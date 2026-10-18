"""H1 model registry and loader: ``load_model(name, device, dtype) -> ModelBundle`` (qwen, internvl, llava).

A bundle holds the model, its processor and tokenizer, the device and dtype, the canvas side (448 for qwen and
internvl, 336 for llava; S4), the number of LLM layers, and the single-token yes/no ids.
``bundle.build_inputs(question, image | None)`` builds
the chat inputs and finds the image-token positions in ``input_ids``; ``next_token_logits`` runs one forward
and returns the logits at the first assistant position (the last prompt token); ``greedy_generate`` is the
H5 greedy-decoding check.

Ported from smoke_test/smoke_test.py (ModelBundle, ModelInputs, load_model, reload_model, build_inputs,
score_yes_no, greedy_generate). Kept: the prompt ("<question>\\nAnswer the question using a single word."),
the processor with min_pixels == max_pixels == 448 * 448, sdpa attention, float16 by default, the letterbox
fill = the image-normalization mean, logits_to_keep=1 with use_cache=False, and plain argmax decoding for the
greedy check. Changes:
- Models are looked up by short name ("qwen", "internvl", "llava"); unknown names raise NotImplementedError.
  The canvas side defaults to the model's own (MODEL_CANVAS).
- ``build_inputs`` takes the image the model is shown (a condition's output, or None for a text-only chat)
  and letterboxes it onto the canvas; a canvas that is already image_side x image_side passes through
  unchanged. Conditions are applied by the caller (vlmhall.conditions).
- Inputs carry ``image_token_positions``; a canvas that does not give the model's visual-token count
  ((image_side / 28)^2 for qwen, 256 for internvl's single 448 tile, 576 for llava's 336 image) raises.
- The bundle records ``n_layers`` (LLM decoder layers) and ``unload()`` frees the weights before a reload.
- Scoring math (logsumexp over yes/no variants, p_yes) lives in vlmhall.scoring; this module returns logits.
- ``image_mode="native"`` (qwen only, SPEC R1.5 / S4): the processor keeps its own min/max pixels (the model's
  preprocessor_config), the image is not letterboxed, and the visual-token count comes from image_grid_thw.

internvl (OpenGVLab/InternVL3-2B-hf, the transformers-native InternVLForConditionalGeneration): one 448 x 448
tile per image (``crop_to_patches=False`` on every image call, so no dynamic tiling and no thumbnail), 14 px
patches pixel-shuffled by 0.5 -> 16 x 16 = 256 ``<IMG_CONTEXT>`` tokens; the processor's own chat template
(no system prompt); letterbox fill = the processor's image_mean (ImageNet mean); n_layers = the Qwen2 LLM's
decoder layers (text_config).

llava (llava-hf/llava-1.5-7b-hf, LlavaForConditionalGeneration): the CLIP ViT-L/14 tower takes one fixed
336 x 336 image of 14 px patches (24 x 24); vision_feature_select_strategy "default" drops the CLS feature, so
576 ``<image>`` tokens; the processor's own LLaVA-1.5 chat template ("USER: <image>\\n<text> ASSISTANT:", no
system prompt); the CLIP image processor (shortest edge 336, centre crop 336) maps a 336 canvas to itself;
letterbox fill = the CLIP image_mean truncated as in LLaVA's own expand2square pad (int(255 * m), (122, 116,
104)), so the canvas matches the LLaVA-1.5 "pad" protocol (external/README.md); n_layers = the Vicuna LLM's
32 decoder layers (text_config).

``device_map="auto"`` (CUDA only; needs accelerate) spreads the model over all visible GPUs (llava on Kaggle's
T4 x2); inputs go to the device of the input embeddings, and a placement that offloads any module to the CPU or
disk raises. ``device_map=None`` (default) puts the whole model on `device`, as before.

Weights are always loaded unquantized in the requested dtype (SPEC I6).
"""

from __future__ import annotations

import gc
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image

from vlmhall.conditions import IMAGE_SIDE, letterbox
from vlmhall.device import DTYPES, check_versions, resolve_device, resolve_dtype
from vlmhall.scoring import NO_VARIANTS, YES_VARIANTS, single_token_ids

log = logging.getLogger(__name__)

# Registry: short name -> Hugging Face model id.
MODEL_IDS: dict[str, str] = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf",
                             "llava": "llava-hf/llava-1.5-7b-hf"}
KNOWN_MODELS: tuple[str, ...] = tuple(MODEL_IDS)

PROMPT_SUFFIX = "Answer the question using a single word."
# Qwen2.5-VL: 14 px patches merged 2x2, so one visual token per 28 x 28 px; 448 x 448 = 256 visual tokens.
QWEN_PATCH_PX = 28
QWEN_MERGE_SIZE = 2
# InternVL3: the vision tower takes one fixed 448 x 448 tile of 14 px patches (32 x 32), pixel-shuffled by
# downsample_ratio 0.5 to 16 x 16 = 256 visual tokens.
INTERNVL_TILE_PX = 448
INTERNVL_PATCH_PX = 14
INTERNVL_DOWNSAMPLE = 0.5
# Processor kwargs on every image call: one tile, no dynamic tiling (the processor's own default is
# crop_to_patches=True, which overrides the preprocessor_config's False and tiles non-square inputs).
INTERNVL_IMAGE_KWARGS: dict[str, Any] = {"crop_to_patches": False}
# LLaVA-1.5: CLIP ViT-L/14 at a fixed 336 px (24 x 24 patches); select strategy "default" drops the CLS
# feature (576 visual tokens), "full" keeps it (577).
LLAVA_IMAGE_PX = 336
LLAVA_PATCH_PX = 14
LLAVA_SELECT_STRATEGIES: tuple[str, ...] = ("default", "full")
LLAVA_PAD_ROUNDING = "floor"  # LLaVA's expand2square fill: tuple(int(x * 255) for x in image_mean)
# Canvas side per model when load_model gets image_side=None (S4: 448 qwen / internvl, 336 llava).
MODEL_CANVAS: dict[str, int] = {"qwen": IMAGE_SIDE, "internvl": INTERNVL_TILE_PX, "llava": LLAVA_IMAGE_PX}
PAD_ROUNDINGS: tuple[str, ...] = ("round", "floor")
IMAGE_MODES: tuple[str, ...] = ("letterbox", "native")  # native: the processor's own resolution (R1.5)
NATIVE_MODELS: tuple[str, ...] = ("qwen",)
# device_map values besides None (the whole model on `device`): accelerate placement over all visible GPUs.
DEVICE_MAPS: tuple[str, ...] = ("auto",)
OFFLOAD_DEVICES: tuple[str, ...] = ("cpu", "disk", "meta")  # a module placed here is not on a GPU
GREEDY_MAX_NEW_TOKENS = 3


# --------------------------------------------------------------------------- pure helpers

def model_id(name: str) -> str:
    """Hugging Face id for a registry name; NotImplementedError for unknown names."""
    if name in MODEL_IDS:
        return MODEL_IDS[name]
    raise NotImplementedError(f"unknown model {name!r}; known: {', '.join(KNOWN_MODELS)}")


def default_image_side(name: str) -> int:
    """The model's own canvas side (MODEL_CANVAS): 448 for qwen and internvl, 336 for llava."""
    model_id(name)
    return MODEL_CANVAS[name]


def check_image_side(image_side: int, patch_px: int = QWEN_PATCH_PX) -> int:
    if image_side <= 0 or image_side % patch_px:
        raise ValueError(f"image_side must be a positive multiple of {patch_px} (14 px patches, 2x2 merge), "
                         f"got {image_side}")
    return image_side


def qwen_visual_tokens(image_side: int) -> int:
    """Visual tokens Qwen2.5-VL gives an image_side x image_side canvas: (image_side / 28)^2 (256 at 448)."""
    return (check_image_side(image_side) // QWEN_PATCH_PX) ** 2


def internvl_visual_tokens(tile_px: int = INTERNVL_TILE_PX, patch_px: int = INTERNVL_PATCH_PX,
                           downsample_ratio: float = INTERNVL_DOWNSAMPLE) -> int:
    """Visual tokens of one InternVL tile: ((tile_px / patch_px) * downsample_ratio)^2 (256 for 448, 14, 0.5)."""
    if tile_px <= 0 or patch_px <= 0 or tile_px % patch_px:
        raise ValueError(f"tile side {tile_px} is not a positive multiple of the {patch_px} px patch")
    side = (tile_px // patch_px) * float(downsample_ratio)
    if side <= 0 or side != int(side):
        raise ValueError(f"{tile_px // patch_px} patches per side x downsample_ratio {downsample_ratio} is not a "
                         "whole number of tokens")
    return int(side) ** 2


def llava_visual_tokens(image_px: int = LLAVA_IMAGE_PX, patch_px: int = LLAVA_PATCH_PX,
                        select_strategy: str = "default") -> int:
    """Visual tokens of one LLaVA image: (image_px / patch_px)^2 patch features, + 1 (CLS) for strategy "full".

    576 for 336 px, 14 px patches and the "default" strategy (LLaVA-1.5).
    """
    if image_px <= 0 or patch_px <= 0 or image_px % patch_px:
        raise ValueError(f"image side {image_px} is not a positive multiple of the {patch_px} px patch")
    if select_strategy not in LLAVA_SELECT_STRATEGIES:
        raise ValueError(f"unknown vision_feature_select_strategy {select_strategy!r}; "
                         f"known: {list(LLAVA_SELECT_STRATEGIES)}")
    return (image_px // patch_px) ** 2 + (1 if select_strategy == "full" else 0)


def check_model_image_side(name: str, image_side: int) -> int:
    """The canvas side a model accepts: qwen any positive multiple of 28; internvl exactly its 448 tile; llava
    exactly its 336 px CLIP input."""
    fixed = {"internvl": (INTERNVL_TILE_PX, "one fixed {s} x {s} tile"),
             "llava": (LLAVA_IMAGE_PX, "one fixed {s} x {s} image (the CLIP tower's input)")}
    if name in fixed:
        side, what = fixed[name]
        if image_side != side:
            raise ValueError(f"{name} takes {what.format(s=side)}; image_side must be {side}, got {image_side}")
        return image_side
    if name == "qwen":
        return check_image_side(image_side)
    raise ValueError(f"no canvas rule for model {name!r}")


def canvas_visual_tokens(name: str, image_side: int) -> int:
    """Visual tokens one image_side x image_side canvas gives model `name` (256 at 448 for qwen and internvl,
    576 at 336 for llava)."""
    if name == "internvl":
        return internvl_visual_tokens(check_model_image_side(name, image_side))
    if name == "llava":
        return llava_visual_tokens(check_model_image_side(name, image_side))
    if name == "qwen":
        return qwen_visual_tokens(image_side)
    raise ValueError(f"no visual-token rule for model {name!r}")


def qwen_grid_visual_tokens(grid_thw: Any, merge_size: int = QWEN_MERGE_SIZE) -> int:
    """Visual tokens of one image from its image_grid_thw (t, h, w patches): t * h * w / merge_size^2."""
    t, h, w = (int(v) for v in (grid_thw.tolist() if isinstance(grid_thw, torch.Tensor) else grid_thw))
    n, rem = divmod(t * h * w, merge_size * merge_size)
    if rem or n <= 0:
        raise ValueError(f"image_grid_thw {[t, h, w]} is not a whole number of {merge_size}x{merge_size} merges")
    return n


def check_image_mode(name: str, image_mode: str) -> str:
    if image_mode not in IMAGE_MODES:
        raise ValueError(f"unknown image_mode {image_mode!r}; choose from {list(IMAGE_MODES)}")
    if image_mode == "native" and name not in NATIVE_MODELS:
        raise ValueError(f"image_mode 'native' is implemented for {list(NATIVE_MODELS)} only, not {name!r}")
    return image_mode


def prompt_text(question: str, suffix: str = PROMPT_SUFFIX) -> str:
    return f"{question.strip()}\n{suffix}"


def chat_messages(question: str, with_image: bool, suffix: str = PROMPT_SUFFIX) -> list[dict[str, Any]]:
    """One user turn: an image entry (only if with_image) followed by the question + answer instruction.

    A text-only chat has no image entry, so no image placeholder tokens at all. The question keeps its
    wording ("... in the image?") in both cases (SPEC §0: the text-only prompt is the language-prior baseline).
    """
    content: list[dict[str, Any]] = [{"type": "image"}] if with_image else []
    content.append({"type": "text", "text": prompt_text(question, suffix)})
    return [{"role": "user", "content": content}]


def pad_fill_from_mean(image_mean: Sequence[float], rounding: str = "round") -> tuple[int, int, int]:
    """Letterbox fill colour: the normalization mean in 0-255, so padded pixels normalize to about 0.

    rounding "round" (qwen, internvl): round(255 * m). "floor" (llava): int(255 * m), the fill of LLaVA's own
    expand2square pad, (122, 116, 104) for the CLIP mean (rounding would give (123, 117, 104)).
    """
    if rounding not in PAD_ROUNDINGS:
        raise ValueError(f"unknown rounding {rounding!r}; choose from {list(PAD_ROUNDINGS)}")
    to_int = (lambda v: int(round(v))) if rounding == "round" else math.floor
    fill = tuple(int(to_int(255 * float(m))) for m in image_mean)
    if len(fill) != 3:
        raise ValueError(f"expected 3 channel means, got {list(image_mean)}")
    return fill  # type: ignore[return-value]


def image_token_positions(input_ids: Any, image_token_id: int) -> list[int]:
    """Indices of the image placeholder tokens in a 1-D sequence or a batch-1 [1, L] input_ids."""
    ids = input_ids if isinstance(input_ids, torch.Tensor) else torch.as_tensor(np.asarray(input_ids))
    if ids.ndim == 2:
        if ids.shape[0] != 1:
            raise ValueError(f"expected a batch of 1, got input_ids of shape {tuple(ids.shape)}")
        ids = ids[0]
    if ids.ndim != 1:
        raise ValueError(f"expected 1-D or [1, L] input_ids, got shape {tuple(ids.shape)}")
    return torch.nonzero(ids == int(image_token_id), as_tuple=False).flatten().tolist()


def n_llm_layers(config: Any) -> int:
    """Number of LLM decoder layers: config.text_config.num_hidden_layers, else config.num_hidden_layers."""
    for cfg in (getattr(config, "text_config", None), config):
        n = getattr(cfg, "num_hidden_layers", None) if cfg is not None else None
        if isinstance(n, int) and n > 0:
            return n
    raise ValueError("config has no num_hidden_layers (neither in text_config nor at the top level)")


def free_memory(device: str | torch.device) -> None:
    """Collect garbage and release cached allocator memory on the device."""
    gc.collect()
    kind = str(device).split(":", 1)[0]
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def check_device_map(device_map: str | None) -> str | None:
    """None (the whole model on one device) or a DEVICE_MAPS value; ValueError otherwise."""
    if device_map is not None and device_map not in DEVICE_MAPS:
        raise ValueError(f"unknown device_map {device_map!r}; choose None or one of {list(DEVICE_MAPS)}")
    return device_map


def hf_device_map(device: str, device_map: str | None) -> str:
    """The from_pretrained(device_map=...) value: the resolved device itself, or "auto" (CUDA only)."""
    if check_device_map(device_map) is None:
        return device
    if str(device).split(":", 1)[0] != "cuda":
        raise ValueError(f"device_map {device_map!r} spreads the model over CUDA GPUs; it needs device 'cuda', "
                         f"got {device!r}")
    return device_map


def placement_summary(hf_map: Mapping[str, Any] | None) -> dict[str, int]:
    """Modules per device in accelerate's model.hf_device_map (int GPU index -> "cuda:<i>"); {} if none."""
    counts: dict[str, int] = {}
    for dev in (hf_map or {}).values():
        key = f"cuda:{dev}" if isinstance(dev, int) else str(dev)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def check_placement(placement: Mapping[str, int]) -> None:
    """Raise if a device_map placement put any module on the CPU or disk (offload: far too slow for a run)."""
    off = {d: n for d, n in placement.items() if str(d).split(":", 1)[0] in OFFLOAD_DEVICES}
    if off:
        raise RuntimeError(f"device_map placed modules off the GPUs {off} (placement {dict(placement)}): the model "
                           "does not fit on the visible GPUs; use more or larger GPUs")


# --------------------------------------------------------------------------- bundle

@dataclass
class ModelInputs:
    tensors: dict[str, Any]
    prompt: str  # chat-template output, before the processor expands the image placeholder
    n_visual_tokens: int
    image_token_positions: list[int] = field(default_factory=list)  # indices into input_ids[0]

    @property
    def has_image(self) -> bool:
        return self.n_visual_tokens > 0


@dataclass
class ModelBundle:
    name: str
    model_id: str
    model: torch.nn.Module | None
    processor: Any
    device: torch.device
    dtype: str  # key of vlmhall.device.DTYPES
    image_side: int
    pad_fill: tuple[int, int, int]
    n_layers: int
    yes_ids: list[int]
    no_ids: list[int]
    token_report: dict[str, Any]
    image_token_id: int
    prompt_suffix: str = PROMPT_SUFFIX
    image_mode: str = "letterbox"  # "native": no letterbox, the processor's own resolution (qwen, R1.5)
    image_kwargs: dict[str, Any] = field(default_factory=dict)  # extra processor kwargs on image calls only
    device_map: str | None = None  # None: the whole model on `device`; "auto": spread over the GPUs
    placement: dict[str, int] = field(default_factory=dict)  # modules per device under a device_map

    @property
    def tokenizer(self) -> Any:
        return self.processor.tokenizer

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    @property
    def expected_visual_tokens(self) -> int | None:
        """Visual tokens per image on the letterbox canvas (canvas_visual_tokens); None in native mode (varies)."""
        return None if self.image_mode == "native" else canvas_visual_tokens(self.name, self.image_side)

    def build_inputs(self, question: str, image: Image.Image | None) -> ModelInputs:
        """Chat inputs for one question; `image` is what the model is shown (None: a text-only chat).

        Letterbox mode puts the image on the image_side canvas; native mode passes it as is (RGB) and the
        processor resizes it to its own pixel range.
        """
        native = self.image_mode == "native"
        if image is None:
            shown = None
        else:
            shown = image.convert("RGB") if native else letterbox(image, self.image_side, self.pad_fill)
        prompt = self.processor.apply_chat_template(
            chat_messages(question, shown is not None, self.prompt_suffix), tokenize=False,
            add_generation_prompt=True)
        if shown is None:
            enc = self.processor(text=[prompt], images=None, return_tensors="pt")
        else:
            enc = self.processor(text=[prompt], images=[shown], return_tensors="pt", **self.image_kwargs)
        positions = image_token_positions(enc["input_ids"], self.image_token_id)
        if shown is None:
            expected, where = 0, "a text-only chat"
        elif native:
            merge = int(getattr(self.processor.image_processor, "merge_size", QWEN_MERGE_SIZE))
            grid = enc["image_grid_thw"][0]
            expected = qwen_grid_visual_tokens(grid, merge)
            where = f"image_grid_thw {list(grid.tolist())} (native {shown.size[0]}x{shown.size[1]} image)"
        else:
            expected = canvas_visual_tokens(self.name, self.image_side)
            where = (f"a {self.image_side}x{self.image_side} canvas (S4); did the processor resize or tile it "
                     f"(image kwargs {self.image_kwargs})?")
        if len(positions) != expected:
            raise RuntimeError(f"{len(positions)} image tokens in input_ids, expected {expected} for {where}")
        tensors = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
        if isinstance(tensors.get("pixel_values"), torch.Tensor):
            tensors["pixel_values"] = tensors["pixel_values"].to(self.torch_dtype)
        return ModelInputs(tensors=tensors, prompt=prompt, n_visual_tokens=len(positions),
                           image_token_positions=positions)

    def _require_model(self) -> torch.nn.Module:
        if self.model is None:
            raise RuntimeError(f"{self.name}: the model was unloaded")
        return self.model

    @torch.inference_mode()
    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        """One forward; float32 CPU logits [vocab] at the first assistant position (the last prompt token)."""
        out = self._require_model()(**inputs.tensors, use_cache=False, logits_to_keep=1)
        return out.logits[0, -1].float().cpu()  # copying to the CPU waits for the device

    @torch.inference_mode()
    def greedy_generate(self, inputs: ModelInputs,
                        max_new_tokens: int = GREEDY_MAX_NEW_TOKENS) -> tuple[list[int], str]:
        """Plain argmax decoding: (new token ids, decoded text without special tokens)."""
        # Qwen's generation_config ships do_sample=True and repetition_penalty=1.05; override both so this
        # is plain argmax decoding, comparable with the forward-pass logits (as in the smoke test).
        out = self._require_model().generate(**inputs.tensors, max_new_tokens=max_new_tokens, do_sample=False,
                                             num_beams=1, repetition_penalty=1.0)
        new_ids = out[0, inputs.tensors["input_ids"].shape[1]:].tolist()
        return new_ids, self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def unload(self) -> None:
        """Drop the weights and free device memory (before a dtype reload or the next model)."""
        self.model = None
        free_memory(self.device)

    def info(self) -> dict[str, Any]:
        """Model facts for a run's meta.json."""
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "device": str(self.device),
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "n_layers": self.n_layers,
                "image_token_id": self.image_token_id, "expected_visual_tokens": self.expected_visual_tokens,
                "prompt_suffix": self.prompt_suffix, "image_mode": self.image_mode,
                "image_kwargs": dict(self.image_kwargs), "device_map": self.device_map,
                "placement": dict(self.placement), "token_ids": self.token_report}


# --------------------------------------------------------------------------- loader

def _yes_no_ids(tokenizer: Any) -> tuple[list[int], list[int], dict[str, Any]]:
    yes_ids, yes_report = single_token_ids(tokenizer, YES_VARIANTS)
    no_ids, no_report = single_token_ids(tokenizer, NO_VARIANTS)
    if set(yes_ids) & set(no_ids):
        raise RuntimeError(f"yes and no token ids overlap: {yes_ids} {no_ids}")
    report = {"yes": yes_report, "no": no_report, "yes_ids_used": yes_ids, "no_ids_used": no_ids}
    return yes_ids, no_ids, report


def _from_pretrained(cls: Any, mid: str, device: str, dtype: str,
                     device_map: str | None) -> tuple[torch.nn.Module, dict[str, int], torch.device]:
    """Unquantized weights in `dtype` with sdpa attention -> (model, placement, input device).

    device_map None: the whole model on `device` (the inputs' device). "auto": accelerate spreads it over the
    visible GPUs; the inputs go to the input embeddings' device, and any CPU/disk offload raises.
    """
    model = cls.from_pretrained(mid, dtype=DTYPES[dtype], attn_implementation="sdpa",
                                device_map=hf_device_map(device, device_map)).eval()
    if device_map is None:
        return model, {}, torch.device(device)
    placement = placement_summary(getattr(model, "hf_device_map", None))
    try:
        check_placement(placement)
    except RuntimeError:
        del model
        free_memory(device)
        raise
    return model, placement, torch.device(model.get_input_embeddings().weight.device)


def _load_qwen(device: str, dtype: str, image_side: int, image_mode: str = "letterbox",
               device_map: str | None = None) -> ModelBundle:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    mid = MODEL_IDS["qwen"]
    pixels = image_side * image_side
    if image_mode == "native":
        # R1.5: the processor's own min/max pixels (preprocessor_config.json), so smart_resize keeps about the
        # image's native size (rounded to multiples of 28 px).
        processor = AutoProcessor.from_pretrained(mid)
    else:
        # Inputs are already image_side x image_side canvases; min == max == that area makes the processor's
        # smart_resize map them to themselves. On their own, equal min/max pixels do NOT fix the token count,
        # because smart_resize keeps the aspect ratio.
        processor = AutoProcessor.from_pretrained(mid, min_pixels=pixels, max_pixels=pixels)
    model, placement, input_device = _from_pretrained(Qwen2_5_VLForConditionalGeneration, mid, device, dtype,
                                                      device_map)
    yes_ids, no_ids, report = _yes_no_ids(processor.tokenizer)
    n_layers = n_llm_layers(model.config)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("loaded %s: %.2fB params, %s on %s (device_map %s, placement %s), attention=%s, image processor=%s, "
             "%d LLM layers, image mode %s", mid, n_params / 1e9, dtype, input_device, device_map, placement,
             getattr(model.config, "_attn_implementation", None), type(processor.image_processor).__name__,
             n_layers, image_mode)
    return ModelBundle(
        name="qwen", model_id=mid, model=model, processor=processor, device=input_device, dtype=dtype,
        image_side=image_side, pad_fill=pad_fill_from_mean(processor.image_processor.image_mean),
        n_layers=n_layers, yes_ids=yes_ids, no_ids=no_ids, token_report=report,
        image_token_id=int(model.config.image_token_id), image_mode=image_mode, device_map=device_map,
        placement=placement,
    )


def _first_int(v: Any) -> int:
    """An int from a side given as an int or a [h, w] pair (must be square)."""
    if isinstance(v, (list, tuple)):
        if len(v) != 2 or int(v[0]) != int(v[1]):
            raise ValueError(f"expected a square [h, w] size, got {list(v)}")
        return int(v[0])
    return int(v)


def _size_value(size: Any, key: str) -> Any:
    """size[key] of an image processor's `size` / `crop_size` (a dict or a SizeDict-like object), else None."""
    return size.get(key) if isinstance(size, dict) else getattr(size, key, None)


def _size_hw(size: Any) -> tuple[int, int]:
    """(height, width) of an image processor's `size` (a dict or a SizeDict-like object)."""
    h, w = _size_value(size, "height"), _size_value(size, "width")
    if h is None or w is None:
        raise ValueError(f"image processor size has no height/width: {size}")
    return int(h), int(w)


def internvl_layout(config: Any, processor: Any, image_side: int) -> dict[str, Any]:
    """Check that the InternVL config and processor give one image_side tile of 256 tokens; return the facts.

    Raises ValueError if the vision tower's tile, the image processor's resize target, the pixel-shuffle token
    count and the processor's image_seq_length disagree, or if the image-token ids differ.
    """
    vis = config.vision_config
    tile = _first_int(vis.image_size)
    patch = _first_int(vis.patch_size)
    ratio = float(config.downsample_ratio)
    resize_hw = _size_hw(processor.image_processor.size)
    tokens = internvl_visual_tokens(tile, patch, ratio)
    seq_len = int(processor.image_seq_length)
    problems = []
    if tile != image_side:
        problems.append(f"vision tower tile {tile} px != image_side {image_side}")
    if resize_hw != (image_side, image_side):
        problems.append(f"image processor resizes to {resize_hw}, not {image_side}x{image_side}")
    if tokens != seq_len:
        problems.append(f"pixel-shuffle gives {tokens} tokens per tile, processor image_seq_length is {seq_len}")
    if tokens != internvl_visual_tokens():
        problems.append(f"{tokens} tokens per tile, expected {internvl_visual_tokens()} (448 px, 14 px, 0.5)")
    proc_id = getattr(processor, "image_token_id", None)
    if proc_id is not None and int(proc_id) != int(config.image_token_id):
        problems.append(f"processor image_token_id {proc_id} != config image_token_id {config.image_token_id}")
    if problems:
        raise ValueError("InternVL layout mismatch: " + "; ".join(problems))
    return {"tile_px": tile, "patch_px": patch, "downsample_ratio": ratio, "visual_tokens": tokens,
            "image_token_id": int(config.image_token_id)}


def _load_internvl(device: str, dtype: str, image_side: int, image_mode: str = "letterbox",
                   device_map: str | None = None) -> ModelBundle:
    from transformers import AutoProcessor, InternVLForConditionalGeneration

    mid = MODEL_IDS["internvl"]
    check_image_mode("internvl", image_mode)  # letterbox only
    processor = AutoProcessor.from_pretrained(mid)
    model, placement, input_device = _from_pretrained(InternVLForConditionalGeneration, mid, device, dtype,
                                                      device_map)
    layout = internvl_layout(model.config, processor, image_side)
    yes_ids, no_ids, report = _yes_no_ids(processor.tokenizer)
    n_layers = n_llm_layers(model.config)
    n_params = sum(p.numel() for p in model.parameters())
    vis_attn = getattr(getattr(model.config, "vision_config", None), "_attn_implementation", None)
    log.info("loaded %s: %.2fB params, %s on %s (device_map %s, placement %s), attention=%s (vision %s), "
             "processor=%s / %s, %d LLM layers, tile %d px -> %d visual tokens, image kwargs %s", mid,
             n_params / 1e9, dtype, input_device, device_map, placement,
             getattr(model.config, "_attn_implementation", None), vis_attn, type(processor).__name__,
             type(processor.image_processor).__name__, n_layers, layout["tile_px"], layout["visual_tokens"],
             INTERNVL_IMAGE_KWARGS)
    return ModelBundle(
        name="internvl", model_id=mid, model=model, processor=processor, device=input_device, dtype=dtype,
        image_side=image_side, pad_fill=pad_fill_from_mean(processor.image_processor.image_mean),
        n_layers=n_layers, yes_ids=yes_ids, no_ids=no_ids, token_report=report,
        image_token_id=layout["image_token_id"], image_mode=image_mode, image_kwargs=dict(INTERNVL_IMAGE_KWARGS),
        device_map=device_map, placement=placement,
    )


def _config_image_token_id(config: Any) -> int:
    """config.image_token_id (older LLaVA configs call it image_token_index)."""
    for attr in ("image_token_id", "image_token_index"):
        v = getattr(config, attr, None)
        if v is not None:
            return int(v)
    raise ValueError("config has no image_token_id / image_token_index")


def llava_layout(config: Any, processor: Any, image_side: int) -> dict[str, Any]:
    """Check that the LLaVA config and processor give one image_side image of 576 tokens; return the facts.

    Raises ValueError if the CLIP tower's input side, the image processor's resize / centre-crop target, the
    model's and the processor's visual-token counts (patch grid, select strategy, num_additional_image_tokens)
    or the image-token ids disagree.
    """
    vis = config.vision_config
    side = _first_int(vis.image_size)
    patch = _first_int(vis.patch_size)
    strategy = str(config.vision_feature_select_strategy)
    tokens = llava_visual_tokens(side, patch, strategy)
    ip = processor.image_processor
    problems = []
    if side != image_side:
        problems.append(f"vision tower input {side} px != image_side {image_side}")
    shortest = _size_value(ip.size, "shortest_edge")
    if shortest is not None:
        if int(shortest) != image_side:
            problems.append(f"image processor resizes the shortest edge to {shortest}, not {image_side}")
    elif _size_hw(ip.size) != (image_side, image_side):
        problems.append(f"image processor resizes to {_size_hw(ip.size)}, not {image_side}x{image_side}")
    if getattr(ip, "do_center_crop", False) and _size_hw(ip.crop_size) != (image_side, image_side):
        problems.append(f"image processor centre-crops to {_size_hw(ip.crop_size)}, not {image_side}x{image_side}")
    proc_strategy = getattr(processor, "vision_feature_select_strategy", None)
    if proc_strategy is not None and str(proc_strategy) != strategy:
        problems.append(f"processor select strategy {proc_strategy!r} != config {strategy!r}")
    proc_patch = getattr(processor, "patch_size", None)
    if proc_patch is not None:
        extra = int(getattr(processor, "num_additional_image_tokens", 0) or 0)
        proc_tokens = (image_side // int(proc_patch)) ** 2 + extra - (1 if proc_strategy == "default" else 0)
        if proc_tokens != tokens:
            problems.append(f"the processor expands <image> to {proc_tokens} tokens, the model gives {tokens}")
    if tokens != llava_visual_tokens():
        problems.append(f"{tokens} visual tokens, expected {llava_visual_tokens()} (336 px, 14 px, 'default')")
    token_id = _config_image_token_id(config)
    proc_id = getattr(processor, "image_token_id", None)
    if proc_id is not None and int(proc_id) != token_id:
        problems.append(f"processor image_token_id {proc_id} != config image_token_id {token_id}")
    if problems:
        raise ValueError("LLaVA layout mismatch: " + "; ".join(problems))
    return {"image_px": side, "patch_px": patch, "select_strategy": strategy,
            "vision_feature_layer": getattr(config, "vision_feature_layer", None), "visual_tokens": tokens,
            "image_token_id": token_id}


def _load_llava(device: str, dtype: str, image_side: int, image_mode: str = "letterbox",
                device_map: str | None = None) -> ModelBundle:
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    mid = MODEL_IDS["llava"]
    check_image_mode("llava", image_mode)  # letterbox only
    processor = AutoProcessor.from_pretrained(mid)
    model, placement, input_device = _from_pretrained(LlavaForConditionalGeneration, mid, device, dtype, device_map)
    layout = llava_layout(model.config, processor, image_side)
    yes_ids, no_ids, report = _yes_no_ids(processor.tokenizer)
    n_layers = n_llm_layers(model.config)
    n_params = sum(p.numel() for p in model.parameters())
    vis_attn = getattr(getattr(model.config, "vision_config", None), "_attn_implementation", None)
    log.info("loaded %s: %.2fB params, %s on %s (device_map %s, placement %s), attention=%s (vision %s), "
             "processor=%s / %s, %d LLM layers, %d px image -> %d visual tokens (select %s, feature layer %s)",
             mid, n_params / 1e9, dtype, input_device, device_map, placement,
             getattr(model.config, "_attn_implementation", None), vis_attn, type(processor).__name__,
             type(processor.image_processor).__name__, n_layers, layout["image_px"], layout["visual_tokens"],
             layout["select_strategy"], layout["vision_feature_layer"])
    return ModelBundle(
        name="llava", model_id=mid, model=model, processor=processor, device=input_device, dtype=dtype,
        image_side=image_side,
        pad_fill=pad_fill_from_mean(processor.image_processor.image_mean, rounding=LLAVA_PAD_ROUNDING),
        n_layers=n_layers, yes_ids=yes_ids, no_ids=no_ids, token_report=report,
        image_token_id=layout["image_token_id"], image_mode=image_mode, device_map=device_map, placement=placement,
    )


def load_model(name: str, device: str = "auto", dtype: str = "float16", image_side: int | None = None,
               image_mode: str = "letterbox", device_map: str | None = None) -> ModelBundle:
    """Load a registry model ("qwen", "internvl", "llava") unquantized in `dtype` on `device` ("auto" resolves
    both).

    image_side None = the model's own canvas (MODEL_CANVAS). image_mode "native" (qwen only) feeds images at
    the processor's own resolution instead of the canvas. device_map "auto" (CUDA only) spreads the model over
    all visible GPUs. Every argument is checked before any download.
    """
    model_id(name)  # NotImplementedError for unknown names, before any download
    side = default_image_side(name) if image_side is None else image_side
    check_model_image_side(name, side)
    check_image_mode(name, image_mode)
    check_device_map(device_map)
    device = resolve_device(device)
    dtype = resolve_dtype(dtype, device)
    hf_device_map(device, device_map)  # device_map "auto" needs CUDA
    check_versions()
    loaders = {"qwen": _load_qwen, "internvl": _load_internvl, "llava": _load_llava}
    return loaders[name](device, dtype, side, image_mode, device_map)
