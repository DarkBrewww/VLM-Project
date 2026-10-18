"""H1 model registry and loader: ``load_model(name, device, dtype) -> ModelBundle`` (qwen branch only in Phase 0).

A bundle holds the model, its processor and tokenizer, the device and dtype, the canvas side (448, S4), the
number of LLM layers, and the single-token yes/no ids. ``bundle.build_inputs(question, image | None)`` builds
the chat inputs and finds the image-token positions in ``input_ids``; ``next_token_logits`` runs one forward
and returns the logits at the first assistant position (the last prompt token); ``greedy_generate`` is the
H5 greedy-decoding check.

Ported from smoke_test/smoke_test.py (ModelBundle, ModelInputs, load_model, reload_model, build_inputs,
score_yes_no, greedy_generate). Kept: the prompt ("<question>\\nAnswer the question using a single word."),
the processor with min_pixels == max_pixels == 448 * 448, sdpa attention, float16 by default, the letterbox
fill = the image-normalization mean, logits_to_keep=1 with use_cache=False, and plain argmax decoding for the
greedy check. Changes:
- Models are looked up by short name ("qwen"); internvl and llava raise NotImplementedError until Phase 1.
- ``build_inputs`` takes the image the model is shown (a condition's output, or None for a text-only chat)
  and letterboxes it onto the canvas; a canvas that is already image_side x image_side passes through
  unchanged. Conditions are applied by the caller (vlmhall.conditions).
- Inputs carry ``image_token_positions``; a canvas that does not give (image_side / 28)^2 visual tokens raises.
- The bundle records ``n_layers`` (LLM decoder layers) and ``unload()`` frees the weights before a reload.
- Scoring math (logsumexp over yes/no variants, p_yes) lives in vlmhall.scoring; this module returns logits.
- ``image_mode="native"`` (qwen only, SPEC R1.5 / S4): the processor keeps its own min/max pixels (the model's
  preprocessor_config), the image is not letterboxed, and the visual-token count comes from image_grid_thw.

Weights are always loaded unquantized in the requested dtype (SPEC I6).
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image

from vlmhall.conditions import IMAGE_SIDE, letterbox
from vlmhall.device import DTYPES, check_versions, resolve_device, resolve_dtype
from vlmhall.scoring import NO_VARIANTS, YES_VARIANTS, single_token_ids

log = logging.getLogger(__name__)

# Registry: short name -> Hugging Face model id. Phase 1 adds internvl and llava.
MODEL_IDS: dict[str, str] = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct"}
PHASE1_MODELS: tuple[str, ...] = ("internvl", "llava")
KNOWN_MODELS: tuple[str, ...] = (*MODEL_IDS, *PHASE1_MODELS)

PROMPT_SUFFIX = "Answer the question using a single word."
# Qwen2.5-VL: 14 px patches merged 2x2, so one visual token per 28 x 28 px; 448 x 448 = 256 visual tokens.
QWEN_PATCH_PX = 28
QWEN_MERGE_SIZE = 2
IMAGE_MODES: tuple[str, ...] = ("letterbox", "native")  # native: the processor's own resolution (R1.5)
NATIVE_MODELS: tuple[str, ...] = ("qwen",)
GREEDY_MAX_NEW_TOKENS = 3


# --------------------------------------------------------------------------- pure helpers

def model_id(name: str) -> str:
    """Hugging Face id for a registry name; NotImplementedError for internvl / llava (Phase 1) and unknown names."""
    if name in MODEL_IDS:
        return MODEL_IDS[name]
    if name in PHASE1_MODELS:
        raise NotImplementedError(f"model {name!r} comes in Phase 1; Phase 0 implements only {list(MODEL_IDS)}")
    raise NotImplementedError(f"unknown model {name!r}; known: {', '.join(KNOWN_MODELS)}")


def check_image_side(image_side: int, patch_px: int = QWEN_PATCH_PX) -> int:
    if image_side <= 0 or image_side % patch_px:
        raise ValueError(f"image_side must be a positive multiple of {patch_px} (14 px patches, 2x2 merge), "
                         f"got {image_side}")
    return image_side


def qwen_visual_tokens(image_side: int) -> int:
    """Visual tokens Qwen2.5-VL gives an image_side x image_side canvas: (image_side / 28)^2 (256 at 448)."""
    return (check_image_side(image_side) // QWEN_PATCH_PX) ** 2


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


def pad_fill_from_mean(image_mean: Sequence[float]) -> tuple[int, int, int]:
    """Letterbox fill colour: the normalization mean in 0-255, so padded pixels normalize to about 0."""
    fill = tuple(int(round(255 * float(m))) for m in image_mean)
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

    @property
    def tokenizer(self) -> Any:
        return self.processor.tokenizer

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    @property
    def expected_visual_tokens(self) -> int | None:
        """Visual tokens per image: (image_side / 28)^2 on the letterbox canvas; None in native mode (varies)."""
        return None if self.image_mode == "native" else qwen_visual_tokens(self.image_side)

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
        enc = self.processor(text=[prompt], images=None if shown is None else [shown], return_tensors="pt")
        positions = image_token_positions(enc["input_ids"], self.image_token_id)
        if shown is None:
            expected, where = 0, "a text-only chat"
        elif native:
            merge = int(getattr(self.processor.image_processor, "merge_size", QWEN_MERGE_SIZE))
            grid = enc["image_grid_thw"][0]
            expected = qwen_grid_visual_tokens(grid, merge)
            where = f"image_grid_thw {list(grid.tolist())} (native {shown.size[0]}x{shown.size[1]} image)"
        else:
            expected = qwen_visual_tokens(self.image_side)
            where = f"a {self.image_side}x{self.image_side} canvas (S4); did the processor resize it?"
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
                "token_ids": self.token_report}


# --------------------------------------------------------------------------- loader

def _yes_no_ids(tokenizer: Any) -> tuple[list[int], list[int], dict[str, Any]]:
    yes_ids, yes_report = single_token_ids(tokenizer, YES_VARIANTS)
    no_ids, no_report = single_token_ids(tokenizer, NO_VARIANTS)
    if set(yes_ids) & set(no_ids):
        raise RuntimeError(f"yes and no token ids overlap: {yes_ids} {no_ids}")
    report = {"yes": yes_report, "no": no_report, "yes_ids_used": yes_ids, "no_ids_used": no_ids}
    return yes_ids, no_ids, report


def _load_qwen(device: str, dtype: str, image_side: int, image_mode: str = "letterbox") -> ModelBundle:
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
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        mid, dtype=DTYPES[dtype], attn_implementation="sdpa", device_map=device,
    ).eval()
    yes_ids, no_ids, report = _yes_no_ids(processor.tokenizer)
    n_layers = n_llm_layers(model.config)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("loaded %s: %.2fB params, %s on %s, attention=%s, image processor=%s, %d LLM layers, image mode %s",
             mid, n_params / 1e9, dtype, device, getattr(model.config, "_attn_implementation", None),
             type(processor.image_processor).__name__, n_layers, image_mode)
    return ModelBundle(
        name="qwen", model_id=mid, model=model, processor=processor, device=torch.device(device), dtype=dtype,
        image_side=image_side, pad_fill=pad_fill_from_mean(processor.image_processor.image_mean),
        n_layers=n_layers, yes_ids=yes_ids, no_ids=no_ids, token_report=report,
        image_token_id=int(model.config.image_token_id), image_mode=image_mode,
    )


def load_model(name: str, device: str = "auto", dtype: str = "float16", image_side: int = IMAGE_SIDE,
               image_mode: str = "letterbox") -> ModelBundle:
    """Load a registry model (Phase 0: "qwen") unquantized in `dtype` on `device` ("auto" resolves both).

    image_mode "native" (qwen only) feeds images at the processor's own resolution instead of the canvas.
    """
    model_id(name)  # NotImplementedError for internvl / llava / unknown names, before any download
    check_image_side(image_side)
    check_image_mode(name, image_mode)
    device = resolve_device(device)
    dtype = resolve_dtype(dtype, device)
    check_versions()
    loaders = {"qwen": _load_qwen}
    return loaders[name](device, dtype, image_side, image_mode)
