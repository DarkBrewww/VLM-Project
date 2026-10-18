"""Shared model loader and yes/no scoring for the three model families.

Every model is scored the same way as in the smoke test: one forward pass, then the
yes/no logits at the first assistant position (the last prompt token). Nothing generated
is parsed, except in the greedy sanity check.

Family-specific details live in FAMILIES; everything else is model-agnostic.
"""
from __future__ import annotations

import gc
import logging
import re
import time
from dataclasses import dataclass, field

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from .conditions import CONDITIONS, ConditionContext, letterbox

log = logging.getLogger("lws")

PROMPT_SUFFIX = "Answer the question using a single word."
YES_VARIANTS = ("Yes", "yes", " Yes")
NO_VARIANTS = ("No", "no", " No")
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    short: str            # used in file names
    note: str = ""


# The three models in the proposal. --model also accepts any local path or Hub id whose
# config.model_type is one of the FAMILIES keys.
MODELS: dict[str, ModelSpec] = {
    "qwen2.5-vl-3b": ModelSpec("Qwen/Qwen2.5-VL-3B-Instruct", "qwen2.5-vl-3b"),
    "internvl3-2b": ModelSpec("OpenGVLab/InternVL3-2B-hf", "internvl3-2b",
                              "the -hf repo is the Transformers-native port; the original repo needs trust_remote_code"),
    "llava-1.5-7b": ModelSpec("llava-hf/llava-1.5-7b-hf", "llava-1.5-7b"),
}


@dataclass(frozen=True)
class Family:
    default_side: int           # canvas side in px
    side_multiple: int          # the canvas must be a multiple of this
    fixed_side: bool            # True: the vision tower only takes default_side
    load_kwargs: object         # side -> kwargs for AutoProcessor.from_pretrained
    image_kwargs: dict = field(default_factory=dict)  # extra processor kwargs when an image is passed


FAMILIES: dict[str, Family] = {
    # 14 px patches merged 2x2: one visual token per 28x28 px, so 448x448 -> 256 tokens.
    # min == max == side^2 makes smart_resize map the square canvas to itself.
    "qwen2_5_vl": Family(448, 28, False, lambda side: {"min_pixels": side * side, "max_pixels": side * side}),
    # One 448x448 tile, pixel-shuffled to 16x16 = 256 tokens. crop_to_patches=False turns off
    # dynamic tiling, which would otherwise add tiles and a thumbnail for non-square inputs.
    "internvl": Family(448, 448, True, lambda side: {}, {"crop_to_patches": False}),
    # CLIP ViT-L/14 at 336 px: 24x24 = 576 tokens. A 336x336 canvas passes through the
    # resize-shortest-edge + centre-crop unchanged.
    "llava": Family(336, 336, True, lambda side: {}),
}


@dataclass
class ModelBundle:
    model_id: str
    family: str
    model: torch.nn.Module | None
    processor: object
    device: torch.device
    device_map: str
    dtype_name: str
    image_side: int
    pad_fill: tuple[int, int, int]
    yes_ids: list[int]
    no_ids: list[int]
    token_report: dict
    image_token_id: int

    @property
    def tokenizer(self):
        return self.processor.tokenizer


@dataclass
class ModelInputs:
    tensors: dict
    prompt: str  # chat-template output, before the processor expands the image placeholder
    n_visual_tokens: int


def resolve_model(name: str) -> tuple[str, str]:
    """Registry key, Hub id or local path -> (model_id, short name for file names)."""
    if name in MODELS:
        return MODELS[name].hf_id, MODELS[name].short
    for spec in MODELS.values():
        if spec.hf_id == name:
            return spec.hf_id, spec.short
    return name, re.sub(r"[^A-Za-z0-9._-]+", "_", name.rstrip("/").split("/")[-1]).lower()


def detect_family(model_id: str) -> str:
    model_type = AutoConfig.from_pretrained(model_id).model_type
    if model_type not in FAMILIES:
        raise SystemExit(f"{model_id}: model_type {model_type!r} is not supported; known: {list(FAMILIES)}")
    return model_type


def _answer_token_ids(tokenizer, variants: tuple[str, ...]) -> tuple[list[int], dict[str, list[int]]]:
    """Single-token encodings of the variants, plus SentencePiece '▁Word' pieces where they exist.

    Byte-level BPE (Qwen, InternVL) has no '▁' pieces, so for those models this is exactly
    the smoke test's token set. LLaMA's tokenizer (LLaVA) emits '▁Yes' after 'ASSISTANT:'.
    """
    report = {v: tokenizer.encode(v, add_special_tokens=False) for v in variants}
    ids = {enc[0] for enc in report.values() if len(enc) == 1}
    unk = tokenizer.unk_token_id
    for v in {v.strip() for v in variants}:
        piece = "▁" + v
        pid = tokenizer.convert_tokens_to_ids(piece)
        if isinstance(pid, int) and pid != unk and tokenizer.convert_ids_to_tokens(pid) == piece:
            report[piece] = [pid]
            ids.add(pid)
    if unk is not None:
        ids.discard(unk)
    if not ids:
        raise RuntimeError(f"none of {variants} encodes to a single token: {report}")
    return sorted(ids), report


def load_model(model_id: str, device: str = "mps", dtype: str = "float16", image_side: int | None = None,
               device_map: str | None = None) -> ModelBundle:
    family = detect_family(model_id)
    fam = FAMILIES[family]
    config = AutoConfig.from_pretrained(model_id)
    if fam.fixed_side:
        vis = config.vision_config.image_size
        native = int(vis[0] if isinstance(vis, (list, tuple)) else vis)
        if image_side not in (None, native):
            log.warning("%s only takes %d px images; ignoring --image-side %s", family, native, image_side)
        image_side = native
    image_side = image_side or fam.default_side
    if image_side % fam.side_multiple:
        raise ValueError(f"image_side must be a multiple of {fam.side_multiple} for {family}")

    processor = AutoProcessor.from_pretrained(model_id, **fam.load_kwargs(image_side))
    if device == "mps" and device_map in (None, "mps"):
        # Loading straight onto MPS segfaulted on macOS 27 / torch 2.14; load on the CPU, then move.
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=DTYPES[dtype], attn_implementation="sdpa").eval().to("mps")
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=DTYPES[dtype], attn_implementation="sdpa", device_map=device_map or device,
        ).eval()
    # With device_map="auto" (e.g. LLaVA-7B split over Kaggle's two T4s) inputs go to the
    # device holding the embeddings, which is the first one.
    split = device_map not in (None, device)
    input_device = model.get_input_embeddings().weight.device if split else torch.device(device)
    yes_ids, yes_report = _answer_token_ids(processor.tokenizer, YES_VARIANTS)
    no_ids, no_report = _answer_token_ids(processor.tokenizer, NO_VARIANTS)
    if set(yes_ids) & set(no_ids):
        raise RuntimeError(f"yes and no token ids overlap: {yes_ids} {no_ids}")
    # Pad (and the gray condition) use the normalization mean, so those pixels normalize to ~0.
    pad_fill = tuple(int(round(255 * m)) for m in processor.image_processor.image_mean)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("loaded %s (%s): %.2fB params, %s on %s, attention=%s, image processor=%s, canvas %d px",
             model_id, family, n_params / 1e9, dtype, device_map or device, model.config._attn_implementation,
             type(processor.image_processor).__name__, image_side)
    return ModelBundle(
        model_id=model_id, family=family, model=model, processor=processor, device=input_device,
        device_map=device_map or device, dtype_name=dtype, image_side=image_side, pad_fill=pad_fill,
        yes_ids=yes_ids, no_ids=no_ids,
        token_report={"yes": yes_report, "no": no_report, "yes_ids_used": yes_ids, "no_ids_used": no_ids},
        image_token_id=int(config.image_token_id),
    )


def reload_model(bundle: ModelBundle, dtype: str) -> ModelBundle:
    n_params = sum(p.numel() for p in bundle.model.parameters())
    bundle.model = None
    gc.collect()
    if bundle.device.type == "mps":
        torch.mps.empty_cache()
    elif bundle.device.type == "cuda":
        torch.cuda.empty_cache()
    if dtype == "float32":
        log.warning("float32 weights need about %.0f GB of memory; on a 16 GB Mac use --fallback-dtype bfloat16",
                    n_params * 4 / 1e9)
    device = bundle.device.type
    device_map = None if bundle.device_map == device else bundle.device_map
    return load_model(bundle.model_id, device, dtype, bundle.image_side, device_map)


def build_inputs(bundle: ModelBundle, question: str, image: Image.Image | None, condition: str,
                 ctx: ConditionContext | None = None) -> ModelInputs:
    transform = CONDITIONS[condition]
    shown = None
    if transform is not None:
        ctx = ctx or ConditionContext(key="", side=bundle.image_side, fill=bundle.pad_fill)
        shown = transform(letterbox(image, bundle.image_side, bundle.pad_fill), ctx)
    text = f"{question.strip()}\n{PROMPT_SUFFIX}"
    content = ([{"type": "image"}] if shown is not None else []) + [{"type": "text", "text": text}]
    prompt = bundle.processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    extra = FAMILIES[bundle.family].image_kwargs if shown is not None else {}
    enc = bundle.processor(text=[prompt], images=None if shown is None else [shown], return_tensors="pt", **extra)
    tensors = {k: v.to(bundle.device) for k, v in enc.items()}
    if "pixel_values" in tensors:
        tensors["pixel_values"] = tensors["pixel_values"].to(DTYPES[bundle.dtype_name])
    n_visual = int((enc["input_ids"] == bundle.image_token_id).sum())
    return ModelInputs(tensors=tensors, prompt=prompt, n_visual_tokens=n_visual)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def score_yes_no(bundle: ModelBundle, inputs: ModelInputs) -> dict:
    """One forward pass; yes/no logits at the first assistant position (the last prompt token)."""
    _sync(bundle.device)
    t0 = time.perf_counter()
    out = bundle.model(**inputs.tensors, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1].float().cpu()  # copying to the CPU waits for the device
    runtime = time.perf_counter() - t0
    finite = bool(torch.isfinite(logits).all())
    yes_logit = torch.logsumexp(logits[bundle.yes_ids], 0).item()
    no_logit = torch.logsumexp(logits[bundle.no_ids], 0).item()
    p_yes = torch.softmax(torch.tensor([yes_logit, no_logit], dtype=torch.float64), 0)[0].item()
    log_probs = torch.log_softmax(logits.double(), 0)
    yes_no_mass = log_probs[bundle.yes_ids + bundle.no_ids].logsumexp(0).exp().item()
    top_id = int(logits.argmax())
    return {"yes_logit": yes_logit, "no_logit": no_logit, "p_yes": p_yes, "yes_no_mass": yes_no_mass,
            "top_id": top_id, "top_token": bundle.tokenizer.convert_ids_to_tokens(top_id),
            "finite": finite, "runtime_s": runtime}


@torch.inference_mode()
def greedy_generate(bundle: ModelBundle, inputs: ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
    # Qwen's generation_config ships do_sample=True and repetition_penalty=1.05; override
    # both so this is plain argmax decoding, comparable with the forward-pass logits.
    out = bundle.model.generate(**inputs.tensors, max_new_tokens=max_new_tokens, do_sample=False,
                                num_beams=1, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
    new_ids = out[0, inputs.tensors["input_ids"].shape[1]:].tolist()
    return new_ids, bundle.tokenizer.decode(new_ids, skip_special_tokens=True)


def first_word(text: str) -> str:
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else ""
