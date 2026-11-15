"""VCD, Visual Contrastive Decoding (Leng et al., CVPR 2024; proposal ref [1]) for POPE (SPEC R4.1), as in the
official code.

Official repo: https://github.com/DAMO-NLP-SG/VCD at commit d6568ff81b8fd306a49e630df44f2db5c2300191 (HEAD of
master on 2026-11-13). Every setting below is cited in SOURCES as file:line in that commit; external/README.md
lists them as well.

Method (vcd_utils/vcd_sample.py:117-161, vcd_utils/vcd_add_noise.py:3-28):
- v' is the image after `noise_step` steps of a 1000-step forward diffusion, applied to the processor's normalized
  pixel tensor: x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps, betas = sigmoid(linspace(-6, 6, 1000)) *
  (0.5e-2 - 1e-5) + 1e-5, abar = cumprod(1 - betas); the noise is drawn once per question and kept for every
  decoding step.
- Per step, two forwards (image v, noised image v') give logits l and l'; the VCD scores are
  (1 + alpha) * l - alpha * l', set to -inf wherever l < log(beta) + max(l) (the adaptive plausibility constraint:
  keep tokens with p(token | v) >= beta * max p).
- The POPE script samples from softmax(VCD scores) (do_sample=True, temperature 1, top_p 1, top_k None: no
  warping) for up to 1024 new tokens; its scorer reads the answer by substring (pope_answer).

Here, POPE is scored both ways (task P3-4): from the VCD scores at the first answer position (yes / no logsumexp,
vlmhall.decoding.masked_yes_no) and by sampling with a per-question seeded generator (vlmhall.decoding). Generation
runs cache-free or, as VCD's own code, with a KV cache per stream (first_token(cache=True); vlmhall.decoding.Stream).

Model-specific detail: Qwen2.5-VL's processor gives pixel_values as flattened patches [n_patches, C * T * P * P]
with the single image copied over the T = temporal_patch_size frames (transformers Qwen2VLImageProcessor.patchify).
The noise is drawn per (patch, channel, pixel) and shared over the T copies, i.e. once per image pixel as in VCD;
4-D pixel tensors (LLaVA, InternVL) get iid noise per element.

Settings for qwen: VCD publishes POPE settings for LLaVA-1.5 (and a Qwen-VL script, not Qwen2.5-VL); this module
uses the LLaVA-1.5 POPE settings for every model.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vlmhall.decoding import DecodeResult, Forwarder, Stream, decode, eos_token_ids, extend_inputs, require_model
from vlmhall.models import ModelInputs

REPO = "https://github.com/DAMO-NLP-SG/VCD"
COMMIT = "d6568ff81b8fd306a49e630df44f2db5c2300191"
NUM_DIFFUSION_STEPS = 1000  # vcd_utils/vcd_add_noise.py:4
BETA_RANGE = (1e-5, 0.5e-2)  # vcd_utils/vcd_add_noise.py:8
SIGMOID_RANGE = (-6.0, 6.0)  # vcd_utils/vcd_add_noise.py:7

SOURCES: dict[str, str] = {
    "alpha": "experiments/cd_scripts/llava1.5_pope.bash:5 (cd_alpha=${5:-1}), passed at :20",
    "beta": "experiments/cd_scripts/llava1.5_pope.bash:6 (cd_beta=${6:-0.2}), passed at :21; the eval script's "
            "own default is 0.1 (experiments/eval/object_hallucination_vqa_llava.py:118)",
    "noise_step": "experiments/cd_scripts/llava1.5_pope.bash:7 (noise_step=${7:-500}), passed at :22",
    "use_cd": "experiments/cd_scripts/llava1.5_pope.bash:19 (--use_cd)",
    "sampling": "experiments/eval/object_hallucination_vqa_llava.py:75-79 (do_sample=True, temperature, top_p, "
                "top_k, max_new_tokens=1024); defaults temperature 1.0, top_p 1, top_k None at :111-113 "
                "(the bash script passes none of them)",
    "seed": "experiments/cd_scripts/llava1.5_pope.bash:1 (seed=${1:-55}); one global transformers.set_seed at "
            "experiments/eval/object_hallucination_vqa_llava.py:121",
    "noise": "vcd_utils/vcd_add_noise.py:3-28 (1000 steps; betas :7-8; alphas_bar_sqrt / one_minus_alphas_bar_sqrt "
             ":12-16; q_x :18-22 with torch.randn_like)",
    "noise_input": "experiments/eval/object_hallucination_vqa_llava.py:57-60 (noise on "
                   "image_processor.preprocess(...)['pixel_values'][0], the normalized tensor)",
    "contrast": "vcd_utils/vcd_sample.py:150 (cutoff = log(cd_beta) + max logit, 'version 2'), :152 "
                "(diffs = (1 + cd_alpha) * logits - cd_alpha * logits_cd), :153 (masked_fill(logits < cutoff, -inf))",
    "sample": "vcd_utils/vcd_sample.py:156-161 (logits_processor and logits_warper, both empty for these settings, "
              "then softmax and torch.multinomial)",
    "cd_stream": "vcd_utils/vcd_sample.py:90, 132-139, 203-206 (a second forward with images_cd and its own "
                 "model_kwargs / cache at every step)",
    "prompt": "experiments/eval/object_hallucination_vqa_llava.py:50 (question + ' Please answer this question with "
              "one word.'), conv_mode llava_v1 at :108",
    "image": "experiments/eval/object_hallucination_vqa_llava.py:57 (image_processor.preprocess: the CLIP processor's "
             "shortest-edge resize and centre crop, no square pad)",
    "parser": "experiments/eval/eval_pope.py:31-53 (lower-case and strip; gt yes: 'yes' in answer -> TP else FN; "
              "gt no: 'no' in answer -> TN else FP)",
    "split": "experiments/cd_scripts/llava1.5_pope.bash:2-3, 16 (coco, type random by default; one run per POPE "
             "question file)",
}

PROTOCOL_DIFFERENCES: tuple[str, ...] = (
    "prompt: ours is '<question>\\nAnswer the question using a single word.' in the model's own chat template; VCD "
    "appends ' Please answer this question with one word.' in LLaVA's llava_v1 conversation (system prompt included)",
    "image: ours is the letterbox canvas (S4; llava's 336 canvas uses LLaVA's pad fill); VCD's POPE script resizes the "
    "shortest edge to 336 and centre-crops",
    "noise: drawn from a per-question seeded torch.Generator (METHOD_SEED_RULE), not the global RNG after "
    "set_seed(55); added to the model-dtype pixel tensor upcast to float32 (VCD adds it to the float32 processor "
    "output, then casts to fp16)",
    "decoding: cache-free in scripts/run_pope.py and in run_bench.py --decode-cache off (vlmhall.decoding); "
    "run_bench.py --decode-cache on (its default) keeps a KV cache per stream, as VCD decodes",
    "checkpoint: llava-hf/llava-1.5-7b-hf (transformers) instead of liuhaotian/llava-v1.5-7b (LLaVA code)",
)


@dataclass(frozen=True)
class VCDParams:
    """VCD settings; the defaults are the official LLaVA-1.5 POPE script's (SOURCES)."""

    alpha: float = 1.0
    beta: float = 0.2
    noise_step: int = 500
    max_new_tokens: int = 1024  # the sampled answer; no temperature / top-p / top-k warping (SOURCES["sampling"])

    def __post_init__(self) -> None:
        if not self.alpha >= 0:
            raise ValueError(f"VCD alpha must be >= 0, got {self.alpha}")
        if not 0 < self.beta <= 1:
            raise ValueError(f"VCD beta must be in (0, 1], got {self.beta}")
        if not 0 <= int(self.noise_step) < NUM_DIFFUSION_STEPS:
            raise ValueError(f"VCD noise_step must be in [0, {NUM_DIFFUSION_STEPS}), got {self.noise_step}")
        if int(self.max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")

    def settings(self) -> dict[str, Any]:
        return {"alpha": float(self.alpha), "beta": float(self.beta), "noise_step": int(self.noise_step),
                "max_new_tokens": int(self.max_new_tokens), "num_diffusion_steps": NUM_DIFFUSION_STEPS,
                "sampling": "softmax over the VCD scores, temperature 1, no top-p / top-k"}


POPE = VCDParams()


def describe(params: VCDParams) -> dict[str, Any]:
    """Settings, published defaults, citations and protocol differences for a run's meta.json."""
    return {"method": "vcd", "settings": params.settings(), "published_defaults": POPE.settings(),
            "matches_published": params == POPE, "repo": REPO, "commit": COMMIT, "sources": dict(SOURCES),
            "protocol_differences": list(PROTOCOL_DIFFERENCES),
            "noise_coefficients": dict(zip(("sqrt_alpha_bar", "sqrt_one_minus_alpha_bar"),
                                           noise_coefficients(params.noise_step), strict=True))}


# --------------------------------------------------------------------------- diffusion noise

def diffusion_schedule(num_steps: int = NUM_DIFFUSION_STEPS) -> tuple[torch.Tensor, torch.Tensor]:
    """(sqrt(abar_t), sqrt(1 - abar_t)) for t = 0 .. num_steps - 1, float32, as vcd_add_noise.py:7-16."""
    betas = torch.linspace(SIGMOID_RANGE[0], SIGMOID_RANGE[1], int(num_steps))
    betas = torch.sigmoid(betas) * (BETA_RANGE[1] - BETA_RANGE[0]) + BETA_RANGE[0]
    alphas_prod = torch.cumprod(1 - betas, dim=0)
    return torch.sqrt(alphas_prod), torch.sqrt(1 - alphas_prod)


def noise_coefficients(noise_step: int, num_steps: int = NUM_DIFFUSION_STEPS) -> tuple[float, float]:
    """(sqrt(abar_t), sqrt(1 - abar_t)) at t = noise_step (0-based index, as alphas_bar_sqrt[t] in VCD)."""
    if not 0 <= int(noise_step) < int(num_steps):
        raise ValueError(f"noise_step must be in [0, {num_steps}), got {noise_step}")
    a, b = diffusion_schedule(num_steps)
    return float(a[int(noise_step)]), float(b[int(noise_step)])


def flat_patch_layout(pixel_values: torch.Tensor, image_processor: Any) -> tuple[int, int, int] | None:
    """(channels, temporal copies, patch px) of flattened-patch pixel_values [n, C * T * P * P] (Qwen2-VL family);
    None for image-shaped pixel tensors ([n, C, H, W]), which get iid noise per element."""
    if pixel_values.ndim != 2:
        return None
    if image_processor is None:
        raise ValueError("flattened-patch pixel_values need the image processor's patch_size / temporal_patch_size")
    t = int(getattr(image_processor, "temporal_patch_size", 1) or 1)
    p = int(image_processor.patch_size)
    dim = int(pixel_values.shape[1])
    c, rem = divmod(dim, t * p * p)
    if rem or c <= 0:
        raise ValueError(f"pixel_values row length {dim} is not channels x {t} x {p} x {p}")
    return c, t, p


def gaussian_noise(shape: tuple[int, ...], generator: torch.Generator,
                   layout: tuple[int, int, int] | None = None) -> torch.Tensor:
    """Standard normal float32 CPU noise of `shape`; with a flat-patch `layout` (C, T, P), one draw per
    (row, channel, pixel), the same for every one of the T temporal copies."""
    if layout is None:
        return torch.randn(tuple(shape), generator=generator, dtype=torch.float32)
    c, t, p = layout
    if len(shape) != 2 or shape[1] != c * t * p * p:
        raise ValueError(f"shape {tuple(shape)} does not match the flat-patch layout {layout}")
    eps = torch.randn((shape[0], c, 1, p * p), generator=generator, dtype=torch.float32)
    return eps.expand(shape[0], c, t, p * p).reshape(shape[0], c * t * p * p)


def add_diffusion_noise(x: torch.Tensor, noise_step: int, generator: torch.Generator,
                        layout: tuple[int, int, int] | None = None) -> torch.Tensor:
    """x_t = sqrt(abar_t) * x + sqrt(1 - abar_t) * eps, computed in float32, returned in x's dtype and device."""
    a, b = diffusion_schedule()
    eps = gaussian_noise(tuple(x.shape), generator, layout).to(x.device)
    t = int(noise_step)
    return (a[t].to(x.device) * x.float() + b[t].to(x.device) * eps).to(x.dtype)


def noised_inputs(inputs: ModelInputs, noise_step: int, generator: torch.Generator,
                  image_processor: Any = None) -> ModelInputs:
    """The same inputs with v' = the diffusion-noised pixel_values (every other tensor is shared, unchanged)."""
    pv = inputs.tensors.get("pixel_values")
    if not isinstance(pv, torch.Tensor):
        raise ValueError("VCD needs an image: the inputs have no pixel_values")
    tensors = dict(inputs.tensors)
    tensors["pixel_values"] = add_diffusion_noise(pv, noise_step, generator, flat_patch_layout(pv, image_processor))
    return dataclasses.replace(inputs, tensors=tensors)


# --------------------------------------------------------------------------- contrast

def contrastive_logits(logits: torch.Tensor, logits_cd: torch.Tensor, alpha: float) -> torch.Tensor:
    """(1 + alpha) * logits - alpha * logits_cd in float32 (vcd_sample.py:152)."""
    return (1 + float(alpha)) * logits.float() - float(alpha) * logits_cd.float()


def plausibility_mask(logits: torch.Tensor, beta: float) -> torch.Tensor:
    """True where logits >= log(beta) + max(logits) (vcd_sample.py:150, 153), i.e. p >= beta * max p."""
    lf = logits.float()
    cutoff = torch.log(torch.tensor(float(beta))) + lf.max(dim=-1, keepdim=True).values
    return ~(lf < cutoff)


def vcd_logits(logits: torch.Tensor, logits_cd: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """The VCD scores: contrastive logits, -inf outside the plausibility set of `logits` (vcd_sample.py:150-153)."""
    return contrastive_logits(logits, logits_cd, alpha).masked_fill(~plausibility_mask(logits, beta), float("-inf"))


# --------------------------------------------------------------------------- answers

def pope_answer(text: str, gt_answer: str) -> str:
    """The answer VCD's POPE scorer counts (experiments/eval/eval_pope.py:31-53); it depends on the label:
    gt yes -> 'yes' if 'yes' is a substring of the lower-cased answer, else 'no'; gt no -> 'no' if 'no' is a
    substring, else 'yes'."""
    gt = str(gt_answer).lower().strip()
    ans = str(text).lower().strip()
    if gt == "yes":
        return "yes" if "yes" in ans else "no"
    if gt == "no":
        return "no" if "no" in ans else "yes"
    raise ValueError(f"unknown POPE label {gt_answer!r}")


# --------------------------------------------------------------------------- one question

@dataclass
class VCDStep:
    """The first answer position: both streams' inputs and logits and the VCD scores."""

    inputs: ModelInputs
    inputs_cd: ModelInputs
    logits: torch.Tensor
    logits_cd: torch.Tensor
    diffs: torch.Tensor  # contrastive logits before the plausibility mask
    scores: torch.Tensor  # VCD scores (-inf outside the plausibility set)
    streams: tuple[Stream, Stream] | None = None  # (image, noised image) KV-cached streams; None = cache-free


def first_token(bundle: Any, inputs: ModelInputs, params: VCDParams, noise_generator: torch.Generator,
                forward: Forwarder, cache: bool = False) -> VCDStep:
    """Noise the image once, run the two forwards at the first answer position, and combine them. cache=True: the
    two forwards are the prefills of two KV-cached streams (vlmhall.decoding.Stream) that `generate` continues."""
    processor = getattr(getattr(bundle, "processor", None), "image_processor", None)
    with torch.inference_mode():
        inputs_cd = noised_inputs(inputs, params.noise_step, noise_generator, processor)
    streams = None
    if cache:
        model = require_model(bundle)
        streams = (Stream(model, inputs, "image"), Stream(model, inputs_cd, "image"))
        logits = forward.prefill(streams[0])
        logits_cd = forward.prefill(streams[1])
    else:
        logits = forward(inputs, "image")
        logits_cd = forward(inputs_cd, "image")
    diffs = contrastive_logits(logits, logits_cd, params.alpha)
    scores = diffs.masked_fill(~plausibility_mask(logits, params.beta), float("-inf"))
    return VCDStep(inputs, inputs_cd, logits, logits_cd, diffs, scores, streams)


def generate(bundle: Any, step: VCDStep, params: VCDParams, pick: Callable[[torch.Tensor], int],
             max_new_tokens: int, forward: Forwarder) -> DecodeResult:
    """Decode from the VCD scores: step 0 from `step`, later steps from two forwards (image and the same noised
    image): cached steps of step.streams if `step` was made with cache=True (VCD's own decoding, vcd_sample.py), else
    cache-free forwards on the prompt plus the tokens so far. `pick`: sample_token (the POPE protocol) or
    argmax_token."""

    def next_scores(tokens: list[int]) -> torch.Tensor:
        if step.streams is not None:
            logits = forward.step(step.streams[0], tokens)
            logits_cd = forward.step(step.streams[1], tokens)
        else:
            logits = forward(extend_inputs(step.inputs, tokens), "image")
            logits_cd = forward(extend_inputs(step.inputs_cd, tokens), "image")
        return vcd_logits(logits, logits_cd, params.alpha, params.beta)

    return decode(step.scores, next_scores, pick, max_new_tokens, eos_token_ids(bundle))
