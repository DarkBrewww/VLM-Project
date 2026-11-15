"""PAI, Paying more Attention to Image (Liu et al., ECCV 2024; proposal ref [2]) for POPE (SPEC R4.2), as in the
official code.

Official repo: https://github.com/LALBJ/PAI at commit 9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58 (HEAD of master on
2026-11-13). Every setting is cited in SOURCES as file:line in that commit; external/README.md lists them as well.

Method:
- Attention boost (attention.py:57-99): in LLM decoder layers [start_layer, end_layer), the newest query row's
  pre-softmax scores on the image keys (after the causal mask is added) become s + alpha * |s|, all heads; then the
  usual float32 softmax. Published POPE run: alpha 0.2, layers 2..31 of LLaVA-1.5's 32 (README.md:65).
- Classifier-free guidance (CFG.py:28-57): with log-probs c (image prompt, boosted) and u (the same prompt without
  the image, not boosted), the scores are gamma * (c - u) + u, set to -inf where c < log(0.1) + max(c). Published
  gamma 1.1 (README.md:65). gamma 1 means no CFG here (log_softmax(c), CFG.py:29-31).
- Decoding: greedy (no --sample, beam 1; pope_eval.py:47-48, 134-143). POPE is scored here from the PAI scores at the
  first answer position (yes / no logsumexp, vlmhall.decoding.masked_yes_no); the H5 check decodes greedily.

First answer token under the official code (FIRST_TOKEN_POLICIES): pope_eval.py:113-122 calls llama_modify with
use_cfg=True, which stores use_cfg=True on the boosted layers (attention.py:125), and the boost runs only when
``use_attn and not use_cfg`` (attention.py:90). CFGLogits sets use_cfg=False only after its first text-only forward
(CFG.py:48-49), and HF generate calls the logits processor after the conditional forward of each step. So with CFG
on, the conditional forward of the first generated token runs without the boost; the boost applies from the second
token on. "official" (default) reproduces that: the first answer token = CFG over the unboosted conditional logits.
"always" boosts every step including the first.

Implementation (no copy of transformers code): a registered attention implementation (ATTN_IMPLEMENTATION, an
eager mask plus ``pai_attention_forward``) is switched on for the LLM decoder's config(s) only, as
vlmhall.attention.eager_attention does for "eager"; the vision tower keeps sdpa. For every LLM layer it calls the
layer's own transformers ``eager_attention_forward`` (looked up in the layer's modeling module); for the boosted
layers it first adds alpha * |s| to the 4-D additive mask at [boosted rows, image-key columns], per head. Eager then
computes s + mask, which is PAI's boosted score exactly. Rows: every query position at or after ``rows_from`` (the
last prompt position + first_boosted_step) is boosted. In a KV-cached step (first_token(cache=True),
vlmhall.decoding.Stream) the only query row is the newest token, boosted iff its step >= first_boosted_step: the
official cached decoding (attention.py:90-94). In a cache-free forward (vlmhall.decoding) every position from the
first boosted step on is boosted, which is the same computation (each of those tokens was the newest row, and
boosted, at its own step).

Settings for qwen: PAI publishes POPE settings for 32-layer LLaMA-based models only. end_layer defaults to the
model's layer count (32 for llava, the published value; 36 for qwen, not published).
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from vlmhall import attention as att
from vlmhall.decoding import (
    DecodeResult,
    Forwarder,
    Stream,
    decode,
    eos_token_ids,
    extend_inputs,
    prompt_length,
    require_model,
)
from vlmhall.models import ModelInputs

REPO = "https://github.com/LALBJ/PAI"
COMMIT = "9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58"
ATTN_IMPLEMENTATION = "vlmhall_pai_eager"  # registered in transformers' AttentionInterface / AttentionMaskInterface
CFG_CUTOFF = 0.1  # CFG.py:53, hard-coded
PUBLISHED_END_LAYER = 32  # README.md:65 (LLaVA-1.5's 32 layers)
FIRST_TOKEN_POLICIES: tuple[str, ...] = ("official", "always")

SOURCES: dict[str, str] = {
    "pope_command": "README.md:65 (pope_eval.py --pope-type random --use-attn --alpha 0.2 --use-cfg --gamma 1.1 "
                    "--start-layer 2 --end-layer 32)",
    "alpha": "README.md:65 (--alpha 0.2); argparse default 0.2 at pope_eval.py:50",
    "gamma": "README.md:65 (--gamma 1.1); argparse default 2 at pope_eval.py:53",
    "layers": "README.md:65 (--start-layer 2 --end-layer 32); defaults at pope_eval.py:54-55; "
              "range(start_layer, end_layer) at attention.py:122",
    "decoding": "pope_eval.py:47-48 (--beam 1, --sample off), :134-143 (generate do_sample=args.sample, "
                "num_beams=args.beam, max_new_tokens=args.max_tokens)",
    "max_new_tokens": "pope_eval.py:56 (--max-tokens 512)",
    "boost": "attention.py:57-59 (scores / sqrt(head_dim)), :67-75 (+ mask, clamp at finfo.min), :90-94 "
             "(attn_weights[:, :, -1, img_start:img_end] = |w| * alpha + w), :97-99 (float32 softmax)",
    "boost_switch": "attention.py:78-90 (boost iff use_attn and not use_cfg), :120-128 (llama_modify sets use_attn, "
                    "alpha, use_cfg, img_start_idx, img_end_idx on layers start..end-1); pope_eval.py:113-122 (called "
                    "per question with args.use_cfg)",
    "cfg": "CFG.py:29 (log_softmax of the conditional scores), :30-31 (gamma == 1 returns them), :32-33 and :48-49 "
           "(use_cfg True during the text-only forward, False after), :35-47 (text-only stream with its own cache), "
           ":51 (log_softmax), :53 (cutoff = log(0.1) + max), :54-57 (gamma * (c - u) + u, masked to -inf)",
    "uncond_prompt": "model_loader.py:253-294 (bos + the prompt text before and after <ImageHere>, no image)",
    "image_positions": "model_loader.py:121-122 (img_start_idx = len(text before the image) + 1, img_end_idx = "
                       "start + 576)",
    "prompt": "constants.py:14 ('USER: <ImageHere> <question> ASSISTANT:'), :27 (SYSTEM_MESSAGE), pope_eval.py:94-96 "
              "(SYSTEM_MESSAGE + template for llava-1.5); no answer-format instruction",
    "questions": "pope_eval.py:65-70, 104-112 and eval_data_loader.py:70-108 (pope_coco/chat files, 6 questions per "
                 "image, each asked as its own single-round prompt)",
    "image": "pope_eval.py:69 (trans = the CLIP image processor: shortest-edge resize and centre crop), "
             "model_loader.py:88",
    "parser": "pope_ans.py:11-24 (drop '.' and ','; split on spaces; 'No' / 'not' / 'no' / 'NO' or a word ending in "
              "\"n't\" -> no, else yes)",
    "seed": "pope_eval.py:18-27 (seed 927; irrelevant for greedy decoding)",
}

PROTOCOL_DIFFERENCES: tuple[str, ...] = (
    "prompt: ours is '<question>\\nAnswer the question using a single word.' in the model's own chat template; PAI "
    "sends the bare question after LLaVA's system message ('USER: <image> <question> ASSISTANT:') with no format "
    "instruction",
    "scoring: ours reads yes / no from the PAI scores at the first answer position; PAI generates up to 512 tokens "
    "greedily and parses the whole answer for negations (pope_answer)",
    "image: ours is the letterbox canvas (S4; llava's 336 canvas uses LLaVA's pad fill); PAI's POPE loader resizes "
    "the shortest edge to 336 and centre-crops",
    "questions: PAI's POPE files are pope_coco/chat (6 questions per image); ours are the lmms-lab POPE questions "
    "of the manifest",
    "decoding: cache-free in scripts/run_pope.py and in run_bench.py --decode-cache off (vlmhall.decoding); "
    "run_bench.py --decode-cache on (its default) keeps a KV cache per stream, as PAI decodes",
    "checkpoint: llava-hf/llava-1.5-7b-hf (transformers) instead of liuhaotian/llava-v1.5-7b (LLaVA code)",
)


@dataclass(frozen=True)
class PAIParams:
    """PAI settings; the defaults are the official POPE command's (SOURCES)."""

    alpha: float = 0.2
    gamma: float = 1.1
    start_layer: int = 2
    end_layer: int | None = None  # exclusive; None = the model's layer count (32 = published for llava)
    first_token: str = "official"
    max_new_tokens: int = 512  # published generation cap; first-token scoring does not use it

    def __post_init__(self) -> None:
        if not self.alpha >= 0:
            raise ValueError(f"PAI alpha must be >= 0, got {self.alpha}")
        if not self.gamma > 0:
            raise ValueError(f"PAI gamma must be > 0, got {self.gamma}")
        if int(self.start_layer) < 0:
            raise ValueError(f"PAI start_layer must be >= 0, got {self.start_layer}")
        if self.end_layer is not None and int(self.end_layer) <= int(self.start_layer):
            raise ValueError(f"PAI end_layer {self.end_layer} must be > start_layer {self.start_layer}")
        if self.first_token not in FIRST_TOKEN_POLICIES:
            raise ValueError(f"unknown first_token policy {self.first_token!r}; choose from {FIRST_TOKEN_POLICIES}")
        if int(self.max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")

    @property
    def use_cfg(self) -> bool:
        return float(self.gamma) != 1.0

    def layers(self, n_layers: int) -> list[int]:
        end = int(n_layers) if self.end_layer is None else int(self.end_layer)
        return layer_range(self.start_layer, end, n_layers)

    def settings(self) -> dict[str, Any]:
        return {"alpha": float(self.alpha), "gamma": float(self.gamma), "start_layer": int(self.start_layer),
                "end_layer": None if self.end_layer is None else int(self.end_layer),
                "first_token": self.first_token, "cfg_cutoff": CFG_CUTOFF, "use_cfg": self.use_cfg,
                "max_new_tokens": int(self.max_new_tokens), "decoding": "greedy"}


POPE = PAIParams()


def describe(params: PAIParams, n_layers: int | None = None) -> dict[str, Any]:
    """Settings, resolved layers, published defaults, citations and protocol differences for a run's meta.json."""
    layers = params.layers(n_layers) if n_layers is not None else None
    published = {**POPE.settings(), "end_layer": PUBLISHED_END_LAYER}
    return {"method": "pai", "settings": params.settings(), "n_layers": n_layers,
            "boosted_layers": None if layers is None else [layers[0], layers[-1] + 1],
            "boosted_layer_rule": "range(start_layer, end_layer), 0-based; end_layer None = the model's layer count",
            "first_boosted_step": first_boosted_step(params.gamma, params.first_token),
            "published_defaults": published,
            "matches_published": (params.settings() | {"end_layer": None if layers is None else layers[-1] + 1})
            == published,
            "attn_implementation": ATTN_IMPLEMENTATION, "repo": REPO, "commit": COMMIT, "sources": dict(SOURCES),
            "protocol_differences": list(PROTOCOL_DIFFERENCES)}


# --------------------------------------------------------------------------- pure math

def layer_range(start: int, end: int, n_layers: int) -> list[int]:
    """Layers start .. end - 1 (0-based, as range(start_layer, end_layer)); ValueError outside 0 .. n_layers."""
    start, end, n = int(start), int(end), int(n_layers)
    if not 0 <= start < end <= n:
        raise ValueError(f"PAI layers [{start}, {end}) are not inside the model's {n} layers")
    return list(range(start, end))


def first_boosted_step(gamma: float, policy: str = "official") -> int:
    """The first decoding step (0 = the first answer token) whose conditional forward is boosted.

    official: 1 with CFG on (the boost starts after CFGLogits' first call, see the module docstring), 0 without CFG
    (gamma 1, the official run without --use-cfg). always: 0.
    """
    if policy not in FIRST_TOKEN_POLICIES:
        raise ValueError(f"unknown first_token policy {policy!r}; choose from {FIRST_TOKEN_POLICIES}")
    if policy == "always" or float(gamma) == 1.0:
        return 0
    return 1


def boost_rows_from(prompt_len: int, first_step: int) -> int:
    """First boosted position in a cache-free forward: the last prompt position belongs to step 0, the token
    generated at step k - 1 is forwarded (as the newest row) at step k."""
    if prompt_len < 1 or first_step < 0:
        raise ValueError(f"need prompt_len >= 1 and first_step >= 0, got {prompt_len}, {first_step}")
    return int(prompt_len) - 1 + int(first_step)


def boost_scores(scores: torch.Tensor, alpha: float) -> torch.Tensor:
    """PAI's boost of masked attention scores: s + alpha * |s| (attention.py:91-94)."""
    return scores.abs() * float(alpha) + scores


def boost_mask(mask: torch.Tensor | None, query: torch.Tensor, key: torch.Tensor, image_positions: Sequence[int],
               alpha: float, scaling: float, rows_from: int | None = None) -> torch.Tensor | None:
    """The additive mask [B, H, Q, K] that makes eager attention compute PAI's boosted scores; None = no change.

    query [B, H, Q, D] (after RoPE), key [B, H_kv, K, D] (H a multiple of H_kv, as repeat_kv). For the query rows
    at or after `rows_from` (None: the last row; row r is position K - Q + r) and the image-key columns, the mask
    entry m becomes m + alpha * |s + m| with s = q . k * scaling, so eager's s + mask = w + alpha * |w| for the
    masked score w = s + m (attention.py:67-94). Every other entry keeps the layer's mask. None when there is
    nothing to boost (no image keys, no such row, or alpha 0).
    """
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError(f"expected 4-D query / key, got {tuple(query.shape)} / {tuple(key.shape)}")
    b, h, q_len, _ = query.shape
    kv_len = int(key.shape[-2])
    pos = att.check_positions(image_positions, kv_len)
    rows = att.knockout_rows(int(q_len), kv_len, rows_from)
    if not pos or len(rows) == 0 or float(alpha) == 0.0:
        return None
    h_kv = int(key.shape[1])
    if h % h_kv:
        raise ValueError(f"{h} query heads are not a multiple of {h_kv} key heads")
    cols = torch.as_tensor(pos, dtype=torch.long, device=query.device)
    k_img = key.index_select(2, cols)
    if h // h_kv > 1:
        k_img = k_img.repeat_interleave(h // h_kv, dim=1)  # = transformers' repeat_kv
    r0, r1 = rows.start, rows.stop
    scores = torch.matmul(query[:, :, r0:r1], k_img.transpose(2, 3)) * scaling  # [B, H, rows, n_image]
    base = att.additive_mask(mask, int(q_len), kv_len, query.dtype, query.device)[..., :kv_len]
    if tuple(base.shape[-2:]) != (q_len, kv_len):
        raise ValueError(f"mask of shape {tuple(base.shape)} does not end in (q_len, kv_len) = ({q_len}, {kv_len})")
    full = base.expand(b, h, int(q_len), kv_len).clone()
    cur = full[:, :, r0:r1].index_select(-1, cols)
    full[:, :, r0:r1, cols] = cur + float(alpha) * (scores.to(cur.dtype) + cur).abs()
    return full


def cfg_unmasked(cond: torch.Tensor, uncond: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """gamma * (log_softmax(c) - log_softmax(u)) + log_softmax(u) (CFG.py:29, 51, 54-56); log_softmax(c) for gamma 1."""
    c = torch.log_softmax(cond.float(), dim=-1)
    if float(gamma) == 1.0:
        return c
    if uncond is None:
        raise ValueError("CFG with gamma != 1 needs the text-only logits")
    u = torch.log_softmax(uncond.float(), dim=-1)
    return float(gamma) * (c - u) + u


def cfg_logits(cond: torch.Tensor, uncond: torch.Tensor | None, gamma: float,
               cutoff: float = CFG_CUTOFF) -> torch.Tensor:
    """PAI's CFG scores: cfg_unmasked, -inf where log_softmax(c) < log(cutoff) + max (CFG.py:53, 57); gamma 1 returns
    log_softmax(c) unmasked (CFG.py:30-31)."""
    out = cfg_unmasked(cond, uncond, gamma)
    if float(gamma) == 1.0:
        return out
    c = torch.log_softmax(cond.float(), dim=-1)
    thr = torch.log(torch.tensor(float(cutoff))) + c.max(dim=-1, keepdim=True).values
    return out.masked_fill(c < thr, float("-inf"))


NEG_WORDS: tuple[str, ...] = ("No", "not", "no", "NO")  # pope_ans.py:12


def pope_answer(text: str) -> str:
    """The answer PAI's POPE scorer records (pope_ans.py:11-24): 'no' if a space-separated word (after dropping '.'
    and ',') is No / not / no / NO or ends in "n't", else 'yes'."""
    words = str(text).replace(".", "").replace(",", "").split(" ")
    negative = any(w in NEG_WORDS for w in words) or any(w.endswith("n't") for w in words)
    return "no" if negative else "yes"


# --------------------------------------------------------------------------- the attention implementation

@dataclass
class AttentionBoost:
    """State of one attention_boost context."""

    layers: list[int]
    image_positions: list[int]
    alpha: float
    rows_from: int | None
    attn_implementation: str
    previous_attn_implementation: str
    n_calls: int = 0  # attention calls of the boosted layers
    n_boosted: int = 0  # of those, calls whose mask was changed
    _modules: list[nn.Module] = field(default_factory=list, repr=False)


_BOOSTS: dict[int, tuple[nn.Module, AttentionBoost]] = {}  # id(self_attn) -> (module, state) while a context is open


def _eager_function(module: nn.Module) -> Callable[..., Any]:
    """The layer's own transformers eager attention (``eager_attention_forward`` of its modeling module)."""
    fn = getattr(sys.modules.get(type(module).__module__), "eager_attention_forward", None)
    if fn is None:
        raise RuntimeError(f"{type(module).__name__} ({type(module).__module__}) has no module-level "
                           "eager_attention_forward to run PAI on")
    return fn


def pai_attention_forward(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                          attention_mask: torch.Tensor | None, scaling: float | None = None, dropout: float = 0.0,
                          **kwargs: Any) -> Any:
    """Eager attention; in a boosted layer, with PAI's boost folded into the additive mask (boost_mask)."""
    entry = _BOOSTS.get(id(module))
    if entry is not None and entry[0] is module:
        state = entry[1]
        state.n_calls += 1
        new = boost_mask(attention_mask, query, key, state.image_positions, state.alpha,
                         float(scaling if scaling is not None else module.scaling), state.rows_from)
        if new is not None:
            state.n_boosted += 1
            attention_mask = new
    return _eager_function(module)(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                                   **kwargs)


def register_attention() -> None:
    """Register ATTN_IMPLEMENTATION with transformers (attention function + the eager mask); idempotent."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    AttentionInterface.register(ATTN_IMPLEMENTATION, pai_attention_forward)
    AttentionMaskInterface.register(ATTN_IMPLEMENTATION, eager_mask)


@contextlib.contextmanager
def attention_boost(target: Any, layers: Sequence[int], image_positions: Sequence[int], alpha: float,
                    rows_from: int | None = None, n_layers: int | None = None) -> Iterator[AttentionBoost]:
    """Inside the block the LLM decoder runs ATTN_IMPLEMENTATION (eager everywhere) and `layers` boost the image keys
    of the rows at or after `rows_from` (None: the last row of each forward). Empty `image_positions` (or alpha 0)
    gives plain eager attention. `target` is a ModelBundle or a model; on exit the implementation is restored and
    the layers are released, also after an error."""
    all_layers = att.decoder_layers(target, n_layers)
    idx = sorted({int(i) for i in layers})
    if not idx or idx[0] < 0 or idx[-1] >= len(all_layers):
        raise IndexError(f"PAI layers {list(layers)} out of range for {len(all_layers)} decoder layers")
    register_attention()
    configs = att._llm_configs(target, all_layers)  # the same decoder configs eager_attention switches
    previous = [c._attn_implementation_internal for c in configs]
    state = AttentionBoost(layers=idx, image_positions=att.check_positions(image_positions), alpha=float(alpha),
                           rows_from=None if rows_from is None else int(rows_from),
                           attn_implementation=ATTN_IMPLEMENTATION,
                           previous_attn_implementation=",".join(sorted({str(p) for p in previous})))
    try:
        for i in idx:
            module = all_layers[i].self_attn
            if id(module) in _BOOSTS:
                raise RuntimeError(f"layer {i} is already inside an attention_boost context")
            _BOOSTS[id(module)] = (module, state)
            state._modules.append(module)
        for c in configs:
            c._attn_implementation_internal = ATTN_IMPLEMENTATION
        yield state
    finally:
        for module in state._modules:
            if _BOOSTS.get(id(module), (None, None))[1] is state:
                del _BOOSTS[id(module)]
        for c, prev in zip(configs, previous, strict=True):
            c._attn_implementation_internal = prev


# --------------------------------------------------------------------------- one question

@dataclass
class PAIStep:
    """The first answer position: both streams' inputs and logits and the PAI scores."""

    cond_inputs: ModelInputs
    uncond_inputs: ModelInputs | None
    layers: list[int]
    rows_from: int  # first boosted position (boost_rows_from)
    cond_logits: torch.Tensor
    uncond_logits: torch.Tensor | None
    unmasked: torch.Tensor  # CFG scores before the plausibility mask
    scores: torch.Tensor  # PAI scores (-inf outside CFG's plausibility set)
    n_boosted_calls: int  # boosted layer calls in the conditional forward (0 under "official" with CFG)
    # (conditional, text-only or None without CFG) KV-cached streams; None = cache-free
    streams: tuple[Stream, Stream | None] | None = None


def _cond_forward(bundle: Any, inputs: ModelInputs, params: PAIParams, layers: list[int], rows_from: int,
                  run: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int]:
    """`run` (one conditional forward: cache-free, a stream's prefill or a cached step) with the boost on for the
    query rows at or after `rows_from` (a cached step's single row is its newest position)."""
    with attention_boost(bundle, layers, inputs.image_token_positions, params.alpha, rows_from) as st:
        logits = run()
    return logits, st.n_boosted


def _uncond_forward(bundle: Any, layers: list[int], params: PAIParams,
                    run: Callable[[], torch.Tensor]) -> torch.Tensor:
    with attention_boost(bundle, layers, [], params.alpha):  # eager, never boosted (CFG.py:32-33, 48-49)
        return run()


def first_token(bundle: Any, cond_inputs: ModelInputs, uncond_inputs: ModelInputs | None, params: PAIParams,
                forward: Forwarder, cache: bool = False) -> PAIStep:
    """The conditional forward (boosted from first_boosted_step on), the text-only forward if CFG is on, and the
    combined scores at the first answer position. cache=True: the forwards are the prefills of KV-cached streams
    (vlmhall.decoding.Stream) that `generate` continues."""
    if not cond_inputs.image_token_positions:
        raise ValueError("PAI needs an image: the conditional inputs have no image tokens")
    layers = params.layers(int(bundle.n_layers))
    rows_from = boost_rows_from(prompt_length(cond_inputs), first_boosted_step(params.gamma, params.first_token))
    if params.use_cfg and (uncond_inputs is None or uncond_inputs.image_token_positions):
        raise ValueError("PAI's CFG needs text-only inputs (no image tokens)")
    text_inputs = uncond_inputs if params.use_cfg else None
    streams: tuple[Stream, Stream | None] | None = None
    if cache:
        model = require_model(bundle)
        cs = Stream(model, cond_inputs, "image")
        us = Stream(model, text_inputs, "text") if text_inputs is not None else None
        streams = (cs, us)
        cond, n_boosted = _cond_forward(bundle, cond_inputs, params, layers, rows_from, lambda: forward.prefill(cs))
        uncond = None if us is None else _uncond_forward(bundle, layers, params, lambda: forward.prefill(us))
    else:
        cond, n_boosted = _cond_forward(bundle, cond_inputs, params, layers, rows_from,
                                        lambda: forward(cond_inputs, "image"))
        uncond = None if text_inputs is None else _uncond_forward(bundle, layers, params,
                                                                   lambda: forward(text_inputs, "text"))
    return PAIStep(cond_inputs, uncond_inputs, layers, rows_from, cond, uncond,
                   cfg_unmasked(cond, uncond, params.gamma), cfg_logits(cond, uncond, params.gamma), n_boosted,
                   streams)


def generate(bundle: Any, step: PAIStep, params: PAIParams, pick: Callable[[torch.Tensor], int],
             max_new_tokens: int, forward: Forwarder) -> DecodeResult:
    """Decode from the PAI scores: step 0 from `step`, later steps from cached steps of step.streams if `step` was
    made with cache=True (PAI's own decoding: the newest row is boosted at each step), else cache-free forwards on
    the prompt plus the tokens so far. Both streams get the same tokens, as CFGLogits feeds the text-only stream
    input_ids[:, -1:]."""

    use_text = params.use_cfg and step.uncond_inputs is not None

    def next_scores(tokens: list[int]) -> torch.Tensor:
        uncond = None
        if step.streams is not None:
            cs, us = step.streams
            cond, _ = _cond_forward(bundle, step.cond_inputs, params, step.layers, step.rows_from,
                                    lambda: forward.step(cs, tokens))
            if use_text:
                if us is None:
                    raise RuntimeError("the cached PAI step has no text-only stream but CFG is on")
                uncond = _uncond_forward(bundle, step.layers, params, lambda: forward.step(us, tokens))
        else:
            ext = extend_inputs(step.cond_inputs, tokens)
            cond, _ = _cond_forward(bundle, ext, params, step.layers, step.rows_from, lambda: forward(ext, "image"))
            if use_text and step.uncond_inputs is not None:
                ext_u = extend_inputs(step.uncond_inputs, tokens)
                uncond = _uncond_forward(bundle, step.layers, params, lambda: forward(ext_u, "text"))
        return cfg_logits(cond, uncond, params.gamma)

    return decode(step.scores, next_scores, pick, max_new_tokens, eos_token_ids(bundle))
