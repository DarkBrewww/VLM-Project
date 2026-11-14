"""R4.1 / R4.2 decoding methods for POPE (SPEC R4.1, R4.2, I6): VCD (vlmhall.decoding.vcd) and PAI
(vlmhall.decoding.pai), plus the pieces both use.

- Per-item seeds. Every random draw (VCD's diffusion noise, VCD's sampling) comes from its own CPU
  ``torch.Generator`` seeded from a stable hash of (run seed, benchmark, split, question_id, method, stream)
  (METHOD_SEED_RULE); never Python's hash() and never the global RNG, so a resumed or reordered run draws the same
  numbers for the same question.
- Cache-free decoding. A method's generation runs token by token: step 0 reuses the scoring forward(s) at the first
  assistant position; step k >= 1 re-runs the whole prompt plus the k tokens generated so far (``extend_inputs``)
  with ``bundle.next_token_logits`` (use_cache=False). Two reasons, both about matching the published cached decoding
  exactly rather than approximately:
  * Each method runs two streams (VCD: image and noised image; PAI: conditional and text-only). Qwen2.5-VL keeps
    its mRoPE offsets (``rope_deltas``) as model state set by the last prefill, so two interleaved KV-cached streams
    would decode one of them with the other's position offsets. A cache-free forward recomputes positions from its
    own input_ids every time.
  * PAI boosts the attention row of the newest token at every cached step; in a cache-free forward the same rows
    (every position from the first boosted step on) are boosted explicitly (vlmhall.decoding.pai).
  The cost is one full forward per stream per generated token; POPE answers end after one or two tokens.
- ``masked_yes_no``: the yes / no logits (logsumexp over the single-token variants, vlmhall.scoring) of a method's
  scores, where tokens outside the adaptive plausibility set are -inf.

Nothing here quantizes or modifies weights (I6).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vlmhall.conditions import stable_hash
from vlmhall.models import ModelInputs
from vlmhall.scoring import yes_no_logits

METHODS: tuple[str, ...] = ("greedy", "vcd", "pai")  # greedy = plain logit scoring (run_pope's default)
METHOD_SEED_RULE = ("torch.Generator().manual_seed(int.from_bytes(sha256(f'{seed}|{benchmark}|{split}|"
                    "{question_id}|{method}|{stream}').digest()[:8], 'little') % 2**63), seed = the run's --seed")
# Per-token input tensors (shape [1, L], like input_ids) and the value a generated token gets in each.
PER_TOKEN_FILL: dict[str, int | None] = {"input_ids": None, "attention_mask": 1, "mm_token_type_ids": 0,
                                         "token_type_ids": 0}

Timer = Callable[[str], contextlib.AbstractContextManager[Any]]


# --------------------------------------------------------------------------- seeds

def item_seed(seed: int, benchmark: str, split: str, question_id: str, method: str, stream: str) -> int:
    """63-bit seed of one random stream of one question (METHOD_SEED_RULE)."""
    if int(seed) < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return stable_hash(int(seed), benchmark, split, question_id, method, stream) % (2**63)


def item_generator(seed: int, record: Mapping[str, Any], method: str, stream: str) -> torch.Generator:
    """CPU torch.Generator for one stream ("noise", "sample", ...) of one question record."""
    s = item_seed(seed, record["benchmark"], record["split"], record["question_id"], method, stream)
    return torch.Generator(device="cpu").manual_seed(s)


# --------------------------------------------------------------------------- inputs

def extend_tensors(tensors: Mapping[str, Any], tokens: Sequence[int]) -> dict[str, Any]:
    """The model inputs with `tokens` appended to every per-token tensor (PER_TOKEN_FILL); others unchanged.

    input_ids gets the tokens, attention_mask 1, mm_token_type_ids / token_type_ids 0 (text). Raises if another
    tensor has input_ids' [1, L] shape (an unknown per-token input would silently fall out of step).
    """
    ids = tensors.get("input_ids")
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("expected batch-1 input_ids of shape [1, L]")
    n_ids = int(ids.shape[1])
    unknown = [k for k, v in tensors.items() if k not in PER_TOKEN_FILL and isinstance(v, torch.Tensor)
               and tuple(v.shape) == (1, n_ids)]
    if unknown:
        raise ValueError(f"unknown per-token input tensor(s) {unknown}; add them to PER_TOKEN_FILL")
    toks = [int(t) for t in tokens]
    out = dict(tensors)
    if not toks:
        return out
    for key, fill in PER_TOKEN_FILL.items():
        v = tensors.get(key)
        if v is None:
            continue
        if not isinstance(v, torch.Tensor) or tuple(v.shape) != (1, n_ids):
            raise ValueError(f"{key} has shape {tuple(getattr(v, 'shape', ()))}, input_ids {tuple(ids.shape)}")
        values = toks if fill is None else [fill] * len(toks)
        new = torch.tensor([values], dtype=v.dtype, device=v.device)
        out[key] = torch.cat([v, new], dim=1)
    return out


def extend_inputs(inputs: ModelInputs, tokens: Sequence[int]) -> ModelInputs:
    """ModelInputs with `tokens` appended (prompt, visual-token count and image positions unchanged)."""
    return dataclasses.replace(inputs, tensors=extend_tensors(inputs.tensors, tokens))


def prompt_length(inputs: ModelInputs) -> int:
    return int(inputs.tensors["input_ids"].shape[1])


def eos_token_ids(bundle: Any) -> list[int]:
    """End-of-sequence ids: the model's generation_config eos_token_id(s) plus the tokenizer's eos_token_id."""
    ids: set[int] = set()
    gen = getattr(getattr(bundle, "model", None), "generation_config", None)
    eos = getattr(gen, "eos_token_id", None)
    for v in (eos if isinstance(eos, (list, tuple)) else [eos]):
        if v is not None:
            ids.add(int(v))
    tok = getattr(getattr(bundle, "tokenizer", None), "eos_token_id", None)
    if tok is not None:
        ids.add(int(tok))
    if not ids:
        raise RuntimeError(f"{getattr(bundle, 'name', 'bundle')}: no eos_token_id in generation_config or tokenizer")
    return sorted(ids)


# --------------------------------------------------------------------------- forwards

class Forwarder:
    """Runs ``bundle.next_token_logits`` and keeps the count, the summed seconds and whether any logits were
    non-finite. `timer` (e.g. TimingGate.measure) times each forward by kind ("image" / "text") and syncs the
    device; without it, wall time around the call (the logits' copy to the CPU waits for the device)."""

    def __init__(self, bundle: Any, timer: Timer | None = None) -> None:
        self.bundle = bundle
        self.timer = timer
        self.n = 0
        self.seconds = 0.0
        self.nonfinite = False

    def __call__(self, inputs: ModelInputs, kind: str = "image") -> torch.Tensor:
        t0 = time.perf_counter()
        if self.timer is None:
            logits = self.bundle.next_token_logits(inputs)
        else:
            with self.timer(kind):
                logits = self.bundle.next_token_logits(inputs)
        self.seconds += time.perf_counter() - t0
        self.n += 1
        if not bool(torch.isfinite(logits).all()):
            self.nonfinite = True
        return logits


# --------------------------------------------------------------------------- token choice and decoding

def argmax_token(scores: torch.Tensor) -> int:
    """Greedy choice: the highest score (ties: the lowest id, as torch.argmax)."""
    return int(torch.as_tensor(scores).float().argmax())


def sample_token(scores: torch.Tensor, generator: torch.Generator) -> int:
    """One draw from softmax(scores) (float32, CPU) with `generator`; -inf scores have probability 0."""
    probs = torch.softmax(torch.as_tensor(scores).detach().float().cpu(), dim=-1)
    if not bool(torch.isfinite(probs).all()) or float(probs.sum()) <= 0:
        raise ValueError("cannot sample: the scores give no finite distribution (all -inf or NaN)")
    return int(torch.multinomial(probs, 1, generator=generator).item())


@dataclass
class DecodeResult:
    tokens: list[int]  # generated ids, the eos token included if one was generated
    stopped_on_eos: bool

    @property
    def n_new_tokens(self) -> int:
        return len(self.tokens)


def decode(first_scores: torch.Tensor, next_scores: Callable[[list[int]], torch.Tensor],
           pick: Callable[[torch.Tensor], int], max_new_tokens: int, eos_ids: Sequence[int]) -> DecodeResult:
    """Token-by-token decoding: step 0 picks from `first_scores` (the scoring forward's method scores); step k >= 1
    picks from ``next_scores(tokens so far)``. Stops after an eos token or `max_new_tokens` tokens."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    eos = {int(e) for e in eos_ids}
    tokens: list[int] = []
    scores = first_scores
    for step in range(int(max_new_tokens)):
        if step > 0:
            scores = next_scores(list(tokens))
        tok = int(pick(scores))
        tokens.append(tok)
        if tok in eos:
            return DecodeResult(tokens, True)
    return DecodeResult(tokens, False)


def decode_text(bundle: Any, tokens: Sequence[int]) -> str:
    """The generated text without special tokens, stripped (as both official scripts strip their outputs)."""
    return str(bundle.tokenizer.decode(list(tokens), skip_special_tokens=True)).strip()


# --------------------------------------------------------------------------- yes / no from method scores

@dataclass(frozen=True)
class YesNo:
    yes_logit: float
    no_logit: float
    yes_plausible: bool  # some yes variant has a finite method score (inside the plausibility set)
    no_plausible: bool
    fallback: bool  # neither was plausible: yes / no taken from the unmasked scores instead


def masked_yes_no(scores: torch.Tensor, unmasked: torch.Tensor, yes_ids: Sequence[int],
                  no_ids: Sequence[int]) -> YesNo:
    """yes / no logits (logsumexp over the variants) of a method's masked scores.

    A variant outside the plausibility set is -inf and drops out of its logsumexp; if every yes (no) variant is out,
    yes_logit (no_logit) is -inf, so p_yes is 0 (1). If both are out, the two-way choice is undefined under the
    method; the logits then come from `unmasked` (the same scores before the plausibility mask) and `fallback` is set.
    """
    s = torch.as_tensor(scores).float()
    yes_ok = bool(torch.isfinite(s[list(yes_ids)]).any())
    no_ok = bool(torch.isfinite(s[list(no_ids)]).any())
    if yes_ok or no_ok:
        y, n = yes_no_logits(s, yes_ids, no_ids)
        return YesNo(y, n, yes_ok, no_ok, False)
    y, n = yes_no_logits(torch.as_tensor(unmasked).float(), yes_ids, no_ids)
    if not (math.isfinite(y) and math.isfinite(n)):
        raise ValueError("the unmasked fallback scores have non-finite yes / no logits")
    return YesNo(y, n, False, False, True)
