"""R4.1 / R4.2 decoding methods for POPE (SPEC R4.1, R4.2, I6): VCD (vlmhall.decoding.vcd) and PAI
(vlmhall.decoding.pai), plus the pieces both use.

- Per-item seeds. Every random draw (VCD's diffusion noise, VCD's sampling) comes from its own CPU
  ``torch.Generator`` seeded from a stable hash of (run seed, benchmark, split, question_id, method, stream)
  (METHOD_SEED_RULE); never Python's hash() and never the global RNG, so a resumed or reordered run draws the same
  numbers for the same question.
- Two ways to decode a method's answer token by token (DECODE_CACHE_CHOICES; scripts/run_bench.py --decode-cache):
  * "off", cache-free (the reference): step 0 reuses the scoring forward(s) at the first assistant position; step
    k >= 1 re-runs the whole prompt plus the k tokens generated so far (``extend_inputs``) with
    ``bundle.next_token_logits`` (use_cache=False). One full forward per stream per generated token.
  * "on", KV-cached (``Stream``), as both official codes decode: each of a method's two streams (VCD: image and
    noised image; PAI: conditional and text-only) keeps its own KV cache; step 0 is the stream's prefill
    (use_cache=True, the same logits as the scoring forward), step k >= 1 feeds only the newest token.
  Why the cache-free path existed: Qwen2.5-VL keeps its mRoPE offsets (``rope_deltas``) as model state, set by the
  last prefill and read by every cached step, so two interleaved cached streams would decode one stream with the
  other's position offsets. ``Stream`` removes that: it keeps its own copy of every such state attribute
  (``rope_state_modules``) and swaps it in around each of its forwards (and the previous value back after), so
  interleaving streams is the same as running them one after the other. PAI's boost of the newest query row at each
  cached step and the boost of every position from the first boosted step on in a cache-free forward are the same
  computation (vlmhall.decoding.pai); tests/test_decoding_cache.py checks cached = cache-free on tiny models.
  POPE / yes-no items are scored at the first answer position either way (one forward per stream, no decoding).
- ``masked_yes_no``: the yes / no logits (logsumexp over the single-token variants, vlmhall.scoring) of a method's
  scores, where tokens outside the adaptive plausibility set are -inf.

Nothing here quantizes or modifies weights (I6).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vlmhall.conditions import stable_hash
from vlmhall.models import ModelInputs
from vlmhall.scoring import yes_no_logits

METHODS: tuple[str, ...] = ("greedy", "vcd", "pai")  # greedy = plain logit scoring (run_pope's default)
DECODE_CACHE_CHOICES: tuple[str, ...] = ("on", "off")  # on: KV-cached streams (Stream); off: cache-free
ROPE_STATE_ATTR = "rope_deltas"  # model state read by cached steps (Qwen2-VL family: <Model>.rope_deltas)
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
    """Runs forwards (``bundle.next_token_logits``, or a Stream's cached prefill / step) and keeps the count, the
    summed seconds and whether any logits were non-finite. `timer` (e.g. TimingGate.measure) times each forward by
    kind ("image" / "text") and syncs the device; without it, wall time around the call (the logits' copy to the
    CPU waits for the device)."""

    def __init__(self, bundle: Any, timer: Timer | None = None) -> None:
        self.bundle = bundle
        self.timer = timer
        self.n = 0
        self.seconds = 0.0
        self.nonfinite = False

    def run(self, fn: Callable[[], torch.Tensor], kind: str = "image") -> torch.Tensor:
        """One forward `fn` (returns the next-token logits), timed and counted."""
        t0 = time.perf_counter()
        if self.timer is None:
            logits = fn()
        else:
            with self.timer(kind):
                logits = fn()
        self.seconds += time.perf_counter() - t0
        self.n += 1
        if not bool(torch.isfinite(logits).all()):
            self.nonfinite = True
        return logits

    def __call__(self, inputs: ModelInputs, kind: str = "image") -> torch.Tensor:
        """A cache-free forward on `inputs` (bundle.next_token_logits)."""
        return self.run(lambda: self.bundle.next_token_logits(inputs), kind)

    def prefill(self, stream: Stream) -> torch.Tensor:
        """The stream's prefill (its prompt, use_cache=True)."""
        return self.run(stream.prefill, stream.kind)

    def step(self, stream: Stream, tokens: Sequence[int]) -> torch.Tensor:
        """The stream's cached step on the newest of `tokens` (every token generated so far)."""
        return self.run(lambda: stream.step(tokens), stream.kind)


# --------------------------------------------------------------------------- KV-cached streams

def require_model(bundle: Any) -> nn.Module:
    """The bundle's loaded HF model."""
    model = getattr(bundle, "model", None)
    if not isinstance(model, nn.Module):
        raise RuntimeError(f"{getattr(bundle, 'name', 'bundle')}: no model loaded (was it unloaded?)")
    return model


def rope_state_modules(model: nn.Module) -> list[nn.Module]:
    """Submodules that hold ROPE_STATE_ATTR as an instance attribute: position offsets set by the last prefill and
    read by every cached step (Qwen2_5_VLModel.rope_deltas in transformers 5.x). Empty for LLaVA / InternVL /
    plain decoders, whose cached positions follow from the cache length alone."""
    return [m for m in model.modules() if ROPE_STATE_ATTR in vars(m)]


class Stream:
    """One decoding stream with its own KV cache and its own copy of the model's position state.

    ``prefill()`` runs the prompt (`inputs`, use_cache=True) and keeps the cache; ``step(tokens)`` feeds the newest
    generated token (input_ids [1, 1], the cache, no attention mask: batch 1 is never padded) and returns its
    next-token logits (float32, CPU, as ModelBundle.next_token_logits). Around each of its forwards the stream
    swaps its own values of ROPE_STATE_ATTR into the model (None before its prefill, so the prefill computes its
    own) and, after the forward, saves them and puts the previous values back; two streams can be interleaved on
    one model. A stream decodes once: steps must extend the tokens it has already been fed by exactly one.
    """

    def __init__(self, model: nn.Module, inputs: ModelInputs, kind: str = "image") -> None:
        ids = inputs.tensors.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("a stream needs batch-1 input_ids of shape [1, L]")
        mask = inputs.tensors.get("attention_mask")
        if isinstance(mask, torch.Tensor) and not bool((mask == 1).all()):
            raise ValueError("cached decoding needs an unpadded prompt (attention_mask all ones)")
        self.model = model
        self.inputs = inputs
        self.kind = kind
        self.prompt_len = int(ids.shape[1])
        self.cache: Any = None
        self.tokens: list[int] = []  # generated tokens fed to the cache so far
        self._owners = rope_state_modules(model)
        self._state: list[Any] = [None] * len(self._owners)

    @property
    def rope_state(self) -> list[Any]:
        """This stream's values of ROPE_STATE_ATTR (one per rope_state_modules entry)."""
        return list(self._state)

    @contextlib.contextmanager
    def _own_state(self) -> Iterator[None]:
        previous = [getattr(m, ROPE_STATE_ATTR) for m in self._owners]
        for m, v in zip(self._owners, self._state, strict=True):
            setattr(m, ROPE_STATE_ATTR, v)
        try:
            yield
        finally:
            self._state = [getattr(m, ROPE_STATE_ATTR) for m in self._owners]
            for m, v in zip(self._owners, previous, strict=True):
                setattr(m, ROPE_STATE_ATTR, v)

    def _run(self, **kwargs: Any) -> torch.Tensor:
        with torch.inference_mode(), self._own_state():
            out = self.model(**kwargs, use_cache=True, logits_to_keep=1)
        if out.past_key_values is None:
            raise RuntimeError(f"{type(self.model).__name__} returned no KV cache with use_cache=True")
        self.cache = out.past_key_values
        return out.logits[0, -1].float().cpu()  # copying to the CPU waits for the device

    def _check_length(self) -> None:
        n = int(self.cache.get_seq_length())
        if n != self.prompt_len + len(self.tokens):
            raise RuntimeError(f"KV cache holds {n} positions, expected {self.prompt_len} + {len(self.tokens)}")

    def prefill(self) -> torch.Tensor:
        """The prompt's forward with use_cache=True: the logits at the first answer position."""
        if self.cache is not None:
            raise RuntimeError("the stream is already prefilled")
        logits = self._run(**self.inputs.tensors)
        self._check_length()
        return logits

    def step(self, tokens: Sequence[int]) -> torch.Tensor:
        """Feed the newest of `tokens` (all generated tokens so far; the others must already be in the cache)."""
        toks = [int(t) for t in tokens]
        if self.cache is None:
            raise RuntimeError("prefill the stream before a cached step")
        if len(toks) != len(self.tokens) + 1 or toks[:-1] != self.tokens:
            raise ValueError(f"a cached step feeds one new token after the {len(self.tokens)} already fed; got "
                             f"{len(toks)} token(s) (a stream decodes once)")
        ids = self.inputs.tensors["input_ids"]
        new = torch.tensor([[toks[-1]]], dtype=ids.dtype, device=ids.device)
        logits = self._run(input_ids=new, past_key_values=self.cache)
        self.tokens.append(toks[-1])
        self._check_length()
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
