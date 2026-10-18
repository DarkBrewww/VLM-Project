"""H5 yes/no scoring math: model-agnostic, pure torch/numpy, no model or tokenizer download.

A model forward gives the next-token logits at the first assistant position (the last prompt token).
These helpers turn that 1-D logit vector into the scored quantities:

- ``yes_no_logits``: logsumexp over the single-token yes variants and over the no variants (SPEC §0).
- ``p_yes``: the 2-way softmax over (yes_logit, no_logit); ``predict`` thresholds it at 0.5.
- ``yes_no_mass``: full-vocabulary probability on the yes/no tokens (is the 2-way softmax meaningful?).
- ``top_token``: argmax token at the scored position.
- ``kl_two_way`` and ``logit_gap``: the R1.2 reliance metrics. The logit-gap shift for a counterfactual is
  ``logit_gap(cf) - logit_gap(original)``.
- ``first_word`` and ``greedy_agreement``: the H5 greedy-decoding check (at least 9/10 items agree).

Ported from smoke_test/smoke_test.py (YES_VARIANTS, NO_VARIANTS, _single_token_ids, score_yes_no,
first_word, kl_two_way, the summary's greedy check). Changes:
- ``yes_no_logits`` upcasts half-precision logits to float32 (the smoke test did ``.float()`` before scoring);
  float32 input gives exactly the smoke test's numbers.
- ``yes_no_logits`` and ``yes_no_mass`` reject empty or overlapping yes/no id lists (the smoke test checked
  the overlap once, at model load).
- ``kl_two_way`` and ``logit_gap`` also accept scalars (returned as length-1 arrays).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

YES_VARIANTS = ("Yes", "yes", " Yes")
NO_VARIANTS = ("No", "no", " No")
N_GREEDY_CHECK = 10
# H5: at least GREEDY_MIN_AGREE of every GREEDY_OF greedy answers must match the logit answer.
GREEDY_MIN_AGREE = 9
GREEDY_OF = 10


# --------------------------------------------------------------------------- token ids

def single_token_ids(tokenizer: Any, variants: Sequence[str]) -> tuple[list[int], dict[str, list[int]]]:
    """Ids of the variants that encode to exactly one token, plus the full encoding report.

    Multi-token variants are dropped (their first piece is not the answer word). Raises if none is left.
    """
    report = {v: list(tokenizer.encode(v, add_special_tokens=False)) for v in variants}
    ids = sorted({enc[0] for enc in report.values() if len(enc) == 1})
    if not ids:
        raise RuntimeError(f"none of {tuple(variants)} encodes to a single token: {report}")
    return ids, report


def _check_ids(yes_ids: Sequence[int], no_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    yes, no = [int(i) for i in yes_ids], [int(i) for i in no_ids]
    if not yes or not no:
        raise ValueError(f"yes_ids and no_ids must be non-empty: {yes} {no}")
    if set(yes) & set(no):
        raise ValueError(f"yes and no token ids overlap: {yes} {no}")
    return yes, no


def _as_logits(logits_1d: torch.Tensor | ArrayLike) -> torch.Tensor:
    logits = torch.as_tensor(logits_1d)
    if logits.ndim != 1:
        raise ValueError(f"expected a 1-D logit vector, got shape {tuple(logits.shape)}")
    if logits.dtype != torch.float64:
        logits = logits.float()  # fp16/bf16 -> float32, as the smoke test did before scoring
    return logits


# --------------------------------------------------------------------------- scoring

def yes_no_logits(logits_1d: torch.Tensor | ArrayLike, yes_ids: Sequence[int],
                  no_ids: Sequence[int]) -> tuple[float, float]:
    """(yes_logit, no_logit): logsumexp of the logits over the yes ids and over the no ids."""
    logits = _as_logits(logits_1d)
    yes, no = _check_ids(yes_ids, no_ids)
    return torch.logsumexp(logits[yes], 0).item(), torch.logsumexp(logits[no], 0).item()


def p_yes(yes_logit: float, no_logit: float) -> float:
    """P(yes) under the 2-way softmax over (yes_logit, no_logit), computed in float64."""
    return torch.softmax(torch.tensor([yes_logit, no_logit], dtype=torch.float64), 0)[0].item()


def predict(p: float) -> str:
    """Logit answer: 'yes' if p_yes > 0.5, else 'no' (ties go to 'no', as in the smoke test)."""
    return "yes" if p > 0.5 else "no"


def yes_no_mass(logits_1d: torch.Tensor | ArrayLike, yes_ids: Sequence[int], no_ids: Sequence[int]) -> float:
    """Full-vocabulary softmax probability on the yes and no tokens together (float64)."""
    logits = _as_logits(logits_1d)
    yes, no = _check_ids(yes_ids, no_ids)
    log_probs = torch.log_softmax(logits.double(), 0)
    return log_probs[yes + no].logsumexp(0).exp().item()


def top_token(logits_1d: torch.Tensor | ArrayLike, tokenizer: Any) -> tuple[int, str]:
    """(argmax id, its token string from ``tokenizer.convert_ids_to_tokens``) at the scored position."""
    top_id = int(_as_logits(logits_1d).argmax())
    return top_id, tokenizer.convert_ids_to_tokens(top_id)


# --------------------------------------------------------------------------- R1.2 reliance metrics

def kl_two_way(yes_p: ArrayLike, no_p: ArrayLike, yes_q: ArrayLike, no_q: ArrayLike) -> np.ndarray:
    """KL(P || Q) in nats between the 2-way softmaxes of (yes, no) logit pairs, one value per question.

    P is the reference (``original``), Q the counterfactual.
    """
    lp = np.stack([np.atleast_1d(np.asarray(yes_p, float)), np.atleast_1d(np.asarray(no_p, float))], axis=1)
    lq = np.stack([np.atleast_1d(np.asarray(yes_q, float)), np.atleast_1d(np.asarray(no_q, float))], axis=1)
    lp = lp - np.logaddexp(lp[:, :1], lp[:, 1:])
    lq = lq - np.logaddexp(lq[:, :1], lq[:, 1:])
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def logit_gap(yes_logit: ArrayLike, no_logit: ArrayLike) -> np.ndarray:
    """yes_logit - no_logit per question. The R1.2 shift is ``logit_gap(cf) - logit_gap(original)``."""
    return np.atleast_1d(np.asarray(yes_logit, float)) - np.atleast_1d(np.asarray(no_logit, float))


# --------------------------------------------------------------------------- greedy check (H5)

def first_word(text: str) -> str:
    """First run of ASCII letters in ``text``, lower-cased ('' if there is none)."""
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else ""


def greedy_agreement(pred_answers: Iterable[str], greedy_texts: Iterable[str],
                     min_agree: int = GREEDY_MIN_AGREE, of: int = GREEDY_OF) -> tuple[int, int, bool]:
    """(n_agree, n, passed): how many greedy generations start with the logit answer.

    ``greedy_texts`` are the decoded generations (not the CSV's repr()). ``passed`` means
    n_agree / n >= min_agree / of (9 of 10 by default, H5), computed in integers; an empty check fails.
    """
    preds, texts = list(pred_answers), list(greedy_texts)
    if len(preds) != len(texts):
        raise ValueError(f"{len(preds)} predicted answers but {len(texts)} greedy texts")
    n = len(preds)
    n_agree = sum(first_word(t) == str(p).strip().lower() for p, t in zip(preds, texts, strict=True))
    passed = n > 0 and n_agree * of >= min_agree * n
    return n_agree, n, passed
