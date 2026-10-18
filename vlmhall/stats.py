"""H7 statistics: bootstrap CIs, paired bootstrap, McNemar, AUROC, precision at recall, ECE, POPE metrics.

Pure numpy; nothing here touches a model, a dataset or the network. Every function returns a dict
that includes ``n`` (SPEC §0 S3: report n next to every FP statistic).

Ported from smoke_test/smoke_test.py (bootstrap_ci, mcnemar, _classification). Changes:
- The bootstrap functions take an integer seed and build their own ``numpy.random.default_rng(seed)``,
  so every call is reproducible on its own. With ``stat=np.mean`` and no groups, ``bootstrap_ci(x, seed=s)``
  draws the same resamples as the smoke test's ``bootstrap_ci(x, np.random.default_rng(s))``.
- Optional cluster resampling: with ``groups``, whole groups are drawn with replacement.
- ``n_boot`` below 1,000 raises (SPEC H7) unless ``allow_small=True``, which is for tests only.
- ``paired_bootstrap_diff`` resamples the same questions for both arrays (the smoke test only had an
  independent two-sample difference).
- ``unpaired_bootstrap_diff`` (P1-5) is that independent two-sample difference, seeded, with optional
  cluster resampling inside each sample.
CIs are 95% percentile intervals (``np.percentile`` at 2.5 and 97.5, linear interpolation, as in the smoke test).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import ArrayLike

N_BOOT = 1000
MIN_N_BOOT = 1000
CI_PERCENTILES = (2.5, 97.5)
ECE_BINS = 15

Stat = Callable[[np.ndarray], float]
# (codes, counts, order, starts): group code of each item, size of each group, item indices sorted by
# group, and where each group starts in `order`.
_GroupIndex = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# --------------------------------------------------------------------------- input checks

def _as_1d(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _as_float(x: ArrayLike, name: str) -> np.ndarray:
    arr = _as_1d(x, name).astype(float)
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN")
    return arr


def _as_binary(x: ArrayLike, name: str) -> np.ndarray:
    """Bool mask from bools, 0/1 numbers, or exact 'yes'/'no' strings (True = yes / positive)."""
    arr = _as_1d(x, name)
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind in "USO":
        s = arr.astype(str)
        bad = ~np.isin(s, ("yes", "no"))
        if bad.any():
            raise ValueError(f"{name} must contain only 'yes'/'no'; got {s[bad][:3].tolist()}")
        return s == "yes"
    if arr.dtype.kind in "iuf":
        bad = ~np.isin(arr, (0, 1))
        if bad.any():
            raise ValueError(f"{name} must contain only 0/1; got {arr[bad][:3].tolist()}")
        return arr == 1
    raise TypeError(f"{name}: unsupported dtype {arr.dtype}")


def _check_same_length(n: int, other: np.ndarray, name: str) -> None:
    if len(other) != n:
        raise ValueError(f"{name} has length {len(other)}, expected {n}")


def _check_n_boot(n_boot: int, allow_small: bool) -> int:
    n_boot = int(n_boot)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if n_boot < MIN_N_BOOT and not allow_small:
        raise ValueError(f"n_boot={n_boot} < {MIN_N_BOOT} (SPEC H7); allow_small=True is for tests only")
    return n_boot


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    return int(seed)


def _count(v: int, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int | np.integer) or v < 0:
        raise ValueError(f"{name} must be a non-negative int, got {v!r}")
    return int(v)


# --------------------------------------------------------------------------- bootstrap

def _group_index(groups: ArrayLike, n: int) -> _GroupIndex:
    g = _as_1d(groups, "groups")
    _check_same_length(n, g, "groups")
    _, codes = np.unique(g, return_inverse=True)
    codes = codes.reshape(-1)
    counts = np.bincount(codes)
    order = np.argsort(codes, kind="stable")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    return codes, counts, order, starts


def _draws(n: int, n_boot: int, seed: int, gidx: _GroupIndex | None) -> np.ndarray:
    """(n_boot, k) draws: item indices (k = n) or group codes (k = number of groups)."""
    rng = np.random.default_rng(seed)
    k = n if gidx is None else len(gidx[1])
    return rng.integers(0, k, size=(n_boot, k))


def _expand(row: np.ndarray, gidx: _GroupIndex) -> np.ndarray:
    """Item indices of the drawn groups, each group's members kept together."""
    _, counts, order, starts = gidx
    if row.size == 0:
        return order[:0]
    sizes = counts[row]
    ends = np.cumsum(sizes)
    shift = np.repeat(starts[row] - (ends - sizes), sizes)
    return order[np.arange(ends[-1]) + shift]


def _replicates(arrays: list[np.ndarray], stat: Stat, draws: np.ndarray, gidx: _GroupIndex | None) -> np.ndarray:
    """(n_boot, len(arrays)) bootstrap replicates of stat, the same resample for every array."""
    if stat is np.mean:  # vectorised; same draws and same values as the generic path
        if gidx is None:
            cols = [a.astype(float)[draws].mean(axis=1) for a in arrays]
        else:
            codes, counts = gidx[0], gidx[1]
            denom = counts[draws].sum(axis=1)
            cols = [np.bincount(codes, weights=a.astype(float), minlength=len(counts))[draws].sum(axis=1) / denom
                    for a in arrays]
        return np.stack(cols, axis=1)
    rows = draws if gidx is None else (_expand(r, gidx) for r in draws)
    return np.array([[float(stat(a[idx])) for a in arrays] for idx in rows], dtype=float).reshape(-1, len(arrays))


def _ci95(reps: np.ndarray) -> list[float]:
    lo, hi = np.percentile(reps, CI_PERCENTILES)
    return [float(lo), float(hi)]


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = 0, groups: ArrayLike | None = None,
                      allow_small: bool = False) -> Iterator[np.ndarray]:
    """Yield the n_boot resampled index arrays that bootstrap_ci uses for the same n, seed and groups.

    Without groups each array has length n. With groups each array is the concatenation of the members
    of the drawn groups (as many draws as there are groups), so its length varies.
    """
    n_boot = _check_n_boot(n_boot, allow_small)
    seed = _check_seed(seed)
    gidx = None if groups is None else _group_index(groups, n)
    draws = _draws(n, n_boot, seed, gidx)

    def _gen() -> Iterator[np.ndarray]:
        for row in draws:
            yield row if gidx is None else _expand(row, gidx)

    return _gen()


def bootstrap_ci(x: ArrayLike, n_boot: int = N_BOOT, seed: int = 0, stat: Stat = np.mean,
                 groups: ArrayLike | None = None, allow_small: bool = False) -> dict:
    """Point estimate stat(x) and its 95% percentile bootstrap CI.

    groups: optional cluster label per item (e.g. an item shared across splits). Whole clusters are
    resampled with replacement, as many as there are clusters. stat receives a resampled 1-D array of
    x's dtype; np.mean takes a vectorised path. NaN in x propagates to the result.
    """
    n_boot = _check_n_boot(n_boot, allow_small)
    seed = _check_seed(seed)
    x = _as_1d(x, "x")
    n = len(x)
    gidx = None if groups is None else _group_index(groups, n)
    out = {"n": n, "n_groups": None if gidx is None else len(gidx[1]), "estimate": math.nan,
           "ci95": [math.nan, math.nan], "n_boot": n_boot, "seed": seed}
    if n == 0:
        return out
    reps = _replicates([x], stat, _draws(n, n_boot, seed, gidx), gidx)[:, 0]
    out["estimate"] = float(stat(x))
    out["ci95"] = _ci95(reps)
    return out


def paired_bootstrap_diff(a: ArrayLike, b: ArrayLike, n_boot: int = N_BOOT, seed: int = 0, stat: Stat = np.mean,
                          groups: ArrayLike | None = None, allow_small: bool = False) -> dict:
    """stat(a) - stat(b) on the same questions, with a 95% paired bootstrap CI.

    a[i] and b[i] belong to the same question (e.g. two conditions). Each replicate draws one set of
    question indices (or whole groups) and applies it to both arrays.
    """
    n_boot = _check_n_boot(n_boot, allow_small)
    seed = _check_seed(seed)
    a, b = _as_1d(a, "a"), _as_1d(b, "b")
    n = len(a)
    _check_same_length(n, b, "b")
    gidx = None if groups is None else _group_index(groups, n)
    out = {"n": n, "n_groups": None if gidx is None else len(gidx[1]), "estimate_a": math.nan,
           "estimate_b": math.nan, "diff": math.nan, "ci95": [math.nan, math.nan], "n_boot": n_boot, "seed": seed}
    if n == 0:
        return out
    reps = _replicates([a, b], stat, _draws(n, n_boot, seed, gidx), gidx)
    est_a, est_b = float(stat(a)), float(stat(b))
    out.update(estimate_a=est_a, estimate_b=est_b, diff=est_a - est_b, ci95=_ci95(reps[:, 0] - reps[:, 1]))
    return out


def unpaired_bootstrap_diff(a: ArrayLike, b: ArrayLike, n_boot: int = N_BOOT, seed: int = 0,
                            groups_a: ArrayLike | None = None, groups_b: ArrayLike | None = None, *,
                            stat: Stat = np.mean, allow_small: bool = False) -> dict:
    """stat(a) - stat(b) for two independent samples (e.g. FP vs TP questions), with a 95% bootstrap CI.

    Each replicate resamples a and b separately, each with its own size (a stratified two-sample
    bootstrap). groups_a / groups_b: optional cluster label per item of a / b; whole clusters are then
    drawn within that sample (e.g. item_key when pooling splits). One default_rng(seed) draws all of a's
    resamples, then all of b's. ``n_groups_shared`` counts cluster labels that occur in both samples;
    those clusters are resampled independently in a and in b. NaN when a or b is empty.
    """
    n_boot = _check_n_boot(n_boot, allow_small)
    seed = _check_seed(seed)
    a, b = _as_1d(a, "a"), _as_1d(b, "b")
    n_a, n_b = len(a), len(b)
    gidx_a = None if groups_a is None else _group_index(groups_a, n_a)
    gidx_b = None if groups_b is None else _group_index(groups_b, n_b)
    shared = None
    if groups_a is not None and groups_b is not None:
        shared = len(set(np.asarray(groups_a).tolist()) & set(np.asarray(groups_b).tolist()))
    out = {"n": n_a + n_b, "n_a": n_a, "n_b": n_b, "n_groups_a": None if gidx_a is None else len(gidx_a[1]),
           "n_groups_b": None if gidx_b is None else len(gidx_b[1]), "n_groups_shared": shared,
           "estimate_a": math.nan, "estimate_b": math.nan, "diff": math.nan, "ci95": [math.nan, math.nan],
           "n_boot": n_boot, "seed": seed}
    if n_a == 0 or n_b == 0:
        out["estimate_a"] = float(stat(a)) if n_a else math.nan
        out["estimate_b"] = float(stat(b)) if n_b else math.nan
        return out
    rng = np.random.default_rng(seed)
    k_a = n_a if gidx_a is None else len(gidx_a[1])
    k_b = n_b if gidx_b is None else len(gidx_b[1])
    draws_a = rng.integers(0, k_a, size=(n_boot, k_a))
    draws_b = rng.integers(0, k_b, size=(n_boot, k_b))
    reps_a = _replicates([a], stat, draws_a, gidx_a)[:, 0]
    reps_b = _replicates([b], stat, draws_b, gidx_b)[:, 0]
    est_a, est_b = float(stat(a)), float(stat(b))
    out.update(estimate_a=est_a, estimate_b=est_b, diff=est_a - est_b, ci95=_ci95(reps_a - reps_b))
    return out


# --------------------------------------------------------------------------- tests and metrics

def mcnemar(b: int, c: int) -> dict:
    """McNemar test, same method as the smoke test: exact two-sided binomial p and continuity-corrected chi2.

    b: questions correct only in the reference condition; c: correct only in the other condition.
    n = b + c (the discordant pairs).
    """
    b, c = _count(b, "b"), _count(c, "c")
    n = b + c
    if n == 0:
        return {"n": 0, "b": b, "c": c, "p_exact": 1.0, "chi2_cc": 0.0, "p_chi2_cc": 1.0}
    p_exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {"n": n, "b": b, "c": c, "p_exact": p_exact, "chi2_cc": chi2, "p_chi2_cc": math.erfc(math.sqrt(chi2 / 2))}


def _average_ranks(s: np.ndarray) -> np.ndarray:
    """1-based ranks of s, ties get the mean of their ranks."""
    order = np.argsort(s, kind="mergesort")
    _, first, counts = np.unique(s[order], return_index=True, return_counts=True)
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return ranks


def auroc(y: ArrayLike, score: ArrayLike) -> dict:
    """Area under the ROC curve (Mann-Whitney U with tied scores counted as 1/2); higher score = positive.

    NaN when y has only one class.
    """
    yb, s = _as_binary(y, "y"), _as_float(score, "score")
    n = len(yb)
    _check_same_length(n, s, "score")
    n_pos = int(yb.sum())
    n_neg = n - n_pos
    value = math.nan
    if n_pos and n_neg:
        value = float((_average_ranks(s)[yb].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return {"auroc": value, "n": n, "n_pos": n_pos, "n_neg": n_neg}


def precision_at_recall(y: ArrayLike, score: ArrayLike, recall: float = 0.9) -> dict:
    """Best precision over score thresholds whose recall is at least `recall`.

    A threshold t flags every item with score >= t; the candidates are the distinct scores, so tied
    items are flagged together. Among thresholds with recall >= target, the one with the highest
    precision is returned (ties: the higher recall). This equals the maximum precision over the points of
    sklearn's precision_recall_curve with recall >= target. NaN when y has no positives.
    """
    if not 0.0 < recall <= 1.0:
        raise ValueError(f"recall must be in (0, 1], got {recall}")
    yb, s = _as_binary(y, "y"), _as_float(score, "score")
    n = len(yb)
    _check_same_length(n, s, "score")
    n_pos = int(yb.sum())
    out = {"precision": math.nan, "recall": math.nan, "threshold": math.nan, "target_recall": float(recall),
           "n": n, "n_pos": n_pos}
    if n_pos == 0:
        return out
    order = np.argsort(-s, kind="mergesort")
    ys, ss = yb[order], s[order]
    last = np.concatenate((np.flatnonzero(ss[1:] != ss[:-1]), [n - 1]))  # last item of each tied score
    tp = np.cumsum(ys)[last]
    fp = np.cumsum(~ys)[last]
    rec = tp / n_pos
    prec = tp / (tp + fp)
    ok = np.flatnonzero(rec >= recall - 1e-12)  # never empty: the lowest threshold has recall 1
    i = ok[np.lexsort((rec[ok], prec[ok]))[-1]]
    out.update(precision=float(prec[i]), recall=float(rec[i]), threshold=float(ss[last[i]]))
    return out


def ece(y: ArrayLike, p: ArrayLike, n_bins: int = ECE_BINS) -> dict:
    """Expected calibration error of p = P(y = 1) with n_bins equal-width bins on [0, 1].

    ECE = sum_b (n_b / n) * |frac_pos_b - mean_p_b|. Bin k covers [k/n_bins, (k+1)/n_bins); the last
    bin also includes 1.0. This is the binary reliability form on P(yes), not the max-class-confidence
    form. Per-bin counts, mean p and fraction of positives are returned (NaN for empty bins).
    """
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    yb, pf = _as_binary(y, "y"), _as_float(p, "p")
    n = len(yb)
    _check_same_length(n, pf, "p")
    if ((pf < 0) | (pf > 1)).any():
        raise ValueError("p must be in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum(np.searchsorted(edges, pf, side="right") - 1, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=pf, minlength=n_bins)
    sum_y = np.bincount(idx, weights=yb.astype(float), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(count > 0, sum_p / count, np.nan)
        frac_pos = np.where(count > 0, sum_y / count, np.nan)
    value = float(np.abs(sum_y - sum_p).sum() / n) if n else math.nan
    return {"ece": value, "n": n, "n_bins": n_bins, "bin_count": count.tolist(), "bin_mean_p": mean_p.tolist(),
            "bin_frac_pos": frac_pos.tolist()}


def pope_metrics(gt: ArrayLike, pred: ArrayLike) -> dict:
    """POPE accuracy, precision, recall, F1 and yes ratio, with the confusion counts ('yes' = positive).

    gt and pred: 'yes'/'no' strings, bools or 0/1. Same formulas as the smoke test's _classification;
    undefined ratios are NaN.
    """
    y, p = _as_binary(gt, "gt"), _as_binary(pred, "pred")
    n = len(y)
    _check_same_length(n, p, "pred")
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else math.nan
    return {"n": n, "accuracy": (tp + tn) / n if n else math.nan, "precision": precision, "recall": recall,
            "f1": f1, "yes_ratio": float(p.mean()) if n else math.nan, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
