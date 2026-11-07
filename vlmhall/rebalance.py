"""R4.3 rebalancing control (Yin et al. 2025): shift the yes-no logit gap by one constant until the yes ratio
matches a target. It uses no image information and no labels, so any accuracy it gains is the part of a
method's gain that a plain yes/no rebalancing would also get.

Prediction rule, as vlmhall.scoring.predict: "yes" when gap + delta > 0 (an exact 0 is "no").
For a target yes ratio t on n questions, k = round(t * n) answers must be "yes": delta puts the threshold halfway
between the k-th and (k+1)-th largest gaps. When those two gaps are tied the exact ratio cannot be reached, and
the achieved ratio is reported next to the target.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from vlmhall import stats

EDGE_MARGIN = 1.0  # logits; how far past the extreme gap delta goes for k = 0 or k = n


def shift_for_ratio(gap: ArrayLike, target: float) -> dict[str, float]:
    """{delta, k, achieved}: the constant that makes `target` of the answers "yes" (see the module docstring)."""
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target yes ratio must be in [0, 1], got {target}")
    g = np.sort(stats._as_float(gap, "gap"))[::-1]
    n = len(g)
    if n == 0:
        raise ValueError("no questions")
    if not np.isfinite(g).all():
        raise ValueError("non-finite gap")
    k = int(round(target * n))
    if k == 0:
        delta = -g[0] - EDGE_MARGIN
    elif k == n:
        delta = -g[-1] + EDGE_MARGIN
    else:
        delta = -(g[k - 1] + g[k]) / 2.0
    achieved = float(np.mean(g + delta > 0))
    return {"delta": float(delta), "k": k, "achieved": achieved, "n": n}


def predict_shifted(gap: ArrayLike, delta: float) -> np.ndarray:
    return stats._as_float(gap, "gap") + delta > 0


def paired_metric_diffs(gt: ArrayLike, pred_a: ArrayLike, pred_b: ArrayLike, n_boot: int = stats.N_BOOT,
                        seed: int = 0, groups: ArrayLike | None = None,
                        allow_small: bool = False) -> dict[str, Any]:
    """a - b for accuracy, F1, precision, recall and yes ratio on the same questions, with paired bootstrap CIs.

    Every metric uses the same resamples (stats.bootstrap_indices; whole groups if given). Also McNemar on
    correctness: b = correct only under a, c = correct only under b.
    """
    y = stats._as_binary(gt, "gt")
    a = stats._as_binary(pred_a, "pred_a")
    b = stats._as_binary(pred_b, "pred_b")
    names = ("accuracy", "f1", "precision", "recall", "yes_ratio")
    pa, pb = stats.pope_metrics(y, a), stats.pope_metrics(y, b)
    reps = np.full((n_boot, len(names)), np.nan)
    for i, idx in enumerate(stats.bootstrap_indices(len(y), n_boot=n_boot, seed=seed, groups=groups,
                                                    allow_small=allow_small)):
        ma, mb = stats.pope_metrics(y[idx], a[idx]), stats.pope_metrics(y[idx], b[idx])
        reps[i] = [ma[k] - mb[k] for k in names]
    ca, cb = a == y, b == y
    mc = stats.mcnemar(int((ca & ~cb).sum()), int((~ca & cb).sum()))
    out: dict[str, Any] = {"n": int(len(y)), "n_boot": n_boot, "seed": seed,
                           "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "mcnemar_p": mc["p_exact"]}
    for j, k in enumerate(names):
        col = reps[:, j][np.isfinite(reps[:, j])]
        out[f"{k}_diff"] = pa[k] - pb[k]
        lo, hi = np.percentile(col, stats.CI_PERCENTILES) if len(col) else (math.nan, math.nan)
        out[f"{k}_diff_ci_lo"], out[f"{k}_diff_ci_hi"] = float(lo), float(hi)
    return out
