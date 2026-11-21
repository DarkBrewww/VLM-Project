"""Margin (confidence) matching of an FP vs TP contrast, shared by the RQ1 and RQ2 margin-matched analyses.

Moved unchanged from scripts/analyze_confidence_matched.py (PR #1) so scripts/analyze_rq2_margin_matched.py can
use the same method. Each FP is compared only with TP answers that started at a similar yes-no logit gap:

- bins = quantiles of the FP starting gap (edges fixed once from the full FP sample); TP outside the FP range
  are not used;
- matched diff = sum over bins of w_b * (mean FP_b - mean TP_b), w_b = share of FP in bin b; a bin with no FP or
  no TP is dropped and the weights renormalised;
- 95% CI: unpaired cluster bootstrap by item_key with the draws of vlmhall.stats.unpaired_bootstrap_diff (one
  numpy.random.default_rng(seed): all FP draws, then all TP draws); the edges stay fixed, so the CI ignores the
  uncertainty of the edges and is slightly narrow.

contrast() needs DataFrames with the metric column, `gap` (starting yes-no logit gap) and `item_key`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_bins(gap: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index per value (edges inclusive at both ends of the range); -1 outside [edges[0], edges[-1]]."""
    n_bins = len(edges) - 1
    b = np.searchsorted(edges, gap, side="right") - 1
    b = np.where(gap == edges[-1], n_bins - 1, b)
    return np.where((b >= 0) & (b < n_bins), b, -1)


def cluster_counts(draws: np.ndarray, k: int) -> np.ndarray:
    """(n_boot, k) matrix: how often each cluster is drawn in each replicate."""
    m = np.zeros((draws.shape[0], k))
    np.add.at(m, (np.repeat(np.arange(draws.shape[0]), draws.shape[1]), draws.ravel()), 1.0)
    return m


def cluster_bin_sums(x: np.ndarray, groups: np.ndarray, bins: np.ndarray, n_bins: int):
    """Number of clusters (codes as np.unique, like vlmhall.stats), per-cluster sums and counts per bin."""
    _, codes = np.unique(groups, return_inverse=True)
    k = codes.max() + 1
    s = np.zeros((k, n_bins))
    c = np.zeros((k, n_bins))
    ok = bins >= 0
    np.add.at(s, (codes[ok], bins[ok]), x[ok])
    np.add.at(c, (codes[ok], bins[ok]), 1.0)
    tot_s = np.bincount(codes, weights=x, minlength=k)
    tot_c = np.bincount(codes, minlength=k).astype(float)
    return k, s, c, tot_s, tot_c


def matched_from_sums(fs, fc, ts, tc) -> np.ndarray:
    """Matched diff from per-bin sums/counts; arrays (..., n_bins). Bins lacking FP or TP are dropped."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = fs / fc - ts / tc
    use = (fc > 0) & (tc > 0)
    w = np.where(use, fc, 0.0)
    return (np.where(use, d, 0.0) * w).sum(-1) / w.sum(-1)


def contrast(fp: pd.DataFrame, tp: pd.DataFrame, col: str, edges: np.ndarray, n_boot: int, seed: int) -> dict:
    """Raw and confidence-matched FP minus TP for one metric column, with 95% cluster-bootstrap CIs."""
    n_bins = len(edges) - 1
    xa, xb = fp[col].to_numpy(float), tp[col].to_numpy(float)
    ga, gb = fp.item_key.to_numpy(), tp.item_key.to_numpy()
    ka, sa, ca, ta_s, ta_c = cluster_bin_sums(xa, ga, assign_bins(fp.gap.to_numpy(), edges), n_bins)
    kb, sb, cb, tb_s, tb_c = cluster_bin_sums(xb, gb, assign_bins(tp.gap.to_numpy(), edges), n_bins)
    rng = np.random.default_rng(seed)  # the draws of vlmhall.stats.unpaired_bootstrap_diff
    da = rng.integers(0, ka, size=(n_boot, ka))
    db = rng.integers(0, kb, size=(n_boot, kb))
    raw_reps = ta_s[da].sum(1) / ta_c[da].sum(1) - tb_s[db].sum(1) / tb_c[db].sum(1)
    ma, mb = cluster_counts(da, ka), cluster_counts(db, kb)
    m_reps = matched_from_sums(ma @ sa, ma @ ca, mb @ sb, mb @ cb)
    raw = xa.mean() - xb.mean()
    matched = float(matched_from_sums(sa.sum(0), ca.sum(0), sb.sum(0), cb.sum(0)))
    lo, hi = np.percentile(raw_reps, [2.5, 97.5])
    mlo, mhi = np.nanpercentile(m_reps, [2.5, 97.5])
    return {"n_fp": len(xa), "n_tp": len(xb), "n_clusters_fp": int(ka), "n_clusters_tp": int(kb),
            "fp_mean": xa.mean(), "tp_mean": xb.mean(), "raw_diff": raw, "raw_ci_lo": lo, "raw_ci_hi": hi,
            "matched_diff": matched, "matched_ci_lo": mlo, "matched_ci_hi": mhi,
            "matched_ci_excludes_0": bool(mlo > 0 or mhi < 0),
            "share_of_raw_remaining": matched / raw if raw else np.nan,
            "tp_used": int(cb.sum()), "tp_per_bin": "/".join(str(int(v)) for v in cb.sum(0)),
            "fp_per_bin": "/".join(str(int(v)) for v in ca.sum(0))}


def bin_balance(fp: pd.DataFrame, tp: pd.DataFrame, edges: np.ndarray) -> list[dict]:
    """Per bin: edges, FP and TP counts and mean starting logit gaps (how well the matching balances them)."""
    bf, bt = assign_bins(fp.gap.to_numpy(), edges), assign_bins(tp.gap.to_numpy(), edges)
    out = []
    for b in range(len(edges) - 1):
        f, t = fp.gap.to_numpy()[bf == b], tp.gap.to_numpy()[bt == b]
        out.append({"bin": b + 1, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n_fp": int(len(f)),
                    "n_tp": int(len(t)), "fp_mean_gap": float(f.mean()) if len(f) else None,
                    "tp_mean_gap": float(t.mean()) if len(t) else None})
    return out
