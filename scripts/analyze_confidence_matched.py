"""Confidence-matched FP vs TP contrasts for RQ1 (margin-confound check; midterm risk "confidence confound").

FP answers start closer to p(yes) = 0.5 than TP answers, and answers near 0.5 move more under any image change.
This script repeats the pooled FP vs TP contrast of scripts/analyze_rq1.py, then compares each FP only with TP
answers that started at a similar yes-no logit gap:

- bins = quantiles of the FP original logit gap (--n-bins, default 5; edges fixed from the full FP sample);
- matched diff = sum over bins of w_b * (mean FP_b - mean TP_b), w_b = share of FP in bin b; a bin with no FP or
  no TP is dropped and the weights renormalised; TP above the top edge or below the bottom edge are not used;
- 95% CI: unpaired cluster bootstrap by item_key, FP and TP resampled independently, bins recomputed on every
  replicate. The raw contrast uses the same draws as vlmhall.stats.unpaired_bootstrap_diff (one
  numpy.random.default_rng(seed): all FP draws, then all TP draws), so its CI equals rq1_contrasts_<m>.csv; the
  script checks that and exits 1 if it does not.

Metrics per counterfactual: flip, kl = KL(original || counterfactual) on the 2-way yes/no softmax, gap_shift.
Pure numpy/pandas: no model, dataset or network.

Outputs in --out (default: the rows' directory), suffixed by the manifest name <m>:
- rq1_confidence_matched_<m>.csv: one row per (counterfactual, metric).
- rq1_confidence_matched_<m>.meta.json: command, inputs and their sha256, settings, the raw-CI check, created_at.

    .venv/Scripts/python scripts/analyze_confidence_matched.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = "scripts/analyze_confidence_matched.py"
ORIGINAL = "original"
COUNTERFACTUALS = ("gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image")
METRICS = ("flip", "kl", "gap_shift")
CI_TOLERANCE = 1e-9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kl_two_way(yes_p, no_p, yes_q, no_q) -> np.ndarray:
    """KL(P || Q) in nats between the 2-way softmaxes of (yes, no) logit pairs (as vlmhall.scoring.kl_two_way)."""
    lp = np.stack([np.asarray(yes_p, float), np.asarray(no_p, float)], axis=1)
    lq = np.stack([np.asarray(yes_q, float), np.asarray(no_q, float)], axis=1)
    lp = lp - np.logaddexp(lp[:, :1], lp[:, 1:])
    lq = lq - np.logaddexp(lq[:, :1], lq[:, 1:])
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def per_question(rows: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """One row per manifest question: outcome, original gap, item_key, and each counterfactual's metrics."""
    key = ["split", "question_id"]
    rows = rows.astype({"question_id": str})
    man = manifest.astype({"question_id": str})[key + ["item_key"]]
    rows = rows.merge(man, on=key, how="inner")
    base = rows[rows.condition == ORIGINAL].set_index(key)
    missing = set(map(tuple, man[key].to_numpy())) - set(base.index)
    if missing:
        raise SystemExit(f"{len(missing)} manifest questions have no original row, e.g. {sorted(missing)[:3]}")
    out = base[["item_key", "gt_answer", "pred_answer", "yes_logit", "no_logit"]].copy()
    out["gap"] = out.yes_logit - out.no_logit
    y, p = out.gt_answer.str.lower() == "yes", out.pred_answer.str.lower() == "yes"
    out["outcome"] = np.select([y & p, ~y & p, ~y & ~p], ["TP", "FP", "TN"], "FN")
    for c in COUNTERFACTUALS:
        cf = rows[rows.condition == c].set_index(key).reindex(out.index)
        if cf.yes_logit.isna().any():
            raise SystemExit(f"condition {c}: {int(cf.yes_logit.isna().sum())} questions have no row")
        out[f"flip_{c}"] = (cf.pred_answer.str.lower() != out.pred_answer.str.lower()).astype(float)
        out[f"kl_{c}"] = kl_two_way(out.yes_logit, out.no_logit, cf.yes_logit, cf.no_logit)
        out[f"gap_shift_{c}"] = (cf.yes_logit - cf.no_logit) - out.gap
    return out.reset_index()


def cluster_counts(draws: np.ndarray, k: int) -> np.ndarray:
    """(n_boot, k) matrix: how often each cluster is drawn in each replicate."""
    m = np.zeros((draws.shape[0], k))
    np.add.at(m, (np.repeat(np.arange(draws.shape[0]), draws.shape[1]), draws.ravel()), 1.0)
    return m


def cluster_bin_sums(x: np.ndarray, groups: np.ndarray, bins: np.ndarray, n_bins: int):
    """Codes (sorted unique groups, as np.unique), per-cluster sums and counts per bin (bin -1 = unused)."""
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
    n_bins = len(edges) - 1
    def binning(g):
        b = np.searchsorted(edges, g, side="right") - 1
        b = np.where(g == edges[-1], n_bins - 1, b)
        return np.where((b >= 0) & (b < n_bins), b, -1)
    xa, xb = fp[col].to_numpy(float), tp[col].to_numpy(float)
    ka, sa, ca, ta_s, ta_c = cluster_bin_sums(xa, fp.item_key.to_numpy(), binning(fp.gap.to_numpy()), n_bins)
    kb, sb, cb, tb_s, tb_c = cluster_bin_sums(xb, tp.item_key.to_numpy(), binning(tp.gap.to_numpy()), n_bins)
    rng = np.random.default_rng(seed)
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path, help="manifest CSV (needs split, question_id, item_key)")
    ap.add_argument("--contrasts", type=Path, help="rq1_contrasts_<m>.csv to check the raw CIs against")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-bins", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    m_name = a.manifest.stem
    out_dir = a.out or a.rows.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(a.rows, usecols=["split", "question_id", "condition", "gt_answer", "pred_answer",
                                        "yes_logit", "no_logit", "model"], dtype={"question_id": str})
    manifest = pd.read_csv(a.manifest, dtype={"question_id": str})
    q = per_question(rows, manifest)
    fp, tp = q[q.outcome == "FP"], q[q.outcome == "TP"]
    if fp.empty or tp.empty:
        raise SystemExit("no FP or no TP questions")
    edges = np.quantile(fp.gap.to_numpy(), np.linspace(0, 1, a.n_bins + 1))

    model = str(rows.model.iloc[0])
    table = []
    for c in COUNTERFACTUALS:
        for met in METRICS:
            r = contrast(fp, tp, f"{met}_{c}", edges, a.n_boot, a.seed)
            table.append({"model": model, "manifest": m_name, "counterfactual": c, "metric": met, **r,
                          "n_bins": a.n_bins, "n_boot": a.n_boot, "seed": a.seed, "resampling": "cluster:item_key"})
    df = pd.DataFrame(table)

    check = None
    if a.contrasts:
        ref = pd.read_csv(a.contrasts)
        ref = ref[(ref.contrast == "FP_vs_TP") & (ref.split == "pooled")].set_index(["counterfactual", "metric"])
        j = df.set_index(["counterfactual", "metric"]).join(ref[["diff", "ci_lo", "ci_hi"]], how="inner")
        dev = float(np.nanmax(np.abs(j[["raw_diff", "raw_ci_lo", "raw_ci_hi"]].to_numpy()
                                     - j[["diff", "ci_lo", "ci_hi"]].to_numpy())))
        check = {"against": str(a.contrasts), "rows_compared": len(j), "max_abs_deviation": dev,
                 "passed": bool(len(j) == len(df) and dev <= CI_TOLERANCE)}
        if not check["passed"]:
            print(f"raw contrasts do not reproduce {a.contrasts}: {check}", file=sys.stderr)
            return 1

    csv_path = out_dir / f"rq1_confidence_matched_{m_name}.csv"
    df.to_csv(csv_path, index=False, float_format="%.6g")
    meta = {"script": SCRIPT, "command": " ".join(shlex.quote(x) for x in [SCRIPT, *(argv or sys.argv[1:])]),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "inputs": {str(p): sha256_file(p) for p in [a.rows, a.manifest] + ([a.contrasts] if a.contrasts else [])},
            "model": model, "manifest": m_name, "n_questions": len(q),
            "outcome_counts": q.outcome.value_counts().to_dict(),
            "fp_gap_bin_edges": [float(e) for e in edges],
            "method": __doc__.split("\n\n")[1:3], "raw_ci_check": check, "output": str(csv_path)}
    csv_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {csv_path} ({len(df)} rows); raw-CI check: {check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
