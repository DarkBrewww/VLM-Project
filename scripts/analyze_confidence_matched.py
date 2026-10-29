"""Confidence-matched FP vs TP contrasts for RQ1 (margin-confound check; midterm risk "confidence confound").

FP answers start closer to p(yes) = 0.5 than TP answers, and how far an answer moves under an image change depends
on where it starts: near 0.5 it flips more easily, but its yes/no distribution has less room to move (smaller KL).
This script repeats the pooled FP vs TP contrast of scripts/analyze_rq1.py, then compares each FP only with TP
answers that started at a similar yes-no logit gap:

- bins = quantiles of the FP original logit gap (--n-bins, default 5); the edges are fixed once, from the full FP
  sample; TP above the top edge or below the bottom edge are not used;
- matched diff = sum over bins of w_b * (mean FP_b - mean TP_b), w_b = share of FP in bin b; a bin with no FP or
  no TP is dropped and the weights renormalised;
- 95% CI: unpaired cluster bootstrap by item_key, FP and TP resampled independently; the edges stay fixed and only
  the per-bin means are recomputed on every replicate, so the CI ignores the uncertainty of the edges and is
  slightly narrow. The replicates are the draws of vlmhall.stats.unpaired_bootstrap_diff (one
  numpy.random.default_rng(seed): all FP draws, then all TP draws); the script checks that its raw CI equals
  unpaired_bootstrap_diff and, with --contrasts, rq1_contrasts_<m>.csv, and exits 1 if not.
- Balance: the meta.json lists, per bin, the FP and TP counts and mean starting gaps. Matching is coarse inside
  the top bin (most TP sit there, above the FP), so check the result with a finer --n-bins (e.g. 10).

Metrics per counterfactual: flip, kl = KL(original || counterfactual) on the 2-way yes/no softmax
(vlmhall.scoring.kl_two_way), gap_shift. CPU only: no model, dataset or network.

Outputs in --out (default: the rows' directory), named by the manifest <m> plus "_bins<N>" when --n-bins is not 5
and "_limit<K>" with --limit:
- rq1_confidence_matched_<m>.csv: one row per (counterfactual, metric).
- rq1_confidence_matched_<m>.meta.json: settings, inputs + sha256, bin balance, checks (vlmhall.io.write_meta).
- analyze_confidence_matched_<m>.log: the run log (appended).

    .venv/Scripts/python scripts/analyze_confidence_matched.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv \\
        --out results/qwen/rq1
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.scoring import kl_two_way, logit_gap  # noqa: E402
from vlmhall.stats import N_BOOT, unpaired_bootstrap_diff  # noqa: E402

log = logging.getLogger("vlmhall.analyze_confidence_matched")

SCRIPT = "scripts/analyze_confidence_matched.py"
ORIGINAL = "original"
COUNTERFACTUALS = ("gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image")
METRICS = ("flip", "kl", "gap_shift")
DEFAULT_N_BINS = 5
CI_TOLERANCE = 1e-9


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
    out["gap"] = logit_gap(out.yes_logit, out.no_logit)
    y, p = out.gt_answer.str.lower() == "yes", out.pred_answer.str.lower() == "yes"
    out["outcome"] = np.select([y & p, ~y & p, ~y & ~p], ["TP", "FP", "TN"], "FN")
    for c in COUNTERFACTUALS:
        cf = rows[rows.condition == c].set_index(key).reindex(out.index)
        if cf.yes_logit.isna().any():
            raise SystemExit(f"condition {c}: {int(cf.yes_logit.isna().sum())} questions have no row")
        out[f"flip_{c}"] = (cf.pred_answer.str.lower() != out.pred_answer.str.lower()).astype(float)
        out[f"kl_{c}"] = kl_two_way(out.yes_logit, out.no_logit, cf.yes_logit, cf.no_logit)
        out[f"gap_shift_{c}"] = logit_gap(cf.yes_logit, cf.no_logit) - out.gap.to_numpy()
    return out.reset_index()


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


def raw_check_against_stats(fp: pd.DataFrame, tp: pd.DataFrame, df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Max |deviation| of the raw diff and CI from vlmhall.stats.unpaired_bootstrap_diff, over all rows."""
    dev = 0.0
    for r in df.itertuples(index=False):
        col = f"{r.metric}_{r.counterfactual}"
        ref = unpaired_bootstrap_diff(fp[col].to_numpy(float), tp[col].to_numpy(float), n_boot=n_boot, seed=seed,
                                      groups_a=fp.item_key.to_numpy(), groups_b=tp.item_key.to_numpy())
        dev = max(dev, abs(r.raw_diff - ref["diff"]), abs(r.raw_ci_lo - ref["ci95"][0]),
                  abs(r.raw_ci_hi - ref["ci95"][1]))
    return {"against": "vlmhall.stats.unpaired_bootstrap_diff", "rows_compared": len(df), "max_abs_deviation": dev,
            "passed": bool(dev <= CI_TOLERANCE)}


def raw_check_against_contrasts(df: pd.DataFrame, path: Path) -> dict:
    ref = pd.read_csv(path)
    ref = ref[(ref.contrast == "FP_vs_TP") & (ref.split == "pooled")].set_index(["counterfactual", "metric"])
    j = df.set_index(["counterfactual", "metric"]).join(ref[["diff", "ci_lo", "ci_hi"]], how="inner")
    dev = float(np.nanmax(np.abs(j[["raw_diff", "raw_ci_lo", "raw_ci_hi"]].to_numpy()
                                 - j[["diff", "ci_lo", "ci_hi"]].to_numpy())))
    return {"against": path.as_posix(), "rows_compared": len(j), "max_abs_deviation": dev,
            "passed": bool(len(j) == len(df) and dev <= CI_TOLERANCE)}


def output_stem(manifest_name: str, n_bins: int, limit: int | None) -> str:
    stem = manifest_name
    if n_bins != DEFAULT_N_BINS:
        stem += f"_bins{n_bins}"
    if limit is not None:
        stem += f"_limit{limit}"
    return stem


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path, help="manifest CSV (needs split, question_id, item_key)")
    p.add_argument("--contrasts", type=Path, help="rq1_contrasts_<m>.csv to check the raw CIs against")
    p.add_argument("--out", type=Path, help="output directory (default: the rows' directory)")
    p.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest questions (manifest order)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.n_bins < 1:
        p.error(f"--n-bins must be >= 1, got {a.n_bins}")
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    m_name = a.manifest.stem
    out_dir = a.out or a.rows.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(m_name, a.n_bins, a.limit)
    setup_logging(out_dir / f"analyze_confidence_matched_{stem}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))

    rows = pd.read_csv(a.rows, usecols=["split", "question_id", "condition", "gt_answer", "pred_answer",
                                        "yes_logit", "no_logit", "model"], dtype={"question_id": str})
    manifest = pd.read_csv(a.manifest, dtype={"question_id": str})
    if a.limit is not None:
        manifest = manifest.head(a.limit)
    q = per_question(rows, manifest)
    fp, tp = q[q.outcome == "FP"], q[q.outcome == "TP"]
    if fp.empty or tp.empty:
        log.error("no FP or no TP questions (%d FP, %d TP)", len(fp), len(tp))
        return 1
    edges = np.quantile(fp.gap.to_numpy(), np.linspace(0, 1, a.n_bins + 1))
    model = str(rows.model.iloc[0])
    log.info("%s on %s: %d questions, %d FP, %d TP, %d bins", model, m_name, len(q), len(fp), len(tp), a.n_bins)

    table = []
    for c in COUNTERFACTUALS:
        for met in METRICS:
            r = contrast(fp, tp, f"{met}_{c}", edges, a.n_boot, a.seed)
            table.append({"model": model, "manifest": m_name, "counterfactual": c, "metric": met, **r,
                          "n_bins": a.n_bins, "n_boot": a.n_boot, "seed": a.seed, "resampling": "cluster:item_key"})
    df = pd.DataFrame(table)

    stats_check = raw_check_against_stats(fp, tp, df, a.n_boot, a.seed)
    log.info("raw CI vs vlmhall.stats.unpaired_bootstrap_diff: %s", stats_check)
    if not stats_check["passed"]:
        log.error("raw contrasts do not reproduce vlmhall.stats.unpaired_bootstrap_diff")
        return 1
    contrasts_check = None
    if a.contrasts and a.limit is None:
        contrasts_check = raw_check_against_contrasts(df, a.contrasts)
        log.info("raw CI vs %s: %s", a.contrasts.as_posix(), contrasts_check)
        if not contrasts_check["passed"]:
            log.error("raw contrasts do not reproduce %s", a.contrasts.as_posix())
            return 1
    elif a.contrasts:
        contrasts_check = {"against": a.contrasts.as_posix(), "skipped": "--limit set"}

    csv_path = out_dir / f"rq1_confidence_matched_{stem}.csv"
    df.to_csv(csv_path, index=False, float_format="%.6g", lineterminator="\n")
    inputs = [a.rows, a.manifest] + ([a.contrasts] if a.contrasts else [])
    meta = {"script": SCRIPT, "model": model, "manifest_name": m_name, "limit": a.limit, "n_questions": len(q),
            "n_bins": a.n_bins, "n_boot": a.n_boot, "seed": a.seed,
            "inputs": {p.as_posix(): sha256_file(p) for p in inputs},
            "outcome_counts": q.outcome.value_counts().to_dict(),
            "fp_gap_bin_edges": [float(e) for e in edges], "bin_balance": bin_balance(fp, tp, edges),
            "method": __doc__.split("\n\n")[1:3], "raw_ci_check_stats": stats_check,
            "raw_ci_check_contrasts": contrasts_check, "output": csv_path.as_posix()}
    write_meta(csv_path.with_suffix(".meta.json"), meta, manifest=a.manifest, device="cpu", env=env_info("cpu"),
               argv=[SCRIPT, *argv], started_at=started, git=git)
    nk = df[(df.counterfactual == "no_image") & (df.metric == "kl")].iloc[0]
    log.info("no_image kl: raw %.4f [%.4f, %.4f]; matched %.4f [%.4f, %.4f]; share remaining %.3f",
             nk.raw_diff, nk.raw_ci_lo, nk.raw_ci_hi, nk.matched_diff, nk.matched_ci_lo, nk.matched_ci_hi,
             nk.share_of_raw_remaining)
    log.info("wrote %s (%d rows) and its .meta.json", csv_path.as_posix(), len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
