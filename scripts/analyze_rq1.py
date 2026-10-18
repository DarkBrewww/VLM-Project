"""RQ1 analysis of one model's rows (SPEC R1.2, R1.3, R1.4; S2, S3; H7): reliance metrics, contrasts, POPE baselines.

Selects the manifest's keys from --rows (joined on (split, question_id); item_key from the manifest), labels each
question TP / FP / TN / FN from the original condition, and computes per counterfactual the flip rate,
KL(original || counterfactual) on the 2-way yes/no softmax and the yes-no logit-gap shift (vlmhall.rq1).

Outputs in --out (default: the rows' directory), all suffixed by the manifest name <m>:
- rq1_condition_metrics_<m>.csv: mean flip / kl / gap_shift with bootstrap 95% CI per split (and pooled) x
  counterfactual x group (all, TP, FP, TN, FN); n per group and the FP count n_fp on every row.
- rq1_contrasts_<m>.csv: FP vs TP (primary), FP vs TN (S2 caveat column), correct vs incorrect; means per
  group, diff = mean_a - mean_b, unpaired bootstrap 95% CI, n_a, n_b, n_fp.
- pope_baseline_<m>.csv: original-condition accuracy, precision, recall, F1, yes ratio with bootstrap CIs and
  TP / FP / TN / FN per split and pooled.
- pope_mean_of_splits_<m>.csv: one 'mean_of_splits' row per metric (accuracy, precision, recall, F1): the mean of
  the 3 per-split values with a joint item_key cluster bootstrap 95% CI across splits (cluster_item_key_joint),
  n per split, n_item_keys and a reason when NaN (H9 'mean_of_splits').
- summary_<m>.json: coverage, NaN rows, outcome counts, the tables' key rows (incl. pope_mean_of_splits),
  definitions, command, environment, manifest name + sha256, input sha256.
- analyze_rq1_<m>.log.
Per split, questions are resampled iid; pooled over splits, whole item_key clusters are resampled.

Missing conditions or keys stop the script with an error that names them (exit 1); --allow-partial analyses what
is there and flags every output as partial. Exit codes: 0 done; 1 missing data or bad input.

    .venv/Scripts/python scripts/analyze_rq1.py --rows results/qwen/rq1/rows.csv --manifest pope_analysis_1500 \\
        --out results/qwen/rq1/
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall import rq1  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.stats import MIN_N_BOOT, N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.analyze_rq1")

SCRIPT = "scripts/analyze_rq1.py"
DEFINITIONS = {
    "outcome": "TP/FP/TN/FN of the original condition, 'yes' = positive",
    "flip": "1 if pred_answer(counterfactual) != pred_answer(original), else 0; its mean is the flip rate",
    "kl": "KL(original || counterfactual) in nats on the 2-way softmax of (yes_logit, no_logit)",
    "gap_shift": "(yes_logit - no_logit)[counterfactual] - (yes_logit - no_logit)[original]",
    "diff": "mean(group_a) - mean(group_b)",
    "ci": "95% percentile bootstrap interval (np.percentile 2.5 / 97.5)",
    "resampling": "per split: iid questions; pooled: whole item_key clusters (yes questions repeat across splits); "
                  "contrasts resample group_a and group_b independently",
    "n_fp": "number of FP questions (original condition) in the row's split x counterfactual",
    "mean_of_splits": "POPE accuracy / precision / recall / F1 averaged over the 3 splits (adversarial, popular, "
                      "random); 95% CI by cluster_item_key_joint: one default_rng(seed) draws n_boot resamples of "
                      "the union of item_keys with replacement; every drawn key brings all its rows in every split "
                      "(with multiplicity); each replicate computes the metric per split and averages the 3; "
                      "replicates where a split's metric is undefined are left out (n_boot_undefined); a split "
                      "with 0 rows gives NaN with the reason",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, help="rows.csv written by run_pope.py / run_rq1.py")
    p.add_argument("--manifest", required=True, help="manifest name in manifests/ (e.g. pope_analysis_1500) or a CSV")
    p.add_argument("--out", default=None, help="output directory (default: the rows' directory)")
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest keys (manifest order)")
    p.add_argument("--allow-partial", action="store_true",
                   help="analyse missing conditions/keys as absent instead of stopping; outputs are flagged partial")
    p.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples (>= 1000, SPEC H7)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (every table uses default_rng(seed))")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.n_boot < MIN_N_BOOT:
        p.error(f"--n-boot must be >= {MIN_N_BOOT} (SPEC H7), got {args.n_boot}")
    return args


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def output_paths(out_dir: Path, manifest_name: str) -> dict[str, Path]:
    return {
        "summary": out_dir / f"summary_{manifest_name}.json",
        "pope_baseline": out_dir / f"pope_baseline_{manifest_name}.csv",
        "pope_mean_of_splits": out_dir / f"pope_mean_of_splits_{manifest_name}.csv",
        "condition_metrics": out_dir / f"rq1_condition_metrics_{manifest_name}.csv",
        "contrasts": out_dir / f"rq1_contrasts_{manifest_name}.csv",
        "log": out_dir / f"analyze_rq1_{manifest_name}.log",
    }


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _tag(df: pd.DataFrame, model: str, manifest_name: str, partial: bool) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "manifest", manifest_name)
    out.insert(0, "model", model)
    out["partial"] = partial
    return out


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()  # at start, not when the summary is written
    rows_path = _resolve(args.rows)
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.is_absolute():
        manifest_file = _resolve(manifest_file)
    out_dir = _resolve(args.out) if args.out is not None else rows_path.parent
    name = manifest_file.stem
    paths = output_paths(out_dir, name)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths["log"])
    try:
        log.info("command: %s", shlex.join(cmd))
        if not rows_path.exists():
            log.error("rows file %s not found", _display(rows_path))
            return 1
        if not manifest_file.exists():
            log.error("manifest %s not found", _display(manifest_file))
            return 1
        rows = read_results(rows_path)
        manifest = M.load_manifest(manifest_file)
        log.info("read %d rows from %s; manifest %s has %d keys (limit %s)", len(rows), _display(rows_path), name,
                 len(manifest), args.limit)
        try:
            data = rq1.prepare(rows, manifest, allow_partial=args.allow_partial, limit=args.limit)
        except (rq1.MissingDataError, ValueError) as e:
            log.error("%s", e)
            return 1
        cov = data.coverage
        if data.partial:
            log.warning("PARTIAL data (--allow-partial): %d of %d keys analysed; conditions missing entirely %s",
                        cov["n_keys_analysed"], cov["n_expected_keys"], cov["conditions_missing_entirely"])
        if cov["nan_rows"]["n"]:
            log.warning("%d NaN row(s) excluded: %s", cov["nan_rows"]["n"], cov["nan_rows"]["rows"])
        if data.long.empty:
            log.warning("no counterfactual rows to analyse; only the POPE baseline is computed")

        cm = rq1.condition_metrics(data.long, n_boot=args.n_boot, seed=args.seed)
        ct = rq1.contrasts(data.long, n_boot=args.n_boot, seed=args.seed)
        pb = rq1.pope_baseline(data.base, n_boot=args.n_boot, seed=args.seed)
        pm = rq1.pope_mean_of_splits(data.base, n_boot=args.n_boot, seed=args.seed)
        cm, ct, pb, pm = (_tag(df, data.model, name, data.partial) for df in (cm, ct, pb, pm))
        write_csv_atomic(cm, paths["condition_metrics"])
        write_csv_atomic(ct, paths["contrasts"])
        write_csv_atomic(pb, paths["pope_baseline"])
        write_csv_atomic(pm, paths["pope_mean_of_splits"])

        counts = rq1.outcome_counts(data.base)
        primary = ct[ct["primary"]].drop(columns=["caveat"])
        rows_dtypes = sorted(set(rows["dtype"].astype(str))) if "dtype" in rows.columns and len(rows) else []
        summary: dict[str, Any] = {
            "script": SCRIPT,
            "model": data.model,
            "manifest_name": name,
            "input": {"rows": _display(rows_path), "sha256": sha256_file(rows_path), "n_rows_read": int(len(rows)),
                      "dtypes_in_rows": rows_dtypes},
            "limit": args.limit,
            "allow_partial": bool(args.allow_partial),
            "partial": data.partial,
            "device": "cpu (analysis only; no model loaded)",
            "dtype": None,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "definitions": DEFINITIONS,
            "s2_caveat": rq1.S2_CAVEAT,
            "coverage": cov,
            "outcome_counts": counts,
            "fp_counts": {k: v["FP"] for k, v in counts.items()},
            "pope_baseline": pb.to_dict(orient="records"),
            "pope_mean_of_splits": pm.to_dict(orient="records"),
            "primary_contrast_fp_vs_tp": primary.to_dict(orient="records"),
            "outputs": {k: _display(v) for k, v in paths.items()},
        }
        write_meta(paths["summary"], rq1.json_clean(summary), manifest=manifest_file, device="cpu",
                   env=env_info("cpu"), argv=cmd, started_at=started, git=git)
        log.info("model %s, %d keys analysed (%s), FP counts %s", data.model, cov["n_keys_analysed"],
                 "PARTIAL" if data.partial else "complete", summary["fp_counts"])
        for r in pb.itertuples(index=False):
            log.info("POPE %s: n=%d acc=%.4f F1=%.4f recall=%.4f yes_ratio=%.4f fp=%d", r.split, r.n, r.accuracy,
                     r.f1, r.recall, r.yes_ratio, r.fp)
        for r in pm.itertuples(index=False):
            log.info("POPE mean_of_splits %s: %s [%s, %s] (n per split %s; %d undefined replicates)", r.metric,
                     r.estimate, r.ci_lo, r.ci_hi, {s: getattr(r, f"n_{s}") for s in M.POPE_SPLITS},
                     r.n_boot_undefined)
        log.info("wrote %s", ", ".join(_display(p) for k, p in paths.items() if k != "log"))
        return 0
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
