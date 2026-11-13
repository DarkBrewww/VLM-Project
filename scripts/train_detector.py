"""RQ3 detector v1: flag likely hallucinations from features of the existing RQ1 runs (R3.1-R3.4; CPU only).

Features come from vlmhall.features.build_features (31 per question; no attention or logit-lens features in v1).
Split (R3.2, H3a): train on the random + popular questions of the train images of
manifests/pope_h3a_partition.csv, test on the adversarial questions of the test images. AMBER is not in v1 (no
AMBER runs yet).

Tasks, each fit and tested separately:
- label fp, population all: hallucination (FP) vs every other answer (R3.4 primary label).
- label error, population all: any wrong answer (R3.4 secondary label).
- label fp, population pred_yes: FP vs TP among the "yes" answers only (the detector runs after the model
  answers, so only "yes" answers can be hallucinations; this is the harder, more useful version).

Feature sets (vlmhall.features.FEATURE_SETS): confidence (top-1 probability alone; the R3.3 baseline), cheap (one
forward pass), cheap_text (+ the text-only pass), full (+ all six counterfactual passes). Model and metrics: see
vlmhall.detector. Every row reports AUROC, precision at 90% recall and ECE with 95% CIs (cluster bootstrap by
image_id) and the paired AUROC / P@90R / ECE differences to the confidence-only detector (the R3.3 baseline) and to
the cheap detector (what the extra counterfactual passes add), each on the same resamples.
Rows with fewer than 20 test positives are flagged small_n.

Outputs in --out (default results/<model>/rq3), stem detector_v1_<manifest> (+ "_limit<K>" with --limit):
- detector_v1_<m>.csv: one row per (label, population, feature_set).
- detector_v1_coefficients_<m>.csv: standardized coefficients of each final model (descriptive).
- detector_v1_cv_<m>.csv: the C grid with its mean CV AUROC per task.
- detector_v1_predictions_<m>.csv: the test questions with label and predicted probability per task.
- detector_v1_<m>.meta.json (vlmhall.io.write_meta) and train_detector_<m>.log.

    .venv/Scripts/python scripts/train_detector.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --out results/qwen/rq3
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

import pandas as pd  # noqa: E402

from vlmhall.detector import (  # noqa: E402
    C_GRID,
    METRIC_NAMES,
    N_FOLDS,
    SMALL_N_POS,
    TARGET_RECALL,
    evaluate,
    fit_detector,
    standardized_coefficients,
)
from vlmhall.device import env_info  # noqa: E402
from vlmhall.features import FEATURE_SETS, build_features, describe, extra_passes, h3a_split  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.stats import N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.train_detector")

SCRIPT = "scripts/train_detector.py"
DEFAULT_PARTITION = PROJECT_ROOT / "manifests" / "pope_h3a_partition.csv"
TASKS: tuple[tuple[str, str], ...] = (("fp", "all"), ("error", "all"), ("fp", "pred_yes"))
REFERENCE_SETS: tuple[str, ...] = ("confidence", "cheap")
ROW_COLUMNS = ["split", "question_id", "image_id", "condition", "gt_answer", "pred_answer", "yes_logit",
               "no_logit", "yes_no_mass", "model"]


def population(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "all":
        return df
    if name == "pred_yes":
        return df[df["pred_yes"] == 1]
    raise ValueError(f"unknown population {name!r}")


def run_task(train: pd.DataFrame, test: pd.DataFrame, label: str, pop: str, n_boot: int, seed: int,
             allow_small: bool = False) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame],
                                                 list[pd.DataFrame]]:
    """Fit every feature set for one (label, population); returns metric rows, coefs, CV tables, predictions."""
    tr, te = population(train, pop), population(test, pop)
    scores: dict[str, object] = {}
    fits: dict[str, dict] = {}
    coefs, cvs, preds = [], [], []
    for name, feats in FEATURE_SETS.items():
        fits[name] = fit = fit_detector(tr, feats, label, seed=seed)
        scores[name] = fit["model"].predict_proba(te[list(feats)].to_numpy(float))[:, 1]
        tag = {"label": label, "population": pop, "feature_set": name}
        coefs.append(standardized_coefficients(fit["model"], feats).assign(**tag))
        cvs.append(fit["cv"].assign(**tag))
        preds.append(te[["split", "question_id", "image_id", "outcome"]].assign(**tag, y=te[label].to_numpy(),
                                                                                  score=scores[name]))
    rows = []
    for name, feats in FEATURE_SETS.items():
        rec = {"label": label, "population": pop, "feature_set": name, "n_features": len(feats),
               "extra_passes": extra_passes(feats), "n_train": len(tr), "n_train_pos": int(tr[label].sum()),
               "n_train_images": int(tr["image_id"].nunique()), "C": fits[name]["C"],
               "cv_auroc": fits[name]["cv_auroc"]}
        for ref in REFERENCE_SETS:
            res = evaluate(te[label], scores[name], te["image_id"], ref_score=scores[ref], n_boot=n_boot,
                           seed=seed, allow_small=allow_small)
            if ref == REFERENCE_SETS[0]:
                rec.update({"n_test": res["n"], "n_test_pos": res["n_pos"], "n_test_images": res["n_groups"],
                            **{k: res[k] for m in METRIC_NAMES for k in (m, f"{m}_ci_lo", f"{m}_ci_hi")},
                            "n_boot_undefined": res["n_boot_undefined"], "small_n": res["n_pos"] < SMALL_N_POS})
            rec.update({k.replace("_vs_ref", f"_vs_{ref}").replace("_diff_ci", f"_diff_vs_{ref}_ci"): res[k]
                        for m in METRIC_NAMES for k in (f"{m}_diff_vs_ref", f"{m}_diff_ci_lo", f"{m}_diff_ci_hi")})
        rec.update(n_boot=n_boot, seed=seed, resampling="cluster:image_id")
        rows.append(rec)
    return rows, coefs, cvs, preds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", required=True, type=Path, help="RQ1 rows.csv with the seven R1.1 conditions")
    p.add_argument("--manifest", required=True, type=Path, help="manifest CSV (split, question_id, item_key)")
    p.add_argument("--partition", type=Path, default=DEFAULT_PARTITION, help="H3a image_id -> train/test")
    p.add_argument("--out", type=Path, help="output directory (default: results/<model>/rq3)")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest questions (manifest order)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    m_name = a.manifest.stem
    out_dir = a.out or a.rows.parent.parent / "rq3"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"detector_v1_{m_name}" + (f"_limit{a.limit}" if a.limit is not None else "")
    setup_logging(out_dir / f"train_detector_{m_name}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))

    rows = pd.read_csv(a.rows, usecols=ROW_COLUMNS, dtype={"question_id": str})
    manifest = pd.read_csv(a.manifest, dtype={"question_id": str})
    if a.limit is not None:
        manifest = manifest.head(a.limit)
    partition = pd.read_csv(a.partition, dtype=str)
    feats = build_features(rows, manifest, partition)
    train, test = h3a_split(feats)
    model = str(rows["model"].iloc[0])
    log.info("%s on %s: %s; train %s; test %s", model, m_name, describe(feats), describe(train), describe(test))

    all_rows, all_coefs, all_cvs, all_preds = [], [], [], []
    for label, pop in TASKS:
        r, c, cv, pr = run_task(train, test, label, pop, a.n_boot, a.seed, allow_small=a.limit is not None)
        all_rows += r
        all_coefs += c
        all_cvs += cv
        all_preds += pr
        for x in r:
            log.info("%s/%s %-10s AUROC %.3f [%.3f, %.3f] P@90R %.3f ECE %.3f | vs conf %+.3f [%+.3f, %+.3f] "
                     "| vs cheap %+.3f [%+.3f, %+.3f] | C %.3g, test %d pos of %d%s", label, pop, x["feature_set"],
                     x["auroc"], x["auroc_ci_lo"], x["auroc_ci_hi"], x["p_at_90r"], x["ece"],
                     x["auroc_diff_vs_confidence"], x["auroc_diff_vs_confidence_ci_lo"],
                     x["auroc_diff_vs_confidence_ci_hi"], x["auroc_diff_vs_cheap"], x["auroc_diff_vs_cheap_ci_lo"],
                     x["auroc_diff_vs_cheap_ci_hi"], x["C"], x["n_test_pos"], x["n_test"],
                     " (small n)" if x["small_n"] else "")

    lead = {"model": model, "manifest": m_name}
    table = pd.DataFrame(all_rows)
    table.insert(0, "manifest", m_name)
    table.insert(0, "model", model)
    outputs = {"metrics": out_dir / f"{stem}.csv",
               "coefficients": out_dir / f"{stem.replace('detector_v1', 'detector_v1_coefficients')}.csv",
               "cv": out_dir / f"{stem.replace('detector_v1', 'detector_v1_cv')}.csv",
               "predictions": out_dir / f"{stem.replace('detector_v1', 'detector_v1_predictions')}.csv"}
    table.to_csv(outputs["metrics"], index=False, float_format="%.6g", lineterminator="\n")
    for key, parts in (("coefficients", all_coefs), ("cv", all_cvs), ("predictions", all_preds)):
        fmt = "%.17g" if key == "predictions" else "%.6g"  # full precision so scores can be re-ranked
        pd.concat(parts, ignore_index=True).assign(**lead).to_csv(outputs[key], index=False, float_format=fmt,
                                                                  lineterminator="\n")
    inputs = [a.rows, a.manifest, a.partition]
    meta = {"script": SCRIPT, "model": model, "manifest_name": m_name, "limit": a.limit,
            "n_boot": a.n_boot, "seed": a.seed, "tasks": [list(t) for t in TASKS],
            "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()}, "c_grid": list(C_GRID),
            "cv_folds": N_FOLDS, "target_recall": TARGET_RECALL, "small_n_threshold": SMALL_N_POS,
            "inputs": {p.as_posix(): sha256_file(p) for p in inputs},
            "counts": {"all": describe(feats), "train": describe(train), "test": describe(test)},
            "not_in_v1": ["per-layer image attention (R2.1 ran on pope_rq2_300 only)", "logit-lens feature",
                          "AMBER test set (no AMBER runs yet)"],
            "outputs": {k: v.as_posix() for k, v in outputs.items()}}
    write_meta(outputs["metrics"].with_suffix(".meta.json"), meta, manifest=a.manifest, device="cpu",
               env=env_info("cpu"), argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("wrote %s (%d rows) and its companions", outputs["metrics"].as_posix(), len(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
