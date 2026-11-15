"""RQ3 detector: v1 from the RQ1 runs, and the final detector with --features-rows (R3.1-R3.4; CPU only).

v1 features come from vlmhall.features.build_features (31 per question; no attention or logit-lens features).
Split (R3.2, H3a): train on the random + popular questions of the train images of
manifests/pope_h3a_partition.csv, test on the adversarial questions of the test images.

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

v1 outputs in --out (default results/<model>/rq3), stem detector_v1_<manifest> (+ "_limit<K>" with --limit):
- detector_v1_<m>.csv: one row per (label, population, feature_set).
- detector_v1_coefficients_<m>.csv: standardized coefficients of each final model (descriptive).
- detector_v1_cv_<m>.csv: the C grid with its mean CV AUROC per task.
- detector_v1_predictions_<m>.csv: the test questions with label and predicted probability per task.
- detector_v1_<m>.meta.json (vlmhall.io.write_meta) and train_detector_<m>.log.

Final detector (R3 final, P4-5; --features-rows given): the rows of scripts/run_rq3_features.py add the 17 one-pass
features (vlmhall.features.ONEPASS_FEATURES) and the sets of vlmhall.features.FEATURE_SETS_V2 (the 4 v1 sets +
onepass + full_v2). Training is unchanged: POPE H3a train only, C tuned by grouped CV on it; the v1 sets therefore
give the v1 rows again on the POPE test.
- POPE rows (benchmark pope) must cover every selected manifest question; their one-pass features are joined on
  (split, question_id). The answer features and labels stay those of the RQ1 rows (as v1).
- AMBER rows (benchmark amber; optional, e.g. a second --features-rows file) form the second test set, aligned to
  --amber-manifest (default manifests/amber_disc.csv; every item needs a row). Only the sets with no counterfactual
  pass are tested there (confidence, cheap, onepass); their answer features and labels come from the same eager pass
  as the one-pass features. Labels (vlmhall.detector.amber_test_set): the POPE rules on every AMBER item (existence,
  attribute, relation), each with the POPE detector of the same task: fp/all = gt "no" and answered "yes" over all
  items; fp/pred_yes = gt "no" among the items answered "yes"; error/all = any wrong answer over all items. (Not the
  existence questions alone: all have gt "no", so there fp = pred_yes and p_yes ranks it by construction.) AMBER items
  are never used for training or CV.
- Test sets: pope_h3a_test (all 6 sets x 3 tasks) and amber_disc (3 sets x 3 tasks); metrics and paired diffs vs
  confidence and vs cheap as v1 (cluster bootstrap by image_id, AMBER_<n> images for AMBER).
- --limit K: the first K manifest questions of each split (POPE and AMBER), so the H3a train and test splits and every
  AMBER split are present.
Outputs in --out, stem detector_final_<manifest> (+ "_limit<K>"): .csv (one row per test set, task and set), .md (the
same table, rounded for reading), .meta.json, and the coefficients / cv / predictions companions as v1, plus
train_detector_final_<m>.log.

Robustness variant (P4-6; --clip-to-train with --features-rows): a sensitivity analysis next to the registered
protocol above, which it never overwrites. Every test feature (POPE H3a test and AMBER) is clipped to the [min, max]
of the task's training rows (vlmhall.detector.train_bounds, clip_to_bounds) before the fitted pipeline standardizes
it; training rows, C grid and CV, fits, feature sets, metrics and bootstrap are unchanged (the training rows lie in
their own range). Outputs in --out, stem detector_final_clipped_<manifest> (+ "_limit<K>"): the same files and columns
as above (detector_final_clipped_{coefficients,cv,predictions}_<m>.csv, train_detector_final_clipped_<m>.log), plus
detector_final_shift_<m>.csv (vlmhall.detector.shift_table): one row per (task, feature) for the features of the sets
tested on AMBER (confidence, cheap, onepass) with the train mean, sd, min and max and, per test set, the fraction of
rows below the train min / above the train max and the min / median / max z on the train scale (unclipped values).

    .venv/Scripts/python scripts/train_detector.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --out results/qwen/rq3
    .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_full_9000.csv \\
        --features-rows results/qwen/rq3_features/pope_full_9000/rows.csv \\
        results/qwen/rq3_features/amber_disc/rows.csv
    .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_full_9000.csv \\
        --features-rows results/qwen/rq3_features/pope_full_9000/rows.csv \\
        results/qwen/rq3_features/amber_disc/rows.csv --clip-to-train
"""

from __future__ import annotations

import argparse
import logging
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall.detector import (  # noqa: E402
    AMBER_BENCHMARK,
    AMBER_TEST_TASKS,
    C_GRID,
    METRIC_NAMES,
    N_FOLDS,
    SMALL_N_POS,
    TARGET_RECALL,
    align_to_manifest,
    amber_test_set,
    check_disjoint,
    clip_to_bounds,
    evaluate_vs_refs,
    first_per_split,
    fit_detector,
    shift_table,
    standardized_coefficients,
    train_bounds,
    union_features,
    zero_pass_sets,
)
from vlmhall.device import env_info  # noqa: E402
from vlmhall.features import (  # noqa: E402
    FEATURE_SETS,
    FEATURE_SETS_V2,
    add_onepass_features,
    build_features,
    describe,
    extra_passes,
    h3a_split,
    onepass_features,
)
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.manifests import RQ2_MODELS  # noqa: E402
from vlmhall.stats import N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.train_detector")

SCRIPT = "scripts/train_detector.py"
DEFAULT_PARTITION = PROJECT_ROOT / "manifests" / "pope_h3a_partition.csv"
DEFAULT_AMBER_MANIFEST = PROJECT_ROOT / "manifests" / "amber_disc.csv"
TASKS: tuple[tuple[str, str], ...] = (("fp", "all"), ("error", "all"), ("fp", "pred_yes"))
REFERENCE_SETS: tuple[str, ...] = ("confidence", "cheap")
ROW_COLUMNS = ["split", "question_id", "image_id", "condition", "gt_answer", "pred_answer", "yes_logit",
               "no_logit", "yes_no_mass", "model"]
POPE_BENCHMARK = "pope"
POPE_TEST = "pope_h3a_test"
AMBER_TEST = "amber_disc"
FINAL_BASE = "detector_final"  # the registered P4-5 protocol
FINAL_CLIPPED_BASE = "detector_final_clipped"  # --clip-to-train (P4-6)
FINAL_SHIFT_BASE = "detector_final_shift"  # --clip-to-train (P4-6)
FEATURE_ROW_TEXT = ("benchmark", "split", "question_id", "condition", "image_id", "item_key", "gt_answer",
                    "pred_answer", "model")
TEST_SET_TITLES = {POPE_TEST: "POPE H3a test (adversarial questions of the test images; all sets)",
                   AMBER_TEST: "AMBER discriminative (sets with no counterfactual pass)"}


def population(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "all":
        return df
    if name == "pred_yes":
        return df[df["pred_yes"] == 1]
    raise ValueError(f"unknown population {name!r}")


def predict(fit: Mapping[str, Any], df: pd.DataFrame, feats: Sequence[str]) -> np.ndarray:
    return fit["model"].predict_proba(df[list(feats)].to_numpy(float))[:, 1]


def train_info(feats: Sequence[str], tr: pd.DataFrame, label: str, fit: Mapping[str, Any]) -> dict[str, Any]:
    """The training part of a metric row (the same for every test set of a fit)."""
    return {"n_features": len(feats), "extra_passes": extra_passes(feats), "n_train": len(tr),
            "n_train_pos": int(tr[label].sum()), "n_train_images": int(tr["image_id"].nunique()), "C": fit["C"],
            "cv_auroc": fit["cv_auroc"]}


def run_task(train: pd.DataFrame, test: pd.DataFrame, label: str, pop: str, n_boot: int, seed: int,
             allow_small: bool = False) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame],
                                                 list[pd.DataFrame]]:
    """v1: fit every FEATURE_SETS set for one (label, population); returns metric rows, coefs, CV tables and
    predictions."""
    tr, te = population(train, pop), population(test, pop)
    scores: dict[str, object] = {}
    fits: dict[str, dict] = {}
    coefs, cvs, preds = [], [], []
    for name, feats in FEATURE_SETS.items():
        fits[name] = fit = fit_detector(tr, feats, label, seed=seed)
        scores[name] = predict(fit, te, feats)
        tag = {"label": label, "population": pop, "feature_set": name}
        coefs.append(standardized_coefficients(fit["model"], feats).assign(**tag))
        cvs.append(fit["cv"].assign(**tag))
        preds.append(te[["split", "question_id", "image_id", "outcome"]].assign(**tag, y=te[label].to_numpy(),
                                                                                  score=scores[name]))
    rows = []
    refs = {ref: scores[ref] for ref in REFERENCE_SETS}
    for name, feats in FEATURE_SETS.items():
        rec = {"label": label, "population": pop, "feature_set": name, **train_info(feats, tr, label, fits[name])}
        rec.update(evaluate_vs_refs(te[label], scores[name], te["image_id"], refs, n_boot=n_boot, seed=seed,
                                    allow_small=allow_small))
        rec.update(n_boot=n_boot, seed=seed, resampling="cluster:image_id")
        rows.append(rec)
    return rows, coefs, cvs, preds


def task_test_sets(test: pd.DataFrame, amber: pd.DataFrame | None, label: str,
                   pop: str) -> list[tuple[str, str, pd.DataFrame]]:
    """(test set, test population, rows) of one POPE task: the POPE H3a test and, for the tasks in AMBER_TEST_TASKS,
    the AMBER test rows with their labels (vlmhall.detector.amber_test_set)."""
    tests = [(POPE_TEST, pop, population(test, pop))]
    if amber is not None and (label, pop) in AMBER_TEST_TASKS:
        a_pop = AMBER_TEST_TASKS[(label, pop)]
        tests.append((AMBER_TEST, a_pop, amber_test_set(amber, label, a_pop)))
    return tests


def run_task_final(train: pd.DataFrame, test: pd.DataFrame, amber: pd.DataFrame | None, label: str, pop: str,
                   n_boot: int, seed: int, allow_small: bool = False,
                   feature_sets: Mapping[str, Sequence[str]] = FEATURE_SETS_V2, clip_to_train: bool = False,
                   ) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
    """Final detector, one POPE task: fit every set on POPE train (only), test on the POPE H3a test and, for the
    tasks in AMBER_TEST_TASKS, the zero-pass sets on AMBER. Returns metric rows, coefs, CV tables, predictions.

    clip_to_train (P4-6): the test features are clipped to the [min, max] of this task's training rows
    (vlmhall.detector.train_bounds) before the fitted pipeline scores them; the fits are unchanged."""
    tr = population(train, pop)
    if amber is not None:
        check_disjoint(tr, amber)
    fits: dict[str, dict] = {}
    coefs, cvs = [], []
    for name, feats in feature_sets.items():
        fits[name] = fit = fit_detector(tr, feats, label, seed=seed)
        tag = {"label": label, "population": pop, "feature_set": name}
        coefs.append(standardized_coefficients(fit["model"], feats).assign(**tag))
        cvs.append(fit["cv"].assign(**tag))
    bounds = train_bounds(tr, union_features(feature_sets)) if clip_to_train else None
    rows, preds = [], []
    for test_set, test_pop, df in task_test_sets(test, amber, label, pop):
        sets = feature_sets if test_set == POPE_TEST else zero_pass_sets(feature_sets)
        x_df = df if bounds is None else clip_to_bounds(df, bounds.loc[list(union_features(sets))])
        scores = {name: predict(fits[name], x_df, feats) for name, feats in sets.items()}
        refs = {ref: scores[ref] for ref in REFERENCE_SETS}
        for name, feats in sets.items():
            tag = {"test_set": test_set, "label": label, "population": pop, "test_population": test_pop,
                   "feature_set": name}
            rec = {**tag, **train_info(feats, tr, label, fits[name])}
            rec.update(evaluate_vs_refs(df[label], scores[name], df["image_id"], refs, n_boot=n_boot, seed=seed,
                                        allow_small=allow_small))
            rec.update(n_boot=n_boot, seed=seed, resampling="cluster:image_id")
            rows.append(rec)
            preds.append(df[["split", "question_id", "image_id", "outcome"]].assign(
                **tag, y=df[label].to_numpy(), score=scores[name]))
    return rows, coefs, cvs, preds


def task_shift(train: pd.DataFrame, test: pd.DataFrame, amber: pd.DataFrame | None, label: str, pop: str,
               features: Sequence[str]) -> pd.DataFrame:
    """Shift table (vlmhall.detector.shift_table) of one POPE task: its training rows against each of its test sets
    (the rows run_task_final scores), one row per feature, tagged with the task."""
    tests = {test_set: df for test_set, _, df in task_test_sets(test, amber, label, pop)}
    out = shift_table(population(train, pop), tests, features)
    out.insert(0, "amber_test_population", AMBER_TEST_TASKS.get((label, pop)) if AMBER_TEST in tests else None)
    out.insert(0, "population", pop)
    out.insert(0, "label", label)
    return out


def _log_shift(s: pd.DataFrame) -> None:
    """Per test set, the feature with the largest |z| on the train scale."""
    for t in (POPE_TEST, AMBER_TEST):
        if f"{t}_z_min" not in s:
            continue
        absz = np.maximum(s[f"{t}_z_min"].abs(), s[f"{t}_z_max"].abs())
        r = s.loc[absz.idxmax()]
        log.info("shift %s/%s %s: largest |z| %s (train sd %.3g; z %.4g..%.4g; %.3f below / %.3f above the train "
                 "range)", r["label"], r["population"], t, r["feature"], r["train_sd"], r[f"{t}_z_min"],
                 r[f"{t}_z_max"], r[f"{t}_frac_below_min"], r[f"{t}_frac_above_max"])


# --------------------------------------------------------------------------- final-detector inputs

def read_feature_rows(paths: Sequence[Path]) -> pd.DataFrame:
    """The rows of one or more scripts/run_rq3_features.py rows.csv files (text columns kept as text)."""
    frames = [pd.read_csv(p, dtype={c: str for c in FEATURE_ROW_TEXT}, keep_default_na=False) for p in paths]
    return pd.concat(frames, ignore_index=True)


def check_feature_rows(rows: pd.DataFrame, model: str) -> None:
    """Refuse rows of another model, another condition or an unknown benchmark."""
    models = sorted(set(rows["model"].astype(str)))
    if models != [model]:
        raise ValueError(f"--features-rows are for {models}, the RQ1 rows for {model!r}")
    conds = sorted(set(rows["condition"].astype(str)))
    if conds != ["original"]:
        raise ValueError(f"--features-rows have conditions {conds}; expected only 'original'")
    unknown = sorted(set(rows["benchmark"].astype(str)) - {POPE_BENCHMARK, AMBER_BENCHMARK})
    if unknown:
        raise ValueError(f"--features-rows have unknown benchmarks {unknown}")
    if not (rows["benchmark"] == POPE_BENCHMARK).any():
        raise ValueError("--features-rows have no POPE rows (the training data needs them)")


def pred_disagreements(features: pd.DataFrame, onepass: pd.DataFrame) -> int:
    """Selected POPE questions whose eager-pass answer (one-pass rows) differs from the RQ1 answer (a diagnostic)."""
    key = ["split", "question_id"]
    one = onepass.astype({c: str for c in key}).set_index(key)["pred_yes"]
    f = features.astype({c: str for c in key}).set_index(key)["pred_yes"]
    return int((one.reindex(f.index).to_numpy() != f.to_numpy()).sum())


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _num_max(s: pd.Series) -> float | None:
    v = pd.to_numeric(s, errors="coerce")
    return float(v.max()) if v.notna().any() else None


# --------------------------------------------------------------------------- final-detector report

def _ci(v: float, lo: float, hi: float, signed: bool = False) -> str:
    if not all(isinstance(x, int | float) and math.isfinite(x) for x in (v, lo, hi)):
        return "n/a"
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


def markdown_report(table: pd.DataFrame, title: str, notes: Sequence[str] = ()) -> str:
    """The metrics table as Markdown, one section per test set (3 decimals; the CSV has the full numbers)."""
    lines = [f"# {title}", "", "Written by scripts/train_detector.py; do not edit. 95% CIs from a cluster bootstrap "
             "by image_id; differences are paired (same resamples).", ""]
    lines += [f"- {n}" for n in notes]
    cols = ["label", "train population", "test population", "feature set", "extra passes", "n test (pos)",
            "AUROC [95% CI]", "P@90R [95% CI]", "ECE [95% CI]", "dAUROC vs confidence", "dAUROC vs cheap", "C"]
    for test_set, heading in TEST_SET_TITLES.items():
        sub = table[table["test_set"] == test_set]
        lines += ["", f"## {heading}", ""]
        if sub.empty:
            lines.append("Not run: no AMBER rows in --features-rows." if test_set == AMBER_TEST else "Not run.")
            continue
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in sub.to_dict("records"):
            n = f"{r['n_test']} ({r['n_test_pos']}{', small n' if r['small_n'] else ''})"
            cells = [r["label"], r["population"], r["test_population"], r["feature_set"], str(r["extra_passes"]), n,
                     _ci(r["auroc"], r["auroc_ci_lo"], r["auroc_ci_hi"]),
                     _ci(r["p_at_90r"], r["p_at_90r_ci_lo"], r["p_at_90r_ci_hi"]),
                     _ci(r["ece"], r["ece_ci_lo"], r["ece_ci_hi"]),
                     *(_ci(r[f"auroc_diff_vs_{ref}"], r[f"auroc_diff_vs_{ref}_ci_lo"],
                           r[f"auroc_diff_vs_{ref}_ci_hi"], signed=True) for ref in REFERENCE_SETS),
                     f"{r['C']:.3g}"]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def _log_row(x: Mapping[str, Any], prefix: str = "") -> None:
    log.info("%s%s/%s %-10s AUROC %.3f [%.3f, %.3f] P@90R %.3f ECE %.3f | vs conf %+.3f [%+.3f, %+.3f] "
             "| vs cheap %+.3f [%+.3f, %+.3f] | C %.3g, test %d pos of %d%s", prefix, x["label"], x["population"],
             x["feature_set"], x["auroc"], x["auroc_ci_lo"], x["auroc_ci_hi"], x["p_at_90r"], x["ece"],
             x["auroc_diff_vs_confidence"], x["auroc_diff_vs_confidence_ci_lo"],
             x["auroc_diff_vs_confidence_ci_hi"], x["auroc_diff_vs_cheap"], x["auroc_diff_vs_cheap_ci_lo"],
             x["auroc_diff_vs_cheap_ci_hi"], x["C"], x["n_test_pos"], x["n_test"],
             " (small n)" if x["small_n"] else "")


# --------------------------------------------------------------------------- CLI

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", type=Path, help="RQ1 rows.csv with the seven R1.1 conditions "
                   "(default with --model: results/<model>/rq1/rows.csv)")
    p.add_argument("--model", choices=RQ2_MODELS, help="short model name; sets the default --rows (and so --out)")
    p.add_argument("--manifest", required=True, type=Path, help="manifest CSV (split, question_id, item_key)")
    p.add_argument("--partition", type=Path, default=DEFAULT_PARTITION, help="H3a image_id -> train/test")
    p.add_argument("--features-rows", type=Path, nargs="+", default=None,
                   help="final detector: scripts/run_rq3_features.py rows.csv file(s); POPE rows for every selected "
                        "manifest question, optionally AMBER rows (the AMBER test set)")
    p.add_argument("--amber-manifest", type=Path, default=DEFAULT_AMBER_MANIFEST,
                   help="AMBER discriminative manifest the AMBER feature rows must cover (final detector)")
    p.add_argument("--out", type=Path, help="output directory (default: results/<model>/rq3)")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first K manifest questions (manifest order); with --features-rows the first K of "
                        "each split (POPE and AMBER)")
    p.add_argument("--clip-to-train", action="store_true",
                   help="final detector robustness variant (P4-6): clip every test feature to the [min, max] of the "
                        "task's training rows before standardization; writes detector_final_clipped_* and "
                        "detector_final_shift_* (never the detector_final_* files)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.clip_to_train and a.features_rows is None:
        p.error("--clip-to-train needs --features-rows (it is a variant of the final detector)")
    if a.rows is None:
        if a.model is None:
            p.error("give --rows or --model")
        a.rows = PROJECT_ROOT / "results" / a.model / "rq1" / "rows.csv"
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    if a.features_rows is not None:
        return main_final(a, argv, started, git)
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
            _log_row(x)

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


def main_final(a: argparse.Namespace, argv: list[str], started: str, git: Mapping[str, Any]) -> int:
    """The final detector (--features-rows; module docstring)."""
    m_name = a.manifest.stem
    out_dir = a.out or a.rows.parent.parent / "rq3"
    out_dir.mkdir(parents=True, exist_ok=True)
    clip = bool(a.clip_to_train)
    out_base = FINAL_CLIPPED_BASE if clip else FINAL_BASE
    suffix = f"_limit{a.limit}" if a.limit is not None else ""
    stem = f"{out_base}_{m_name}{suffix}"
    setup_logging(out_dir / f"train_{out_base}_{m_name}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))
    if clip:
        log.info("robustness variant (P4-6): test features clipped to the train range of each task")

    rows = pd.read_csv(a.rows, usecols=ROW_COLUMNS, dtype={"question_id": str})
    manifest = pd.read_csv(a.manifest, dtype={"question_id": str})
    if a.limit is not None:
        manifest = first_per_split(manifest, a.limit)
    partition = pd.read_csv(a.partition, dtype=str)
    model = str(rows["model"].iloc[0])
    frows = read_feature_rows(a.features_rows)
    check_feature_rows(frows, model)
    pope_one = onepass_features(frows[frows["benchmark"] == POPE_BENCHMARK])
    base = build_features(rows, manifest, partition)
    feats = add_onepass_features(base, pope_one)
    train, test = h3a_split(feats)
    log.info("%s on %s: %s; train %s; test %s", model, m_name, describe(feats), describe(train), describe(test))

    amber, amber_manifest = None, None
    amber_rows = frows[frows["benchmark"] == AMBER_BENCHMARK]
    if len(amber_rows):
        amber_manifest = pd.read_csv(a.amber_manifest, dtype={c: str for c in ("benchmark", "split", "question_id",
                                                                               "image_id", "answer")},
                                     keep_default_na=False)
        if a.limit is not None:
            amber_manifest = first_per_split(amber_manifest, a.limit)
        amber = align_to_manifest(onepass_features(amber_rows), amber_manifest)
        check_disjoint(train, amber)
        log.info("AMBER test (%s): %s", a.amber_manifest.stem, describe(amber))
    else:
        log.warning("no AMBER rows in --features-rows: the AMBER test set is not run")

    all_rows, all_coefs, all_cvs, all_preds, all_shift = [], [], [], [], []
    shift_feats = union_features(zero_pass_sets(FEATURE_SETS_V2))
    for label, pop in TASKS:
        r, c, cv, pr = run_task_final(train, test, amber, label, pop, a.n_boot, a.seed,
                                      allow_small=a.limit is not None, clip_to_train=clip)
        all_rows += r
        all_coefs += c
        all_cvs += cv
        all_preds += pr
        for x in r:
            _log_row(x, prefix=f"{x['test_set']} ")
        if clip:
            all_shift.append(task_shift(train, test, amber, label, pop, shift_feats))
            _log_shift(all_shift[-1])

    lead = {"model": model, "manifest": m_name}
    table = pd.DataFrame(all_rows)
    table.insert(0, "manifest", m_name)
    table.insert(0, "model", model)
    outputs = {"metrics": out_dir / f"{stem}.csv", "report": out_dir / f"{stem}.md",
               "coefficients": out_dir / f"{out_base}_coefficients_{m_name}{suffix}.csv",
               "cv": out_dir / f"{out_base}_cv_{m_name}{suffix}.csv",
               "predictions": out_dir / f"{out_base}_predictions_{m_name}{suffix}.csv"}
    if clip:
        outputs["shift"] = out_dir / f"{FINAL_SHIFT_BASE}_{m_name}{suffix}.csv"
    table.to_csv(outputs["metrics"], index=False, float_format="%.6g", lineterminator="\n")
    for key, parts in (("coefficients", all_coefs), ("cv", all_cvs), ("predictions", all_preds)):
        fmt = "%.17g" if key == "predictions" else "%.6g"  # full precision so scores can be re-ranked
        pd.concat(parts, ignore_index=True).assign(**lead).to_csv(outputs[key], index=False, float_format=fmt,
                                                                  lineterminator="\n")
    if clip:
        shift = pd.concat(all_shift, ignore_index=True)
        shift.insert(0, "manifest", m_name)
        shift.insert(0, "model", model)
        shift.to_csv(outputs["shift"], index=False, float_format="%.6g", lineterminator="\n")
    amber_sets = list(zero_pass_sets(FEATURE_SETS_V2))
    notes = [f"model {model}; manifest {m_name}" + (f" (--limit {a.limit} per split)" if a.limit else ""),
             "training: POPE H3a train only (random + popular questions of the train images); C by grouped CV on it",
             f"n_boot {a.n_boot}, seed {a.seed}; small n = fewer than {SMALL_N_POS} test positives"]
    if amber is not None:
        notes.append(f"AMBER: {len(amber)} items of {a.amber_manifest.stem} (all splits); sets "
                     f"{', '.join(amber_sets)}; POPE rules: fp/all = gt 'no' and answered 'yes'; fp/pred_yes = gt "
                     "'no' among the 'yes' answers; error/all = any wrong answer")
    title = f"RQ3 final detector: {model} on {m_name}"
    if clip:
        title = f"RQ3 final detector, clipped variant: {model} on {m_name}"
        notes.append(f"robustness variant (P4-6), not the registered protocol ({FINAL_BASE}_{m_name}{suffix}): "
                     "every test feature clipped to the [min, max] of the task's training rows before "
                     "standardization; training rows, C, CV and fits unchanged; shift diagnostics in "
                     f"{outputs['shift'].name}")
    with outputs["report"].open("w", encoding="utf-8", newline="\n") as f:
        f.write(markdown_report(table, title, notes))

    inputs = [a.rows, a.manifest, a.partition, *a.features_rows] + ([a.amber_manifest] if amber is not None else [])
    counts: dict[str, Any] = {"all": describe(feats), "train": describe(train), "test": describe(test)}
    if amber is not None:
        counts["amber"] = describe(amber)
        counts["amber_by_split"] = {s: describe(g) for s, g in amber.groupby("split", sort=False)}
    meta = {"script": SCRIPT, "model": model, "manifest_name": m_name, "detector": "final", "limit": a.limit,
            "limit_rule": None if a.limit is None else "first K manifest questions of each split (POPE and AMBER)",
            "n_boot": a.n_boot, "seed": a.seed, "tasks": [list(t) for t in TASKS],
            "feature_sets": {k: list(v) for k, v in FEATURE_SETS_V2.items()},
            "extra_passes": {k: extra_passes(v) for k, v in FEATURE_SETS_V2.items()},
            "test_sets": {POPE_TEST: "adversarial questions of the H3a test images; all sets",
                          AMBER_TEST: None if amber is None else f"{a.amber_manifest.stem}; sets {amber_sets}"},
            "training_data": "POPE H3a train only (random + popular questions of the train images); C by grouped CV "
                             "on it; AMBER items are test-only",
            "amber_tasks": {f"{k[0]}/{k[1]}": f"{k[0]}/{v}" for k, v in AMBER_TEST_TASKS.items()},
            "amber_label_rules": {"fp/all": "gt 'no' and answered 'yes'; population every AMBER item (all splits)",
                                  "fp/pred_yes": "gt 'no'; population the AMBER items answered 'yes' (all splits)",
                                  "error/all": "any wrong answer; population every AMBER item (all splits)"},
            "not_tested_on_amber": ["cheap_text, full, full_v2: no counterfactual passes on AMBER"],
            "answer_features": {"pope": "RQ1 rows (as v1)", "amber": "the rq3_features eager pass (same rows as "
                                "the one-pass features)"},
            "feature_rows": {"files": [_rel(p) for p in a.features_rows],
                             "n_rows": {k: int(v) for k, v in frows["benchmark"].value_counts().items()},
                             "n_layers": sorted({int(v) for v in pd.to_numeric(frows["n_layers"], errors="coerce")
                                                 .dropna()}) if "n_layers" in frows else None,
                             "dtype": sorted(set(frows["dtype"].astype(str))) if "dtype" in frows else None,
                             "attn_implementation": (sorted(set(frows["attn_implementation"].astype(str)))
                                                     if "attn_implementation" in frows else None),
                             "pope_pred_disagree_eager_vs_rq1": pred_disagreements(base, pope_one),
                             "amber_ref_abs_diff_p_yes_max": (_num_max(amber_rows["ref_abs_diff_p_yes"])
                                                              if len(amber_rows) and "ref_abs_diff_p_yes" in frows
                                                              else None)},
            "c_grid": list(C_GRID), "cv_folds": N_FOLDS, "target_recall": TARGET_RECALL,
            "small_n_threshold": SMALL_N_POS, "metric_names": list(METRIC_NAMES),
            "reference_sets": list(REFERENCE_SETS),
            "inputs": {_rel(p): sha256_file(p) for p in inputs},
            "counts": counts,
            "outputs": {k: v.as_posix() for k, v in outputs.items()}}
    if clip:
        meta.update({
            "variant": "clip_to_train",
            "registered_protocol": f"{FINAL_BASE}_{m_name}{suffix} (this variant is a sensitivity analysis next to it)",
            "clip_rule": "each test feature (POPE H3a test and AMBER) clipped to the [min, max] of the task's training "
                         "rows (POPE H3a train, task population) before the fitted StandardScaler; training rows, C "
                         "grid, CV, fits, feature sets, metrics and bootstrap unchanged",
            "shift_table": {"features": list(shift_feats), "sets": amber_sets,
                            "z": "StandardScaler fitted on the task's training rows applied to the unclipped test "
                                 "values (train sd ddof 0)",
                            "outside": "fraction of test rows strictly below the train min / above the train max"}})
    write_meta(outputs["metrics"].with_suffix(".meta.json"), meta, manifest=a.manifest, device="cpu",
               env=env_info("cpu"), argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("wrote %s (%d rows), %s and the companions", outputs["metrics"].as_posix(), len(table),
             outputs["report"].name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
