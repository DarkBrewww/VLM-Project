"""RQ1 analysis logic (SPEC R1.2-R1.5, S2-S4): pure pandas/numpy, no model, dataset or network.

Inputs are the rows written by scripts/run_pope.py (one row per (benchmark, split, question_id, condition)) and
a frozen manifest, joined on (split, question_id); the manifest supplies item_key.

- Outcome labels (TP / FP / TN / FN, "yes" = positive) come from the ``original`` condition.
- R1.2, per counterfactual c and question: flip = pred_c != pred_original; kl = KL(original || c) in nats on
  the 2-way yes/no softmax (vlmhall.scoring.kl_two_way); gap_shift = gap_c - gap_original, gap = yes - no logit.
- R1.3 contrasts: FP vs TP (primary, same predicted answer), FP vs TN (S2 caveat), correct vs incorrect.
  diff = mean(group_a) - mean(group_b) with an unpaired bootstrap 95% CI (vlmhall.stats.unpaired_bootstrap_diff).
- Per split, questions are resampled iid; pooled over splits, whole item_key clusters are resampled (POPE
  asks each image's "yes" questions in every split).
- Every table carries n per group and the FP count of its (split, counterfactual) (S3).
- POPE baseline (H9): per split and pooled (pope_baseline), plus the mean of the 3 per-split values with a joint
  item_key cluster bootstrap CI across the splits (pope_mean_of_splits, method cluster_item_key_joint).
- Missing conditions or keys raise MissingDataError naming them, unless allow_partial (then they are excluded
  and listed in the coverage report). Rows with a non-finite yes_logit / no_logit / p_yes or a pred_answer
  other than yes/no are "NaN rows": listed in the coverage report and excluded, never silently dropped.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vlmhall import stats
from vlmhall.conditions import IMAGE_CONDITIONS, TEXT_CONDITIONS
from vlmhall.manifests import POPE_SPLITS, make_item_key, normalize_answer, outcome_labels
from vlmhall.scoring import kl_two_way, logit_gap

ORIGINAL = "original"
RQ1_CONDITIONS: tuple[str, ...] = (*IMAGE_CONDITIONS, *TEXT_CONDITIONS)
COUNTERFACTUALS: tuple[str, ...] = tuple(c for c in RQ1_CONDITIONS if c != ORIGINAL)
KEY: tuple[str, str] = ("split", "question_id")
OUTCOMES: tuple[str, ...] = ("TP", "FP", "TN", "FN")
METRICS: tuple[str, ...] = ("flip", "kl", "gap_shift")
METRIC_GROUPS: tuple[str, ...] = ("all", *OUTCOMES)
POOLED = "pooled"
IID = "iid"
CLUSTER = "cluster:item_key"
S2_CAVEAT = ("S2: FP vs TN is confounded by construction. The text-only prior says 'yes' on most questions, "
             "so KL against it is low for any 'yes' answer; FP (said yes) and TN (said no) differ in the "
             "predicted answer. FP vs TP (same predicted answer) is the primary contrast.")
S2_CAVEAT_SHORT = "S2: confounded by the predicted answer (FP said yes, TN said no); FP vs TP is primary"
# (name, group_a, group_b, primary, caveat); diff = mean(group_a) - mean(group_b)
CONTRASTS: tuple[tuple[str, str, str, bool, str], ...] = (
    ("FP_vs_TP", "FP", "TP", True, ""),
    ("FP_vs_TN", "FP", "TN", False, S2_CAVEAT_SHORT),
    ("correct_vs_incorrect", "correct", "incorrect", False, ""),
)
REQUIRED_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "condition", "gt_answer", "pred_answer",
                                     "yes_logit", "no_logit", "p_yes", "model")
NUMERIC_COLUMNS: tuple[str, ...] = ("yes_logit", "no_logit", "p_yes")
MAX_LISTED = 20  # keys listed in error messages and coverage reports


class MissingDataError(ValueError):
    """Expected conditions or keys are missing from the rows (the message names them)."""


# --------------------------------------------------------------------------- R1.2 per-question metrics

def reliance_metrics(orig_yes: ArrayLike, orig_no: ArrayLike, orig_pred: ArrayLike, cf_yes: ArrayLike,
                     cf_no: ArrayLike, cf_pred: ArrayLike) -> dict[str, np.ndarray]:
    """flip (0/1), kl = KL(original || counterfactual) in nats, gap_shift = gap_cf - gap_original, per question."""
    op, cp = np.asarray(orig_pred).astype(str), np.asarray(cf_pred).astype(str)
    if op.shape != cp.shape:
        raise ValueError(f"orig_pred has shape {op.shape}, cf_pred {cp.shape}")
    flip = (op != cp).astype(float)
    kl = kl_two_way(orig_yes, orig_no, cf_yes, cf_no)
    gap_shift = logit_gap(cf_yes, cf_no) - logit_gap(orig_yes, orig_no)
    if not (len(flip) == len(kl) == len(gap_shift)):
        raise ValueError("logit arrays and predictions differ in length")
    return {"flip": flip, "kl": kl, "gap_shift": gap_shift}


def group_masks(outcome: ArrayLike) -> dict[str, np.ndarray]:
    """Boolean masks per analysis group from original-condition outcome labels."""
    o = np.asarray(outcome).astype(str)
    bad = ~np.isin(o, OUTCOMES)
    if bad.any():
        raise ValueError(f"outcome labels must be in {OUTCOMES}; got {sorted(set(o[bad]))[:3]}")
    masks = {"all": np.ones(len(o), dtype=bool)}
    masks.update({k: o == k for k in OUTCOMES})
    masks["correct"] = masks["TP"] | masks["TN"]
    masks["incorrect"] = masks["FP"] | masks["FN"]
    return masks


# --------------------------------------------------------------------------- loading and coverage

@dataclass
class RQ1Data:
    """base: one row per analysed key (original condition) with outcome; long: one row per (key, counterfactual)."""
    base: pd.DataFrame
    long: pd.DataFrame
    model: str
    partial: bool
    coverage: dict[str, Any] = field(default_factory=dict)


def _key_list(df: pd.DataFrame, limit: int = MAX_LISTED) -> list[str]:
    return [f"{s}/{q}" for s, q in zip(df["split"].head(limit), df["question_id"].head(limit), strict=True)]


def _valid_mask(rows: pd.DataFrame) -> pd.Series:
    num = rows[list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(num.to_numpy(dtype=float)).all(axis=1)
    pred_ok = rows["pred_answer"].map(normalize_answer).isin(("yes", "no")).to_numpy()
    return pd.Series(finite & pred_ok, index=rows.index)


def prepare(rows: pd.DataFrame, manifest: pd.DataFrame, conditions: Sequence[str] = RQ1_CONDITIONS,
            allow_partial: bool = False, limit: int | None = None) -> RQ1Data:
    """Select the manifest's keys from `rows`, check coverage, label outcomes and compute R1.2 per question.

    limit: only the first `limit` manifest keys (manifest order) are expected. Rows outside the manifest are
    ignored (counted in the coverage report), so qwen's 9,000-question rows serve both manifests.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
    if missing_cols:
        raise ValueError(f"rows lack column(s) {missing_cols}")
    for c in ("split", "question_id", "item_key", "answer", "benchmark"):
        if c not in manifest.columns:
            raise ValueError(f"manifest lacks column {c!r}")
    conditions = list(conditions)
    if ORIGINAL not in conditions:
        raise ValueError(f"conditions must include {ORIGINAL!r}: {conditions}")
    expected = manifest[["benchmark", *KEY, "item_key", "answer"]].astype(str)
    if limit is not None:
        expected = expected.head(limit)
    expected = expected.reset_index(drop=True)
    n_expected = len(expected)
    if n_expected == 0:
        raise ValueError("the manifest selection is empty")

    r = rows.copy()
    for c in ("benchmark", "split", "question_id", "condition", "gt_answer", "pred_answer", "model"):
        r[c] = r[c].astype(str)
    sel = r.merge(expected.rename(columns={"benchmark": "manifest_benchmark"}), on=list(KEY), how="inner")
    n_outside = int(len(r) - len(sel))
    bad_bench = sel["benchmark"] != sel["manifest_benchmark"]
    if bad_bench.any():
        raise ValueError(f"{int(bad_bench.sum())} row(s) have a benchmark other than the manifest's, e.g. "
                         f"{_key_list(sel[bad_bench], 5)}")
    gt_bad = sel["gt_answer"].map(normalize_answer) != sel["answer"].map(normalize_answer)
    if gt_bad.any():
        raise ValueError(f"{int(gt_bad.sum())} row(s) have gt_answer != the manifest answer, e.g. "
                         f"{_key_list(sel[gt_bad], 5)}")
    models = sorted(set(sel["model"]))
    if len(models) > 1:
        raise ValueError(f"rows hold more than one model: {models}")
    model = models[0] if models else ""

    ignored = sel[~sel["condition"].isin(conditions)]
    sel = sel[sel["condition"].isin(conditions)].copy()
    dup = sel.duplicated([*KEY, "condition"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows repeat a (split, question_id, condition) key, e.g. "
                         f"{_key_list(sel[dup], 5)}")
    valid =_valid_mask(sel) if len(sel) else pd.Series(dtype=bool)
    nan_rows = sel[~valid]
    sel = sel[valid]
    for c in NUMERIC_COLUMNS:
        sel[c] = pd.to_numeric(sel[c])
    sel["pred_answer"] = sel["pred_answer"].map(normalize_answer)

    present_keys = {c: set() for c in conditions}
    for c, s, q in r.merge(expected[list(KEY)], on=list(KEY), how="inner")[["condition", *KEY]].itertuples(
            index=False):
        if c in present_keys:
            present_keys[c].add((s, q))
    expected_keys = list(zip(expected["split"], expected["question_id"], strict=True))
    per_condition: dict[str, dict[str, Any]] = {}
    missing_entirely, problems = [], []
    for c in conditions:
        miss = [k for k in expected_keys if k not in present_keys[c]]
        nan_c = nan_rows[nan_rows["condition"] == c]
        per_condition[c] = {"n_present": n_expected - len(miss), "n_missing": len(miss), "n_nan": int(len(nan_c)),
                            "missing_examples": [f"{s}/{q}" for s, q in miss[:MAX_LISTED]]}
        if len(miss) == n_expected:
            missing_entirely.append(c)
        elif miss:
            problems.append(f"{c}: {len(miss)} of {n_expected} keys missing, e.g. "
                            f"{per_condition[c]['missing_examples'][:5]}")
    partial = bool(missing_entirely or problems)
    if partial and not allow_partial:
        parts = []
        if missing_entirely:
            parts.append(f"condition(s) {missing_entirely} have no rows for the {n_expected} manifest keys")
        parts.extend(problems)
        raise MissingDataError("missing RQ1 data (pass --allow-partial to analyse what is there, flagged as "
                               "partial): " + "; ".join(parts))

    by_cond = {c: g.set_index(list(KEY)) for c, g in sel.groupby("condition", sort=False)}
    if ORIGINAL not in by_cond:
        raise MissingDataError(f"no valid {ORIGINAL!r} rows for the manifest keys; outcome labels need them")
    orig = by_cond[ORIGINAL]
    base = expected.join(orig[["gt_answer", "pred_answer", "yes_logit", "no_logit", "p_yes"]],
                         on=list(KEY), how="inner")
    base["outcome"] = outcome_labels(base["answer"], base["pred_answer"])
    base["correct"] = base["outcome"].isin(("TP", "TN"))
    base = base.drop(columns=["benchmark"]).reset_index(drop=True)

    long_parts = []
    for c in conditions:
        if c == ORIGINAL or c not in by_cond:
            continue
        m = base.join(by_cond[c][["pred_answer", "yes_logit", "no_logit"]], on=list(KEY), how="inner", rsuffix="_cf")
        met = reliance_metrics(m["yes_logit"], m["no_logit"], m["pred_answer"], m["yes_logit_cf"], m["no_logit_cf"],
                               m["pred_answer_cf"])
        long_parts.append(pd.DataFrame({"split": m["split"].to_numpy(), "question_id": m["question_id"].to_numpy(),
                                        "item_key": m["item_key"].to_numpy(), "outcome": m["outcome"].to_numpy(),
                                        "correct": m["correct"].to_numpy(), "counterfactual": c, **met}))
    long_cols = ["split", "question_id", "item_key", "outcome", "correct", "counterfactual", *METRICS]
    long = pd.concat(long_parts, ignore_index=True) if long_parts else pd.DataFrame(columns=long_cols)

    coverage = {
        "n_expected_keys": n_expected,
        "n_keys_analysed": int(len(base)),
        "conditions_expected": conditions,
        "conditions_analysed": [c for c in conditions if c in by_cond],
        "conditions_missing_entirely": missing_entirely,
        "per_condition": per_condition,
        "per_counterfactual_n": {c: int((long["counterfactual"] == c).sum()) for c in conditions if c != ORIGINAL},
        "ignored_conditions": {str(k): int(v) for k, v in ignored["condition"].value_counts().sort_index().items()},
        "n_rows_outside_manifest_selection": n_outside,
        "nan_rows": {"n": int(len(nan_rows)),
                     "rows": [f"{s}/{q}/{c}" for s, q, c in nan_rows[["split", "question_id", "condition"]]
                              .head(MAX_LISTED).itertuples(index=False)]},
    }
    return RQ1Data(base=base, long=long, model=model, partial=partial, coverage=coverage)


# --------------------------------------------------------------------------- scopes (split / pooled)

def split_order(splits: Sequence[str]) -> list[str]:
    present = list(dict.fromkeys(str(s) for s in splits))
    return [s for s in POPE_SPLITS if s in present] + sorted(s for s in present if s not in POPE_SPLITS)


def scopes(df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame, str]]:
    """(scope name, rows, resampling): each split with iid resampling, then all splits pooled by item_key."""
    for s in split_order(df["split"]):
        yield s, df[df["split"] == s], IID
    yield POOLED, df, CLUSTER


def _int_columns(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Nullable integer dtype for count columns that are None under iid resampling (CSV: '' not 'nan')."""
    for c in cols:
        df[c] = pd.array([None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v)
                          for v in df[c]], dtype="Int64")
    return df


def _groups(df: pd.DataFrame, resampling: str) -> np.ndarray | None:
    return df["item_key"].to_numpy().astype(str) if resampling == CLUSTER else None


def outcome_counts(base: pd.DataFrame) -> dict[str, dict[str, int]]:
    """{scope: {n, TP, FP, TN, FN}} from the original-condition outcomes."""
    out = {}
    for name, d, _ in scopes(base):
        vc = d["outcome"].value_counts()
        out[name] = {"n": int(len(d)), **{k: int(vc.get(k, 0)) for k in OUTCOMES}}
    return out


# --------------------------------------------------------------------------- R1.2 / R1.3 tables

def condition_metrics(long: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0,
                      allow_small: bool = False) -> pd.DataFrame:
    """Mean flip / kl / gap_shift with 95% bootstrap CI per split (and pooled) x counterfactual x group."""
    recs = []
    for cf in dict.fromkeys(long["counterfactual"]):
        d_cf = long[long["counterfactual"] == cf]
        for scope, d, resampling in scopes(d_cf):
            masks = group_masks(d["outcome"])
            n_fp = int(masks["FP"].sum())
            groups = _groups(d, resampling)
            for g in METRIC_GROUPS:
                m = masks[g]
                for metric in METRICS:
                    res = stats.bootstrap_ci(d[metric].to_numpy(float)[m], n_boot=n_boot, seed=seed,
                                             groups=None if groups is None else groups[m], allow_small=allow_small)
                    recs.append({"split": scope, "counterfactual": cf, "group": g, "metric": metric,
                                 "estimate": res["estimate"], "ci_lo": res["ci95"][0], "ci_hi": res["ci95"][1],
                                 "n": res["n"], "n_groups": res["n_groups"], "n_fp": n_fp,
                                 "resampling": resampling, "n_boot": n_boot, "seed": seed})
    out = pd.DataFrame(recs, columns=["split", "counterfactual", "group", "metric", "estimate", "ci_lo", "ci_hi",
                                      "n", "n_groups", "n_fp", "resampling", "n_boot", "seed"])
    return _int_columns(out, ["n_groups"])


CONTRAST_COLUMNS = ["split", "counterfactual", "contrast", "primary", "group_a", "group_b", "metric", "mean_a",
                    "mean_b", "diff", "ci_lo", "ci_hi", "n_a", "n_b", "n_fp", "n_groups_a", "n_groups_b",
                    "n_groups_shared", "resampling", "caveat", "n_boot", "seed"]


def contrasts(long: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0,
              allow_small: bool = False) -> pd.DataFrame:
    """R1.3 contrasts (FP vs TP primary, FP vs TN with the S2 caveat, correct vs incorrect) per split and pooled.

    diff = mean(group_a) - mean(group_b); unpaired bootstrap 95% CI (pooled: item_key clusters within each group).
    """
    recs = []
    for cf in dict.fromkeys(long["counterfactual"]):
        d_cf = long[long["counterfactual"] == cf]
        for scope, d, resampling in scopes(d_cf):
            masks = group_masks(d["outcome"])
            n_fp = int(masks["FP"].sum())
            groups = _groups(d, resampling)
            for name, ga, gb, primary, caveat in CONTRASTS:
                ma, mb = masks[ga], masks[gb]
                for metric in METRICS:
                    x = d[metric].to_numpy(float)
                    res = stats.unpaired_bootstrap_diff(
                        x[ma], x[mb], n_boot=n_boot, seed=seed, groups_a=None if groups is None else groups[ma],
                        groups_b=None if groups is None else groups[mb], allow_small=allow_small)
                    recs.append({"split": scope, "counterfactual": cf, "contrast": name, "primary": primary,
                                 "group_a": ga, "group_b": gb, "metric": metric, "mean_a": res["estimate_a"],
                                 "mean_b": res["estimate_b"], "diff": res["diff"], "ci_lo": res["ci95"][0],
                                 "ci_hi": res["ci95"][1], "n_a": res["n_a"], "n_b": res["n_b"], "n_fp": n_fp,
                                 "n_groups_a": res["n_groups_a"], "n_groups_b": res["n_groups_b"],
                                 "n_groups_shared": res["n_groups_shared"], "resampling": resampling,
                                 "caveat": caveat, "n_boot": n_boot, "seed": seed})
    return _int_columns(pd.DataFrame(recs, columns=CONTRAST_COLUMNS), ["n_groups_a", "n_groups_b", "n_groups_shared"])


# --------------------------------------------------------------------------- POPE baseline

POPE_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "yes_ratio")


def pope_metrics_ci(gt: ArrayLike, pred: ArrayLike, n_boot: int = stats.N_BOOT, seed: int = 0,
                    groups: ArrayLike | None = None, allow_small: bool = False) -> dict[str, Any]:
    """vlmhall.stats.pope_metrics plus a 95% percentile bootstrap CI for each of POPE_METRICS.

    Every metric is computed on the same resamples (stats.bootstrap_indices; whole groups if given). Replicates
    where a ratio is undefined (e.g. no predicted yes) are left out of that metric's CI and counted in
    ``n_boot_undefined``.
    """
    y = stats._as_binary(gt, "gt")
    p = stats._as_binary(pred, "pred")
    point = stats.pope_metrics(y, p)
    out: dict[str, Any] = dict(point)
    n = len(y)
    reps = np.full((n_boot, len(POPE_METRICS)), np.nan)
    if n:
        for i, idx in enumerate(stats.bootstrap_indices(n, n_boot=n_boot, seed=seed, groups=groups,
                                                        allow_small=allow_small)):
            yi, pi = y[idx], p[idx]
            tp, fp = int((yi & pi).sum()), int((~yi & pi).sum())
            fn, tn = int((yi & ~pi).sum()), int((~yi & ~pi).sum())
            prec = tp / (tp + fp) if tp + fp else math.nan
            rec = tp / (tp + fn) if tp + fn else math.nan
            f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else math.nan
            reps[i] = ((tp + tn) / len(idx), prec, rec, f1, pi.mean())
    for j, name in enumerate(POPE_METRICS):
        col = reps[:, j][np.isfinite(reps[:, j])]
        out[f"{name}_ci95"] = ([float(v) for v in np.percentile(col, stats.CI_PERCENTILES)] if len(col)
                               else [math.nan, math.nan])
        out[f"{name}_n_boot_undefined"] = int(n_boot - len(col)) if n else n_boot
    out["n_groups"] = None if groups is None else len(np.unique(np.asarray(groups)))
    out["n_boot"] = n_boot
    out["seed"] = seed
    return out


POPE_BASELINE_COLUMNS = ["split", "n", "tp", "fp", "tn", "fn",
                         *[f"{m}{s}" for m in POPE_METRICS for s in ("", "_ci_lo", "_ci_hi")],
                         "n_boot_undefined", "n_groups", "resampling", "n_boot", "seed"]


def pope_baseline(base: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0,
                  allow_small: bool = False) -> pd.DataFrame:
    """POPE metrics of the original condition per split and pooled (pooled resamples item_key clusters)."""
    recs = []
    for scope, d, resampling in scopes(base):
        res = pope_metrics_ci(d["answer"].map(normalize_answer).to_numpy(), d["pred_answer"].to_numpy(),
                              n_boot=n_boot, seed=seed, groups=_groups(d, resampling), allow_small=allow_small)
        rec: dict[str, Any] = {"split": scope, **{k: res[k] for k in ("n", "tp", "fp", "tn", "fn")}}
        for m in POPE_METRICS:
            rec[m], rec[f"{m}_ci_lo"], rec[f"{m}_ci_hi"] = res[m], *res[f"{m}_ci95"]
        rec["n_boot_undefined"] = max(res[f"{m}_n_boot_undefined"] for m in POPE_METRICS)
        rec.update(n_groups=res["n_groups"], resampling=resampling, n_boot=n_boot, seed=seed)
        recs.append(rec)
    return _int_columns(pd.DataFrame(recs, columns=POPE_BASELINE_COLUMNS), ["n_groups"])


# --------------------------------------------------------------------------- POPE mean of splits (H9)

MEAN_OF_SPLITS = "mean_of_splits"
MEAN_OF_SPLITS_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1")
CLUSTER_JOINT = "cluster_item_key_joint"
MEAN_OF_SPLITS_COLUMNS = ["split", "metric", "estimate", "ci_lo", "ci_hi", "n", *[f"n_{s}" for s in POPE_SPLITS],
                          "n_item_keys", "n_boot_undefined", "resampling", "reason", "n_boot", "seed"]


def metrics_from_counts(tp: ArrayLike, fp: ArrayLike, fn: ArrayLike, tn: ArrayLike) -> dict[str, np.ndarray]:
    """Vectorised accuracy / precision / recall / F1 from confusion counts (one entry per replicate).

    Same formulas as stats.pope_metrics; NaN where a ratio is undefined (no rows, no predicted yes, no gt yes,
    P + R = 0).
    """
    tp, fp, fn, tn = (np.asarray(v, dtype=float) for v in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(n > 0, (tp + tn) / n, np.nan)
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), np.nan)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def mean_of_splits_ci(split: ArrayLike, gt: ArrayLike, pred: ArrayLike, groups: ArrayLike,
                      splits: Sequence[str] = POPE_SPLITS, n_boot: int = stats.N_BOOT, seed: int = 0,
                      allow_small: bool = False) -> dict[str, Any]:
    """Mean over `splits` of accuracy / precision / recall / F1 with a joint item_key cluster bootstrap CI.

    One row per question: its split, gt, pred and cluster label (item_key). Rows whose split is not in
    `splits` are ignored. Method cluster_item_key_joint: take the union of the item_keys of the rows; in each
    of n_boot replicates draw that many item_keys with replacement (one default_rng(seed); the draws of
    stats.bootstrap_ci with groups=item_key). Every drawn key brings all of its rows in every split, with
    multiplicity, so questions shared across splits (POPE's yes questions) move together. The metric is
    computed per split on those rows and the splits are averaged. Point estimate = the mean of the per-split
    metrics on the original rows; CI = 2.5 / 97.5 percentiles of the replicates. Replicates where a split's
    metric is undefined are left out of that metric's CI and counted in ``n_boot_undefined``.
    A split with 0 rows (or an undefined per-split point value) gives NaN with the reason stated.
    Returns {"n_per_split", "n", "n_item_keys", "metrics": {metric: {estimate, ci95, n_boot_undefined, reason}},
    "resampling", "n_boot", "seed"}.
    """
    n_boot = stats._check_n_boot(n_boot, allow_small)
    seed = stats._check_seed(seed)
    splits = list(splits)
    if not splits:
        raise ValueError("splits is empty")
    sp = stats._as_1d(split, "split").astype(str)
    y, p = stats._as_binary(gt, "gt"), stats._as_binary(pred, "pred")
    g = stats._as_1d(groups, "groups").astype(str)
    for name, arr in (("gt", y), ("pred", p), ("groups", g)):
        if len(arr) != len(sp):
            raise ValueError(f"{name} has length {len(arr)}, split {len(sp)}")
    keep = np.isin(sp, splits)
    sp, y, p, g = sp[keep], y[keep], p[keep], g[keep]
    n_per_split = {s: int((sp == s).sum()) for s in splits}
    out: dict[str, Any] = {"n_per_split": n_per_split, "n": int(len(sp)),
                           "n_item_keys": int(len(np.unique(g))), "metrics": {},
                           "resampling": CLUSTER_JOINT, "n_boot": n_boot, "seed": seed}
    empty = [f"split {s} has 0 rows" for s in splits if n_per_split[s] == 0]
    if empty:
        out["metrics"] = {m: {"estimate": math.nan, "ci95": [math.nan, math.nan], "n_boot_undefined": n_boot,
                              "reason": "; ".join(empty)} for m in MEAN_OF_SPLITS_METRICS}
        return out
    gidx = stats._group_index(g, len(g))
    codes, k = gidx[0], len(gidx[1])
    draws = stats._draws(len(g), n_boot, seed, gidx)  # (n_boot, k) item_key codes
    mult = np.bincount((draws + (np.arange(n_boot) * k)[:, None]).ravel(), minlength=n_boot * k).reshape(n_boot, k)
    reps = {m: np.zeros(n_boot) for m in MEAN_OF_SPLITS_METRICS}
    points: dict[str, list[float]] = {m: [] for m in MEAN_OF_SPLITS_METRICS}
    undefined_points: dict[str, list[str]] = {m: [] for m in MEAN_OF_SPLITS_METRICS}
    for s in splits:
        in_s = sp == s
        cells = [in_s & y & p, in_s & ~y & p, in_s & y & ~p, in_s & ~y & ~p]  # tp, fp, fn, tn rows
        counts = [mult @ np.bincount(codes[c], minlength=k) for c in cells]  # per replicate, with multiplicity
        split_reps = metrics_from_counts(*counts)
        point = stats.pope_metrics(y[in_s], p[in_s])
        for m in MEAN_OF_SPLITS_METRICS:
            reps[m] += split_reps[m]
            points[m].append(float(point[m]))
            if not math.isfinite(point[m]):
                undefined_points[m].append(f"{m} undefined in split {s}")
    for m in MEAN_OF_SPLITS_METRICS:
        col = reps[m] / len(splits)
        col = col[np.isfinite(col)]
        defined = not undefined_points[m]
        out["metrics"][m] = {
            "estimate": math.fsum(points[m]) / len(splits) if defined else math.nan,
            "ci95": [float(v) for v in np.percentile(col, stats.CI_PERCENTILES)] if len(col) else [math.nan, math.nan],
            "n_boot_undefined": int(n_boot - len(col)),
            "reason": "; ".join(undefined_points[m])}
    return out


def pope_mean_of_splits(base: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0,
                        allow_small: bool = False) -> pd.DataFrame:
    """One 'mean_of_splits' row per metric (accuracy, precision, recall, F1) of the original condition.

    estimate = mean of the 3 per-split POPE values (adversarial, popular, random); 95% CI from
    mean_of_splits_ci (cluster_item_key_joint over the union of the analysed rows' item_keys); n per split
    and n_item_keys. A split with no analysed rows gives NaN with reason "split X has 0 rows".
    """
    res = mean_of_splits_ci(base["split"].to_numpy(dtype=str), base["answer"].map(normalize_answer).to_numpy(dtype=str),
                            base["pred_answer"].to_numpy(dtype=str), base["item_key"].to_numpy(dtype=str),
                            n_boot=n_boot, seed=seed, allow_small=allow_small)
    recs = []
    for m in MEAN_OF_SPLITS_METRICS:
        r = res["metrics"][m]
        recs.append({"split": MEAN_OF_SPLITS, "metric": m, "estimate": r["estimate"], "ci_lo": r["ci95"][0],
                     "ci_hi": r["ci95"][1], "n": res["n"],
                     **{f"n_{s}": res["n_per_split"][s] for s in POPE_SPLITS},
                     "n_item_keys": res["n_item_keys"], "n_boot_undefined": r["n_boot_undefined"],
                     "resampling": res["resampling"], "reason": r["reason"], "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(recs, columns=MEAN_OF_SPLITS_COLUMNS)


# --------------------------------------------------------------------------- R1.5 resolution

RESOLUTION_COLUMNS: tuple[str, ...] = ("split", "question_id", "condition", "image_id", "question", "gt_answer",
                                       "pred_answer", "p_yes", "model")


_SIDE_COLUMNS: tuple[str, ...] = ("split", "question_id", "image_id", "question", "gt_answer", "pred_answer", "model",
                                  "n_visual_tokens")


def _resolution_side(df: pd.DataFrame, condition: str, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """(the condition's rows in file order with normalized answers, boolean mask of valid rows)."""
    missing = [c for c in RESOLUTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name} rows lack column(s) {missing}")
    d = df[df["condition"].astype(str) == condition].reset_index(drop=True)
    d = pd.DataFrame({c: (d[c].astype(str) if c in d.columns else pd.Series(np.nan, index=d.index))
                      for c in _SIDE_COLUMNS} | {"p_yes": d["p_yes"]})
    d["gt_answer"] = d["gt_answer"].map(normalize_answer)
    d["pred_answer"] = d["pred_answer"].map(normalize_answer)
    dup = d.duplicated(list(KEY), keep=False)
    if dup.any():
        raise ValueError(f"{name} rows repeat keys for condition {condition!r}: {_key_list(d[dup], 5)}")
    p = pd.to_numeric(d["p_yes"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(p) & d["pred_answer"].isin(("yes", "no")).to_numpy()
    return d, ok


def resolution_comparison(native: pd.DataFrame, canvas: pd.DataFrame, condition: str = ORIGINAL,
                          n_boot: int = stats.N_BOOT, seed: int = 0, limit: int | None = None,
                          allow_small: bool = False) -> dict[str, Any]:
    """R1.5 (S4): recall and accuracy at native resolution vs the letterbox canvas on the native run's keys.

    diff = native - canvas, paired bootstrap 95% CI over item_key clusters (item_key from image_id + question).
    McNemar on the yes questions: b = correct only on the canvas, c = correct only at native resolution.
    limit: only the first `limit` native keys (file order). Every native key must have a canvas row (else
    MissingDataError naming them); NaN rows are reported and their keys excluded from both sides.
    """
    nat, nat_ok_row = _resolution_side(native, condition, "native")
    can, can_ok_row = _resolution_side(canvas, condition, "canvas")
    if nat.empty:
        raise MissingDataError(f"native rows have no {condition!r} condition")
    if limit is not None:
        nat, nat_ok_row = nat.head(limit), nat_ok_row[:limit]
    m = nat.merge(can, on=list(KEY), how="left", suffixes=("_native", "_canvas"), indicator=True,
                  validate="one_to_one")
    if m.empty or (m["_merge"] == "left_only").any():
        miss = m[m["_merge"] == "left_only"]
        raise MissingDataError(f"{len(miss)} of {len(nat)} native key(s) have no canvas {condition!r} row, "
                               f"e.g. {_key_list(miss, MAX_LISTED)}")
    can_ok_by_key = dict(zip(zip(can["split"], can["question_id"], strict=True), can_ok_row, strict=True))
    can_ok_m = np.array([can_ok_by_key[k] for k in zip(m["split"], m["question_id"], strict=True)], dtype=bool)
    keep = nat_ok_row & can_ok_m
    nat_nan, can_nan = nat[~nat_ok_row], m[~can_ok_m]
    both = m[keep].reset_index(drop=True)
    gt_bad = both["gt_answer_native"] != both["gt_answer_canvas"]
    img_bad = both["image_id_native"] != both["image_id_canvas"]
    if gt_bad.any() or img_bad.any():
        raise ValueError(f"native and canvas rows disagree on gt_answer/image_id for "
                         f"{_key_list(both[gt_bad | img_bad], 5)}")
    gt_yes = (both["gt_answer_native"] == "yes").to_numpy()
    nat_ok = (both["pred_answer_native"] == both["gt_answer_native"]).to_numpy()
    can_ok = (both["pred_answer_canvas"] == both["gt_answer_native"]).to_numpy()
    item_key = np.array([make_item_key(i, q) for i, q in zip(both["image_id_native"], both["question_native"],
                                                              strict=True)], dtype=str)
    models_seen = {"native": sorted(set(both["model_native"])), "canvas": sorted(set(both["model_canvas"]))}
    if len(set(models_seen["native"]) | set(models_seen["canvas"])) > 1:
        raise ValueError(f"native and canvas rows come from different models: {models_seen}")
    rec = stats.paired_bootstrap_diff(nat_ok[gt_yes].astype(float), can_ok[gt_yes].astype(float), n_boot=n_boot,
                                      seed=seed, groups=item_key[gt_yes], allow_small=allow_small)
    acc = stats.paired_bootstrap_diff(nat_ok.astype(float), can_ok.astype(float), n_boot=n_boot, seed=seed,
                                      groups=item_key, allow_small=allow_small)
    b = int((can_ok & ~nat_ok & gt_yes).sum())
    c = int((nat_ok & ~can_ok & gt_yes).sum())

    def _tokens(col: str) -> dict[str, Any] | None:
        v = pd.to_numeric(both[col], errors="coerce").dropna()
        return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())} if len(v) else None

    def _diff(res: Mapping[str, Any]) -> dict[str, Any]:
        return {"native": res["estimate_a"], "canvas": res["estimate_b"], "diff_native_minus_canvas": res["diff"],
                "ci95": res["ci95"], "n": res["n"], "n_item_keys": res["n_groups"]}

    return {
        "condition": condition,
        "n": int(len(both)),
        "n_yes": int(gt_yes.sum()),
        "n_no": int((~gt_yes).sum()),
        "n_item_keys": int(len(np.unique(item_key))) if len(item_key) else 0,
        "n_by_split": {s: int((both["split"] == s).sum()) for s in split_order(both["split"])},
        "models": models_seen,
        "recall": _diff(rec),
        "accuracy": _diff(acc),
        "mcnemar_yes": {**stats.mcnemar(b, c), "b_definition": "correct only on the canvas",
                        "c_definition": "correct only at native resolution"},
        "n_visual_tokens": {"native": _tokens("n_visual_tokens_native"), "canvas": _tokens("n_visual_tokens_canvas")},
        "nan_rows": {"native": _key_list(nat_nan), "canvas": _key_list(can_nan),
                     "n_native": int(len(nat_nan)), "n_canvas": int(len(can_nan)),
                     "n_keys_excluded": int((~keep).sum())},
        "n_native_keys": int(len(nat)),
        "resampling": CLUSTER,
        "n_boot": n_boot,
        "seed": seed,
    }


# --------------------------------------------------------------------------- JSON helper

def json_clean(x: Any) -> Any:
    """Recursively turn NaN/inf floats and pd.NA into None and numpy scalars into Python ones (strict JSON)."""
    if isinstance(x, Mapping):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [json_clean(v) for v in x]
    if x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
