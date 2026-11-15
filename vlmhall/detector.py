"""R3.2-R3.3 hallucination detector: standardized logistic regression, C tuned by grouped CV, bootstrap metrics.

- Model: sklearn Pipeline(StandardScaler, LogisticRegression(C)), lbfgs, no class weights (so the predicted
  probabilities stay calibrated for ECE).
- C: grid C_GRID; mean AUROC over StratifiedGroupKFold folds of the training data, grouped by image_id so no
  image is in both a CV-train and a CV-validation fold. Folds whose validation part has one class only are
  skipped. Ties in CV AUROC (always the case for a single feature, whose ranking no C changes) are broken by the
  lower mean CV log loss, then the smaller C, so the probabilities used for ECE are not flattened by an arbitrary
  heavy penalty. Test data is never seen while tuning (I4).
- Why C_GRID stops at C = 1 (P3-7; the PR #2 grid went to 100). The features are near-collinear by construction
  (top1, entropy and abs_gap are monotone in |gap|, p_yes in gap; p_yes_c, kl_c and gap_shift_c are functions of
  gap and the counterfactual gap). With a weak penalty (C > 1) the loss has nearly flat directions and lbfgs stops
  at a point that depends on the floating-point summation order: the qwen error/all/full fit at C = 100 differed
  between a Linux and a Windows run. On the RQ1 features of all three models, refitting on permuted training rows
  (a proxy for another BLAS / platform) moved test predictions by less than 1e-8 at every C <= 1, but by order
  1e-4 at C = 3.16 and 1e-2 at C = 10 (qwen), so a cap at 10 is not enough. Dropping the deterministic duplicates
  instead was rejected: it lowered CV AUROC by up to about 0.03 (internvl) and still left C >= 10 order-dependent.
  A tighter lbfgs tolerance made it worse (the optimum itself is ill-determined there). The cap costs less than
  0.001 CV AUROC on average over the 36 (model, task, feature set) fits and about 0.01 at most (one fit). The grid
  points <= 1 are unchanged, so fits that chose C <= 1 before give the same model.
- Metrics on the test data (R3.3): AUROC, precision at 90% recall, ECE (15 bins) from vlmhall.stats, each with a
  95% percentile CI from a cluster bootstrap by image_id (stats.bootstrap_indices). The difference to a
  reference score (the confidence-only detector) uses the same resamples, so it is paired. Replicates where a
  metric is undefined (no positive or no negative drawn) are left out and counted.

R3 final (P4-5; scripts/train_detector.py --features-rows): the same model, grid and metrics on
vlmhall.features.FEATURE_SETS_V2, still trained (and C tuned) on the POPE H3a train questions only, plus a second test
set, AMBER discriminative, for the sets that need no counterfactual pass (``zero_pass_sets``: confidence, cheap,
onepass; AMBER has no counterfactual runs). AMBER labels (``amber_test_set``; R3.4) use the POPE rules on every
AMBER discriminative item (existence, attribute, relation), one AMBER test per POPE task (AMBER_TEST_TASKS):
- fp/all: every item; fp = 1 iff gt "no" and the model answered "yes". Tested with the POPE fp/all detector.
- fp/pred_yes: the items answered "yes"; fp = 1 iff gt "no" (FP vs TP). Tested with the POPE fp/pred_yes detector.
- error/all: every item; error = 1 iff the answer is wrong. Tested with the POPE error/all detector.
Why not the existence questions alone (P4-5 reassignment 1): every AMBER existence question has gt "no", so there
fp = pred_yes = (p_yes > 0.5), and any set containing p_yes scores AUROC near 1 by construction.
AMBER items are test-only: ``check_disjoint`` refuses AMBER images in the training data (I4).

Robustness variant (P4-6; scripts/train_detector.py --clip-to-train): a sensitivity analysis next to the registered
protocol, not a replacement. ``train_bounds`` takes the [min, max] of each feature over one task's training rows only;
``clip_to_bounds`` clips the test rows (POPE H3a test and AMBER) to them before the fitted pipeline standardizes them.
Training rows lie inside their own bounds, so the scaler, C, CV and the fit are those of the unclipped detector.
``shift_table`` is the diagnostic behind it: per feature, the train mean and sd, and per test set the fraction of rows
below the train min / above the train max and the min / median / max z on the train scale (the StandardScaler fitted
on the training rows, i.e. the standardized value the unclipped detector sees).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vlmhall import stats
from vlmhall.features import extra_passes
from vlmhall.manifests import normalize_answer

C_GRID: tuple[float, ...] = tuple(float(c) for c in np.logspace(-3, 0, 7))  # half decades; capped at 1 (see above)
N_FOLDS = 5
MAX_ITER = 10_000
TARGET_RECALL = 0.9
AUROC_TIE = 1e-12
SMALL_N_POS = 20  # fewer test positives than this: the metrics are reported but flagged


def make_model(c: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=c, max_iter=MAX_ITER))])


def _fit(model: Pipeline, x: np.ndarray, y: np.ndarray) -> Pipeline:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


def tune_c(x: ArrayLike, y: ArrayLike, groups: ArrayLike, c_grid: Sequence[float] = C_GRID,
           n_folds: int = N_FOLDS, seed: int = 0) -> tuple[float, pd.DataFrame]:
    """(best C, table of C x mean CV AUROC) by grouped, stratified K-fold CV on the training data only."""
    x, y, groups = np.asarray(x, float), np.asarray(y, int), np.asarray(groups)
    n_pos = int(y.sum())
    if n_pos < 2 or n_pos == len(y):
        raise ValueError(f"need at least 2 positives and 1 negative to tune C, got {n_pos} of {len(y)}")
    k = min(n_folds, n_pos)
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(x, y, groups))
    recs = []
    for c in c_grid:
        scores, losses = [], []
        for tr, va in folds:
            if y[tr].min() == y[tr].max() or y[va].min() == y[va].max():
                continue
            m = _fit(make_model(c), x[tr], y[tr])
            pv = m.predict_proba(x[va])[:, 1]
            scores.append(stats.auroc(y[va], pv)["auroc"])
            losses.append(log_loss(y[va], pv, labels=[0, 1]))
        recs.append({"C": float(c), "cv_auroc": float(np.mean(scores)) if scores else math.nan,
                     "cv_log_loss": float(np.mean(losses)) if losses else math.nan,
                     "n_folds_used": len(scores), "n_folds": k})
    table = pd.DataFrame(recs)
    ok = table[table["cv_auroc"].notna()]
    if ok.empty:
        raise ValueError("no CV fold had both classes")
    top = ok[ok["cv_auroc"] >= ok["cv_auroc"].max() - AUROC_TIE]
    best = top.sort_values(["cv_log_loss", "C"]).iloc[0]["C"]
    return float(best), table


def fit_detector(train: pd.DataFrame, features: Sequence[str], label: str, seed: int = 0,
                 c_grid: Sequence[float] = C_GRID) -> dict[str, Any]:
    """Tune C on train (grouped by image_id), refit on all of train. Returns the model, C and the CV table."""
    x = train[list(features)].to_numpy(float)
    y = train[label].to_numpy(int)
    c, cv = tune_c(x, y, train["image_id"].to_numpy(), c_grid=c_grid, seed=seed)
    model = _fit(make_model(c), x, y)
    return {"model": model, "C": c, "cv": cv, "cv_auroc": float(cv.loc[cv["C"] == c, "cv_auroc"].iloc[0])}


def standardized_coefficients(model: Pipeline, features: Sequence[str]) -> pd.DataFrame:
    """Coefficient per feature on the standardized scale (descriptive only), plus the intercept."""
    lr = model.named_steps["lr"]
    recs = [{"feature": f, "coef": float(w)} for f, w in zip(features, lr.coef_[0], strict=True)]
    recs.append({"feature": "(intercept)", "coef": float(lr.intercept_[0])})
    return pd.DataFrame(recs)


def _metrics(y: np.ndarray, s: np.ndarray, recall: float) -> tuple[float, float, float]:
    """(AUROC, precision at recall, ECE); s must be a probability for ECE."""
    a = stats.auroc(y, s)["auroc"]
    pr = stats.precision_at_recall(y, s, recall)["precision"]
    e = stats.ece(y, s)["ece"]
    return a, pr, e


METRIC_NAMES: tuple[str, ...] = ("auroc", "p_at_90r", "ece")


def evaluate(y: ArrayLike, score: ArrayLike, groups: ArrayLike, ref_score: ArrayLike | None = None,
             n_boot: int = stats.N_BOOT, seed: int = 0, recall: float = TARGET_RECALL,
             allow_small: bool = False) -> dict[str, Any]:
    """Point estimates and 95% cluster-bootstrap CIs of AUROC, precision at `recall` and ECE.

    With ref_score, also the paired difference score - ref_score of each metric on the same resamples.
    """
    y = stats._as_binary(y, "y")
    s = stats._as_float(score, "score")
    groups = np.asarray(groups)
    r = None if ref_score is None else stats._as_float(ref_score, "ref_score")
    point = _metrics(y, s, recall)
    ref_point = None if r is None else _metrics(y, r, recall)
    reps = np.full((n_boot, len(METRIC_NAMES)), np.nan)
    diff_reps = np.full((n_boot, len(METRIC_NAMES)), np.nan)
    for i, idx in enumerate(stats.bootstrap_indices(len(y), n_boot=n_boot, seed=seed, groups=groups,
                                                    allow_small=allow_small)):
        yi = y[idx]
        if yi.all() or not yi.any():
            continue
        m = _metrics(yi, s[idx], recall)
        reps[i] = m
        if r is not None:
            diff_reps[i] = np.subtract(m, _metrics(yi, r[idx], recall))
    out: dict[str, Any] = {"n": int(len(y)), "n_pos": int(y.sum()), "n_groups": int(len(np.unique(groups))),
                           "n_boot": n_boot, "seed": seed,
                           "n_boot_undefined": int(np.isnan(reps[:, 0]).sum())}
    for j, name in enumerate(METRIC_NAMES):
        col = reps[:, j][np.isfinite(reps[:, j])]
        out[name] = point[j]
        out[f"{name}_ci_lo"], out[f"{name}_ci_hi"] = (np.percentile(col, stats.CI_PERCENTILES) if len(col)
                                                      else (math.nan, math.nan))
        if r is not None:
            dcol = diff_reps[:, j][np.isfinite(diff_reps[:, j])]
            out[f"{name}_diff_vs_ref"] = point[j] - ref_point[j]
            out[f"{name}_diff_ci_lo"], out[f"{name}_diff_ci_hi"] = (
                np.percentile(dcol, stats.CI_PERCENTILES) if len(dcol) else (math.nan, math.nan))
    for k, v in list(out.items()):
        if isinstance(v, np.floating):
            out[k] = float(v)
    return out


def evaluate_vs_refs(y: ArrayLike, score: ArrayLike, groups: ArrayLike, ref_scores: Mapping[str, ArrayLike],
                     n_boot: int = stats.N_BOOT, seed: int = 0, recall: float = TARGET_RECALL,
                     allow_small: bool = False) -> dict[str, Any]:
    """One metric row's test part: `evaluate` against every reference score in `ref_scores` (in order).

    Keys: n_test, n_test_pos, n_test_images, <metric> with _ci_lo / _ci_hi, n_boot_undefined and small_n (from the
    first reference's call), then for each reference r: <metric>_diff_vs_<r> with _ci_lo / _ci_hi (paired: the same
    cluster resamples as the score's own CIs).
    """
    if not ref_scores:
        raise ValueError("need at least one reference score")
    rec: dict[str, Any] = {}
    for i, (ref, r) in enumerate(ref_scores.items()):
        res = evaluate(y, score, groups, ref_score=r, n_boot=n_boot, seed=seed, recall=recall,
                       allow_small=allow_small)
        if i == 0:
            rec.update({"n_test": res["n"], "n_test_pos": res["n_pos"], "n_test_images": res["n_groups"],
                        **{k: res[k] for m in METRIC_NAMES for k in (m, f"{m}_ci_lo", f"{m}_ci_hi")},
                        "n_boot_undefined": res["n_boot_undefined"], "small_n": res["n_pos"] < SMALL_N_POS})
        for m in METRIC_NAMES:
            rec[f"{m}_diff_vs_{ref}"] = res[f"{m}_diff_vs_ref"]
            rec[f"{m}_diff_vs_{ref}_ci_lo"] = res[f"{m}_diff_ci_lo"]
            rec[f"{m}_diff_vs_{ref}_ci_hi"] = res[f"{m}_diff_ci_hi"]
    return rec


# --------------------------------------------------------------------------- R3 final: AMBER test set (P4-5)

AMBER_BENCHMARK = "amber"
# POPE training task (label, population) -> AMBER test population, the same rule on every AMBER item (module docstring).
AMBER_TEST_TASKS: dict[tuple[str, str], str] = {("fp", "all"): "all", ("error", "all"): "all",
                                                ("fp", "pred_yes"): "pred_yes"}
MANIFEST_KEY: tuple[str, ...] = ("benchmark", "split", "question_id")


def zero_pass_sets(feature_sets: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """The feature sets that need no extra forward pass (vlmhall.features.extra_passes == 0), in order."""
    return {k: tuple(v) for k, v in feature_sets.items() if extra_passes(v) == 0}


def first_per_split(manifest: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first k rows of each split, in manifest order (the --limit rule of the final detector)."""
    if isinstance(k, bool) or int(k) != k or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return manifest.groupby("split", sort=False).head(int(k)).reset_index(drop=True)


def align_to_manifest(features: pd.DataFrame, manifest: pd.DataFrame,
                      key: Sequence[str] = MANIFEST_KEY) -> pd.DataFrame:
    """The feature rows (vlmhall.features.onepass_features) of the manifest items, one per item, in manifest order.

    Rows of items not in the manifest are dropped. Raises ValueError if an item has no row, or a row's gt answer
    (gt_yes) or image_id differs from the manifest's answer / image_id.
    """
    key = list(key)
    man = manifest.astype({c: str for c in key})
    feats = features.astype({c: str for c in key})
    for name, df in (("manifest", man), ("feature rows", feats)):
        if df.duplicated(key).any():
            raise ValueError(f"{name} repeat {int(df.duplicated(key).sum())} {tuple(key)} keys")
    left = man[[*key, "image_id", "answer"]].rename(columns={"image_id": "_man_image_id", "answer": "_man_answer"})
    m = left.merge(feats, on=key, how="left", validate="one_to_one", indicator=True)
    missing = m["_merge"] != "both"
    if missing.any():
        ex = ["/".join(t) for t in m.loc[missing, key].head(3).itertuples(index=False)]
        raise ValueError(f"{int(missing.sum())} of {len(m)} manifest items have no feature row, e.g. {ex}")
    gt = (m["_man_answer"].map(normalize_answer) == "yes").astype(int)
    if (gt != m["gt_yes"].astype(int)).any():
        raise ValueError(f"{int((gt != m['gt_yes'].astype(int)).sum())} feature rows have a gt answer that differs "
                         "from the manifest")
    if (m["_man_image_id"].astype(str) != m["image_id"].astype(str)).any():
        raise ValueError("feature rows have an image_id that differs from the manifest")
    return m.drop(columns=["_man_image_id", "_man_answer", "_merge"]).reset_index(drop=True)


def amber_test_set(features: pd.DataFrame, label: str, population: str = "all") -> pd.DataFrame:
    """The AMBER discriminative test rows for one (label, population) of AMBER_TEST_TASKS (module docstring; R3.4).

    features: one row per AMBER item with split, image_id, gt_yes and pred_yes (vlmhall.features.onepass_features);
    every split (existence, attribute, relation) is used, with the POPE rules:
    - ("fp", "all"): every item; fp = 1 iff gt_yes == 0 and pred_yes == 1.
    - ("fp", "pred_yes"): the items with pred_yes == 1; fp = 1 iff gt_yes == 0.
    - ("error", "all"): every item; error = 1 iff pred_yes != gt_yes.
    The label column is recomputed here from gt_yes / pred_yes; outcome is left as given. Raises ValueError for another
    (label, population), missing columns or an empty population.
    """
    known = [(k[0], v) for k, v in AMBER_TEST_TASKS.items()]
    if (label, population) not in known:
        raise ValueError(f"no AMBER rule for {label!r}/{population!r} (known: "
                         f"{', '.join(f'{lab}/{pop}' for lab, pop in known)})")
    missing = [c for c in ("split", "image_id", "gt_yes", "pred_yes") if c not in features.columns]
    if missing:
        raise ValueError(f"AMBER features lack columns {missing}")
    gt, pred = features["gt_yes"].astype(int).to_numpy(), features["pred_yes"].astype(int).to_numpy()
    sel = pred == 1 if population == "pred_yes" else np.ones(len(features), bool)
    if not sel.any():
        raise ValueError(f"no AMBER items in population {population!r}")
    out = features[sel].copy()
    out[label] = ((gt != pred) if label == "error" else ((gt == 0) & (pred == 1)))[sel].astype(int)
    return out.reset_index(drop=True)


def check_disjoint(train: pd.DataFrame, test: pd.DataFrame, name: str = "AMBER") -> None:
    """Raise ValueError if a test image or (split, question_id) key is in the training data (I4)."""
    shared = set(train["image_id"].astype(str)) & set(test["image_id"].astype(str))
    if shared:
        raise ValueError(f"{len(shared)} {name} images are in the training data, e.g. {sorted(shared)[:3]}")
    keys = set(zip(train["split"].astype(str), train["question_id"].astype(str), strict=True))
    clash = keys & set(zip(test["split"].astype(str), test["question_id"].astype(str), strict=True))
    if clash:
        raise ValueError(f"{len(clash)} {name} (split, question_id) keys are in the training data")


# --------------------------------------------------------------------------- robustness variant (P4-6)

SHIFT_STATS: tuple[str, ...] = ("n", "frac_below_min", "frac_above_max", "z_min", "z_median", "z_max")


def union_features(feature_sets: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Every feature of the sets, once each, in first-seen order."""
    return tuple(dict.fromkeys(f for feats in feature_sets.values() for f in feats))


def train_bounds(train: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """The clip bounds of --clip-to-train: [min, max] of each feature over the training rows (index feature).

    Raises ValueError for no rows or a non-finite bound (a NaN or infinite training value).
    """
    feats = list(features)
    if not len(train):
        raise ValueError("no training rows to take clip bounds from")
    x = train[feats].to_numpy(float)
    lo, hi = x.min(axis=0), x.max(axis=0)
    bad = [f for f, a, b in zip(feats, lo, hi, strict=True) if not (math.isfinite(a) and math.isfinite(b))]
    if bad:
        raise ValueError(f"non-finite training values in {bad}")
    return pd.DataFrame({"min": lo, "max": hi}, index=pd.Index(feats, name="feature"))


def clip_to_bounds(df: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    """A copy of df with each feature of bounds (train_bounds) clipped to [min, max]; other columns unchanged."""
    missing = [f for f in bounds.index if f not in df.columns]
    if missing:
        raise ValueError(f"rows lack the bounded features {missing}")
    out = df.copy()
    for f, lo, hi in zip(bounds.index, bounds["min"], bounds["max"], strict=True):
        out[f] = out[f].astype(float).clip(lower=lo, upper=hi)
    return out


def shift_table(train: pd.DataFrame, tests: Mapping[str, pd.DataFrame], features: Sequence[str]) -> pd.DataFrame:
    """Train-to-test shift of each feature (one row per feature, in order).

    Columns: feature, n_train, train_mean, train_sd (ddof 0, as StandardScaler), train_min, train_max, then for each
    test set t (in order): t_n, t_frac_below_min, t_frac_above_max (fractions of the test rows strictly outside the
    train range), t_z_min, t_z_median, t_z_max, with z = StandardScaler fitted on the training rows applied to the
    unclipped test values (scale 1 for a constant training feature, as sklearn). Only `train` sets the train columns
    and the z scale. Raises ValueError for an empty test set.
    """
    feats = list(features)
    bounds = train_bounds(train, feats)
    scaler = StandardScaler().fit(train[feats].to_numpy(float))
    lo, hi = bounds["min"].to_numpy(), bounds["max"].to_numpy()
    out = pd.DataFrame({"feature": feats, "n_train": len(train), "train_mean": scaler.mean_,
                        "train_sd": np.sqrt(scaler.var_), "train_min": lo, "train_max": hi})
    for name, df in tests.items():
        if not len(df):
            raise ValueError(f"test set {name!r} has no rows")
        x = df[feats].to_numpy(float)
        z = scaler.transform(x)
        cols = {"n": len(df), "frac_below_min": (x < lo).mean(axis=0), "frac_above_max": (x > hi).mean(axis=0),
                "z_min": z.min(axis=0), "z_median": np.median(z, axis=0), "z_max": z.max(axis=0)}
        for stat in SHIFT_STATS:
            out[f"{name}_{stat}"] = cols[stat]
    return out
