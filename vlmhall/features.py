"""R3.1 detector features, one row per POPE question, built from the RQ1 rows (no new model pass).

Every feature comes from the yes/no logits that scripts/run_rq1.py already wrote for the seven R1.1 conditions.
Each feature carries its inference cost in extra forward passes beyond the answer pass itself (R3.1):

- answer pass (0 extra): p_yes, top1 = max(p_yes, 1 - p_yes), entropy of the 2-way yes/no softmax (nats), gap =
  yes_logit - no_logit, abs_gap, pred_yes, yes_no_mass (full-vocabulary probability on the yes/no tokens).
- one counterfactual pass each (1 extra): for c in COUNTERFACTUALS, flip_c (the answer changes), kl_c =
  KL(original || c) on the 2-way softmax, gap_shift_c = gap(c) - gap(original), p_yes_c. The no_image pass has no
  visual tokens, so it is much cheaper than the image passes; it is still counted as 1.

Not in v1 (needs runs that do not exist for the 1,500/9,000 questions): per-layer image-attention mass (R2.1 ran on
pope_rq2_300 only) and the logit-lens feature. R3.1's "about 60 features" therefore shrinks to 31 here.

R3 final adds 17 one-pass features (ONEPASS_FEATURES, 0 extra passes: the answer pass itself, run with eager
attention) from the rows of scripts/run_rq3_features.py (per-layer attn_img_L<l> and lens_gap_L<l>,
vlmhall.rq3_features):

- attn_bin1 .. attn_bin8: the answer position's attention mass on the image tokens, averaged over 8 equal bins of
  relative depth (``layer_bin_weights``); lens_bin1 .. lens_bin8: the logit-lens yes-no gap, averaged the same way.
- lens_commit: c / n_layers, where c is the first 0-based layer from which the lens answer ("yes" iff the lens gap is
  > 0, as vlmhall.scoring.predict) equals the final answer at that and every later layer; c = n_layers (value 1.0)
  when even the last layer's lens answer differs.

``onepass_features`` builds them (plus the answer features of the same eager pass and the labels) from those rows;
``add_onepass_features`` appends them to a ``build_features`` table. The v1 FEATURE_SETS are unchanged;
FEATURE_SETS_V2 = FEATURE_SETS + onepass (cheap + 17 = 24) + full_v2 (full + 17 = 48).

Labels (R3.4): ``fp`` = gt "no" answered "yes" (hallucination); ``error`` = any wrong answer (FP or FN).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from vlmhall.manifests import normalize_answer
from vlmhall.rq3_features import ATTN_PREFIX, LENS_PREFIX, layer_columns, n_layers_from_columns
from vlmhall.scoring import kl_two_way, logit_gap

ORIGINAL = "original"
COUNTERFACTUALS: tuple[str, ...] = ("gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image")
ANSWER_FEATURES: tuple[str, ...] = ("p_yes", "top1", "entropy", "gap", "abs_gap", "pred_yes", "yes_no_mass")
CF_METRICS: tuple[str, ...] = ("flip", "kl", "gap_shift", "p_yes")
KEY = ("split", "question_id")
LABELS: tuple[str, ...] = ("fp", "error")


def cf_features(counterfactuals: Sequence[str]) -> list[str]:
    return [f"{m}_{c}" for c in counterfactuals for m in CF_METRICS]


ALL_FEATURES: tuple[str, ...] = (*ANSWER_FEATURES, *cf_features(COUNTERFACTUALS))

# R3.3 baseline (confidence alone), the "cheap-only" variant (one forward pass), cheap + the text-only pass, and all.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "confidence": ("top1",),
    "cheap": ANSWER_FEATURES,
    "cheap_text": (*ANSWER_FEATURES, *cf_features(["no_image"])),
    "full": ALL_FEATURES,
}

# R3 final one-pass features (module docstring): 0 extra passes each.
N_LAYER_BINS = 8
ATTN_BIN_FEATURES: tuple[str, ...] = tuple(f"attn_bin{b}" for b in range(1, N_LAYER_BINS + 1))
LENS_BIN_FEATURES: tuple[str, ...] = tuple(f"lens_bin{b}" for b in range(1, N_LAYER_BINS + 1))
LENS_COMMIT = "lens_commit"
ONEPASS_FEATURES: tuple[str, ...] = (*ATTN_BIN_FEATURES, *LENS_BIN_FEATURES, LENS_COMMIT)
ONEPASS_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "onepass": (*ANSWER_FEATURES, *ONEPASS_FEATURES),
    "full_v2": (*ALL_FEATURES, *ONEPASS_FEATURES),
}
FEATURE_SETS_V2: dict[str, tuple[str, ...]] = {**FEATURE_SETS, **ONEPASS_FEATURE_SETS}


def extra_passes(features: Sequence[str]) -> int:
    """Extra forward passes needed for a feature list: one per distinct counterfactual used (answer features and the
    one-pass features cost 0: they come from the answer pass itself)."""
    used = {c for c in COUNTERFACTUALS for f in features if f.endswith(f"_{c}") and f not in ANSWER_FEATURES}
    return len(used)


def feature_costs(features: Sequence[str] = ALL_FEATURES) -> dict[str, int]:
    return {f: extra_passes([f]) for f in features}


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Entropy in nats of a Bernoulli(p); 0 at p = 0 or 1."""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log(p) + (1 - p) * np.log1p(-p))
    return np.nan_to_num(h, nan=0.0)


def _p_yes_from_gap(gap: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-gap))


def build_features(rows: pd.DataFrame, manifest: pd.DataFrame, partition: pd.DataFrame | None = None,
                   counterfactuals: Sequence[str] = COUNTERFACTUALS) -> pd.DataFrame:
    """One row per manifest question: keys, image_id, item_key, partition, outcome, labels and features.

    rows: RQ1 rows (needs split, question_id, image_id, condition, gt_answer, pred_answer, yes_logit, no_logit,
    yes_no_mass). manifest: needs split, question_id, item_key. partition: image_id -> train/test (H3a); every
    image must be listed. Missing original or counterfactual rows raise ValueError.
    """
    key = list(KEY)
    rows = rows.astype({"question_id": str})
    man = manifest.astype({"question_id": str})[key + ["item_key"]]
    if man.duplicated(key).any():
        raise ValueError("manifest has duplicate (split, question_id) keys")
    sel = rows[rows["condition"].isin([ORIGINAL, *counterfactuals])]
    if sel.duplicated(key + ["condition"]).any():
        raise ValueError("rows have duplicate (split, question_id, condition) keys")
    sel = sel.merge(man, on=key, how="inner")
    base = sel[sel["condition"] == ORIGINAL].set_index(key).reindex(pd.MultiIndex.from_frame(man[key]))
    if base["yes_logit"].isna().any():
        missing = base.index[base["yes_logit"].isna()].tolist()
        raise ValueError(f"{len(missing)} manifest questions have no original row, e.g. {missing[:3]}")

    gap = logit_gap(base["yes_logit"], base["no_logit"])
    p = _p_yes_from_gap(gap)
    gt = base["gt_answer"].map(normalize_answer).to_numpy() == "yes"
    pred = base["pred_answer"].map(normalize_answer).to_numpy() == "yes"
    out = pd.DataFrame({"split": base.index.get_level_values(0), "question_id": base.index.get_level_values(1),
                        "image_id": base["image_id"].to_numpy(), "item_key": base["item_key"].to_numpy()})
    out["gt_yes"] = gt.astype(int)
    out["pred_yes"] = pred.astype(int)
    out["outcome"] = np.select([gt & pred, ~gt & pred, ~gt & ~pred], ["TP", "FP", "TN"], "FN")
    out["fp"] = (~gt & pred).astype(int)
    out["error"] = (gt != pred).astype(int)
    out["p_yes"] = p
    out["top1"] = np.maximum(p, 1 - p)
    out["entropy"] = binary_entropy(p)
    out["gap"] = gap
    out["abs_gap"] = np.abs(gap)
    out["yes_no_mass"] = base["yes_no_mass"].to_numpy(float)
    for c in counterfactuals:
        cf = sel[sel["condition"] == c].set_index(key).reindex(base.index)
        if cf["yes_logit"].isna().any():
            raise ValueError(f"condition {c}: {int(cf['yes_logit'].isna().sum())} questions have no row")
        cf_gap = logit_gap(cf["yes_logit"], cf["no_logit"])
        cf_pred = cf["pred_answer"].map(normalize_answer).to_numpy() == "yes"
        out[f"flip_{c}"] = (cf_pred != pred).astype(float)
        out[f"kl_{c}"] = kl_two_way(base["yes_logit"], base["no_logit"], cf["yes_logit"], cf["no_logit"])
        out[f"gap_shift_{c}"] = cf_gap - gap
        out[f"p_yes_{c}"] = _p_yes_from_gap(cf_gap)
    if partition is not None:
        part = dict(zip(partition["image_id"].astype(str), partition["partition"].astype(str), strict=True))
        out["partition"] = out["image_id"].astype(str).map(part)
        if out["partition"].isna().any():
            n = int(out["partition"].isna().sum())
            raise ValueError(f"{n} questions have an image_id missing from the partition")
    feats = [f for f in ALL_FEATURES if f in out.columns]
    if not np.isfinite(out[feats].to_numpy(float)).all():
        raise ValueError("non-finite feature values")
    return out


def h3a_split(features: pd.DataFrame, train_splits: Sequence[str] = ("random", "popular"),
              test_splits: Sequence[str] = ("adversarial",)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R3.2 split: train = train_splits questions of train images, test = test_splits questions of test images."""
    train = features[(features["partition"] == "train") & features["split"].isin(train_splits)]
    test = features[(features["partition"] == "test") & features["split"].isin(test_splits)]
    shared = set(train["image_id"]) & set(test["image_id"])
    if shared:
        raise ValueError(f"{len(shared)} images are in both train and test")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def describe(features: pd.DataFrame) -> Mapping[str, int]:
    return {"n": len(features), "n_images": int(features["image_id"].nunique()),
            **{k: int(v) for k, v in features["outcome"].value_counts().items()}}


# --------------------------------------------------------------------------- one-pass features (R3 final)

def layer_bin_weights(n_layers: int, n_bins: int = N_LAYER_BINS) -> np.ndarray:
    """(n_bins, n_layers) averaging weights of `n_bins` equal bins of relative depth; every row sums to 1.

    Layer l of an L-layer decoder covers relative depth [l/L, (l+1)/L) (as RQ2), bin b covers [b/B, (b+1)/B); the
    weight of layer l in bin b is the fraction of the bin that the layer covers. When B divides L this is the plain
    mean of L/B consecutive layers (32 layers: 4 per bin); otherwise a layer on a bin edge is split between the two
    bins (36 layers: 4.5 per bin). Computed exactly in integers (units of 1/(L*B)).
    """
    for name, v in (("n_layers", n_layers), ("n_bins", n_bins)):
        if isinstance(v, bool) or int(v) != v or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    n_layers, n_bins = int(n_layers), int(n_bins)
    w = np.zeros((n_bins, n_layers))
    for b in range(n_bins):
        lo, hi = b * n_layers, (b + 1) * n_layers  # bin b in units of 1/(L*B)
        for layer in range(n_layers):
            overlap = min(hi, (layer + 1) * n_bins) - max(lo, layer * n_bins)
            if overlap > 0:
                w[b, layer] = overlap / n_layers
    return w


def bin_layer_values(values: np.ndarray, n_bins: int = N_LAYER_BINS) -> np.ndarray:
    """Per-layer values (n_questions, n_layers), or one (n_layers,) vector, averaged into n_bins relative-depth bins."""
    v = np.asarray(values, float)
    if v.ndim not in (1, 2) or v.shape[-1] < 1:
        raise ValueError(f"expected (n_layers,) or (n_questions, n_layers) values, got shape {v.shape}")
    return v @ layer_bin_weights(v.shape[-1], n_bins).T


def lens_commit(lens_gaps: np.ndarray, final_yes: np.ndarray) -> np.ndarray:
    """c / n_layers per question: c = the first 0-based layer from which the lens answer (yes iff gap > 0) equals the
    final answer at every later layer; c = n_layers (1.0) when the last layer's lens answer already differs."""
    g = np.asarray(lens_gaps, float)
    if g.ndim == 1:
        g = g[None, :]
    if g.ndim != 2 or g.shape[1] < 1:
        raise ValueError(f"expected (n_questions, n_layers) lens gaps, got shape {np.shape(lens_gaps)}")
    final = np.asarray(final_yes, bool).reshape(-1)
    if final.shape[0] != g.shape[0]:
        raise ValueError(f"{g.shape[0]} questions of lens gaps but {final.shape[0]} final answers")
    agree = (g > 0) == final[:, None]
    n_layers = g.shape[1]
    trailing = np.cumprod(agree[:, ::-1], axis=1).sum(axis=1)  # agreeing layers counted back from the last
    return (n_layers - trailing) / n_layers


ONEPASS_KEY: tuple[str, ...] = ("benchmark", "split", "question_id")


def onepass_features(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per question of scripts/run_rq3_features.py rows: keys, image_id, item_key, labels, the answer features
    of the same eager pass (ANSWER_FEATURES, as build_features computes them) and the 17 ONEPASS_FEATURES.

    Raises ValueError for repeated keys, missing or incomplete per-layer columns, or non-finite values.
    """
    n_layers = n_layers_from_columns(list(rows.columns))
    key = list(ONEPASS_KEY)
    r = rows.astype({c: str for c in key}).reset_index(drop=True)
    if r.duplicated(key).any():
        raise ValueError(f"{int(r.duplicated(key).sum())} rows repeat a (benchmark, split, question_id) key")
    attn = r[layer_columns(ATTN_PREFIX, n_layers)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    lens = r[layer_columns(LENS_PREFIX, n_layers)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    gap = logit_gap(pd.to_numeric(r["yes_logit"], errors="coerce"), pd.to_numeric(r["no_logit"], errors="coerce"))
    p = _p_yes_from_gap(gap)
    gt = r["gt_answer"].map(normalize_answer).to_numpy() == "yes"
    pred = r["pred_answer"].map(normalize_answer).to_numpy() == "yes"
    out = r[key + ["image_id"]].copy()
    out["item_key"] = r["item_key"].astype(str) if "item_key" in r.columns else ""
    out["gt_yes"] = gt.astype(int)
    out["pred_yes"] = pred.astype(int)
    out["outcome"] = np.select([gt & pred, ~gt & pred, ~gt & ~pred], ["TP", "FP", "TN"], "FN")
    out["fp"] = (~gt & pred).astype(int)
    out["error"] = (gt != pred).astype(int)
    out["p_yes"] = p
    out["top1"] = np.maximum(p, 1 - p)
    out["entropy"] = binary_entropy(p)
    out["gap"] = gap
    out["abs_gap"] = np.abs(gap)
    out["yes_no_mass"] = pd.to_numeric(r["yes_no_mass"], errors="coerce").to_numpy(float)
    out[list(ATTN_BIN_FEATURES)] = bin_layer_values(attn)
    out[list(LENS_BIN_FEATURES)] = bin_layer_values(lens)
    out[LENS_COMMIT] = lens_commit(lens, pred)
    feats = [*ANSWER_FEATURES, *ONEPASS_FEATURES]
    if not np.isfinite(out[feats].to_numpy(float)).all():
        raise ValueError("non-finite one-pass feature values (a row has a missing or non-finite number)")
    return out


def add_onepass_features(features: pd.DataFrame, onepass: pd.DataFrame) -> pd.DataFrame:
    """A build_features table with the 17 ONEPASS_FEATURES of `onepass` (onepass_features output) appended, joined on
    (split, question_id). Raises if a question has no one-pass row or the image_ids disagree."""
    key = list(KEY)
    one = onepass.astype({c: str for c in key})
    if one.duplicated(key).any():
        raise ValueError("one-pass features repeat a (split, question_id) key")
    clash = [f for f in ONEPASS_FEATURES if f in features.columns]
    if clash:
        raise ValueError(f"the features already have one-pass columns {clash}")
    left = features.astype({c: str for c in key})
    m = left.merge(one[key + ["image_id", *ONEPASS_FEATURES]].rename(columns={"image_id": "_onepass_image_id"}),
                   on=key, how="left", validate="one_to_one")
    missing = m["_onepass_image_id"].isna()
    if missing.any():
        ex = [f"{s}/{q}" for s, q in m.loc[missing, key].head(3).itertuples(index=False)]
        raise ValueError(f"{int(missing.sum())} questions have no one-pass row, e.g. {ex}")
    if "image_id" in m.columns:
        bad = m["image_id"].astype(str) != m["_onepass_image_id"].astype(str)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} questions have a different image_id in the one-pass rows")
    return m.drop(columns=["_onepass_image_id"])
