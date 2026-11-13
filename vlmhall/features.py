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

Labels (R3.4): ``fp`` = gt "no" answered "yes" (hallucination); ``error`` = any wrong answer (FP or FN).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from vlmhall.manifests import normalize_answer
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


def extra_passes(features: Sequence[str]) -> int:
    """Extra forward passes needed for a feature list: one per distinct counterfactual used."""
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
