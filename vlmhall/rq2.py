"""RQ2 analysis logic (SPEC R2.1-R2.5, S3, H7): pure pandas/numpy, no model, dataset or network.

Inputs are the rows written by scripts/run_rq2.py (one row per (benchmark, split, question_id, condition): the
rq2_unmasked row with the per-layer attention mass as JSON lists, then knockout_L{l:02d} rows with delta_logp_gt)
and a frozen manifest, joined on (split, question_id); the manifest supplies item_key.

- Groups (R2.4): TP / FP / TN / FN ("yes" = positive) from the model's own rq2_unmasked prediction vs gt (the
  original condition, eager attention); correct = TP + TN, incorrect (hallucinated or missed) = FP + FN. They are
  cross-checked against the RQ1 original-condition rows and the manifest's outcome_<model> column when available.
- Sign convention: delta_logp_gt = log p_2way(gt | image keys masked at layer l) - log p_2way(gt | unmasked), per
  question; drop = -mean(delta_logp_gt), positive when masking hurts the gt answer; the drop CI is the negated delta
  CI ([-delta_ci_hi, -delta_ci_lo]).
- CIs: 95% percentile bootstrap (vlmhall.stats, n_boot >= 1000, one seed), resampling whole item_key clusters
  (POPE asks each image's yes questions in every split, so pooled questions are not independent). Contrasts (FP vs
  TP primary, correct vs incorrect) resample the two groups independently (stats.unpaired_bootstrap_diff).
- Image-access band (R2.3): layers whose all-question drop CI excludes 0 and whose mean drop is at least 10% of
  the maximum mean drop over layers (no band when that maximum is not positive); reported as contiguous runs.
- Relative depth: 0-based layer l of an L-layer LLM covers [l/L, (l+1)/L); a run l_a..l_b covers [l_a/L, (l_b+1)/L).
  Cross-family consistency: the bands of at least 2 families overlap in relative depth (intersection of positive
  length; touching endpoints do not count). Fractions are exact (fractions.Fraction) before they are reported.
- R2.5: attention mass is descriptive; the knockout carries the causal claim (R2_5_STATEMENT goes into every summary).
- Missing keys or layers raise MissingDataError naming them, unless allow_partial (then the statistics use what is
  there, n per cell says how much, and the coverage report lists what is missing). Rows with non-finite numbers or a
  malformed attention list count as missing and are listed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vlmhall import stats
from vlmhall.manifests import normalize_answer, outcome_labels
from vlmhall.rq1 import OUTCOMES, group_masks

UNMASKED = "rq2_unmasked"  # = scripts/run_rq2.py UNMASKED
KNOCKOUT_PREFIX = "knockout_L"  # = scripts/run_rq2.py KNOCKOUT_PREFIX
ORIGINAL = "original"  # the RQ1 condition the unmasked RQ2 forward shows
KEY: tuple[str, str] = ("split", "question_id")
GROUPS: tuple[str, ...] = ("all", *OUTCOMES, "correct", "incorrect")
# (name, group_a, group_b, primary); diff = mean(group_a) - mean(group_b)
CONTRASTS: tuple[tuple[str, str, str, bool], ...] = (
    ("FP_vs_TP", "FP", "TP", True),
    ("correct_vs_incorrect", "correct", "incorrect", False),
)
DROP = "drop"
ATTN_IMAGE = "attn_image_mass"
BAND_FRACTION = 0.10
BAND_GROUP = "all"
RESAMPLING = "cluster:item_key"
DELTA_TOLERANCE = 1e-6  # |delta_logp_gt - (logp_gt - logp_gt of the unmasked row)| allowed (CSV floats round-trip)
MAX_LISTED = 20
MIN_CLUSTERS = 2  # fewer item_key clusters give a degenerate (point) bootstrap CI; flagged, rule unchanged
FAMILIES: dict[str, str] = {"qwen": "Qwen2.5-VL", "internvl": "InternVL3", "llava": "LLaVA-1.5"}
REQUIRED_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "condition", "layer", "n_layers", "gt_answer",
                                     "pred_answer", "yes_logit", "no_logit", "p_yes", "logp_gt", "delta_logp_gt",
                                     "attn_image_mass", "attn_text_mass", "model")
FINITE_COLUMNS: tuple[str, ...] = ("yes_logit", "no_logit", "p_yes", "logp_gt")

SIGN_CONVENTION = ("delta_logp_gt = log p_2way(gt | image-token keys masked at layer l) - log p_2way(gt | unmasked), "
                   "per question; drop = -mean(delta_logp_gt): positive when masking the image keys at layer l hurts "
                   "the gt answer; drop CI = [-delta_ci_hi, -delta_ci_lo]")
BAND_RULE = (f"image-access band (SPEC R2.3): the layers whose all-question ('{BAND_GROUP}') drop has a 95% cluster "
             f"bootstrap CI that excludes 0 and whose mean drop is >= {BAND_FRACTION:g} x the maximum mean drop over "
             "the model's layers; no band when that maximum is not positive; reported as contiguous runs of layers")
RELATIVE_DEPTH = ("0-based layer l of an L-layer LLM decoder covers relative depth [l/L, (l+1)/L); a run of layers "
                  "l_a..l_b covers [l_a/L, (l_b+1)/L)")
CROSS_FAMILY_RULE = ("consistent = the image-access bands of at least 2 model families overlap in relative depth: "
                     "some pair of families whose band intervals (" + RELATIVE_DEPTH + "; a family's band is the "
                     "union of its models' bands) intersect with positive length (touching endpoints do not count). "
                     "null when fewer than 2 families were analysed")
R2_5_STATEMENT = ("SPEC R2.5: the per-layer attention mass (R2.1) is descriptive: it shows where the answer position "
                  "attends, not whether the answer uses it. The knockout (R2.2) carries the causal claim: the drop in "
                  "log p(gt) when the image-token keys are masked at one layer.")
GROUP_DEFINITIONS = ("TP / FP / TN / FN from the model's own rq2_unmasked prediction vs gt ('yes' = positive); "
                     "correct = TP + TN; incorrect = FP + FN (FP = hallucinated object); all = every analysed question")


class MissingDataError(ValueError):
    """Expected keys or knockout layers are missing from the rows (the message names them)."""


# --------------------------------------------------------------------------- conditions and cells

def knockout_condition(layer: int) -> str:
    """knockout_L00, knockout_L01, ... for a 0-based layer."""
    if isinstance(layer, bool) or int(layer) != layer or layer < 0:
        raise ValueError(f"layer must be a non-negative integer, got {layer!r}")
    return f"{KNOCKOUT_PREFIX}{int(layer):02d}"


def condition_layer(condition: str) -> int | None:
    """The knocked-out layer of a knockout_L.. condition, None for rq2_unmasked; ValueError for anything else."""
    if condition == UNMASKED:
        return None
    digits = condition[len(KNOCKOUT_PREFIX):] if condition.startswith(KNOCKOUT_PREFIX) else ""
    if digits.isascii() and digits.isdigit() and knockout_condition(int(digits)) == condition:
        return int(digits)
    raise ValueError(f"not an RQ2 condition: {condition!r} (expected {UNMASKED} or {KNOCKOUT_PREFIX}<layer:02d>)")


def parse_layer_list(cell: Any, n_layers: int) -> np.ndarray | None:
    """A JSON per-layer list cell as a float array of length n_layers; None if empty, malformed or non-finite."""
    try:
        values = json.loads(str(cell))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(values, list) or len(values) != n_layers:
        return None
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or not np.isfinite(arr).all():
        return None
    return arr


def _keys(df: pd.DataFrame, limit: int = MAX_LISTED) -> list[str]:
    return [f"{s}/{q}" for s, q in zip(df["split"].head(limit), df["question_id"].head(limit), strict=True)]


# --------------------------------------------------------------------------- loading and coverage

@dataclass
class RQ2Data:
    """questions: one row per analysed key (valid rq2_unmasked row), manifest order, with outcome; image_mass /
    text_mass: (n_questions, n_layers) in the same order; knockout: one row per valid (key, layer) knockout row."""
    questions: pd.DataFrame
    image_mass: np.ndarray
    text_mass: np.ndarray
    knockout: pd.DataFrame
    n_layers: int
    model: str
    partial: bool
    coverage: dict[str, Any] = field(default_factory=dict)


def _classify(conditions: pd.Series) -> tuple[list[str], list[int | None]]:
    kinds: list[str] = []
    layers: list[int | None] = []
    for c in conditions:
        try:
            layer = condition_layer(str(c))
        except ValueError:
            kinds.append("other")
            layers.append(None)
            continue
        kinds.append("unmasked" if layer is None else "knockout")
        layers.append(layer)
    return kinds, layers


def _n_layers(sel: pd.DataFrame) -> int:
    values = pd.to_numeric(sel["n_layers"], errors="coerce")
    uniq = sorted(set(values.dropna().tolist()))
    if values.isna().any() or len(uniq) != 1 or int(uniq[0]) != uniq[0] or uniq[0] < 1:
        raise ValueError(f"rows must carry one positive integer n_layers; got {sorted(set(sel['n_layers']))[:5]}")
    return int(uniq[0])


def prepare(rows: pd.DataFrame, manifest: pd.DataFrame, *, allow_partial: bool = False, limit: int | None = None,
            outcome_column: str | None = None) -> RQ2Data:
    """Select the manifest's keys from RQ2 `rows`, check them, label outcomes and collect the per-layer values.

    limit: only the first `limit` manifest keys (manifest order) are expected. Rows outside the selection are ignored
    (counted). outcome_column: the manifest's outcome_<model> column, cross-checked when present (never used to group).
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
    if missing_cols:
        raise ValueError(f"rows lack column(s) {missing_cols}")
    for c in ("benchmark", *KEY, "item_key", "answer"):
        if c not in manifest.columns:
            raise ValueError(f"manifest lacks column {c!r}")
    has_oc = outcome_column is not None and outcome_column in manifest.columns
    cols = ["benchmark", *KEY, "item_key", "answer", *([outcome_column] if has_oc else [])]
    expected = manifest[cols].astype(str)
    if limit is not None:
        expected = expected.head(limit)
    expected = expected.reset_index(drop=True)
    n_expected = len(expected)
    if n_expected == 0:
        raise ValueError("the manifest selection is empty")
    if expected.duplicated(list(KEY)).any():
        raise ValueError("the manifest repeats a (split, question_id) key")

    r = rows.copy()
    for c in ("benchmark", *KEY, "condition", "gt_answer", "pred_answer", "model"):
        r[c] = r[c].astype(str)
    r = r.rename(columns={"item_key": "row_item_key", "benchmark": "row_benchmark"})
    if has_oc and outcome_column in r.columns:
        r = r.drop(columns=[outcome_column])
    sel = r.merge(expected, on=list(KEY), how="inner")
    n_outside = int(len(r) - len(sel))
    bad = sel["row_benchmark"] != sel["benchmark"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have a benchmark other than the manifest's, e.g. "
                         f"{_keys(sel[bad], 5)}")
    bad = sel["gt_answer"].map(normalize_answer) != sel["answer"].map(normalize_answer)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have gt_answer != the manifest answer, e.g. {_keys(sel[bad], 5)}")
    if "row_item_key" in sel.columns:
        rk = sel["row_item_key"].astype(str)
        bad = (rk != "") & (rk != sel["item_key"])
        if bad.any():
            raise ValueError(f"{int(bad.sum())} row(s) have an item_key other than the manifest's, e.g. "
                             f"{_keys(sel[bad], 5)}")
    models = sorted(set(sel["model"]))
    if len(models) > 1:
        raise ValueError(f"rows hold more than one model: {models}")
    model = models[0] if models else ""

    kinds, layers = _classify(sel["condition"])
    sel["kind"] = kinds
    sel["ko_layer"] = pd.array(layers, dtype="Int64")
    ignored = sel[sel["kind"] == "other"]
    sel = sel[sel["kind"] != "other"].copy()
    if sel.empty:
        raise MissingDataError(f"no {UNMASKED} or {KNOCKOUT_PREFIX}.. rows for the {n_expected} manifest keys")
    dup = sel.duplicated([*KEY, "condition"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows repeat a (split, question_id, condition) key, e.g. "
                         f"{_keys(sel[dup], 5)}")
    n_layers = _n_layers(sel)
    is_u = (sel["kind"] == "unmasked").to_numpy()
    ko = sel.loc[~is_u]
    layer_col = pd.to_numeric(ko["layer"], errors="coerce")
    bad = layer_col.isna().to_numpy() | (layer_col.to_numpy() != ko["ko_layer"].to_numpy(dtype=float))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} knockout row(s) have a layer column that does not match the condition, "
                         f"e.g. {_keys(ko[bad], 5)}")
    bad = (ko["ko_layer"].to_numpy(dtype=int) >= n_layers)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} knockout row(s) have a layer >= n_layers = {n_layers}")

    num = sel[list(FINITE_COLUMNS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(num).all(axis=1)
    pred_ok = sel["pred_answer"].map(normalize_answer).isin(("yes", "no")).to_numpy()
    delta = pd.to_numeric(sel["delta_logp_gt"], errors="coerce").to_numpy(dtype=float)
    image = [parse_layer_list(c, n_layers) if u else None for c, u in zip(sel["attn_image_mass"], is_u, strict=True)]
    text = [parse_layer_list(c, n_layers) if u else None for c, u in zip(sel["attn_text_mass"], is_u, strict=True)]
    mass_ok = np.array([i is not None and t is not None for i, t in zip(image, text, strict=True)])
    valid = finite & pred_ok & np.where(is_u, mass_ok, np.isfinite(delta))
    sel["logp_gt"] = num[:, FINITE_COLUMNS.index("logp_gt")]
    sel["p_yes"] = num[:, FINITE_COLUMNS.index("p_yes")]
    sel["delta_logp_gt"] = delta
    sel["pred_answer"] = sel["pred_answer"].map(normalize_answer)
    nan_rows = sel[~valid]

    u = sel[is_u & valid]
    masses = {(s, q): (image[i], text[i]) for i, (s, q, ok) in
              enumerate(zip(sel["split"], sel["question_id"], is_u & valid, strict=True)) if ok}
    questions = expected.merge(u[[*KEY, "pred_answer", "p_yes", "logp_gt"]], on=list(KEY), how="inner")
    questions["outcome"] = outcome_labels(questions["answer"], questions["pred_answer"]) if len(questions) else []
    questions["correct"] = questions["outcome"].isin(("TP", "TN"))
    questions = questions.drop(columns=["benchmark"]).reset_index(drop=True)
    keys_q = list(zip(questions["split"], questions["question_id"], strict=True))
    shape = (len(questions), n_layers)
    image_mass = np.stack([masses[k][0] for k in keys_q]) if keys_q else np.empty(shape)
    text_mass = np.stack([masses[k][1] for k in keys_q]) if keys_q else np.empty(shape)

    k = sel[~is_u & valid][[*KEY, "ko_layer", "logp_gt", "delta_logp_gt"]]
    k = k.merge(questions[[*KEY, "item_key", "outcome", "correct", "logp_gt"]].rename(
        columns={"logp_gt": "logp_gt_unmasked"}), on=list(KEY), how="left", indicator=True)
    orphans = k[k["_merge"] != "both"]
    k = k[k["_merge"] == "both"].copy()
    err = np.abs(k["delta_logp_gt"].to_numpy(float) - (k["logp_gt"].to_numpy(float)
                                                        - k["logp_gt_unmasked"].to_numpy(float)))
    delta_max_err = float(err.max()) if len(err) else None
    if len(err) and delta_max_err > DELTA_TOLERANCE:
        bad_k = k[err > DELTA_TOLERANCE]
        raise ValueError(f"{len(bad_k)} knockout row(s) have delta_logp_gt != logp_gt - the {UNMASKED} logp_gt "
                         f"(max |diff| {delta_max_err:.3g} > {DELTA_TOLERANCE:g}), e.g. {_keys(bad_k, 5)}")
    order = {key: i for i, key in enumerate(keys_q)}
    k["_order"] = [order[key] for key in zip(k["split"], k["question_id"], strict=True)]
    knockout = (k.sort_values(["ko_layer", "_order"], kind="stable")
                .rename(columns={"ko_layer": "layer"})
                [[*KEY, "item_key", "outcome", "correct", "layer", "delta_logp_gt"]].reset_index(drop=True))
    knockout["layer"] = knockout["layer"].astype(int)

    expected_keys = list(zip(expected["split"], expected["question_id"], strict=True))
    unmasked_present = set(zip(sel.loc[is_u, "split"], sel.loc[is_u, "question_id"], strict=True))
    missing_unmasked = [f"{s}/{q}" for s, q in expected_keys if (s, q) not in unmasked_present]
    invalid_unmasked = [f"{s}/{q}" for s, q in expected_keys if (s, q) in unmasked_present and (s, q) not in order]
    ko_keys = {(s, q, int(lay)) for s, q, lay in knockout[[*KEY, "layer"]].itertuples(index=False)}
    per_layer = {}
    for layer in range(n_layers):
        miss = [f"{s}/{q}" for s, q in expected_keys if (s, q, layer) not in ko_keys]
        per_layer[knockout_condition(layer)] = {"n_present": n_expected - len(miss), "n_missing": len(miss),
                                                "missing_examples": miss[:MAX_LISTED]}
    complete = [(s, q) for s, q in expected_keys if (s, q) in order
                and all((s, q, layer) in ko_keys for layer in range(n_layers))]
    partial = len(complete) < n_expected
    if partial and not allow_partial:
        parts = [f"{n_expected - len(complete)} of {n_expected} manifest keys lack a valid {UNMASKED} row or one of "
                 f"the {n_layers} knockout rows"]
        if missing_unmasked:
            parts.append(f"no {UNMASKED} row: {len(missing_unmasked)}, e.g. {missing_unmasked[:5]}")
        if invalid_unmasked:
            parts.append(f"invalid {UNMASKED} row: {len(invalid_unmasked)}, e.g. {invalid_unmasked[:5]}")
        short = {c: v["n_missing"] for c, v in per_layer.items() if v["n_missing"]}
        if short:
            parts.append(f"knockout rows missing per layer: {dict(list(short.items())[:5])}")
        raise MissingDataError("missing RQ2 data (pass --allow-partial to analyse what is there, flagged as "
                               "partial): " + "; ".join(parts))
    if questions.empty:
        raise MissingDataError(f"no valid {UNMASKED} rows for the manifest keys; outcome labels need them")

    mass_err = float(np.abs(image_mass + text_mass - 1.0).max()) if image_mass.size else None
    coverage: dict[str, Any] = {
        "n_expected_keys": n_expected,
        "n_keys_analysed": int(len(questions)),
        "n_keys_complete": len(complete),
        "n_layers": n_layers,
        "n_knockout_rows_analysed": int(len(knockout)),
        "missing_unmasked": {"n": len(missing_unmasked), "examples": missing_unmasked[:MAX_LISTED]},
        "invalid_unmasked": {"n": len(invalid_unmasked), "examples": invalid_unmasked[:MAX_LISTED]},
        "per_knockout_layer": per_layer,
        "nan_rows": {"n": int(len(nan_rows)),
                     "rows": [f"{s}/{q}/{c}" for s, q, c in nan_rows[[*KEY, "condition"]]
                              .head(MAX_LISTED).itertuples(index=False)]},
        "orphan_knockout_rows": {"n": int(len(orphans)), "rows": _keys(orphans)},
        "ignored_conditions": {str(c): int(v) for c, v in ignored["condition"].value_counts().sort_index().items()},
        "n_rows_outside_manifest_selection": n_outside,
        "delta_check": {"max_abs_err": delta_max_err, "tolerance": DELTA_TOLERANCE,
                        "rule": f"delta_logp_gt == logp_gt - logp_gt of the question's {UNMASKED} row"},
        "attention_mass_sum_max_abs_err": mass_err,
    }
    if has_oc:
        coverage["manifest_outcome_check"] = crosscheck_outcomes(
            questions, questions[[*KEY, outcome_column]].rename(columns={outcome_column: "outcome"}),
            f"manifest {outcome_column}")
    return RQ2Data(questions=questions, image_mass=image_mass, text_mass=text_mass, knockout=knockout,
                   n_layers=n_layers, model=model, partial=partial, coverage=coverage)


# --------------------------------------------------------------------------- outcome cross-checks

def rq1_outcomes(rq1_rows: pd.DataFrame, model_id: str, condition: str = ORIGINAL) -> pd.DataFrame:
    """(split, question_id, outcome) of `model_id`'s valid `condition` rows in an RQ1 rows table."""
    need = ["split", "question_id", "condition", "gt_answer", "pred_answer", "model"]
    missing = [c for c in need if c not in rq1_rows.columns]
    if missing:
        raise ValueError(f"RQ1 rows lack column(s) {missing}")
    d = rq1_rows[(rq1_rows["condition"].astype(str) == condition) & (rq1_rows["model"].astype(str) == model_id)]
    gt, pred = d["gt_answer"].map(normalize_answer), d["pred_answer"].map(normalize_answer)
    ok = gt.isin(("yes", "no")) & pred.isin(("yes", "no"))
    d = d[ok]
    return pd.DataFrame({"split": d["split"].astype(str).to_numpy(), "question_id": d["question_id"].astype(str)
                         .to_numpy(), "outcome": outcome_labels(gt[ok], pred[ok]) if len(d) else []})


def crosscheck_outcomes(questions: pd.DataFrame, other: pd.DataFrame, source: str) -> dict[str, Any]:
    """Agreement of the RQ2 outcomes with `other` (split, question_id, outcome; empty outcome = not available)."""
    o = other[[*KEY, "outcome"]].astype(str)
    o = o[o["outcome"] != ""].drop_duplicates(list(KEY), keep="last")
    m = questions[[*KEY, "outcome"]].merge(o, on=list(KEY), how="inner", suffixes=("", "_other"))
    dis = m[m["outcome"] != m["outcome_other"]]
    return {"source": source, "n_questions": int(len(questions)), "n_compared": int(len(m)),
            "n_agree": int(len(m) - len(dis)), "n_disagree": int(len(dis)),
            "n_not_available": int(len(questions) - len(m)),
            "disagreements": [{"key": f"{s}/{q}", "rq2": a, "other": b} for s, q, a, b in
                              dis[[*KEY, "outcome", "outcome_other"]].head(MAX_LISTED).itertuples(index=False)]}


def outcome_counts(questions: pd.DataFrame) -> dict[str, int]:
    """n and the size of every group in GROUPS among the analysed questions."""
    masks = group_masks(questions["outcome"].to_numpy(dtype=str))
    return {"n": int(len(questions)), **{g: int(masks[g].sum()) for g in GROUPS if g != "all"}}


# --------------------------------------------------------------------------- per-layer statistics

def relative_interval(start: int, end: int, n_layers: int) -> tuple[Fraction, Fraction]:
    """Relative depth [start/L, (end + 1)/L) of the layer run start..end (0-based, inclusive) of an L-layer LLM."""
    if not 0 <= start <= end < n_layers:
        raise ValueError(f"need 0 <= start <= end < n_layers, got {start}, {end}, {n_layers}")
    return Fraction(start, n_layers), Fraction(end + 1, n_layers)


def _depth(layer: int, n_layers: int) -> dict[str, float]:
    a, b = relative_interval(layer, layer, n_layers)
    return {"rel_depth_start": float(a), "rel_depth_end": float(b)}


def _clusters(df: pd.DataFrame) -> np.ndarray:
    return df["item_key"].to_numpy().astype(str)


def _pos(x: float) -> float:
    return x + 0.0  # -0.0 -> 0.0 (a negated zero estimate)


CURVE_COLUMNS = ["layer", "rel_depth_start", "rel_depth_end", "group", "mean_delta", "delta_ci_lo", "delta_ci_hi",
                 DROP, "drop_ci_lo", "drop_ci_hi", "n", "n_clusters", "n_fp", "resampling", "n_boot", "seed"]


def knockout_curves(data: RQ2Data, n_boot: int = stats.N_BOOT, seed: int = 0,
                    allow_small: bool = False) -> pd.DataFrame:
    """Per layer x group: mean delta_logp_gt and the drop (= -mean) with 95% item_key cluster bootstrap CIs."""
    recs = []
    for layer in range(data.n_layers):
        d = data.knockout[data.knockout["layer"] == layer]
        masks = group_masks(d["outcome"].to_numpy(dtype=str))
        n_fp = int(masks["FP"].sum())
        x, g = d["delta_logp_gt"].to_numpy(float), _clusters(d)
        for grp in GROUPS:
            m = masks[grp]
            res = stats.bootstrap_ci(x[m], n_boot=n_boot, seed=seed, groups=g[m], allow_small=allow_small)
            est, (lo, hi) = res["estimate"], res["ci95"]
            recs.append({"layer": layer, **_depth(layer, data.n_layers), "group": grp, "mean_delta": est,
                         "delta_ci_lo": lo, "delta_ci_hi": hi, DROP: _pos(-est), "drop_ci_lo": _pos(-hi),
                         "drop_ci_hi": _pos(-lo), "n": res["n"], "n_clusters": res["n_groups"], "n_fp": n_fp,
                         "resampling": RESAMPLING, "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(recs, columns=CURVE_COLUMNS)


ATTENTION_COLUMNS = ["layer", "rel_depth_start", "rel_depth_end", "group", "metric", "estimate", "ci_lo", "ci_hi",
                     "n", "n_clusters", "n_fp", "resampling", "n_boot", "seed"]


def attention_curves(data: RQ2Data, n_boot: int = stats.N_BOOT, seed: int = 0,
                     allow_small: bool = False) -> pd.DataFrame:
    """Per layer x group: mean attention mass from the answer position to the image tokens, 95% cluster CI."""
    q = data.questions
    masks = group_masks(q["outcome"].to_numpy(dtype=str))
    n_fp = int(masks["FP"].sum())
    g = _clusters(q)
    recs = []
    for layer in range(data.n_layers):
        x = data.image_mass[:, layer]
        for grp in GROUPS:
            m = masks[grp]
            res = stats.bootstrap_ci(x[m], n_boot=n_boot, seed=seed, groups=g[m], allow_small=allow_small)
            recs.append({"layer": layer, **_depth(layer, data.n_layers), "group": grp, "metric": ATTN_IMAGE,
                         "estimate": res["estimate"], "ci_lo": res["ci95"][0], "ci_hi": res["ci95"][1],
                         "n": res["n"], "n_clusters": res["n_groups"], "n_fp": n_fp, "resampling": RESAMPLING,
                         "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(recs, columns=ATTENTION_COLUMNS)


CONTRAST_COLUMNS = ["layer", "rel_depth_start", "rel_depth_end", "metric", "contrast", "primary", "group_a",
                    "group_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "n_a", "n_b", "n_clusters_a",
                    "n_clusters_b", "n_clusters_shared", "n_fp", "resampling", "n_boot", "seed"]


def layer_contrasts(data: RQ2Data, n_boot: int = stats.N_BOOT, seed: int = 0,
                    allow_small: bool = False) -> pd.DataFrame:
    """Per layer: FP vs TP (primary) and correct vs incorrect on the drop and on the image attention mass.

    diff = mean(group_a) - mean(group_b); for the drop, positive = masking hurts group_a's gt answer more. Unpaired
    bootstrap 95% CI, item_key clusters resampled within each group.
    """
    q = data.questions
    recs = []
    for layer in range(data.n_layers):
        d = data.knockout[data.knockout["layer"] == layer]
        for metric, outcome, x, g in ((DROP, d["outcome"], -d["delta_logp_gt"].to_numpy(float), _clusters(d)),
                                      (ATTN_IMAGE, q["outcome"], data.image_mass[:, layer], _clusters(q))):
            masks = group_masks(outcome.to_numpy(dtype=str))
            n_fp = int(masks["FP"].sum())
            for name, ga, gb, primary in CONTRASTS:
                ma, mb = masks[ga], masks[gb]
                res = stats.unpaired_bootstrap_diff(x[ma], x[mb], n_boot=n_boot, seed=seed, groups_a=g[ma],
                                                    groups_b=g[mb], allow_small=allow_small)
                recs.append({"layer": layer, **_depth(layer, data.n_layers), "metric": metric, "contrast": name,
                             "primary": primary, "group_a": ga, "group_b": gb, "mean_a": res["estimate_a"],
                             "mean_b": res["estimate_b"], "diff": res["diff"], "ci_lo": res["ci95"][0],
                             "ci_hi": res["ci95"][1], "n_a": res["n_a"], "n_b": res["n_b"],
                             "n_clusters_a": res["n_groups_a"], "n_clusters_b": res["n_groups_b"],
                             "n_clusters_shared": res["n_groups_shared"], "n_fp": n_fp, "resampling": RESAMPLING,
                             "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(recs, columns=CONTRAST_COLUMNS)


# --------------------------------------------------------------------------- R2.3 band

def contiguous_runs(layers: Sequence[int]) -> list[tuple[int, int]]:
    """Sorted distinct layers as inclusive (start, end) runs of consecutive layers: [1, 2, 5] -> [(1, 2), (5, 5)]."""
    runs: list[tuple[int, int]] = []
    for layer in sorted({int(v) for v in layers}):
        if runs and layer == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], layer)
        else:
            runs.append((layer, layer))
    return runs


def image_access_band(layers: ArrayLike, drop: ArrayLike, drop_ci_lo: ArrayLike, drop_ci_hi: ArrayLike,
                      n_layers: int, fraction: float = BAND_FRACTION) -> dict[str, Any]:
    """R2.3 band from one curve (one value per layer): CI excludes 0 and drop >= fraction x the maximum mean drop.

    Layers with a non-finite drop or CI (no rows) are never in the band. No band when the maximum finite mean drop is
    not positive (then every layer's flag at_least_fraction_of_max is False).
    """
    lay = np.asarray(layers, dtype=int)
    d, lo, hi = (np.asarray(v, dtype=float) for v in (drop, drop_ci_lo, drop_ci_hi))
    if not (len(lay) == len(d) == len(lo) == len(hi)):
        raise ValueError("layers, drop and CI arrays differ in length")
    if len(set(lay.tolist())) != len(lay) or (len(lay) and (lay.min() < 0 or lay.max() >= n_layers)):
        raise ValueError(f"layers must be distinct and in [0, {n_layers})")
    ok = np.isfinite(d) & np.isfinite(lo) & np.isfinite(hi)
    excludes0 = ok & ((lo > 0) | (hi < 0))
    out: dict[str, Any] = {"rule": BAND_RULE, "fraction": fraction, "n_layers": int(n_layers), "max_drop": None,
                           "peak_layer": None, "threshold": None, "layers": [], "runs": [], "relative_runs": [],
                           "reason": None}
    if not ok.any():
        out["reason"] = "no layer has a finite drop and CI"
        above = np.zeros(len(lay), dtype=bool)
    else:
        i_max = int(np.flatnonzero(ok)[np.argmax(d[ok])])
        max_drop = float(d[i_max])
        threshold = fraction * max_drop
        out.update(max_drop=max_drop, peak_layer=int(lay[i_max]), threshold=threshold)
        if max_drop > 0:
            above = ok & (d >= threshold)
        else:
            above = np.zeros(len(lay), dtype=bool)
            out["reason"] = "no layer has a positive mean drop"
    in_band = excludes0 & above
    band_layers = sorted(int(v) for v in lay[in_band])
    runs = contiguous_runs(band_layers)
    out["layers"] = band_layers
    out["runs"] = [[a, b] for a, b in runs]
    out["relative_runs"] = [[float(x) for x in relative_interval(a, b, n_layers)] for a, b in runs]
    if not band_layers and out["reason"] is None:
        out["reason"] = "no layer meets both conditions"
    order = np.argsort(lay, kind="stable")
    out["per_layer"] = [{"layer": int(lay[i]), DROP: float(d[i]), "drop_ci_lo": float(lo[i]),
                         "drop_ci_hi": float(hi[i]), "ci_excludes_0": bool(excludes0[i]),
                         "at_least_fraction_of_max": bool(above[i]), "in_band": bool(in_band[i])} for i in order]
    return out


def band_from_curves(curves: pd.DataFrame, n_layers: int, group: str = BAND_GROUP,
                     fraction: float = BAND_FRACTION) -> dict[str, Any]:
    """image_access_band on one group's rows of knockout_curves, with n per layer next to the flags."""
    c = curves[curves["group"] == group].sort_values("layer")
    band = image_access_band(c["layer"], c[DROP], c["drop_ci_lo"], c["drop_ci_hi"], n_layers, fraction)
    n_by_layer = dict(zip(c["layer"].astype(int), c["n"].astype(int), strict=True))
    fp_by_layer = dict(zip(c["layer"].astype(int), c["n_fp"].astype(int), strict=True))
    cl_by_layer = dict(zip(c["layer"].astype(int), c["n_clusters"].astype(int), strict=True))
    for rec in band["per_layer"]:
        rec["n"] = n_by_layer[rec["layer"]]
        rec["n_clusters"] = cl_by_layer[rec["layer"]]
        rec["n_fp"] = fp_by_layer[rec["layer"]]
    band["group"] = group
    band["n_min"] = int(c["n"].min()) if len(c) else 0
    band["n_max"] = int(c["n"].max()) if len(c) else 0
    band["n_clusters_min"] = int(c["n_clusters"].min()) if len(c) else 0
    band["warning"] = (f"some layer has fewer than {MIN_CLUSTERS} item_key clusters: its bootstrap CI is degenerate "
                       "(a point), so 'CI excludes 0' carries no evidence there" if band["n_clusters_min"] <
                       MIN_CLUSTERS else None)
    return band


def band_text(model: str, band: Mapping[str, Any], n_questions: int) -> str:
    """One-sentence band summary from the computed band, followed by the R2.5 statement."""
    if band["runs"]:
        parts = [f"layers {a}-{b} (relative depth {x:.3f}-{y:.3f})" if a != b else
                 f"layer {a} (relative depth {x:.3f}-{y:.3f})"
                 for (a, b), (x, y) in zip(band["runs"], band["relative_runs"], strict=True)]
        what = "image-access band " + ", ".join(parts)
    else:
        what = f"no image-access band ({band['reason']})"
    return (f"{model}: {what} of {band['n_layers']} LLM layers, from the all-question knockout drop "
            f"(n = {n_questions} questions). {R2_5_STATEMENT}")


# --------------------------------------------------------------------------- cross-family consistency

Interval = tuple[Fraction, Fraction]


def _union(intervals: Sequence[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _intersect(x: Sequence[Interval], y: Sequence[Interval]) -> list[Interval]:
    out = []
    for a1, b1 in x:
        for a2, b2 in y:
            a, b = max(a1, a2), min(b1, b2)
            if a < b:
                out.append((a, b))
    return _union(out)


def cross_family_consistency(bands: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """CROSS_FAMILY_RULE over per-model bands: model -> {"family", "n_layers", "runs": [[start, end], ...]}.

    Returns the families' relative-depth bands, every pair's overlap, the regions where >= 2 families' bands overlap
    and `consistent` (None with a reason when fewer than 2 families were analysed).
    """
    fam_intervals: dict[str, list[Interval]] = {}
    fam_models: dict[str, list[str]] = {}
    for model, b in bands.items():
        fam = str(b["family"])
        fam_models.setdefault(fam, []).append(model)
        ivs = fam_intervals.setdefault(fam, [])
        for start, end in b["runs"]:
            ivs.append(relative_interval(int(start), int(end), int(b["n_layers"])))
    fams = list(fam_intervals)
    unions = {f: _union(fam_intervals[f]) for f in fams}
    pairs = []
    for i, fa in enumerate(fams):
        for fb in fams[i + 1:]:
            inter = _intersect(unions[fa], unions[fb])
            length = sum((b - a for a, b in inter), Fraction(0))
            pairs.append({"families": [fa, fb], "overlap": [[float(a), float(b)] for a, b in inter],
                          "overlap_length": float(length), "overlaps": length > 0})
    points = sorted({p for ivs in unions.values() for iv in ivs for p in iv})
    regions: list[dict[str, Any]] = []
    for p, q in zip(points[:-1], points[1:], strict=True):
        cover = [f for f in fams if any(a <= p and q <= b for a, b in unions[f])]
        if len(cover) < 2:
            continue
        if regions and regions[-1]["_end"] == p and regions[-1]["families"] == cover:
            regions[-1]["_end"] = q
        else:
            regions.append({"_start": p, "_end": q, "families": cover})
    n_with_band = sum(bool(unions[f]) for f in fams)
    if len(fams) < 2:
        consistent, reason = None, f"fewer than 2 families analysed ({len(fams)})"
    else:
        consistent = any(p["overlaps"] for p in pairs)
        reason = None if consistent else (
            "fewer than 2 families have a band" if n_with_band < 2 else "no two families' bands overlap")
    return {"rule": CROSS_FAMILY_RULE, "relative_depth": RELATIVE_DEPTH, "n_families_analysed": len(fams),
            "n_families_with_band": n_with_band,
            "families": {f: {"models": fam_models[f], "relative_bands": [[float(a), float(b)] for a, b in unions[f]]}
                         for f in fams},
            "pairs": pairs,
            "overlap_regions": [{"relative_depth": [float(r["_start"]), float(r["_end"])], "families": r["families"]}
                                for r in regions],
            "consistent": consistent, "reason": reason}


def cross_family_text(result: Mapping[str, Any]) -> str:
    """One sentence on the cross-family result, its rule and the R2.5 statement."""
    c = result["consistent"]
    verdict = ("undetermined" if c is None else "consistent" if c else "not consistent")
    regions = "; ".join(f"{', '.join(r['families'])} overlap at relative depth {r['relative_depth'][0]:.3f}-"
                        f"{r['relative_depth'][1]:.3f}" for r in result["overlap_regions"])
    why = f" ({result['reason']})" if result["reason"] else ""
    return (f"Image-access band across families: {verdict}{why}"
            f"{'; ' + regions if regions else ''}. Rule: {result['rule']}. {R2_5_STATEMENT}")

