"""Tests for vlmhall.rq1 (SPEC R1.2-R1.5, S2, S3) on tiny synthetic rows and manifests (no model, no download).

make_manifest / make_rows are also used by tests/test_analyze_rq1.py.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from vlmhall import rq1, stats
from vlmhall.manifests import make_item_key

SPLITS = ("adversarial", "popular", "random")
MODEL_ID = "Fake/VLM-1B"
# The rows.csv columns that scripts/run_pope.py writes (benchmark + smoke_test.CSV_COLUMNS).
ROW_COLUMNS = ("benchmark", "question_id", "image_id", "split", "condition", "question", "gt_answer", "pred_answer",
               "yes_logit", "no_logit", "p_yes", "correct", "model", "prompt_template", "dtype", "runtime_s",
               "yes_no_mass", "top_token", "n_visual_tokens", "greedy_text")
# Counterfactual gap shift by original outcome: FP questions lose much more of their "yes" than TP questions.
SHIFT = {"TP": -0.5, "FP": -3.0, "TN": 0.5, "FN": 1.0}


def make_manifest(n_yes: int = 8, n_no: int = 8, splits: Sequence[str] = SPLITS) -> pd.DataFrame:
    """POPE-like manifest: the same n_yes yes questions in every split (shared item_key), n_no no questions each."""
    recs = []
    for s in splits:
        qid = 0
        for i in range(n_yes):
            qid += 1
            recs.append(("pope", s, str(qid), f"img{i}", f"Is there a dog{i} in the image?", "yes"))
        for j in range(n_no):
            qid += 1
            recs.append(("pope", s, str(qid), f"img{j}", f"Is there a {s}cat{j} in the image?", "no"))
    df = pd.DataFrame(recs, columns=["benchmark", "split", "question_id", "image_id", "question", "answer"])
    df["item_key"] = [make_item_key(i, q) for i, q in zip(df["image_id"], df["question"], strict=True)]
    df["row_index"] = np.arange(len(df))
    return df[["benchmark", "split", "question_id", "image_id", "question", "answer", "item_key", "row_index"]]


def original_gap(answer: str, item_key: str, split: str, qid: str) -> float:
    """Deterministic original yes-no gap: yes questions keyed by item_key (same in every split), so some yes
    questions are FN; a few no questions per split are FP."""
    h = sum(map(ord, item_key)) if answer == "yes" else sum(map(ord, f"{split}{qid}"))
    if answer == "yes":
        return -1.5 if h % 4 == 0 else 2.0 + (h % 5) / 5
    return 1.0 + (h % 3) / 3 if h % 3 == 0 else -2.0 - (h % 7) / 7


def _row(m: pd.Series, condition: str, gap: float) -> dict:
    y, n = gap / 2, -gap / 2
    p = 1.0 / (1.0 + math.exp(-gap))
    pred = "yes" if p > 0.5 else "no"
    return {"benchmark": m["benchmark"], "question_id": m["question_id"], "image_id": m["image_id"],
            "split": m["split"], "condition": condition, "question": m["question"], "gt_answer": m["answer"],
            "pred_answer": pred, "yes_logit": y, "no_logit": n, "p_yes": p, "correct": int(pred == m["answer"]),
            "model": MODEL_ID, "prompt_template": "Q", "dtype": "float32", "runtime_s": 0.01, "yes_no_mass": 0.9,
            "top_token": "Yes" if pred == "yes" else "No", "n_visual_tokens": 0 if condition == "no_image" else 256,
            "greedy_text": ""}


def make_rows(manifest: pd.DataFrame, conditions: Sequence[str] = rq1.RQ1_CONDITIONS, seed: int = 0,
              shift: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per (key, condition); counterfactual gap = original gap + SHIFT[outcome] + small seeded noise."""
    shift = SHIFT if shift is None else shift
    rng = np.random.default_rng(seed)
    recs = []
    for _, m in manifest.iterrows():
        g0 = original_gap(m["answer"], m["item_key"], m["split"], m["question_id"])
        pred0 = "yes" if g0 > 0 else "no"
        outcome = {("yes", "yes"): "TP", ("no", "yes"): "FP", ("no", "no"): "TN", ("yes", "no"): "FN"}[
            (m["answer"], pred0)]
        for c in conditions:
            gap = g0 if c == rq1.ORIGINAL else g0 + shift[outcome] + 0.1 * rng.normal()
            recs.append(_row(m, c, gap))
    return pd.DataFrame(recs, columns=list(ROW_COLUMNS))


def as_csv_strings(df: pd.DataFrame) -> pd.DataFrame:
    """What vlmhall.io.read_results returns: every value a string."""
    return df.astype(str)


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return make_manifest()


@pytest.fixture(scope="module")
def rows(manifest: pd.DataFrame) -> pd.DataFrame:
    return as_csv_strings(make_rows(manifest))


@pytest.fixture(scope="module")
def data(rows: pd.DataFrame, manifest: pd.DataFrame) -> rq1.RQ1Data:
    return rq1.prepare(rows, manifest)


# --------------------------------------------------------------------------- R1.2 per-question metrics


def test_kl_known_values() -> None:
    # P = softmax(0, 0) = (.5, .5); Q = softmax(ln 3, 0) = (.75, .25): KL(P||Q) = .5 ln(4/3), KL(Q||P) = .75 ln 1.5
    # + .25 ln .5.
    res = rq1.reliance_metrics([0.0, 0.0, 1.0], [0.0, 0.0, -2.0], ["no", "no", "yes"], [math.log(3), 0.0, 1.0],
                               [0.0, 0.0, -2.0], ["yes", "no", "yes"])
    assert res["kl"][0] == pytest.approx(0.5 * math.log(4 / 3), abs=1e-12)
    assert res["kl"][1] == 0.0 and res["kl"][2] == 0.0
    back = rq1.reliance_metrics([math.log(3)], [0.0], ["yes"], [0.0], [0.0], ["no"])
    assert back["kl"][0] == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5), abs=1e-12)
    # Only the 2-way softmax matters: adding a constant to both logits changes nothing.
    shifted = rq1.reliance_metrics([5.0], [5.0], ["no"], [5 + math.log(3)], [5.0], ["yes"])
    assert shifted["kl"][0] == pytest.approx(res["kl"][0], abs=1e-12)


def test_flip_and_gap_shift() -> None:
    res = rq1.reliance_metrics([2.0, -1.0, 0.5], [0.0, 1.0, 0.0], ["yes", "no", "yes"], [0.0, 3.0, 1.0],
                               [1.0, 0.0, 0.0], ["no", "yes", "yes"])
    np.testing.assert_array_equal(res["flip"], [1.0, 1.0, 0.0])
    # gap_cf - gap_orig: (0-1) - (2-0) = -3; (3-0) - (-1-1) = 5; (1-0) - (0.5-0) = 0.5
    np.testing.assert_allclose(res["gap_shift"], [-3.0, 5.0, 0.5], rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        rq1.reliance_metrics([1.0], [0.0], ["yes", "no"], [1.0], [0.0], ["yes"])


def test_group_masks() -> None:
    m = rq1.group_masks(["TP", "FP", "TN", "FN", "FP"])
    assert m["FP"].tolist() == [False, True, False, False, True]
    assert m["correct"].tolist() == [True, False, True, False, False]
    assert m["incorrect"].tolist() == [False, True, False, True, True]
    assert m["all"].all()
    with pytest.raises(ValueError):
        rq1.group_masks(["TP", "XX"])


# --------------------------------------------------------------------------- prepare: selection and coverage


def test_prepare_complete(data: rq1.RQ1Data, manifest: pd.DataFrame) -> None:
    assert data.model == MODEL_ID and not data.partial
    assert len(data.base) == len(manifest)
    assert len(data.long) == len(manifest) * len(rq1.COUNTERFACTUALS)
    assert set(data.long["counterfactual"]) == set(rq1.COUNTERFACTUALS)
    expected_outcomes = []
    for _, m in manifest.iterrows():
        pred = "yes" if original_gap(m["answer"], m["item_key"], m["split"], m["question_id"]) > 0 else "no"
        expected_outcomes.append({("yes", "yes"): "TP", ("no", "yes"): "FP", ("no", "no"): "TN",
                                  ("yes", "no"): "FN"}[(m["answer"], pred)])
    assert data.base["outcome"].tolist() == expected_outcomes
    assert data.base["item_key"].tolist() == manifest["item_key"].tolist()
    cov = data.coverage
    assert cov["n_expected_keys"] == cov["n_keys_analysed"] == len(manifest)
    assert cov["conditions_missing_entirely"] == [] and cov["nan_rows"]["n"] == 0
    counts = rq1.outcome_counts(data.base)
    assert set(counts) == {*SPLITS, rq1.POOLED}
    assert all(counts[s]["FP"] > 0 and counts[s]["TP"] > 0 and counts[s]["FN"] > 0 for s in SPLITS)
    assert counts[rq1.POOLED]["FP"] == sum(counts[s]["FP"] for s in SPLITS)


def test_prepare_ignores_rows_outside_manifest_and_respects_limit(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    sub = manifest[manifest["split"] == "popular"]
    d = rq1.prepare(rows, sub)
    assert len(d.base) == len(sub) and set(d.base["split"]) == {"popular"}
    assert d.coverage["n_rows_outside_manifest_selection"] == len(rows) - len(sub) * len(rq1.RQ1_CONDITIONS)
    d5 = rq1.prepare(rows, manifest, limit=5)
    assert d5.base["question_id"].tolist() == manifest["question_id"].head(5).tolist() and not d5.partial


def test_missing_condition_raises_and_names_it(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    no_blur = rows[rows["condition"] != "blur_high"]
    with pytest.raises(rq1.MissingDataError, match="blur_high"):
        rq1.prepare(no_blur, manifest)
    d = rq1.prepare(no_blur, manifest, allow_partial=True)
    assert d.partial and d.coverage["conditions_missing_entirely"] == ["blur_high"]
    assert "blur_high" not in set(d.long["counterfactual"])
    assert d.coverage["per_counterfactual_n"]["blur_high"] == 0


def test_missing_key_raises_and_names_it(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    drop = (rows["split"] == "random") & (rows["question_id"] == "3") & (rows["condition"] == "shuffle4")
    with pytest.raises(rq1.MissingDataError, match=r"shuffle4: 1 of 48 keys missing, e\.g\. \['random/3'\]"):
        rq1.prepare(rows[~drop], manifest)
    d = rq1.prepare(rows[~drop], manifest, allow_partial=True)
    assert d.partial and d.coverage["per_condition"]["shuffle4"]["missing_examples"] == ["random/3"]
    assert d.coverage["per_counterfactual_n"]["shuffle4"] == len(manifest) - 1
    assert d.coverage["per_counterfactual_n"]["gray"] == len(manifest)
    # A key without its original row leaves the analysis entirely.
    drop_orig = (rows["split"] == "random") & (rows["question_id"] == "3") & (rows["condition"] == "original")
    with pytest.raises(rq1.MissingDataError, match="original"):
        rq1.prepare(rows[~drop_orig], manifest)
    d2 = rq1.prepare(rows[~drop_orig], manifest, allow_partial=True)
    assert len(d2.base) == len(manifest) - 1


def test_nan_rows_reported_and_excluded(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    bad = rows.copy()
    hit = (bad["split"] == "adversarial") & (bad["question_id"] == "2") & (bad["condition"] == "gray")
    bad.loc[hit, "yes_logit"] = "nan"
    d = rq1.prepare(bad, manifest)  # NaN rows are reported, not an error
    assert d.coverage["nan_rows"] == {"n": 1, "rows": ["adversarial/2/gray"]}
    assert d.coverage["per_condition"]["gray"]["n_nan"] == 1
    assert d.coverage["per_counterfactual_n"]["gray"] == len(manifest) - 1
    assert not d.partial
    assert np.isfinite(d.long[list(rq1.METRICS)].to_numpy(float)).all()


def test_bad_inputs_raise(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    wrong_gt = rows.copy()
    wrong_gt.loc[(wrong_gt["split"] == "popular") & (wrong_gt["question_id"] == "1"), "gt_answer"] = "no"
    with pytest.raises(ValueError, match="gt_answer"):
        rq1.prepare(wrong_gt, manifest)
    two_models = rows.copy()
    two_models.loc[two_models.index[:3], "model"] = "Other/VLM"
    with pytest.raises(ValueError, match="more than one model"):
        rq1.prepare(two_models, manifest)
    with pytest.raises(ValueError, match="repeat"):
        rq1.prepare(pd.concat([rows, rows.head(1)]), manifest)
    with pytest.raises(ValueError, match="lack column"):
        rq1.prepare(rows.drop(columns=["no_logit"]), manifest)


# --------------------------------------------------------------------------- R1.2 / R1.3 tables


def test_condition_metrics_values_and_fp_counts(data: rq1.RQ1Data) -> None:
    cm = rq1.condition_metrics(data.long, seed=0)
    assert len(cm) == len(rq1.COUNTERFACTUALS) * (len(SPLITS) + 1) * len(rq1.METRIC_GROUPS) * len(rq1.METRICS)
    counts = rq1.outcome_counts(data.base)
    for scope in (*SPLITS, rq1.POOLED):
        sub = cm[(cm["split"] == scope) & (cm["counterfactual"] == "gray")]
        assert (sub["n_fp"] == counts[scope]["FP"]).all()
        fp_kl = sub[(sub["group"] == "FP") & (sub["metric"] == "kl")].iloc[0]
        assert fp_kl["n"] == counts[scope]["FP"]
        d = data.long[(data.long["counterfactual"] == "gray") & (data.long["outcome"] == "FP")]
        if scope != rq1.POOLED:
            d = d[d["split"] == scope]
        assert fp_kl["estimate"] == pytest.approx(d["kl"].mean(), abs=1e-12)
        assert fp_kl["ci_lo"] <= fp_kl["estimate"] <= fp_kl["ci_hi"]
    flip_all = cm[(cm["split"] == rq1.POOLED) & (cm["counterfactual"] == "no_image") & (cm["group"] == "all")
                  & (cm["metric"] == "flip")].iloc[0]
    sub = data.long[data.long["counterfactual"] == "no_image"]
    assert flip_all["estimate"] == pytest.approx(sub["flip"].mean(), abs=1e-12)
    assert flip_all["resampling"] == rq1.CLUSTER and flip_all["n_groups"] == sub["item_key"].nunique()
    per_split = cm[cm["split"] == "random"]
    assert (per_split["resampling"] == rq1.IID).all() and per_split["n_groups"].isna().all()


def test_contrast_sign_ci_and_counts(data: rq1.RQ1Data) -> None:
    ct = rq1.contrasts(data.long, seed=0)
    assert len(ct) == len(rq1.COUNTERFACTUALS) * (len(SPLITS) + 1) * len(rq1.CONTRASTS) * len(rq1.METRICS)
    counts = rq1.outcome_counts(data.base)
    row = ct[(ct["split"] == rq1.POOLED) & (ct["counterfactual"] == "blur_low") & (ct["contrast"] == "FP_vs_TP")]
    kl, gap = row[row["metric"] == "kl"].iloc[0], row[row["metric"] == "gap_shift"].iloc[0]
    # FP lose more of their yes than TP (SHIFT): gap shift FP - TP is about -2.5, KL FP - TP is positive.
    assert gap["diff"] == pytest.approx(gap["mean_a"] - gap["mean_b"], abs=1e-12)
    assert gap["ci_hi"] < 0 and gap["ci_lo"] <= gap["diff"] <= gap["ci_hi"]
    assert gap["diff"] == pytest.approx(SHIFT["FP"] - SHIFT["TP"], abs=0.2)
    assert kl["diff"] > 0 and kl["ci_lo"] > 0
    assert (kl["n_a"], kl["n_b"], kl["n_fp"]) == (counts[rq1.POOLED]["FP"], counts[rq1.POOLED]["TP"],
                                                  counts[rq1.POOLED]["FP"])
    assert bool(kl["primary"]) and kl["group_a"] == "FP" and kl["group_b"] == "TP" and kl["caveat"] == ""
    fp_tn = ct[ct["contrast"] == "FP_vs_TN"]
    assert (~fp_tn["primary"].astype(bool)).all() and fp_tn["caveat"].str.startswith("S2").all()
    ci = ct[ct["contrast"] == "correct_vs_incorrect"]
    assert (ci["group_a"] == "correct").all() and (ci["group_b"] == "incorrect").all()
    assert int(ct["primary"].astype(bool).sum()) == len(rq1.COUNTERFACTUALS) * (len(SPLITS) + 1) * len(rq1.METRICS)


def test_pooled_contrast_resamples_item_key_clusters(data: rq1.RQ1Data) -> None:
    ct = rq1.contrasts(data.long, seed=5)
    long = data.long[data.long["counterfactual"] == "gray"]
    fp, tp = long[long["outcome"] == "FP"], long[long["outcome"] == "TP"]
    direct = stats.unpaired_bootstrap_diff(fp["kl"].to_numpy(), tp["kl"].to_numpy(), seed=5,
                                           groups_a=fp["item_key"].to_numpy(), groups_b=tp["item_key"].to_numpy())
    row = ct[(ct["split"] == rq1.POOLED) & (ct["counterfactual"] == "gray") & (ct["contrast"] == "FP_vs_TP")
             & (ct["metric"] == "kl")].iloc[0]
    assert [row["ci_lo"], row["ci_hi"]] == pytest.approx(direct["ci95"], abs=1e-12)
    assert row["resampling"] == rq1.CLUSTER
    # TP questions repeat in all three splits: fewer clusters than rows.
    assert row["n_groups_b"] == tp["item_key"].nunique() < len(tp) == row["n_b"]
    iid = stats.unpaired_bootstrap_diff(fp["kl"].to_numpy(), tp["kl"].to_numpy(), seed=5)
    assert [row["ci_lo"], row["ci_hi"]] != pytest.approx(iid["ci95"], abs=1e-12)


def test_tables_deterministic_under_seed(data: rq1.RQ1Data) -> None:
    pd.testing.assert_frame_equal(rq1.contrasts(data.long, seed=1), rq1.contrasts(data.long, seed=1))
    a, b = rq1.contrasts(data.long, seed=1), rq1.contrasts(data.long, seed=2)
    assert not np.allclose(a["ci_lo"].to_numpy(float), b["ci_lo"].to_numpy(float), equal_nan=True)
    pd.testing.assert_frame_equal(rq1.pope_baseline(data.base, seed=3), rq1.pope_baseline(data.base, seed=3))


def test_empty_fp_group_gives_nan_not_an_error() -> None:
    m = make_manifest(n_yes=4, n_no=4, splits=("random",))
    r = make_rows(m, conditions=("original", "gray"))
    orig = r[r["condition"] == "original"]
    fp_ids = set(orig.loc[(orig["gt_answer"] == "no") & (orig["pred_answer"] == "yes"), "question_id"])
    assert fp_ids
    r = r[~r["question_id"].isin(fp_ids)]  # remove the FP keys entirely
    d = rq1.prepare(as_csv_strings(r), m[~m["question_id"].isin(fp_ids)], conditions=("original", "gray"))
    ct = rq1.contrasts(d.long)
    fp_tp = ct[ct["contrast"] == "FP_vs_TP"]
    assert (fp_tp["n_a"] == 0).all() and fp_tp["diff"].isna().all() and (fp_tp["n_fp"] == 0).all()


# --------------------------------------------------------------------------- POPE baseline


def test_pope_baseline_matches_pope_metrics(data: rq1.RQ1Data) -> None:
    pb = rq1.pope_baseline(data.base, seed=0)
    assert pb["split"].tolist() == [*SPLITS, rq1.POOLED]
    for _, r in pb.iterrows():
        d = data.base if r["split"] == rq1.POOLED else data.base[data.base["split"] == r["split"]]
        ref = stats.pope_metrics(d["answer"].to_numpy(), d["pred_answer"].to_numpy())
        for k in ("n", "tp", "fp", "tn", "fn"):
            assert r[k] == ref[k]
        for k in rq1.POPE_METRICS:
            assert r[k] == pytest.approx(ref[k], abs=1e-12)
            assert r[f"{k}_ci_lo"] <= r[k] + 1e-12 and r[k] - 1e-12 <= r[f"{k}_ci_hi"]
    pooled = pb[pb["split"] == rq1.POOLED].iloc[0]
    assert pooled["resampling"] == rq1.CLUSTER and pooled["n_groups"] == data.base["item_key"].nunique()


def test_pope_metrics_ci_accuracy_uses_bootstrap_draws() -> None:
    rng = np.random.default_rng(3)
    gt = rng.integers(0, 2, size=60).astype(bool)
    pred = np.where(rng.random(60) < 0.8, gt, ~gt)
    groups = np.arange(60) // 3
    for g in (None, groups):
        res = rq1.pope_metrics_ci(gt, pred, seed=4, groups=g)
        ref = stats.bootstrap_ci((gt == pred).astype(float), seed=4, groups=g)
        np.testing.assert_allclose(res["accuracy_ci95"], ref["ci95"], rtol=0, atol=1e-12)
        ref_yes = stats.bootstrap_ci(pred.astype(float), seed=4, groups=g)
        np.testing.assert_allclose(res["yes_ratio_ci95"], ref_yes["ci95"], rtol=0, atol=1e-12)
    tiny = rq1.pope_metrics_ci(["yes", "no"], ["no", "no"], n_boot=1000, seed=0)
    assert math.isnan(tiny["precision"]) and tiny["precision_n_boot_undefined"] == 1000


# --------------------------------------------------------------------------- POPE mean of splits (H9)


@pytest.fixture(scope="module")
def big_base() -> pd.DataFrame:
    """Original-condition base of 60 questions per split (30 yes shared across splits by item_key, 30 no each)."""
    m = make_manifest(n_yes=30, n_no=30)
    rows = as_csv_strings(make_rows(m, conditions=(rq1.ORIGINAL,)))
    return rq1.prepare(rows, m, conditions=(rq1.ORIGINAL,)).base


def _independent_split_ci(base: pd.DataFrame, metric: str, seed: int = 0) -> list[float]:
    """Reference: each split resampled iid and independently, metric per split, averaged (the wrong method)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(stats.N_BOOT)
    for s in SPLITS:
        d = base[base["split"] == s]
        y, p = (d["answer"] == "yes").to_numpy(), (d["pred_answer"] == "yes").to_numpy()
        draws = rng.integers(0, len(y), size=(stats.N_BOOT, len(y)))
        yi, pi = y[draws], p[draws]
        total += rq1.metrics_from_counts((yi & pi).sum(1), (~yi & pi).sum(1), (yi & ~pi).sum(1),
                                         (~yi & ~pi).sum(1))[metric]
    return [float(v) for v in np.percentile(total / len(SPLITS), stats.CI_PERCENTILES)]


def test_mean_of_splits_cluster_ci_wider_than_independent_and_contains_estimate(big_base: pd.DataFrame) -> None:
    pm = rq1.pope_mean_of_splits(big_base, seed=0)
    pb = rq1.pope_baseline(big_base, seed=0).set_index("split")
    assert pm["metric"].tolist() == list(rq1.MEAN_OF_SPLITS_METRICS)
    assert (pm["split"] == rq1.MEAN_OF_SPLITS).all() and (pm["resampling"] == rq1.CLUSTER_JOINT).all()
    assert (pm["n_boot"] == 1000).all() and (pm["reason"] == "").all()
    for r in pm.to_dict(orient="records"):
        assert r["n"] == 180 and all(r[f"n_{s}"] == 60 for s in SPLITS)
        assert r["n_item_keys"] == big_base["item_key"].nunique() == 30 + 3 * 30
        assert r["estimate"] == math.fsum(pb.loc[s, r["metric"]] for s in SPLITS) / 3
        assert r["ci_lo"] <= r["estimate"] <= r["ci_hi"], r
        lo, hi = _independent_split_ci(big_base, r["metric"])
        assert r["ci_hi"] - r["ci_lo"] > hi - lo, (r, lo, hi)


def test_mean_of_splits_deterministic_under_seed(big_base: pd.DataFrame) -> None:
    a = rq1.pope_mean_of_splits(big_base, seed=3)
    pd.testing.assert_frame_equal(a, rq1.pope_mean_of_splits(big_base, seed=3))
    b = rq1.pope_mean_of_splits(big_base, seed=4)
    assert (a["estimate"] == b["estimate"]).all()
    assert not np.allclose(a[["ci_lo", "ci_hi"]].to_numpy(float), b[["ci_lo", "ci_hi"]].to_numpy(float))


def test_mean_of_splits_one_split_matches_pope_metrics_ci_with_groups() -> None:
    """Same draws as stats.bootstrap_ci(groups=item_key): one split equals pope_metrics_ci with those groups."""
    rng = np.random.default_rng(11)
    gt = rng.integers(0, 2, size=90).astype(bool)
    pred = np.where(rng.random(90) < 0.75, gt, ~gt)
    groups = (np.arange(90) // 3).astype(str)
    joint = rq1.mean_of_splits_ci(np.full(90, "random"), gt, pred, groups, splits=("random",), seed=6)
    ref = rq1.pope_metrics_ci(gt, pred, seed=6, groups=groups)
    assert joint["n_item_keys"] == 30
    for m in rq1.MEAN_OF_SPLITS_METRICS:
        assert joint["metrics"][m]["estimate"] == ref[m]
        np.testing.assert_allclose(joint["metrics"][m]["ci95"], ref[f"{m}_ci95"], rtol=0, atol=1e-12)


def test_mean_of_splits_empty_split_is_nan_with_reason() -> None:
    base = pd.DataFrame({"split": ["adversarial"] * 4 + ["random"] * 4, "answer": ["yes", "no"] * 4,
                         "pred_answer": ["yes", "no", "no", "no"] * 2, "item_key": [f"k{i}" for i in range(8)]})
    pm = rq1.pope_mean_of_splits(base)
    assert pm["estimate"].isna().all() and pm["ci_lo"].isna().all() and (pm["n_boot_undefined"] == 1000).all()
    assert (pm["reason"] == "split popular has 0 rows").all()
    assert (pm["n_popular"] == 0).all() and (pm["n_random"] == 4).all()
    with pytest.raises(ValueError, match="length"):
        rq1.mean_of_splits_ci(["random"], ["yes"], ["yes", "no"], ["k"])
    with pytest.raises(ValueError, match="n_boot"):
        rq1.mean_of_splits_ci(["random"], ["yes"], ["yes"], ["k"], n_boot=10)


# --------------------------------------------------------------------------- R1.5 resolution


def _resolution_rows(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    canvas = make_rows(manifest, conditions=("original",))
    native = canvas.iloc[: len(canvas) // 2].copy()
    # At native resolution two FN questions become TP and one TP becomes FN.
    fn = native.index[(native["gt_answer"] == "yes") & (native["pred_answer"] == "no")][:2]
    tp = native.index[(native["gt_answer"] == "yes") & (native["pred_answer"] == "yes")][:1]
    native.loc[fn, ["pred_answer", "p_yes", "yes_logit", "no_logit"]] = ["yes", 0.9, 1.1, -1.1]
    native.loc[tp, ["pred_answer", "p_yes", "yes_logit", "no_logit"]] = ["no", 0.2, -0.7, 0.7]
    native["n_visual_tokens"] = 1024
    return as_csv_strings(native), as_csv_strings(canvas)


def test_resolution_comparison(manifest: pd.DataFrame) -> None:
    native, canvas = _resolution_rows(manifest)
    res = rq1.resolution_comparison(native, canvas, seed=0)
    nat = native.copy()
    yes = nat["gt_answer"] == "yes"
    can = canvas.set_index(["split", "question_id"]).loc[list(zip(nat["split"], nat["question_id"], strict=True))]
    nat_rec = float((nat.loc[yes, "pred_answer"] == "yes").mean())
    can_rec = float((can["pred_answer"].to_numpy()[yes.to_numpy()] == "yes").mean())
    assert res["n"] == len(native) and res["n_yes"] == int(yes.sum())
    assert res["recall"]["native"] == pytest.approx(nat_rec, abs=1e-12)
    assert res["recall"]["canvas"] == pytest.approx(can_rec, abs=1e-12)
    assert res["recall"]["diff_native_minus_canvas"] == pytest.approx(1 / int(yes.sum()), abs=1e-12)
    lo, hi = res["recall"]["ci95"]
    assert lo <= res["recall"]["diff_native_minus_canvas"] <= hi
    assert (res["mcnemar_yes"]["b"], res["mcnemar_yes"]["c"]) == (1, 2)
    assert res["mcnemar_yes"]["p_exact"] == pytest.approx(stats.mcnemar(1, 2)["p_exact"])
    assert res["accuracy"]["n"] == len(native)
    assert res["n_visual_tokens"]["native"]["mean"] == 1024 and res["n_visual_tokens"]["canvas"]["mean"] == 256
    assert res["n_item_keys"] == nat.assign(k=[make_item_key(i, q) for i, q in
                                               zip(nat["image_id"], nat["question"], strict=True)])["k"].nunique()
    assert rq1.resolution_comparison(native, canvas, seed=0) == res
    assert rq1.resolution_comparison(native, canvas, seed=0, limit=5)["n"] == 5


def test_resolution_missing_canvas_key_and_nan(manifest: pd.DataFrame) -> None:
    native, canvas = _resolution_rows(manifest)
    k = native.iloc[3]
    gone = canvas[~((canvas["split"] == k["split"]) & (canvas["question_id"] == k["question_id"]))]
    with pytest.raises(rq1.MissingDataError, match=f"{k['split']}/{k['question_id']}"):
        rq1.resolution_comparison(native, gone)
    bad = native.copy()
    bad.loc[bad.index[0], "p_yes"] = "nan"
    res = rq1.resolution_comparison(bad, canvas)
    assert res["n"] == len(native) - 1 and res["nan_rows"]["n_native"] == 1 and res["nan_rows"]["n_keys_excluded"] == 1
    other = canvas.copy()
    other["model"] = "Other/VLM"
    with pytest.raises(ValueError, match="different models"):
        rq1.resolution_comparison(native, other)


def test_json_clean() -> None:
    out = rq1.json_clean({"a": math.nan, "b": [np.float64(1.5), np.int64(2), pd.NA], "c": (np.bool_(True), math.inf)})
    assert out == {"a": None, "b": [1.5, 2, None], "c": [True, None]}
    json.dumps(out, allow_nan=False)
