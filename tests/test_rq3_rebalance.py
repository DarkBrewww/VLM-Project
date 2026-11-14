"""Offline tests for RQ3 detector v1 (vlmhall.features, vlmhall.detector, scripts/train_detector.py) and the R4.3
rebalancing control (vlmhall.rebalance, scripts/rebalance_control.py). Synthetic data only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlmhall import stats
from vlmhall.detector import C_GRID, evaluate, fit_detector, tune_c
from vlmhall.features import (
    ALL_FEATURES,
    COUNTERFACTUALS,
    FEATURE_SETS,
    build_features,
    extra_passes,
    h3a_split,
)
from vlmhall.rebalance import paired_metric_diffs, predict_shifted, shift_for_ratio
from vlmhall.scoring import kl_two_way

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


td = _load("train_detector")
rc = _load("rebalance_control")


def synthetic_pope(n_images: int = 80, seed: int = 0, signal: float = 2.0):
    """Fake RQ1 rows, manifest and partition: per image and split one "yes" and one "no" question.

    Hallucination-prone "no" questions (latent h) get a positive original gap; their gap barely moves when the
    image is removed (low reliance), while correct answers move a lot. `signal` scales that difference.
    """
    rng = np.random.default_rng(seed)
    rows, man = [], []
    images = [f"img{i:03d}" for i in range(n_images)]
    qid = 0
    for split in ("adversarial", "popular", "random"):
        for img in images:
            for gt in ("yes", "no"):
                qid += 1
                h = gt == "no" and rng.random() < 0.25
                gap = rng.normal(3.0, 1.0) if gt == "yes" else (rng.normal(0.8, 0.6) if h else rng.normal(-3, 1))
                q = f"Is there a thing{qid % 7} in the image?"
                man.append({"benchmark": "pope", "split": split, "question_id": str(qid), "image_id": img,
                            "question": q, "answer": gt, "item_key": f"{img}|{q.lower()}"})
                for cond in ("original", *COUNTERFACTUALS):
                    if cond == "original":
                        g = gap
                    else:
                        move = 0.2 if h else signal
                        g = gap - np.sign(gap) * abs(rng.normal(move, 0.3))
                    rows.append({"benchmark": "pope", "split": split, "question_id": str(qid), "image_id": img,
                                 "condition": cond, "gt_answer": gt, "pred_answer": "yes" if g > 0 else "no",
                                 "yes_logit": g / 2, "no_logit": -g / 2, "yes_no_mass": rng.uniform(0.95, 1.0),
                                 "model": "fake/model"})
    part = pd.DataFrame({"image_id": images, "partition": ["train" if i % 2 == 0 else "test"
                                                           for i in range(n_images)]})
    return pd.DataFrame(rows), pd.DataFrame(man), part


# --------------------------------------------------------------------------- features

def test_build_features_values_and_labels():
    rows, man, part = synthetic_pope(n_images=6)
    f = build_features(rows, man, part)
    assert len(f) == len(man)
    assert list(f[["split", "question_id"]].itertuples(index=False, name=None)) == list(
        man[["split", "question_id"]].itertuples(index=False, name=None))
    assert set(ALL_FEATURES) <= set(f.columns)
    assert ((f.fp == 1) == (f.outcome == "FP")).all()
    assert ((f.error == 1) == f.outcome.isin(["FP", "FN"])).all()
    assert np.allclose(f.top1, np.maximum(f.p_yes, 1 - f.p_yes))
    assert f.entropy.between(0, np.log(2) + 1e-12).all()
    r = rows.set_index(["split", "question_id", "condition"])
    i = 5
    k = (f.split[i], f.question_id[i])
    o, c = r.loc[(*k, "original")], r.loc[(*k, "no_image")]
    assert f.kl_no_image[i] == pytest.approx(kl_two_way(o.yes_logit, o.no_logit, c.yes_logit, c.no_logit)[0])
    assert f.gap_shift_no_image[i] == pytest.approx((c.yes_logit - c.no_logit) - (o.yes_logit - o.no_logit))
    assert f.flip_no_image[i] == float(o.pred_answer != c.pred_answer)


def test_build_features_rejects_missing_rows_and_images():
    rows, man, part = synthetic_pope(n_images=4)
    with pytest.raises(ValueError, match="gray"):
        build_features(rows.drop(rows.index[(rows.condition == "gray")][:1]), man, part)
    with pytest.raises(ValueError, match="no original row"):
        build_features(rows.drop(rows.index[(rows.condition == "original")][:1]), man, part)
    with pytest.raises(ValueError, match="partition"):
        build_features(rows, man, part.iloc[1:])


def test_extra_passes_and_feature_sets():
    assert extra_passes(FEATURE_SETS["confidence"]) == 0
    assert extra_passes(FEATURE_SETS["cheap"]) == 0
    assert extra_passes(FEATURE_SETS["cheap_text"]) == 1
    assert extra_passes(FEATURE_SETS["full"]) == len(COUNTERFACTUALS)
    assert len(FEATURE_SETS["full"]) == 7 + 4 * len(COUNTERFACTUALS)


def test_h3a_split_is_image_disjoint_and_split_specific():
    rows, man, part = synthetic_pope(n_images=10)
    train, test = h3a_split(build_features(rows, man, part))
    assert set(train.split) == {"random", "popular"} and set(test.split) == {"adversarial"}
    assert not set(train.image_id) & set(test.image_id)
    assert set(train.partition) == {"train"} and set(test.partition) == {"test"}


# --------------------------------------------------------------------------- detector

def test_reliance_features_beat_confidence_when_they_carry_the_signal():
    rows, man, part = synthetic_pope(n_images=160, seed=3)
    train, test = h3a_split(build_features(rows, man, part))
    yes_tr, yes_te = train[train.pred_yes == 1], test[test.pred_yes == 1]
    full = fit_detector(yes_tr, FEATURE_SETS["full"], "fp")
    conf = fit_detector(yes_tr, FEATURE_SETS["confidence"], "fp")
    s_full = full["model"].predict_proba(yes_te[list(FEATURE_SETS["full"])].to_numpy(float))[:, 1]
    s_conf = conf["model"].predict_proba(yes_te[["top1"]].to_numpy(float))[:, 1]
    res = evaluate(yes_te.fp, s_full, yes_te.image_id, ref_score=s_conf, n_boot=1000, seed=0)
    assert res["auroc"] == pytest.approx(stats.auroc(yes_te.fp, s_full)["auroc"])
    assert res["auroc"] > 0.95
    assert res["auroc_diff_ci_lo"] > 0
    assert res["auroc_ci_lo"] <= res["auroc"] <= res["auroc_ci_hi"]
    assert 0 <= res["ece"] <= 1
    assert res["n_groups"] == yes_te.image_id.nunique()


def test_tune_c_breaks_auroc_ties_by_log_loss():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 1))
    y = (rng.random(200) < 1 / (1 + np.exp(-2 * x[:, 0] + 1))).astype(int)  # x carries signal
    groups = np.repeat(np.arange(50), 4)
    c, table = tune_c(x, y, groups, c_grid=[1e-3, 1.0, 10.0])
    assert table.cv_auroc.nunique() == 1  # one feature: no C changes the ranking
    assert c == table.sort_values(["cv_log_loss", "C"]).C.iloc[0]
    assert c != 1e-3  # with a real signal, the flattest model is not chosen just for being the smallest C
    assert set(table.columns) >= {"C", "cv_auroc", "cv_log_loss", "n_folds_used"}
    with pytest.raises(ValueError, match="positives"):
        tune_c(x, np.zeros(200, int), groups)


def test_c_grid_is_capped_at_one_and_keeps_the_old_points():
    # P3-7: C > 1 made the near-collinear qwen fits depend on the platform; the points <= 1 of the PR #2 grid
    # (logspace(-3, 2, 11)) are kept bit-identical so fits that chose them are unchanged.
    assert max(C_GRID) == 1.0
    assert np.array_equal(C_GRID, np.logspace(-3, 2, 11)[:7])
    assert np.allclose(np.diff(np.log10(C_GRID)), 0.5)


def test_fit_detector_does_not_depend_on_row_order():
    rows, man, part = synthetic_pope(n_images=80, seed=0)
    train, test = h3a_split(build_features(rows, man, part))
    feats = list(FEATURE_SETS["full"])  # includes the deterministic near-duplicates (top1, entropy, abs_gap, ...)
    perm = np.random.default_rng(0).permutation(len(train))
    a = fit_detector(train, feats, "error")
    b = fit_detector(train.iloc[perm].reset_index(drop=True), feats, "error")
    assert a["C"] == b["C"]
    assert np.allclose(a["cv"].cv_auroc, b["cv"].cv_auroc, rtol=0, atol=1e-12)
    xt = test[feats].to_numpy(float)
    pa, pb = a["model"].predict_proba(xt)[:, 1], b["model"].predict_proba(xt)[:, 1]
    assert np.allclose(pa, pb, rtol=0, atol=1e-9)


def test_evaluate_paired_diff_is_zero_against_itself():
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.2
    s = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    res = evaluate(y, s, np.arange(300) // 3, ref_score=s, n_boot=1000, seed=0)
    assert res["auroc_diff_vs_ref"] == 0 and res["auroc_diff_ci_lo"] == 0 and res["auroc_diff_ci_hi"] == 0


def test_train_detector_script_end_to_end(tmp_path):
    rows, man, part = synthetic_pope(n_images=60, seed=5)
    rp, mp, pp = tmp_path / "rows.csv", tmp_path / "pope_fake.csv", tmp_path / "part.csv"
    rows.to_csv(rp, index=False)
    man.to_csv(mp, index=False)
    part.to_csv(pp, index=False)
    out = tmp_path / "rq3"
    assert td.main(["--rows", str(rp), "--manifest", str(mp), "--partition", str(pp), "--out", str(out)]) == 0
    t = pd.read_csv(out / "detector_v1_pope_fake.csv")
    assert len(t) == len(td.TASKS) * len(FEATURE_SETS)
    assert set(t.feature_set) == set(FEATURE_SETS)
    conf = t[t.feature_set == "confidence"]
    assert (conf.auroc_diff_vs_confidence == 0).all()
    cheap = t[t.feature_set == "cheap"]
    assert (cheap.auroc_diff_vs_cheap == 0).all()
    ref = t.merge(cheap[["label", "population", "auroc"]], on=["label", "population"], suffixes=("", "_cheap"))
    assert np.allclose(ref.auroc_diff_vs_cheap, ref.auroc - ref.auroc_cheap, atol=1e-5)  # CSV has 6 digits
    preds = pd.read_csv(out / "detector_v1_predictions_pope_fake.csv")
    assert set(preds.split) == {"adversarial"}
    meta = json.loads((out / "detector_v1_pope_fake.meta.json").read_text())
    assert meta["counts"]["test"]["n"] == int(((part.partition == "test").sum()) * 2)
    for name in ("coefficients", "cv"):
        assert (out / f"detector_v1_{name}_pope_fake.csv").exists()


# --------------------------------------------------------------------------- rebalancing

def test_shift_for_ratio_hits_the_target_and_the_edges():
    rng = np.random.default_rng(0)
    g = rng.normal(size=1000)
    for t in (0.0, 0.1, 0.5, 0.731, 1.0):
        sh = shift_for_ratio(g, t)
        assert np.mean(predict_shifted(g, sh["delta"])) == pytest.approx(round(t * 1000) / 1000)
        assert sh["achieved"] == pytest.approx(round(t * 1000) / 1000)
    assert shift_for_ratio(np.array([1.0, 1.0, -1.0, -1.0]), 0.25)["achieved"] in (0.0, 0.5)
    with pytest.raises(ValueError):
        shift_for_ratio(g, 1.5)


def test_shift_keeps_the_ranking():
    g = np.array([3.0, -1.0, 0.5, -2.0, 1.5])
    rb = predict_shifted(g, shift_for_ratio(g, 0.4)["delta"])
    assert rb.tolist() == [True, False, False, False, True]


def test_paired_metric_diffs_matches_pope_metrics():
    rng = np.random.default_rng(2)
    y = rng.random(400) < 0.5
    a = np.where(rng.random(400) < 0.8, y, ~y)
    b = np.where(rng.random(400) < 0.7, y, ~y)
    d = paired_metric_diffs(y, a, b, n_boot=1000, seed=0)
    ma, mb = stats.pope_metrics(y, a), stats.pope_metrics(y, b)
    for k in ("accuracy", "f1", "yes_ratio"):
        assert d[f"{k}_diff"] == pytest.approx(ma[k] - mb[k])
        assert d[f"{k}_diff_ci_lo"] <= d[f"{k}_diff"] <= d[f"{k}_diff_ci_hi"]
    assert d["mcnemar_b"] == int(((a == y) & (b != y)).sum())
    assert d["mcnemar_c"] == int(((a != y) & (b == y)).sum())


def test_rebalance_script_fixed_and_matched_targets(tmp_path):
    rows, man, _ = synthetic_pope(n_images=40, seed=7)
    rp, mp = tmp_path / "rows.csv", tmp_path / "pope_fake.csv"
    rows.to_csv(rp, index=False)
    man.to_csv(mp, index=False)
    # a fake "method": the gray condition renamed, so its yes ratio differs from the baseline's
    meth = rows[rows.condition == "gray"].assign(condition="vcd")
    meth_path = tmp_path / "vcd_rows.csv"
    meth.to_csv(meth_path, index=False)
    out = tmp_path / "rq4"
    assert rc.main(["--rows", str(rp), "--manifest", str(mp), "--targets", "0.5", "--match-rows", str(meth_path),
                    "--match-condition", "vcd", "--out", str(out)]) == 0
    t = pd.read_csv(out / "rebalance_pope_fake.csv")
    assert set(t.target_source) == {"fixed:0.5", "match:vcd"}
    assert set(t.scope) == {"adversarial", "popular", "random", "pooled"}
    fixed = t[t.target_source == "fixed:0.5"]
    assert np.allclose(fixed.rb_yes_ratio, 0.5)
    matched = t[t.target_source == "match:vcd"]
    assert np.allclose(matched.rb_yes_ratio, matched.method_yes_ratio)
    assert np.allclose(matched.method_minus_rb_accuracy, matched.method_accuracy - matched.rb_accuracy)
    curve = pd.read_csv(out / "rebalance_curve_pope_fake.csv")
    assert len(curve) == 4 * 41
    assert np.allclose(curve.achieved_yes_ratio, curve.target_yes_ratio, atol=1 / 80)
