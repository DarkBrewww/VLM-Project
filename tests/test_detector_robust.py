"""P4-6 offline: the final detector's robustness variant (--clip-to-train) and the train-to-test shift table.

Tiny hand-made frames for the clip rule and the shift statistics; the P4-5 synthetic inputs
(tests.test_detector_final.synthetic_inputs) for the script, with AMBER and POPE test features pushed out of the train
range so that clipping changes scores.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from tests.test_detector_final import _final_argv, synthetic_inputs, td
from vlmhall import detector as D
from vlmhall.features import ANSWER_FEATURES, FEATURE_SETS_V2, ONEPASS_FEATURES

STEM = "pope_fake"
# the features of confidence, cheap and onepass, in first-seen order
SHIFT_FEATURES = ("top1", *(f for f in ANSWER_FEATURES if f != "top1"), *ONEPASS_FEATURES)


# --------------------------------------------------------------------------- clip rule

def test_train_bounds_and_clip_below_above_and_inside():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [-1.0, 0.0, 5.0], "y": [0, 1, 0]})
    test = pd.DataFrame({"a": [0.0, 2.5, 7.0, 1.0, 3.0], "b": [-3.0, 10.0, 1.0, -1.0, 5.0], "c": [9.0] * 5,
                         "id": list("vwxyz")})
    before = test.copy()
    bounds = D.train_bounds(train, ["a", "b"])
    assert list(bounds.index) == ["a", "b"] and bounds.index.name == "feature"
    assert bounds.loc["a"].tolist() == [1.0, 3.0] and bounds.loc["b"].tolist() == [-1.0, 5.0]
    out = D.clip_to_bounds(test, bounds)
    assert out["a"].tolist() == [1.0, 2.5, 3.0, 1.0, 3.0]  # below min -> min, inside kept, above max -> max
    assert out["b"].tolist() == [-1.0, 5.0, 1.0, -1.0, 5.0]  # the bounds themselves are kept
    assert out["c"].tolist() == [9.0] * 5 and out["id"].tolist() == list("vwxyz")  # unbounded columns untouched
    pd.testing.assert_frame_equal(test, before)  # input not modified
    pd.testing.assert_frame_equal(D.clip_to_bounds(train, bounds), train, check_dtype=False)  # train in its range


def test_train_bounds_and_clip_refuse_bad_input():
    with pytest.raises(ValueError, match="no training rows"):
        D.train_bounds(pd.DataFrame({"a": []}), ["a"])
    with pytest.raises(ValueError, match="non-finite"):
        D.train_bounds(pd.DataFrame({"a": [1.0, np.nan]}), ["a"])
    with pytest.raises(ValueError, match="non-finite"):
        D.train_bounds(pd.DataFrame({"a": [1.0, np.inf]}), ["a"])
    bounds = D.train_bounds(pd.DataFrame({"a": [0.0, 1.0]}), ["a"])
    with pytest.raises(ValueError, match="lack the bounded"):
        D.clip_to_bounds(pd.DataFrame({"b": [2.0]}), bounds)


def test_union_features_keeps_first_seen_order():
    assert D.union_features({"s1": ("a", "b"), "s2": ("b", "c", "a"), "s3": ()}) == ("a", "b", "c")
    zp = D.union_features(D.zero_pass_sets(FEATURE_SETS_V2))
    assert zp == SHIFT_FEATURES and "yes_no_mass" in zp


# --------------------------------------------------------------------------- shift table

def test_shift_table_columns_and_values():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "k": [5.0] * 5})
    tests = {"t1": pd.DataFrame({"x": [-1.0, 2.0, 9.0], "k": [5.0, 6.0, 4.0]}),
             "t2": pd.DataFrame({"x": [0.0, 4.0], "k": [5.0, 5.0]})}
    s = D.shift_table(train, tests, ["x", "k"])
    stats_cols = ["n", "frac_below_min", "frac_above_max", "z_min", "z_median", "z_max"]
    assert list(s.columns) == ["feature", "n_train", "train_mean", "train_sd", "train_min", "train_max",
                               *(f"{t}_{c}" for t in ("t1", "t2") for c in stats_cols)]
    assert list(s.feature) == ["x", "k"] and (s.n_train == 5).all()
    x, k = s.iloc[0], s.iloc[1]
    sd = math.sqrt(2.0)  # population sd (ddof 0), as StandardScaler
    assert (x.train_mean, x.train_min, x.train_max) == (2.0, 0.0, 4.0) and x.train_sd == pytest.approx(sd)
    assert x.t1_n == 3 and x.t1_frac_below_min == pytest.approx(1 / 3) and x.t1_frac_above_max == pytest.approx(1 / 3)
    assert x.t1_z_min == pytest.approx(-3 / sd) and x.t1_z_median == pytest.approx(0.0)
    assert x.t1_z_max == pytest.approx(7 / sd)
    assert x.t2_frac_below_min == 0 and x.t2_frac_above_max == 0  # values at the bounds are inside
    assert x.t2_z_min == pytest.approx(-2 / sd) and x.t2_z_max == pytest.approx(2 / sd)
    # a constant training feature: sd 0, z on sklearn's unit scale (x - mean)
    assert k.train_sd == 0 and (k.t1_z_min, k.t1_z_median, k.t1_z_max) == (-1.0, 0.0, 1.0)
    assert k.t1_frac_below_min == pytest.approx(1 / 3) and k.t1_frac_above_max == pytest.approx(1 / 3)


def test_shift_table_train_columns_come_from_train_only():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x": rng.normal(1.0, 0.01, 50)})
    t_a = pd.DataFrame({"x": rng.normal(0.0, 1.0, 30)})
    s1 = D.shift_table(train, {"t": t_a}, ["x"])
    s2 = D.shift_table(train, {"t": t_a * 100 - 7}, ["x"])
    train_cols = ["feature", "n_train", "train_mean", "train_sd", "train_min", "train_max"]
    pd.testing.assert_frame_equal(s1[train_cols], s2[train_cols])
    z = (t_a["x"] - train["x"].mean()) / train["x"].std(ddof=0)
    assert s1.t_z_min.iloc[0] == pytest.approx(z.min()) and s1.t_z_max.iloc[0] == pytest.approx(z.max())
    assert s1.t_z_median.iloc[0] == pytest.approx(z.median())
    with pytest.raises(ValueError, match="no rows"):
        D.shift_table(train, {"t": t_a.iloc[:0]}, ["x"])


# --------------------------------------------------------------------------- run_task_final with clipping

def _task_frames(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[str, ...]]]:
    """A train and a test frame with two features; the test has values below and above the train range."""
    rng = np.random.default_rng(seed)

    def frame(n: int, prefix: str, split: str) -> pd.DataFrame:
        y = (rng.random(n) < 0.35).astype(int)
        return pd.DataFrame({"split": split, "question_id": [f"{prefix}{i}" for i in range(n)],
                             "image_id": [f"{prefix}img{i // 2}" for i in range(n)],
                             "outcome": np.where(y == 1, "FP", "TN"), "fp": y, "pred_yes": y,
                             "top1": np.clip(0.9 - 0.3 * y + rng.normal(0, 0.05, n), 0.5, 1.0),
                             "x2": rng.normal(0, 1, n) + y})

    train, test = frame(120, "tr", "random"), frame(40, "te", "adversarial")
    test.loc[:4, "x2"] = [-50.0, 40.0, -30.0, 25.0, 60.0]  # far outside the train range
    test.loc[5, "top1"] = 0.2
    return train, test, {"confidence": ("top1",), "cheap": ("top1", "x2")}


def test_run_task_final_clips_test_features_with_train_bounds_only(monkeypatch):
    train, test, sets = _task_frames()
    seen: list[pd.DataFrame] = []
    real = td.train_bounds

    def spy(df, features):
        seen.append(df.copy())
        return real(df, features)

    monkeypatch.setattr(td, "train_bounds", spy)
    raw = td.run_task_final(train, test, None, "fp", "all", 200, 0, allow_small=True, feature_sets=sets)
    assert not seen  # no bounds without clipping
    clp = td.run_task_final(train, test, None, "fp", "all", 200, 0, allow_small=True, feature_sets=sets,
                            clip_to_train=True)
    assert len(seen) == 1 and seen[0]["question_id"].tolist() == train["question_id"].tolist()  # train rows only
    for i in (1, 2):  # coefficients and CV tables: the fit is unchanged
        pd.testing.assert_frame_equal(pd.concat(raw[i]), pd.concat(clp[i]))
    train_cols = ["n_train", "n_train_pos", "C", "cv_auroc"]
    assert [{k: r[k] for k in train_cols} for r in raw[0]] == [{k: r[k] for k in train_cols} for r in clp[0]]
    # the clipped scores are the same fit applied to the test features clipped to the train [min, max]
    manual = test.copy()
    for f in ("top1", "x2"):
        manual[f] = manual[f].clip(train[f].min(), train[f].max())
    for name, feats in sets.items():
        fit = D.fit_detector(train, feats, "fp", seed=0)
        p_raw = [p for p in raw[3] if p.feature_set.iloc[0] == name][0]
        p_clp = [p for p in clp[3] if p.feature_set.iloc[0] == name][0]
        assert np.allclose(p_clp.score, td.predict(fit, manual, feats), rtol=0, atol=1e-12)
        inside = np.ones(len(test), bool)
        for f in feats:
            inside &= test[f].between(train[f].min(), train[f].max()).to_numpy()
        assert inside.sum() >= len(test) - 6 and (~inside).any()
        assert np.array_equal(p_clp.score.to_numpy()[inside], p_raw.score.to_numpy()[inside])
        assert (p_clp.score.to_numpy()[~inside] != p_raw.score.to_numpy()[~inside]).any()
        assert p_clp.y.tolist() == p_raw.y.tolist() == test["fp"].tolist()  # labels never clipped


# --------------------------------------------------------------------------- script

def _push_out_of_range(p: dict, amber_mass: float = 0.2, pope_attn_scale: float = 3.0) -> None:
    """AMBER: every other item gets a yes_no_mass far below the POPE range; POPE adversarial (test) questions get
    scaled image attention. Neither touches a POPE training question."""
    a = pd.read_csv(p["amber_feats"], dtype=str, keep_default_na=False)
    a.loc[::2, "yes_no_mass"] = str(amber_mass)
    a.to_csv(p["amber_feats"], index=False, lineterminator="\n")
    f = pd.read_csv(p["pope_feats"], dtype=str, keep_default_na=False)
    adv = f.split == "adversarial"
    for c in [c for c in f.columns if c.startswith("attn_img_L")]:
        f.loc[adv, c] = (f.loc[adv, c].astype(float) * pope_attn_scale).astype(str)
    f.to_csv(p["pope_feats"], index=False, lineterminator="\n")


def test_clip_variant_writes_new_stems_and_keeps_the_fits(tmp_path):
    p = synthetic_inputs(tmp_path)
    _push_out_of_range(p)
    out = tmp_path / "rq3"
    assert td.main(_final_argv(p, out)) == 0
    reg = {f.name: f.read_bytes() for f in out.glob("detector_final_*") if "clipped" not in f.name}
    assert not list(out.glob("*clipped*")) and not list(out.glob("*shift*"))  # the registered path is unchanged
    assert td.main(_final_argv(p, out, extra=("--clip-to-train",))) == 0
    after = {f.name: f.read_bytes() for f in out.glob("detector_final_*")
             if "clipped" not in f.name and "shift" not in f.name}
    assert after == reg  # the P4-5 files are never overwritten
    for name in (f"detector_final_clipped_{STEM}.csv", f"detector_final_clipped_{STEM}.md",
                 f"detector_final_clipped_{STEM}.meta.json", f"detector_final_clipped_coefficients_{STEM}.csv",
                 f"detector_final_clipped_cv_{STEM}.csv", f"detector_final_clipped_predictions_{STEM}.csv",
                 f"detector_final_shift_{STEM}.csv", f"train_detector_final_clipped_{STEM}.log"):
        assert (out / name).is_file(), name
    for comp in ("coefficients", "cv"):  # the same fits, byte for byte
        assert ((out / f"detector_final_clipped_{comp}_{STEM}.csv").read_bytes()
                == (out / f"detector_final_{comp}_{STEM}.csv").read_bytes())
    t_raw, t_clp = (pd.read_csv(out / f"{b}_{STEM}.csv") for b in ("detector_final", "detector_final_clipped"))
    assert list(t_clp.columns) == list(t_raw.columns)
    keys = ["test_set", "label", "population", "test_population", "feature_set"]
    train_cols = ["n_features", "extra_passes", "n_train", "n_train_pos", "n_train_images", "C", "cv_auroc",
                  "n_test", "n_test_pos", "n_test_images"]
    pd.testing.assert_frame_equal(t_raw[keys + train_cols], t_clp[keys + train_cols])
    amb = (t_raw.test_set == td.AMBER_TEST) & (t_raw.feature_set != "confidence")
    assert (t_raw.loc[amb, "auroc"] != t_clp.loc[amb, "auroc"]).any()  # clipping the low yes_no_mass matters
    pr_raw, pr_clp = (pd.read_csv(out / f"{b}_predictions_{STEM}.csv", dtype={"question_id": str})
                      for b in ("detector_final", "detector_final_clipped"))
    assert list(pr_raw.columns) == list(pr_clp.columns)
    pd.testing.assert_frame_equal(pr_raw.drop(columns="score"), pr_clp.drop(columns="score"))

    s = pd.read_csv(out / f"detector_final_shift_{STEM}.csv", keep_default_na=False)
    stats_cols = ["n", "frac_below_min", "frac_above_max", "z_min", "z_median", "z_max"]
    assert list(s.columns) == ["model", "manifest", "label", "population", "amber_test_population", "feature",
                               "n_train", "train_mean", "train_sd", "train_min", "train_max",
                               *(f"{t}_{c}" for t in (td.POPE_TEST, td.AMBER_TEST) for c in stats_cols)]
    assert len(s) == len(td.TASKS) * len(SHIFT_FEATURES)
    assert list(s.feature[(s.label == "fp") & (s.population == "all")]) == list(SHIFT_FEATURES)
    assert set(zip(s.label, s.population, s.amber_test_population, strict=True)) == {
        ("fp", "all", "all"), ("error", "all", "all"), ("fp", "pred_yes", "pred_yes")}
    ynm = s[(s.feature == "yes_no_mass") & (s.population == "all")].iloc[0]
    assert ynm.train_min >= 0.95 and ynm[f"{td.AMBER_TEST}_frac_below_min"] >= 0.4
    assert ynm[f"{td.AMBER_TEST}_z_min"] == pytest.approx((0.2 - ynm.train_mean) / ynm.train_sd, rel=1e-4)
    attn = s[(s.feature == "attn_bin1") & (s.population == "all")].iloc[0]
    assert attn[f"{td.POPE_TEST}_frac_above_max"] > 0  # POPE test rows are outside the range too
    yes = s[s.population == "pred_yes"]
    assert (yes[f"{td.AMBER_TEST}_n"] < s[s.population == "all"][f"{td.AMBER_TEST}_n"].iloc[0]).all()

    md = (out / f"detector_final_clipped_{STEM}.md").read_text(encoding="utf-8")
    assert md.startswith("# RQ3 final detector, clipped variant:") and "not the registered protocol" in md
    assert (out / f"detector_final_{STEM}.md").read_text(encoding="utf-8").startswith("# RQ3 final detector: ")
    meta = json.loads((out / f"detector_final_clipped_{STEM}.meta.json").read_text())
    assert meta["variant"] == "clip_to_train" and meta["outputs"]["shift"].endswith(f"detector_final_shift_{STEM}.csv")
    assert meta["shift_table"]["features"] == list(SHIFT_FEATURES)
    assert "variant" not in json.loads((out / f"detector_final_{STEM}.meta.json").read_text())


def test_clip_bounds_and_fits_ignore_amber_and_test_rows(tmp_path, monkeypatch):
    p = synthetic_inputs(tmp_path, n_images=30, n_amber=20, seed=1)
    seen: list[pd.DataFrame] = []
    real = td.train_bounds

    def spy(df, features):
        seen.append(df)
        return real(df, features)

    monkeypatch.setattr(td, "train_bounds", spy)
    extra = ("--limit", "1000", "--n-boot", "50", "--clip-to-train")
    out1, out2 = tmp_path / "a", tmp_path / "b"
    assert td.main(_final_argv(p, out1, extra=extra)) == 0
    part = pd.read_csv(p["part"])
    train_images = set(part.image_id[part.partition == "train"])
    assert len(seen) == len(td.TASKS)  # one set of bounds per task
    assert all(set(df.image_id) <= train_images and set(df.split) <= {"random", "popular"} for df in seen)
    assert not any(df.image_id.str.startswith("AMBER").any() for df in seen)

    _push_out_of_range(p, amber_mass=0.01, pope_attn_scale=5.0)  # other AMBER and POPE test values only
    assert td.main(_final_argv(p, out2, extra=extra)) == 0
    sfx = f"{STEM}_limit1000.csv"
    for comp in ("coefficients", "cv"):
        f = f"detector_final_clipped_{comp}_{sfx}"
        assert (out1 / f).read_bytes() == (out2 / f).read_bytes()
    s1, s2 = (pd.read_csv(o / f"detector_final_shift_{sfx}", keep_default_na=False) for o in (out1, out2))
    train_cols = ["label", "population", "feature", "n_train", "train_mean", "train_sd", "train_min", "train_max"]
    pd.testing.assert_frame_equal(s1[train_cols], s2[train_cols])  # bounds and train scale unchanged
    assert not s1[f"{td.AMBER_TEST}_z_min"].equals(s2[f"{td.AMBER_TEST}_z_min"])  # the test columns did change
    t1, t2 = (pd.read_csv(o / f"detector_final_clipped_{sfx}") for o in (out1, out2))
    pd.testing.assert_frame_equal(t1[["C", "cv_auroc", "n_train"]], t2[["C", "cv_auroc", "n_train"]])


def test_clip_to_train_needs_features_rows():
    with pytest.raises(SystemExit):
        td.parse_args(["--model", "qwen", "--manifest", "m.csv", "--clip-to-train"])
    a = td.parse_args(["--rows", "r.csv", "--manifest", "m.csv", "--features-rows", "x.csv", "--clip-to-train"])
    assert a.clip_to_train
    assert not td.parse_args(["--rows", "r.csv", "--manifest", "m.csv", "--features-rows", "x.csv"]).clip_to_train
