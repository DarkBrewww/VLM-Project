"""vlmhall.rq2 on tiny synthetic RQ2 rows: loading and coverage, groups, CIs, the R2.3 band, the cross-family rule."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from vlmhall import rq2, stats
from vlmhall.manifests import make_item_key

SPLITS = ("adversarial", "popular", "random")
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
N_LAYERS = 8
# per-layer magnitude of the knockout push away from gt: a band at layers 2-3, a weak (< 10% of max) effect at 5
PROFILE = (0.0, 0.0, 2.0, 1.5, 0.0, 0.1, 0.0, 0.0)
ROW_COLUMNS = ("benchmark", "split", "question_id", "condition", "image_id", "item_key", "layer", "n_layers",
               "question", "gt_answer", "pred_answer", "yes_logit", "no_logit", "p_yes", "correct", "logp_gt",
               "delta_logp_gt", "attn_image_mass", "attn_text_mass", "model", "dtype")
N_BOOT = 1000


def make_manifest(n_yes: int = 6, n_no: int = 6, splits: Sequence[str] = SPLITS) -> pd.DataFrame:
    """POPE-like: the same n_yes yes questions in every split (shared item_key), n_no split-specific no questions."""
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
    return df


def intended_outcome(answer: str, question: str) -> str:
    """yes question i: FN if i % 4 == 0 else TP; no question j: FP if j % 3 == 0 else TN."""
    k = int("".join(ch for ch in question if ch.isdigit()))
    if answer == "yes":
        return "FN" if k % 4 == 0 else "TP"
    return "FP" if k % 3 == 0 else "TN"


GAP0 = {"TP": 2.0, "FN": -1.5, "FP": 1.0, "TN": -2.0}


def logp(gap: float, gt: str) -> float:
    """log p_2way(gt) for yes - no logit gap `gap`."""
    return float(-np.logaddexp(0.0, -gap)) if gt == "yes" else float(-np.logaddexp(0.0, gap))


def _row(m: Mapping[str, str], condition: str, layer: int | str, gap: float, n_layers: int, model_id: str,
         delta: float | str, image: Sequence[float] | None) -> dict[str, str]:
    p = float(1.0 / (1.0 + np.exp(-gap)))
    pred = "yes" if p > 0.5 else "no"
    return {"benchmark": "pope", "split": m["split"], "question_id": m["question_id"], "condition": condition,
            "image_id": m["image_id"], "item_key": m["item_key"], "layer": str(layer), "n_layers": str(n_layers),
            "question": m["question"], "gt_answer": m["answer"], "pred_answer": pred, "yes_logit": str(gap / 2),
            "no_logit": str(-gap / 2), "p_yes": str(p), "correct": str(int(pred == m["answer"])),
            "logp_gt": str(logp(gap, m["answer"])), "delta_logp_gt": str(delta),
            "attn_image_mass": "" if image is None else json.dumps([float(v) for v in image]),
            "attn_text_mass": "" if image is None else json.dumps([1.0 - float(v) for v in image]),
            "model": model_id, "dtype": "float16"}


def make_rows(manifest: pd.DataFrame, profile: Sequence[float] = PROFILE, model_id: str = MODEL_ID,
              seed: int = 0) -> pd.DataFrame:
    """RQ2 rows as read_results returns them (all strings): rq2_unmasked then knockout_L00.. per question.

    Knockout gap = unmasked gap - sign(gt) * profile[l] + 0.01 * seeded noise, so the drop follows `profile`.
    Image attention mass = 0.1 + 0.02 * (l % 3), minus 0.03 on FP questions.
    """
    n_layers = len(profile)
    rng = np.random.default_rng(seed)
    recs = []
    for _, m in manifest.iterrows():
        outcome = intended_outcome(m["answer"], m["question"])
        g0 = GAP0[outcome] + 0.05 * (int(m["question_id"]) % 3)
        image = [0.1 + 0.02 * (lay % 3) - (0.03 if outcome == "FP" else 0.0) for lay in range(n_layers)]
        recs.append(_row(m, rq2.UNMASKED, "", g0, n_layers, model_id, "", image))
        sign = 1.0 if m["answer"] == "yes" else -1.0
        lp0 = float(recs[-1]["logp_gt"])
        for lay in range(n_layers):
            g = g0 - sign * profile[lay] + 0.01 * rng.normal()
            recs.append(_row(m, rq2.knockout_condition(lay), lay, g, n_layers, model_id, logp(g, m["answer"]) - lp0,
                             None))
    return pd.DataFrame(recs, columns=list(ROW_COLUMNS))


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return make_manifest()


@pytest.fixture(scope="module")
def rows(manifest: pd.DataFrame) -> pd.DataFrame:
    return make_rows(manifest)


@pytest.fixture(scope="module")
def data(rows: pd.DataFrame, manifest: pd.DataFrame) -> rq2.RQ2Data:
    return rq2.prepare(rows, manifest)


# --------------------------------------------------------------------------- conditions and cells

def test_condition_names_round_trip() -> None:
    assert rq2.knockout_condition(3) == "knockout_L03" and rq2.knockout_condition(12) == "knockout_L12"
    assert rq2.condition_layer("knockout_L03") == 3 and rq2.condition_layer(rq2.UNMASKED) is None
    for bad in ("knockout_L3", "knockout_Lx", "original", "knockout_L-1", "knockout_L1x"):
        with pytest.raises(ValueError):
            rq2.condition_layer(bad)
    with pytest.raises(ValueError):
        rq2.knockout_condition(-1)


def test_parse_layer_list() -> None:
    np.testing.assert_array_equal(rq2.parse_layer_list("[0.5, 0.25]", 2), [0.5, 0.25])
    for bad in ("", "[0.5]", "[0.5, NaN]", "{}", "[\"a\", 1]", "nan", "[[1], [2]]"):
        assert rq2.parse_layer_list(bad, 2) is None, bad


# --------------------------------------------------------------------------- prepare

def test_prepare_complete(data: rq2.RQ2Data, manifest: pd.DataFrame) -> None:
    assert not data.partial and data.n_layers == N_LAYERS and data.model == MODEL_ID
    assert len(data.questions) == len(manifest) == 36
    assert len(data.knockout) == 36 * N_LAYERS
    assert data.image_mass.shape == data.text_mass.shape == (36, N_LAYERS)
    assert rq2.outcome_counts(data.questions) == {"n": 36, "TP": 12, "FP": 6, "TN": 12, "FN": 6, "correct": 24,
                                                  "incorrect": 12}
    cov = data.coverage
    assert cov["n_keys_complete"] == 36 and cov["nan_rows"]["n"] == 0 and cov["orphan_knockout_rows"]["n"] == 0
    assert cov["delta_check"]["max_abs_err"] < 1e-12
    assert cov["attention_mass_sum_max_abs_err"] < 1e-12
    assert set(data.knockout["layer"]) == set(range(N_LAYERS))
    # item_key from the manifest, questions in manifest order
    assert data.questions["item_key"].tolist() == manifest["item_key"].tolist()


def test_groups_come_from_the_unmasked_prediction(rows: pd.DataFrame, manifest: pd.DataFrame,
                                                  data: rq2.RQ2Data) -> None:
    want = [intended_outcome(a, q) for a, q in zip(manifest["answer"], manifest["question"], strict=True)]
    assert data.questions["outcome"].tolist() == want
    # flip one question's unmasked prediction: only its group changes (TN -> FP), knockouts follow it
    r = rows.copy()
    sel = (r["split"] == "random") & (r["question_id"] == "8") & (r["condition"] == rq2.UNMASKED)
    assert r.loc[sel, "pred_answer"].item() == "no"
    gap = 0.5
    r.loc[sel, ["yes_logit", "no_logit", "pred_answer", "p_yes"]] = [str(gap / 2), str(-gap / 2), "yes",
                                                                     str(1 / (1 + np.exp(-gap)))]
    lp0 = logp(gap, "no")
    r.loc[sel, "logp_gt"] = str(lp0)
    ko = (r["split"] == "random") & (r["question_id"] == "8") & (r["condition"] != rq2.UNMASKED)
    r.loc[ko, "delta_logp_gt"] = [str(float(v) - lp0) for v in r.loc[ko, "logp_gt"]]
    d = rq2.prepare(r, manifest)
    q = d.questions.set_index(["split", "question_id"])
    assert q.loc[("random", "8"), "outcome"] == "FP"
    assert rq2.outcome_counts(d.questions)["FP"] == 7
    assert set(d.knockout.loc[(d.knockout["split"] == "random") & (d.knockout["question_id"] == "8"), "outcome"]) \
        == {"FP"}


def test_prepare_missing_rows_raise_unless_allow_partial(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    drop_ko = (rows["split"] == "popular") & (rows["question_id"] == "2") & (rows["condition"] == "knockout_L05")
    drop_u = (rows["split"] == "random") & (rows["question_id"] == "9") & (rows["condition"] == rq2.UNMASKED)
    r = rows[~(drop_ko | drop_u)]
    with pytest.raises(rq2.MissingDataError, match="allow-partial") as e:
        rq2.prepare(r, manifest)
    assert "random/9" in str(e.value)
    d = rq2.prepare(r, manifest, allow_partial=True)
    assert d.partial and len(d.questions) == 35
    cov = d.coverage
    assert cov["n_keys_complete"] == 34
    assert cov["missing_unmasked"] == {"n": 1, "examples": ["random/9"]}
    assert cov["orphan_knockout_rows"]["n"] == N_LAYERS  # random/9's knockouts have no unmasked reference
    assert cov["per_knockout_layer"]["knockout_L05"]["n_missing"] == 2
    assert "popular/2" in cov["per_knockout_layer"]["knockout_L05"]["missing_examples"]
    kc = rq2.knockout_curves(d, n_boot=N_BOOT)
    all5 = kc[(kc["layer"] == 5) & (kc["group"] == "all")].iloc[0]
    all4 = kc[(kc["layer"] == 4) & (kc["group"] == "all")].iloc[0]
    assert (all5["n"], all4["n"]) == (34, 35)  # n per cell says how much is there


def test_limit_selects_the_first_manifest_keys(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    d = rq2.prepare(rows, manifest, limit=5)
    assert not d.partial and len(d.questions) == 5
    assert d.coverage["n_rows_outside_manifest_selection"] == 31 * (1 + N_LAYERS)


def test_nan_row_counts_as_missing(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    r = rows.copy()
    bad = (r["split"] == "adversarial") & (r["question_id"] == "1") & (r["condition"] == "knockout_L02")
    r.loc[bad, "yes_logit"] = "nan"
    with pytest.raises(rq2.MissingDataError):
        rq2.prepare(r, manifest)
    d = rq2.prepare(r, manifest, allow_partial=True)
    assert d.coverage["nan_rows"] == {"n": 1, "rows": ["adversarial/1/knockout_L02"]}
    r = rows.copy()
    bad = (r["split"] == "adversarial") & (r["question_id"] == "1") & (r["condition"] == rq2.UNMASKED)
    r.loc[bad, "attn_image_mass"] = "[0.1]"  # wrong length
    d = rq2.prepare(r, manifest, allow_partial=True)
    assert d.coverage["invalid_unmasked"]["examples"] == ["adversarial/1"]


@pytest.mark.parametrize("change, match", [
    ("delta", "delta_logp_gt"),
    ("item_key", "item_key"),
    ("gt", "gt_answer"),
    ("model", "more than one model"),
    ("n_layers", "n_layers"),
    ("layer", "layer column"),
    ("duplicate", "repeat"),
])
def test_prepare_rejects_inconsistent_rows(rows: pd.DataFrame, manifest: pd.DataFrame, change: str,
                                           match: str) -> None:
    r = rows.copy()
    first_ko = r.index[r["condition"] == "knockout_L03"][0]
    if change == "delta":
        r.loc[first_ko, "delta_logp_gt"] = str(float(r.loc[first_ko, "delta_logp_gt"]) + 1e-3)
    elif change == "item_key":
        r.loc[first_ko, "item_key"] = "other|key"
    elif change == "gt":
        r.loc[r["question_id"] == "1", "gt_answer"] = "no"
    elif change == "model":
        r.loc[first_ko, "model"] = "Other/Model"
    elif change == "n_layers":
        r.loc[first_ko, "n_layers"] = "9"
    elif change == "layer":
        r.loc[first_ko, "layer"] = "4"
    elif change == "duplicate":
        r = pd.concat([r, r.loc[[first_ko]]], ignore_index=True)
    with pytest.raises(ValueError, match=match):
        rq2.prepare(r, manifest)


def test_missing_columns_raise(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="delta_logp_gt"):
        rq2.prepare(rows.drop(columns=["delta_logp_gt"]), manifest)
    with pytest.raises(ValueError, match="item_key"):
        rq2.prepare(rows, manifest.drop(columns=["item_key"]))


def test_manifest_outcome_crosscheck(rows: pd.DataFrame, manifest: pd.DataFrame) -> None:
    man = manifest.copy()
    man["outcome_qwen"] = [intended_outcome(a, q) for a, q in zip(man["answer"], man["question"], strict=True)]
    man.loc[0, "outcome_qwen"] = "FN" if man.loc[0, "outcome_qwen"] == "TP" else "TP"
    man.loc[1, "outcome_qwen"] = ""  # model not covered
    d = rq2.prepare(rows, man, outcome_column="outcome_qwen")
    chk = d.coverage["manifest_outcome_check"]
    assert (chk["n_compared"], chk["n_agree"], chk["n_disagree"], chk["n_not_available"]) == (35, 34, 1, 1)
    assert chk["disagreements"][0]["key"] == "adversarial/1"
    # the manifest column never changes the groups
    assert d.questions["outcome"].tolist() == rq2.prepare(rows, manifest).questions["outcome"].tolist()
    assert "manifest_outcome_check" not in rq2.prepare(rows, manifest, outcome_column="outcome_qwen").coverage


def test_rq1_outcome_crosscheck(data: rq2.RQ2Data) -> None:
    q = data.questions
    pred = q["pred_answer"].tolist()
    pred[2] = "yes" if pred[2] == "no" else "no"
    rq1_rows = pd.DataFrame({"split": q["split"], "question_id": q["question_id"], "condition": "original",
                             "gt_answer": q["answer"], "pred_answer": pred, "model": MODEL_ID})
    other = pd.DataFrame({"split": ["adversarial"], "question_id": ["1"], "condition": ["original"],
                          "gt_answer": ["yes"], "pred_answer": ["no"], "model": ["Other/Model"]})
    gray = rq1_rows.assign(condition="gray", pred_answer="yes")
    ref = rq2.rq1_outcomes(pd.concat([rq1_rows.head(30), other, gray], ignore_index=True), MODEL_ID)
    assert len(ref) == 30
    chk = rq2.crosscheck_outcomes(q, ref, "RQ1")
    assert (chk["n_compared"], chk["n_disagree"], chk["n_not_available"]) == (30, 1, 6)
    assert chk["disagreements"][0]["key"] == f"{q.loc[2, 'split']}/{q.loc[2, 'question_id']}"
    with pytest.raises(ValueError, match="pred_answer"):
        rq2.rq1_outcomes(rq1_rows.drop(columns=["pred_answer"]), MODEL_ID)


# --------------------------------------------------------------------------- per-layer statistics

def test_knockout_curves_cluster_ci_and_sign(data: rq2.RQ2Data) -> None:
    kc = rq2.knockout_curves(data, n_boot=N_BOOT, seed=0)
    assert len(kc) == N_LAYERS * len(rq2.GROUPS) and list(kc.columns) == rq2.CURVE_COLUMNS
    for layer in (2, 5):
        d = data.knockout[data.knockout["layer"] == layer]
        for grp, mask in (("all", np.ones(len(d), dtype=bool)), ("FP", (d["outcome"] == "FP").to_numpy()),
                          ("correct", d["correct"].to_numpy(dtype=bool))):
            x = d["delta_logp_gt"].to_numpy(float)[mask]
            ref = stats.bootstrap_ci(x, n_boot=N_BOOT, seed=0, groups=d["item_key"].to_numpy()[mask])
            row = kc[(kc["layer"] == layer) & (kc["group"] == grp)].iloc[0]
            assert row["mean_delta"] == pytest.approx(x.mean(), abs=1e-15)
            assert [row["delta_ci_lo"], row["delta_ci_hi"]] == ref["ci95"]
            assert row["drop"] == -row["mean_delta"]
            assert (row["drop_ci_lo"], row["drop_ci_hi"]) == (-row["delta_ci_hi"], -row["delta_ci_lo"])
            assert row["n"] == mask.sum() and row["n_clusters"] == ref["n_groups"] and row["n_fp"] == 6
    a = kc[kc["group"] == "all"].set_index("layer")
    assert a.loc[2, "n"] == 36 and a.loc[2, "n_clusters"] == 24  # 6 yes item_keys shared by 3 splits + 18 no
    assert a.loc[2, "drop"] > 0.5 and a.loc[2, "drop_ci_lo"] > 0  # masking hurts gt at the band layers
    assert a.loc[2, "rel_depth_start"] == 2 / N_LAYERS and a.loc[2, "rel_depth_end"] == 3 / N_LAYERS
    sizes = kc[kc["layer"] == 0].set_index("group")["n"].to_dict()
    assert sizes == {"all": 36, "TP": 12, "FP": 6, "TN": 12, "FN": 6, "correct": 24, "incorrect": 12}


def test_attention_curves(data: rq2.RQ2Data) -> None:
    ac = rq2.attention_curves(data, n_boot=N_BOOT, seed=0)
    assert set(ac["metric"]) == {rq2.ATTN_IMAGE} and len(ac) == N_LAYERS * len(rq2.GROUPS)
    fp = ac[(ac["layer"] == 1) & (ac["group"] == "FP")].iloc[0]
    tp = ac[(ac["layer"] == 1) & (ac["group"] == "TP")].iloc[0]
    assert fp["estimate"] == pytest.approx(0.12 - 0.03) and tp["estimate"] == pytest.approx(0.12)
    assert (fp["n"], tp["n"], fp["n_fp"]) == (6, 12, 6)
    mask = (data.questions["outcome"] == "TP").to_numpy()
    ref = stats.bootstrap_ci(data.image_mass[mask, 1], n_boot=N_BOOT, seed=0,
                             groups=data.questions["item_key"].to_numpy()[mask])
    assert [tp["ci_lo"], tp["ci_hi"]] == ref["ci95"] and tp["n_clusters"] == ref["n_groups"] == 4


def test_layer_contrasts(data: rq2.RQ2Data) -> None:
    ct = rq2.layer_contrasts(data, n_boot=N_BOOT, seed=0)
    assert len(ct) == N_LAYERS * 2 * len(rq2.CONTRASTS)
    assert set(ct.loc[ct["primary"], "contrast"]) == {"FP_vs_TP"}
    row = ct[(ct["layer"] == 2) & (ct["metric"] == rq2.DROP) & (ct["contrast"] == "FP_vs_TP")].iloc[0]
    d = data.knockout[data.knockout["layer"] == 2]
    drop = -d["delta_logp_gt"].to_numpy(float)
    fp, tp = (d["outcome"] == "FP").to_numpy(), (d["outcome"] == "TP").to_numpy()
    g = d["item_key"].to_numpy()
    ref = stats.unpaired_bootstrap_diff(drop[fp], drop[tp], n_boot=N_BOOT, seed=0, groups_a=g[fp], groups_b=g[tp])
    assert row["diff"] == pytest.approx(drop[fp].mean() - drop[tp].mean(), abs=1e-12)
    assert [row["ci_lo"], row["ci_hi"]] == ref["ci95"]
    assert (row["n_a"], row["n_b"], row["n_fp"]) == (6, 12, 6)
    ci = ct[(ct["layer"] == 0) & (ct["metric"] == rq2.ATTN_IMAGE) & (ct["contrast"] == "correct_vs_incorrect")]
    assert (ci["n_a"].item(), ci["n_b"].item()) == (24, 12)


def test_statistics_do_not_depend_on_row_order(rows: pd.DataFrame, manifest: pd.DataFrame,
                                               data: rq2.RQ2Data) -> None:
    shuffled = rows.sample(frac=1.0, random_state=7).reset_index(drop=True)
    d2 = rq2.prepare(shuffled, manifest)
    pd.testing.assert_frame_equal(rq2.knockout_curves(data, n_boot=N_BOOT), rq2.knockout_curves(d2, n_boot=N_BOOT))
    pd.testing.assert_frame_equal(rq2.attention_curves(data, n_boot=N_BOOT), rq2.attention_curves(d2, n_boot=N_BOOT))


# --------------------------------------------------------------------------- R2.3 band

def test_contiguous_runs_and_relative_interval() -> None:
    assert rq2.contiguous_runs([5, 1, 2, 2]) == [(1, 2), (5, 5)]
    assert rq2.contiguous_runs([]) == []
    assert rq2.relative_interval(3, 4, 10) == (Fraction(3, 10), Fraction(1, 2))
    with pytest.raises(ValueError):
        rq2.relative_interval(4, 3, 10)
    with pytest.raises(ValueError):
        rq2.relative_interval(0, 10, 10)


def test_band_rule() -> None:
    layers = np.arange(7)
    drop = [0.0, 0.5, 1.0, 0.05, 0.6, 0.2, 0.1]
    lo = [-0.1, 0.2, 0.8, 0.01, -0.1, 0.1, 0.05]
    hi = [0.1, 0.8, 1.2, 0.09, 1.3, 0.3, 0.15]
    b = rq2.image_access_band(layers, drop, lo, hi, 7)
    # 3: CI excludes 0 but < 10% of max; 4: >= 10% but CI includes 0; 6: exactly 10% of max counts
    assert b["layers"] == [1, 2, 5, 6] and b["runs"] == [[1, 2], [5, 6]]
    assert b["relative_runs"] == [[1 / 7, 3 / 7], [5 / 7, 1.0]]
    assert (b["max_drop"], b["peak_layer"], b["threshold"], b["reason"]) == (1.0, 2, 0.1, None)
    flags = {r["layer"]: (r["ci_excludes_0"], r["at_least_fraction_of_max"], r["in_band"]) for r in b["per_layer"]}
    assert flags[3] == (True, False, False) and flags[4] == (False, True, False) and flags[1] == (True, True, True)


def test_band_edge_cases() -> None:
    # no positive drop: CI excluding 0 below zero (masking helps) never makes a band
    b = rq2.image_access_band([0, 1], [-0.5, -0.1], [-0.7, -0.2], [-0.3, -0.05], 2)
    assert b["layers"] == [] and b["reason"] == "no layer has a positive mean drop"
    # a negative-drop layer whose CI excludes 0 is not in the band next to a positive one
    b = rq2.image_access_band([0, 1], [1.0, -0.5], [0.5, -0.7], [1.5, -0.3], 2)
    assert b["layers"] == [0]
    # a layer without data (NaN) is skipped, not the max
    b = rq2.image_access_band([0, 1, 2], [np.nan, 0.4, 0.3], [np.nan, 0.1, 0.2], [np.nan, 0.6, 0.4], 3)
    assert b["layers"] == [1, 2] and b["peak_layer"] == 1
    b = rq2.image_access_band([0], [np.nan], [np.nan], [np.nan], 1)
    assert b["layers"] == [] and b["max_drop"] is None and "finite" in b["reason"]
    b = rq2.image_access_band([0, 1], [0.5, 0.4], [-0.1, -0.2], [1.0, 0.9], 2)
    assert b["layers"] == [] and b["reason"] == "no layer meets both conditions"
    with pytest.raises(ValueError):
        rq2.image_access_band([0, 0], [1.0, 1.0], [0.5, 0.5], [1.5, 1.5], 2)
    with pytest.raises(ValueError):
        rq2.image_access_band([0, 2], [1.0, 1.0], [0.5, 0.5], [1.5, 1.5], 2)


def test_band_from_fixture_curves(data: rq2.RQ2Data) -> None:
    kc = rq2.knockout_curves(data, n_boot=N_BOOT)
    band = rq2.band_from_curves(kc, data.n_layers)
    assert band["group"] == "all" and band["runs"] == [[2, 3]] and band["peak_layer"] == 2
    assert band["relative_runs"] == [[0.25, 0.5]]
    assert band["n_min"] == band["n_max"] == 36 and band["n_clusters_min"] == 24 and band["warning"] is None
    assert all(r["n"] == 36 and r["n_fp"] == 6 for r in band["per_layer"])
    layer5 = band["per_layer"][5]
    assert not layer5["at_least_fraction_of_max"] and not layer5["in_band"]  # weak effect, < 10% of the max
    text = rq2.band_text("qwen", band, 36)
    assert "layers 2-3" in text and "n = 36" in text and rq2.R2_5_STATEMENT in text
    fp_band = rq2.band_from_curves(kc, data.n_layers, group="FP")
    assert fp_band["group"] == "FP" and fp_band["n_max"] == 6
    one = rq2.band_from_curves(kc.assign(n_clusters=1), data.n_layers)
    assert one["warning"] is not None and "degenerate" in one["warning"]


# --------------------------------------------------------------------------- cross-family rule

def _b(family: str, n_layers: int, runs: list[list[int]]) -> dict:
    return {"family": family, "n_layers": n_layers, "runs": runs}


def test_cross_family_overlap() -> None:
    res = rq2.cross_family_consistency({"a": _b("A", 10, [[3, 4]]), "b": _b("B", 20, [[9, 9]]),
                                        "c": _b("C", 4, [])})
    assert res["consistent"] is True and res["reason"] is None
    assert res["n_families_analysed"] == 3 and res["n_families_with_band"] == 2
    pair = next(p for p in res["pairs"] if p["families"] == ["A", "B"])
    assert pair["overlaps"] and pair["overlap"] == [[0.45, 0.5]] and pair["overlap_length"] == pytest.approx(0.05)
    assert res["overlap_regions"] == [{"relative_depth": [0.45, 0.5], "families": ["A", "B"]}]
    assert res["families"]["A"]["relative_bands"] == [[0.3, 0.5]]
    assert "at least 2" in res["rule"] and "[l/L, (l+1)/L)" in res["rule"]
    text = rq2.cross_family_text(res)
    assert "consistent" in text and res["rule"] in text and rq2.R2_5_STATEMENT in text


def test_cross_family_touching_or_disjoint_is_not_consistent() -> None:
    # A covers [0.3, 0.5), B covers [0.5, 0.6): exact rational endpoints touch, no overlap
    res = rq2.cross_family_consistency({"a": _b("A", 10, [[3, 4]]), "b": _b("B", 20, [[10, 11]])})
    assert res["consistent"] is False and res["reason"] == "no two families' bands overlap"
    assert res["overlap_regions"] == [] and not res["pairs"][0]["overlaps"]
    res = rq2.cross_family_consistency({"a": _b("A", 10, [[3, 4]]), "b": _b("B", 20, [])})
    assert res["consistent"] is False and res["reason"] == "fewer than 2 families have a band"


def test_cross_family_needs_two_families() -> None:
    res = rq2.cross_family_consistency({"a": _b("A", 10, [[3, 4]])})
    assert res["consistent"] is None and "fewer than 2 families" in res["reason"]
    # two models of one family are one family: their bands are merged, never compared with each other
    res = rq2.cross_family_consistency({"a1": _b("A", 10, [[3, 4]]), "a2": _b("A", 10, [[4, 6]])})
    assert res["consistent"] is None and res["families"]["A"]["models"] == ["a1", "a2"]
    assert res["families"]["A"]["relative_bands"] == [[0.3, 0.7]]
    assert rq2.cross_family_consistency({})["consistent"] is None


def test_cross_family_three_way_regions() -> None:
    res = rq2.cross_family_consistency({"a": _b("A", 10, [[2, 5]]), "b": _b("B", 10, [[4, 7]]),
                                        "c": _b("C", 10, [[5, 5], [8, 8]])})
    assert res["consistent"] is True
    assert res["overlap_regions"] == [{"relative_depth": [0.4, 0.5], "families": ["A", "B"]},
                                      {"relative_depth": [0.5, 0.6], "families": ["A", "B", "C"]}]
