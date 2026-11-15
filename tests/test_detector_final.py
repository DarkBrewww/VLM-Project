"""P4-5 offline: the final RQ3 detector (vlmhall.detector R3-final helpers, scripts/train_detector.py --features-rows).

Synthetic data only: fake RQ1 rows (seven conditions), a fake POPE manifest and H3a partition, fake one-pass rows in the
scripts/run_rq3_features.py format (4 layers) for POPE and AMBER, and a fake amber_disc-format manifest.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlmhall import detector as D
from vlmhall.detector import evaluate, evaluate_vs_refs
from vlmhall.features import COUNTERFACTUALS, FEATURE_SETS, FEATURE_SETS_V2, onepass_features

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
N_LAYERS = 4
MODEL = "fake/model"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


td = _load("train_detector")


def _layers(rng: np.random.Generator, gap: float, attn_level: float) -> dict[str, float]:
    """Per-layer image-attention mass in [0, 1] and lens gaps ending at the final gap (as a real lens does)."""
    attn = np.clip(rng.normal(attn_level, 0.05, N_LAYERS), 0.0, 1.0)
    lens = np.append(rng.normal(0.0, 1.0, N_LAYERS - 1) + np.linspace(0, gap, N_LAYERS - 1), gap)
    return {**{f"attn_img_L{i}": float(v) for i, v in enumerate(attn)},
            **{f"lens_gap_L{i}": float(v) for i, v in enumerate(lens)}}


def _feature_row(rng, benchmark, split, qid, img, item_key, gt, gap, attn_level, model=MODEL) -> dict:
    return {"benchmark": benchmark, "split": split, "question_id": qid, "condition": "original", "image_id": img,
            "item_key": item_key, "question": "q?", "gt_answer": gt, "pred_answer": "yes" if gap > 0 else "no",
            "yes_logit": gap / 2, "no_logit": -gap / 2, "p_yes": 1 / (1 + np.exp(-gap)), "correct": 1,
            "yes_no_mass": rng.uniform(0.95, 1.0), "ref_abs_diff_p_yes": rng.uniform(0, 1e-3), "n_layers": N_LAYERS,
            "attn_implementation": "eager", "model": model, "dtype": "float32", **_layers(rng, gap, attn_level)}


def synthetic_inputs(tmp: Path, n_images: int = 40, n_amber: int = 30, seed: int = 0) -> dict[str, Path]:
    """Write fake RQ1 rows, POPE manifest, partition, POPE + AMBER feature rows and an AMBER manifest into tmp.

    Hallucination-prone "no" questions (latent h) get a positive gap, little reliance (small counterfactual moves) and
    low image attention; AMBER existence questions (all gt "no") follow the same rule.
    """
    rng = np.random.default_rng(seed)
    rows, man, frows = [], [], []
    images = [f"img{i:03d}" for i in range(n_images)]
    qid = 0
    for split in ("adversarial", "popular", "random"):
        for img in images:
            for gt in ("yes", "no"):
                qid += 1
                h = gt == "no" and rng.random() < 0.3
                gap = rng.normal(3.0, 1.0) if gt == "yes" else (rng.normal(0.8, 0.6) if h else rng.normal(-3, 1))
                q = f"Is there a thing{qid % 7} in the image?"
                key = f"{img}|{q.lower()}"
                man.append({"benchmark": "pope", "split": split, "question_id": str(qid), "image_id": img,
                            "question": q, "answer": gt, "item_key": key})
                for cond in ("original", *COUNTERFACTUALS):
                    g = gap if cond == "original" else gap - np.sign(gap) * abs(rng.normal(0.2 if h else 2.0, 0.3))
                    rows.append({"benchmark": "pope", "split": split, "question_id": str(qid), "image_id": img,
                                 "condition": cond, "gt_answer": gt, "pred_answer": "yes" if g > 0 else "no",
                                 "yes_logit": g / 2, "no_logit": -g / 2, "yes_no_mass": rng.uniform(0.95, 1.0),
                                 "model": MODEL})
                frows.append(_feature_row(rng, "pope", split, str(qid), img, key, gt, gap, 0.1 if h else 0.3))
    part = pd.DataFrame({"image_id": images, "partition": ["train" if i % 2 == 0 else "test"
                                                           for i in range(n_images)]})
    arows, aman = [], []
    aq = 1000
    for i in range(1, n_amber + 1):
        img = f"AMBER_{i}"
        for split, gt in (("existence", "no"), ("existence", "no"), ("attribute", "yes"), ("attribute", "no"),
                          ("relation", "yes")):
            aq += 1
            h = rng.random() < 0.35
            gap = (rng.normal(0.8, 0.6) if h else rng.normal(-3, 1)) if gt == "no" else rng.normal(2.0, 1.5)
            aman.append({"benchmark": "amber", "split": split, "question_id": str(aq), "image_id": img,
                         "question": "q?", "answer": gt, "amber_type": f"discriminative-{split}",
                         "image_file": f"{img}.jpg"})
            arows.append(_feature_row(rng, "amber", split, str(aq), img, "", gt, gap, 0.1 if h else 0.3))
    paths = {k: tmp / f"{k}.csv" for k in ("rows", "pope_fake", "part", "pope_feats", "amber_feats", "amber_man")}
    for k, df in (("rows", pd.DataFrame(rows)), ("pope_fake", pd.DataFrame(man)), ("part", part),
                  ("pope_feats", pd.DataFrame(frows)), ("amber_feats", pd.DataFrame(arows)),
                  ("amber_man", pd.DataFrame(aman))):
        df.to_csv(paths[k], index=False, lineterminator="\n")
    return paths


def _final_argv(p: dict[str, Path], out: Path, amber: bool = True, extra: tuple[str, ...] = ()) -> list[str]:
    feats = [str(p["pope_feats"])] + ([str(p["amber_feats"])] if amber else [])
    return ["--rows", str(p["rows"]), "--manifest", str(p["pope_fake"]), "--partition", str(p["part"]),
            "--features-rows", *feats, "--amber-manifest", str(p["amber_man"]), "--out", str(out), *extra]


def _amber_table(splits, gts, preds, images=None) -> pd.DataFrame:
    n = len(splits)
    return pd.DataFrame({"split": splits, "question_id": [str(i) for i in range(n)],
                         "image_id": images or [f"AMBER_{i // 2}" for i in range(n)],
                         "gt_yes": gts, "pred_yes": preds, "outcome": ["?"] * n})


# --------------------------------------------------------------------------- AMBER label rules

AMBER_SPLITS = ["existence", "existence", "attribute", "attribute", "attribute", "relation", "relation", "relation"]
AMBER_GT = [0, 0, 1, 0, 0, 1, 0, 1]
AMBER_PRED = [1, 0, 1, 1, 0, 0, 1, 1]


def test_amber_fp_all_is_the_pope_rule_on_every_split():
    f = _amber_table(AMBER_SPLITS, AMBER_GT, AMBER_PRED)
    f["fp"] = 0  # a stale column is overwritten from gt_yes / pred_yes
    t = D.amber_test_set(f, "fp", "all")
    assert list(t.split) == AMBER_SPLITS and list(t.question_id) == list(f.question_id)  # all items, all splits
    assert list(t.fp) == [1, 0, 0, 1, 0, 0, 1, 0]  # gt "no" and answered "yes"; a gt-"yes" "yes" (TP) is 0
    assert set(t.split[t.fp == 1]) == {"existence", "attribute", "relation"}  # FPs counted on every split
    assert D.amber_test_set(f, "fp").equals(t)  # population defaults to "all"


def test_amber_fp_pred_yes_is_fp_vs_tp_among_yes_answers_of_every_split():
    f = _amber_table(AMBER_SPLITS, AMBER_GT, AMBER_PRED)
    t = D.amber_test_set(f, "fp", "pred_yes")
    assert (t.pred_yes == 1).all() and len(t) == sum(AMBER_PRED)  # only the "yes" answers
    assert list(t.question_id) == [q for q, p in zip(f.question_id, AMBER_PRED, strict=True) if p]
    assert list(t.split) == ["existence", "attribute", "attribute", "relation", "relation"]
    assert list(t.fp) == [1, 0, 1, 1, 0]  # fp = gt "no"; both classes present once attribute/relation are in
    with pytest.raises(ValueError, match="no AMBER items"):
        D.amber_test_set(_amber_table(["existence", "attribute"], [0, 1], [0, 0]), "fp", "pred_yes")


def test_amber_existence_gt_yes_follows_the_same_rule():
    # no existence-only assumption remains: an existence question with gt "yes" is a TP / FN like any other item
    f = _amber_table(["existence", "existence", "relation"], [1, 0, 0], [1, 1, 0])
    assert list(D.amber_test_set(f, "fp", "all").fp) == [0, 1, 0]
    assert list(D.amber_test_set(f, "fp", "pred_yes").fp) == [0, 1]
    assert list(D.amber_test_set(f, "error", "all").error) == [0, 1, 0]


def test_amber_error_is_any_wrong_answer_on_all_items():
    f = _amber_table(["existence", "existence", "attribute", "attribute", "relation", "relation"],
                     [0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 1, 1])
    f["error"] = 0  # a stale column is overwritten from gt_yes / pred_yes
    t = D.amber_test_set(f, "error", "all")
    assert len(t) == len(f) and set(t.split) == {"existence", "attribute", "relation"}
    assert list(t.error) == [1, 0, 1, 0, 0, 1]
    for label, pop in (("fn", "all"), ("error", "pred_yes"), ("fp", "existence")):
        with pytest.raises(ValueError, match="no AMBER rule"):
            D.amber_test_set(f, label, pop)
    with pytest.raises(ValueError, match="lack columns"):
        D.amber_test_set(f.drop(columns="pred_yes"), "error", "all")


def test_amber_tasks_and_zero_pass_sets():
    assert D.AMBER_TEST_TASKS == {("fp", "all"): "all", ("error", "all"): "all", ("fp", "pred_yes"): "pred_yes"}
    assert set(D.AMBER_TEST_TASKS) == set(td.TASKS)  # every POPE task has its AMBER test
    assert "existence" not in D.AMBER_TEST_TASKS.values() and not hasattr(D, "AMBER_EXISTENCE")
    zp = D.zero_pass_sets(FEATURE_SETS_V2)
    assert list(zp) == ["confidence", "cheap", "onepass"]
    assert zp["onepass"] == FEATURE_SETS_V2["onepass"]
    assert set(td.REFERENCE_SETS) <= set(zp)  # the paired references exist on AMBER


def test_first_per_split_keeps_manifest_order():
    m = pd.DataFrame({"split": ["a", "a", "a", "b", "b", "c", "a"], "question_id": list("1234567")})
    out = D.first_per_split(m, 2)
    assert list(out.question_id) == ["1", "2", "4", "5", "6"]
    with pytest.raises(ValueError):
        D.first_per_split(m, 0)


def test_align_to_manifest_orders_drops_and_checks(tmp_path):
    p = synthetic_inputs(tmp_path, n_images=2, n_amber=3)
    one = onepass_features(pd.read_csv(p["amber_feats"], dtype=str, keep_default_na=False))
    man = pd.read_csv(p["amber_man"], dtype=str, keep_default_na=False)
    sub = man.iloc[[4, 0, 2]]
    out = D.align_to_manifest(one.iloc[::-1], sub)
    assert list(out.question_id) == list(sub.question_id)  # manifest order; rows of other items dropped
    with pytest.raises(ValueError, match="no feature row"):
        D.align_to_manifest(one[one.question_id != sub.question_id.iloc[0]], sub)
    bad = sub.copy()
    bad.loc[bad.index[0], "answer"] = "yes" if bad.answer.iloc[0] == "no" else "no"
    with pytest.raises(ValueError, match="gt answer"):
        D.align_to_manifest(one, bad)
    bad = sub.copy()
    bad.loc[bad.index[1], "image_id"] = "AMBER_999"
    with pytest.raises(ValueError, match="image_id"):
        D.align_to_manifest(one, bad)


def test_check_disjoint_refuses_shared_images_and_keys():
    tr = pd.DataFrame({"split": ["random"], "question_id": ["1"], "image_id": ["img0"]})
    D.check_disjoint(tr, pd.DataFrame({"split": ["existence"], "question_id": ["1"], "image_id": ["AMBER_1"]}))
    with pytest.raises(ValueError, match="images"):
        D.check_disjoint(tr, pd.DataFrame({"split": ["existence"], "question_id": ["2"], "image_id": ["img0"]}))
    with pytest.raises(ValueError, match="keys"):
        D.check_disjoint(tr, pd.DataFrame({"split": ["random"], "question_id": ["1"], "image_id": ["AMBER_1"]}))


def test_evaluate_vs_refs_matches_evaluate():
    rng = np.random.default_rng(2)
    y = rng.random(240) < 0.25
    s, r1, r2 = (np.clip(y * w + rng.random(240) * (1 - w), 0, 1) for w in (0.4, 0.2, 0.0))
    g = np.arange(240) // 4
    rec = evaluate_vs_refs(y, s, g, {"confidence": r1, "cheap": r2}, n_boot=1000, seed=0)
    a = evaluate(y, s, g, ref_score=r1, n_boot=1000, seed=0)
    b = evaluate(y, s, g, ref_score=r2, n_boot=1000, seed=0)
    assert rec["n_test"] == 240 and rec["n_test_images"] == 60 and rec["auroc"] == a["auroc"]
    assert rec["auroc_ci_lo"] == a["auroc_ci_lo"] and rec["ece_ci_hi"] == a["ece_ci_hi"]
    assert rec["auroc_diff_vs_confidence"] == a["auroc_diff_vs_ref"]
    assert rec["p_at_90r_diff_vs_cheap_ci_lo"] == b["p_at_90r_diff_ci_lo"]
    assert rec["small_n"] == (a["n_pos"] < D.SMALL_N_POS)
    with pytest.raises(ValueError):
        evaluate_vs_refs(y, s, g, {}, n_boot=1000)


# --------------------------------------------------------------------------- script

def test_final_detector_end_to_end_and_v1_rows_unchanged(tmp_path):
    p = synthetic_inputs(tmp_path)
    out = tmp_path / "rq3"
    assert td.main(_final_argv(p, out)) == 0
    t = pd.read_csv(out / "detector_final_pope_fake.csv")
    pope, amber = t[t.test_set == td.POPE_TEST], t[t.test_set == td.AMBER_TEST]
    assert len(pope) == len(td.TASKS) * len(FEATURE_SETS_V2) and len(amber) == 3 * 3
    assert set(amber.feature_set) == {"confidence", "cheap", "onepass"} and (amber.extra_passes == 0).all()
    got = set(zip(amber.label, amber.population, amber.test_population, strict=True))
    assert got == {("fp", "all", "all"), ("error", "all", "all"), ("fp", "pred_yes", "pred_yes")}
    man = pd.read_csv(p["amber_man"], dtype=str)
    a_one = onepass_features(pd.read_csv(p["amber_feats"], dtype=str, keep_default_na=False))
    n_yes, n_fp = int(a_one.pred_yes.sum()), int(((a_one.gt_yes == 0) & (a_one.pred_yes == 1)).sum())
    fp_all, fp_yes = amber[amber.population == "all"], amber[amber.population == "pred_yes"]
    assert fp_all[fp_all.label == "fp"].n_test.unique().tolist() == [len(man)]  # every item, not existence only
    assert fp_all[fp_all.label == "fp"].n_test_pos.unique().tolist() == [n_fp]
    assert fp_yes.n_test.unique().tolist() == [n_yes] and fp_yes.n_test_pos.unique().tolist() == [n_fp]
    assert 0 < n_fp < n_yes  # both classes among the "yes" answers
    assert amber[amber.label == "error"].n_test.unique().tolist() == [len(man)]
    assert (t[t.feature_set == "confidence"].auroc_diff_vs_confidence == 0).all()
    assert (t[t.feature_set == "cheap"].auroc_diff_vs_cheap == 0).all()
    # training columns are shared by the POPE and AMBER rows of a fit
    keys = ["label", "population", "feature_set"]
    m = amber.merge(pope, on=keys, suffixes=("", "_pope"))
    assert len(m) == len(amber) and (m.C == m.C_pope).all() and (m.n_train == m.n_train_pope).all()

    # the v1 sets on the POPE test give the v1 rows
    v1_out = tmp_path / "v1"
    assert td.main(["--rows", str(p["rows"]), "--manifest", str(p["pope_fake"]), "--partition", str(p["part"]),
                    "--out", str(v1_out)]) == 0
    v1 = pd.read_csv(v1_out / "detector_v1_pope_fake.csv")
    sub = pope[pope.feature_set.isin(FEATURE_SETS)][v1.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub, v1, check_dtype=False)
    assert not list(v1_out.glob("detector_final*"))

    preds = pd.read_csv(out / "detector_final_predictions_pope_fake.csv", dtype={"question_id": str})
    ap = preds[preds.test_set == td.AMBER_TEST]
    assert set(ap.split[ap.label == "fp"]) == {"existence", "attribute", "relation"}
    yes_keys = set(a_one.question_id[a_one.pred_yes == 1])
    assert set(ap.question_id[ap.population == "pred_yes"]) == yes_keys
    assert set(preds.split[preds.test_set == td.POPE_TEST]) == {"adversarial"}
    md = (out / "detector_final_pope_fake.md").read_text(encoding="utf-8")
    assert "## POPE H3a test" in md and "## AMBER discriminative" in md and "Not run" not in md
    meta = json.loads((out / "detector_final_pope_fake.meta.json").read_text())
    assert meta["detector"] == "final" and meta["counts"]["amber"]["n"] == len(man)
    assert meta["amber_tasks"] == {"fp/all": "fp/all", "error/all": "error/all", "fp/pred_yes": "fp/pred_yes"}
    assert set(meta["amber_label_rules"]) == {"fp/all", "fp/pred_yes", "error/all"}
    assert not any("pred_yes" in s or "existence" in s for s in meta["not_tested_on_amber"])
    assert meta["feature_rows"]["n_layers"] == [N_LAYERS] and meta["feature_rows"]["n_rows"]["amber"] == len(man)
    assert set(meta["feature_sets"]) == set(FEATURE_SETS_V2)
    for name in ("coefficients", "cv"):
        c = pd.read_csv(out / f"detector_final_{name}_pope_fake.csv")
        assert set(c.feature_set) == set(FEATURE_SETS_V2)


def test_amber_is_never_used_for_training_or_cv(tmp_path, monkeypatch):
    p = synthetic_inputs(tmp_path, n_images=30, n_amber=20, seed=1)
    seen: list[pd.DataFrame] = []
    real_fit = td.fit_detector

    def spy(train, features, label, seed=0, **kw):
        seen.append(train)
        return real_fit(train, features, label, seed=seed, **kw)

    monkeypatch.setattr(td, "fit_detector", spy)
    out = tmp_path / "a"
    assert td.main(_final_argv(p, out, extra=("--limit", "1000", "--n-boot", "50"))) == 0
    part = pd.read_csv(p["part"])
    train_images = set(part.image_id[part.partition == "train"])
    assert seen and all(set(df.image_id) <= train_images for df in seen)
    assert all(set(df.split) <= {"random", "popular"} for df in seen)

    # different AMBER rows leave every fit (C, CV table, coefficients) and every POPE row unchanged
    a = pd.read_csv(p["amber_feats"], dtype=str, keep_default_na=False)
    flip = a.split == "existence"
    a.loc[flip, "yes_logit"], a.loc[flip, "no_logit"] = a.loc[flip, "no_logit"], a.loc[flip, "yes_logit"]
    a.loc[flip, "pred_answer"] = a.loc[flip, "pred_answer"].map({"yes": "no", "no": "yes"})
    a.to_csv(p["amber_feats"], index=False, lineterminator="\n")
    out2 = tmp_path / "b"
    assert td.main(_final_argv(p, out2, extra=("--limit", "1000", "--n-boot", "50"))) == 0
    for name in ("coefficients", "cv"):
        f = f"detector_final_{name}_pope_fake_limit1000.csv"
        assert (out / f).read_bytes() == (out2 / f).read_bytes()
    t1, t2 = (pd.read_csv(o / "detector_final_pope_fake_limit1000.csv") for o in (out, out2))
    pd.testing.assert_frame_equal(t1[t1.test_set == td.POPE_TEST], t2[t2.test_set == td.POPE_TEST])
    assert not t1[t1.test_set == td.AMBER_TEST].equals(t2[t2.test_set == td.AMBER_TEST])


def test_run_task_final_refuses_amber_images_in_training():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame({"split": ["random"] * 4, "question_id": list("1234"), "image_id": ["AMBER_1"] * 4,
                       "fp": [0, 1, 0, 1], "top1": rng.random(4)})
    amber = pd.DataFrame({"split": ["existence"], "question_id": ["9"], "image_id": ["AMBER_1"],
                          "gt_yes": [0], "pred_yes": [1]})
    with pytest.raises(ValueError, match="training data"):
        td.run_task_final(tr, tr, amber, "fp", "all", 1000, 0)


def test_limit_takes_the_first_k_of_each_split_and_amber_is_optional(tmp_path):
    p = synthetic_inputs(tmp_path, n_images=40, n_amber=10, seed=2)
    out = tmp_path / "rq3"
    assert td.main(_final_argv(p, out, amber=False, extra=("--limit", "60", "--n-boot", "50"))) == 0
    t = pd.read_csv(out / "detector_final_pope_fake_limit60.csv")
    assert set(t.test_set) == {td.POPE_TEST}
    meta = json.loads((out / "detector_final_pope_fake_limit60.meta.json").read_text())
    assert meta["counts"]["all"]["n"] == 3 * 60 and "amber" not in meta["counts"]
    assert meta["test_sets"][td.AMBER_TEST] is None
    md = (out / "detector_final_pope_fake_limit60.md").read_text(encoding="utf-8")
    assert "Not run: no AMBER rows" in md


def test_final_detector_refuses_bad_feature_rows(tmp_path):
    p = synthetic_inputs(tmp_path, n_images=10, n_amber=4, seed=3)
    f = pd.read_csv(p["pope_feats"], dtype=str, keep_default_na=False)
    f.iloc[:-1].to_csv(p["pope_feats"], index=False, lineterminator="\n")  # one POPE question without a row
    with pytest.raises(ValueError, match="no one-pass row"):
        td.main(_final_argv(p, tmp_path / "o1", amber=False))
    f.assign(model="other/model").to_csv(p["pope_feats"], index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="RQ1 rows"):
        td.main(_final_argv(p, tmp_path / "o2", amber=False))
    f.to_csv(p["pope_feats"], index=False, lineterminator="\n")
    a = pd.read_csv(p["amber_feats"], dtype=str, keep_default_na=False)
    a.iloc[1:].to_csv(p["amber_feats"], index=False, lineterminator="\n")  # one AMBER item without a row
    with pytest.raises(ValueError, match="no feature row"):
        td.main(_final_argv(p, tmp_path / "o3"))
    with pytest.raises(ValueError, match="no POPE rows"):
        td.main(["--rows", str(p["rows"]), "--manifest", str(p["pope_fake"]), "--partition", str(p["part"]),
                 "--features-rows", str(p["amber_feats"]), "--out", str(tmp_path / "o4")])


def test_parse_args_model_sets_the_default_rows():
    a = td.parse_args(["--model", "qwen", "--manifest", "m.csv"])
    assert a.rows == td.PROJECT_ROOT / "results" / "qwen" / "rq1" / "rows.csv" and a.features_rows is None
    a = td.parse_args(["--rows", "r.csv", "--manifest", "m.csv", "--features-rows", "x.csv", "y.csv"])
    assert a.rows == Path("r.csv") and a.features_rows == [Path("x.csv"), Path("y.csv")]
    with pytest.raises(SystemExit):
        td.parse_args(["--manifest", "m.csv"])


def test_markdown_report_formats_rows_and_missing_values():
    rec = {"test_set": td.AMBER_TEST, "label": "fp", "population": "all", "test_population": "all",
           "feature_set": "onepass", "extra_passes": 0, "n_test": 10, "n_test_pos": 3, "small_n": True, "C": 0.1,
           **{f"{m}{s}": v for m in D.METRIC_NAMES for s, v in (("", 0.5), ("_ci_lo", 0.4), ("_ci_hi", 0.6))},
           **{f"auroc_diff_vs_{r}{s}": v for r in td.REFERENCE_SETS
              for s, v in (("", 0.01), ("_ci_lo", -0.02), ("_ci_hi", float("nan")))}}
    md = td.markdown_report(pd.DataFrame([rec]), "T", ["note"])
    assert "Not run." in md  # no POPE rows in this table
    line = next(x for x in md.splitlines() if x.startswith("| fp"))
    assert "0.500 [0.400, 0.600]" in line and "10 (3, small n)" in line and line.count("n/a") == 2
