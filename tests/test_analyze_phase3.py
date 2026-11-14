"""scripts/analyze_bench.py and scripts/analyze_rq4_repro.py (P3-6): pure helpers on hand-computed fixtures, and both
CLIs end to end in a tmp dir (synthetic rows; no model, data download or network)."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from vlmhall import bench as B
from vlmhall import bench_metrics as BM
from vlmhall.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "phase3"
REAL_PUBLISHED = ROOT / "external" / "published_vcd_pai.csv"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ab() -> ModuleType:
    return _load("analyze_bench")


@pytest.fixture(scope="module")
def rq() -> ModuleType:
    return _load("analyze_rq4_repro")


# =========================================================================== analyze_bench: per-unit counts

def mme_frame() -> pd.DataFrame:
    """existence: image A both right, image B one right (acc 3/4, acc+ 1/2 -> 125); count: image C both right,
    image D both wrong, one answer unparseable (acc 2/4, acc+ 1/2 -> 100). Total 225."""
    rows = [("existence", "A", "yes", "yes"), ("existence", "A", "no", "no"),
            ("existence", "B", "yes", "Yes, it is."), ("existence", "B", "no", "yes"),
            ("count", "C", "yes", "yes"), ("count", "C", "no", "no"),
            ("count", "D", "yes", "no"), ("count", "D", "no", "maybe")]
    return pd.DataFrame([{"split": s, "image_id": i, "question_id": f"{i}{k}", "answer": a, "pred": p}
                         for k, (s, i, a, p) in enumerate(rows)])


def hb_frame() -> pd.DataFrame:
    """5 questions, 4 right (all 0.8); pairs VS_chart_0_0 right, VS_chart_0_1 wrong, VD_math_1_0 right (2/3);
    figures (VS figure 0 has none) VS_chart_0_1 wrong, VD_math_1_0 right, VD_math_1_1 right (2/3)."""
    rows = [("VS", "chart", "0", "0", "0", "yes", "yes"), ("VS", "chart", "0", "1", "0", "no", "no"),
            ("VS", "chart", "0", "1", "1", "yes", "no"), ("VD", "math", "1", "0", "0", "yes", "yes"),
            ("VD", "math", "1", "1", "0", "no", "no")]
    cols = ("category", "subcategory", "set_id", "figure_id", "hb_question_id", "answer", "pred")
    return pd.DataFrame([dict(zip(cols, r, strict=True)) for r in rows])


def amber_disc_frame() -> pd.DataFrame:
    """acc 3/5; "no" positive: truth no 3, answered no 3, right no 2 -> P = R = F1 = 2/3."""
    rows = [("yes", "yes"), ("no", "no"), ("no", "yes"), ("yes", "no"), ("no", "no")]
    return pd.DataFrame([{"amber_type": "discriminative-hallucination", "answer": a, "pred": p} for a, p in rows])


def vqa_frame() -> pd.DataFrame:
    """'Yes' vs ten 'yes' (1, normalised), 'two' vs ten '2' (1), 'cat' vs ten 'dog' (0): accuracy 2/3."""
    return pd.DataFrame({"pred": ["Yes", "two", "cat"],
                         "answers": [json.dumps(["yes"] * 10), json.dumps(["2"] * 10), json.dumps(["dog"] * 10)]})


class WordNLP:
    def nouns(self, text: str) -> list[str]:
        return text.split()

    def similarity(self, a: str, b: str) -> float:
        return 1.0 if a == b else 0.0


AMBER_ANN = [{"id": 1, "type": "generative", "truth": ["dog"], "hallu": ["cat"]},
             {"id": 2, "type": "generative", "truth": ["car"], "hallu": ["bus"]}]
AMBER_RES = BM.AmberResources(association={"dog": [], "cat": [], "car": [], "bus": []}, safe_words=[])
CHAIR_GT = {1: {"dog"}, 2: {"cat"}}


def stand_in_scoring() -> B.ScoringResources:
    return B.ScoringResources(chair_vocab=BM.read_chair_synonyms(), chair_lemmatize=lambda c: c.lower().split(),
                              chair_ground_truth=lambda ids: {int(i): CHAIR_GT[int(i)] for i in ids},
                              amber_annotations=AMBER_ANN, amber_resources=AMBER_RES, amber_nlp=WordNLP())


def test_headline_metrics_are_bench_headline_keys(ab: ModuleType) -> None:
    samples = {"mme_perception": {"perception_total": 1.0, "n_subtasks": 1}, "amber_disc": {"overall": {}}}
    for name, spec in B.BENCHMARKS.items():
        keys = set(B.headline(spec, {"scores": samples.get(name, {"x": 1})})) - {"n_subtasks"}
        assert set(ab.HEADLINE[name]) == keys, name
    assert set(ab.HEADLINE) == set(B.BENCHMARKS)


def test_mme_units_hand_computed(ab: ModuleType) -> None:
    frame = mme_frame()
    units = ab.mme_units(frame)
    assert len(units.counts) == 4 and sorted(units.strata.tolist()) == ["count", "count", "existence", "existence"]
    assert ab.point_estimates(units)["perception_total"] == pytest.approx(225.0)
    assert BM.mme_scores(frame)["perception_total"] == pytest.approx(225.0)


def test_unit_draws_stay_within_strata(ab: ModuleType) -> None:
    rng = np.random.default_rng(0)
    strata = np.array(["b", "a", "a", "b", "b"])
    for _ in range(50):
        idx = ab.unit_draws(5, strata, rng)
        assert sorted(strata[idx].tolist()) == ["a", "a", "b", "b", "b"]
    assert len(ab.unit_draws(7, None, rng)) == 7


def test_hallusionbench_units_hand_computed(ab: ModuleType) -> None:
    frame = hb_frame()
    est = ab.point_estimates(ab.hallusionbench_units(frame))
    scorer = BM.hallusionbench_scores(frame)
    assert est["all_accuracy"] == pytest.approx(0.8) == scorer["all_accuracy"]
    assert est["pair_accuracy"] == pytest.approx(2 / 3) == scorer["pair_accuracy"]
    assert est["figure_accuracy"] == pytest.approx(2 / 3) == scorer["figure_accuracy"]
    assert len(ab.hallusionbench_units(frame).counts) == 2  # two question sets


def test_amber_disc_and_vqa_units_hand_computed(ab: ModuleType) -> None:
    est = ab.point_estimates(ab.amber_disc_units(amber_disc_frame()))
    overall = BM.amber_disc_scores(amber_disc_frame())["overall"]
    assert est["accuracy"] == pytest.approx(0.6) == overall["accuracy"]
    assert est["f1"] == pytest.approx(2 / 3) == pytest.approx(overall["f1"])
    acc = ab.point_estimates(ab.vqa_units(vqa_frame()))["accuracy"]
    assert acc == pytest.approx(2 / 3) == BM.vqa_scores(vqa_frame(), normalize_unanimous=True)["accuracy"]


def test_generative_units_sum_to_the_scorer_totals(ab: ModuleType) -> None:
    chair = pd.DataFrame({"question_id": ["1", "2"], "pred": ["a dog and a cat", "a cat"]})
    vocab = BM.read_chair_synonyms()
    units = ab.chair_units(chair, CHAIR_GT, vocab, lambda c: c.lower().split())
    whole = BM.chair_scores(chair, CHAIR_GT, vocab, lambda c: c.lower().split())
    assert {k: int(units.counts[k].sum()) for k in ab.CHAIR_COUNTS} == {k: whole[k] for k in ab.CHAIR_COUNTS}
    assert ab.point_estimates(units) == pytest.approx({"chair_s": 0.5, "chair_i": 1 / 3, "recall": 1.0})
    amber = pd.DataFrame({"question_id": ["1", "2"], "pred": ["dog cat", "car"]})
    units = ab.amber_gen_units(amber, AMBER_ANN, AMBER_RES, WordNLP())
    whole = BM.amber_gen_scores(amber, AMBER_ANN, AMBER_RES, WordNLP())
    assert {k: int(units.counts[k].sum()) for k in ab.AMBER_GEN_COUNTS} == {k: whole[k] for k in ab.AMBER_GEN_COUNTS}
    assert ab.point_estimates(units) == pytest.approx({"chair": 1 / 3, "cover": 1.0, "hal": 0.5, "cog": 0.5})


def test_bootstrap_units_seeded_and_guarded(ab: ModuleType) -> None:
    units = ab.amber_disc_units(amber_disc_frame())
    a = ab.bootstrap_units(units, n_boot=1000, seed=3)
    b = ab.bootstrap_units(units, n_boot=1000, seed=3)
    assert a == b
    assert a["accuracy"]["ci_lo"] <= a["accuracy"]["estimate"] <= a["accuracy"]["ci_hi"]
    assert a["f1"]["n_boot_undefined"] >= 0 and a["accuracy"]["n_units"] == 5
    right = ab.amber_disc_units(pd.DataFrame({"amber_type": ["x"] * 4, "answer": ["yes"] * 4, "pred": ["yes"] * 4}))
    r = ab.bootstrap_units(right, n_boot=1000, seed=0)["accuracy"]
    assert (r["estimate"], r["ci_lo"], r["ci_hi"]) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        ab.bootstrap_units(units, n_boot=10, seed=0)
    assert ab.bootstrap_units(units, n_boot=10, seed=0, allow_small=True)["accuracy"]["n_units"] == 5
    empty = ab.Units(units.counts.iloc[0:0], units.metrics, "iid")
    assert math.isnan(ab.bootstrap_units(empty, n_boot=1000)["accuracy"]["ci_lo"])


def test_scores_json_check(ab: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / "scores.json"
    assert ab.scores_json_check(p, "vqav2_1000", "abc", 3) == ("absent", None)
    p.write_text(json.dumps({"method": "greedy", "rows": {"sha256": "abc", "n_rows_scored": 3},
                             "scores": {"accuracy": 0.5}}), encoding="utf-8")
    assert ab.scores_json_check(p, "vqav2_1000", "abc", 3) == ("fresh", {"accuracy": 0.5})
    assert ab.scores_json_check(p, "vqav2_1000", "abd", 3)[0] == "stale"
    assert ab.scores_json_check(p, "vqav2_1000", "abc", 4)[0] == "stale"
    p.write_text("{not json", encoding="utf-8")
    assert ab.scores_json_check(p, "vqav2_1000", "abc", 3) == ("unreadable", None)


# =========================================================================== analyze_bench end to end

def _manifests() -> dict[str, pd.DataFrame]:
    mme = mme_frame()
    mme_m = pd.DataFrame({"benchmark": "mme", "split": mme["split"], "question_id": mme["question_id"],
                          "image_id": mme["image_id"], "question": "q?", "answer": mme["answer"]})
    hb = hb_frame()
    hb_m = pd.DataFrame({"benchmark": "hallusionbench", "split": "image",
                         "question_id": [f"q{i}" for i in range(len(hb))], "image_id": "img", "question": "q?",
                         "answer": hb["answer"], **{c: hb[c] for c in ("category", "subcategory", "set_id",
                                                                       "figure_id", "hb_question_id")},
                         "visual_input": "1"})
    ad = amber_disc_frame()
    ad_m = pd.DataFrame({"benchmark": "amber", "split": "existence", "question_id": [str(100 + i) for i in range(5)],
                         "image_id": "AMBER_1", "question": "q?", "answer": ad["answer"],
                         "amber_type": ad["amber_type"]})
    ag_m = pd.DataFrame({"benchmark": "amber", "split": "generative", "question_id": ["1", "2"],
                         "image_id": ["AMBER_1", "AMBER_2"], "question": "Describe this image.", "answer": "",
                         "amber_type": "generative"})
    ch_m = pd.DataFrame({"benchmark": "chair", "split": "val2014", "question_id": ["1", "2"],
                         "image_id": ["COCO_val2014_000000000001", "COCO_val2014_000000000002"],
                         "question": "Please help me describe the image in detail.", "answer": "",
                         "coco_id": ["1", "2"]})
    vq = vqa_frame()
    vq_m = pd.DataFrame({"benchmark": "vqav2", "split": "val2014", "question_id": ["11", "12", "13"],
                         "image_id": "COCO_val2014_000000000001", "question": "q?", "answer": ["yes", "2", "dog"],
                         "answer_type": "other", "answers": vq["answers"]})
    return {"mme_perception": mme_m, "hallusionbench": hb_m, "amber_disc": ad_m, "amber_gen": ag_m,
            "chair_500": ch_m, "vqav2_1000": vq_m}


PREDS = {"mme_perception": ["yes", "no", "yes", "yes", "yes", "no", "no", "yes"],  # 225 as in mme_frame
         "hallusionbench": ["yes", "no", "no"],  # first 3 of 5 questions: partial
         "amber_disc": list(amber_disc_frame()["pred"]),
         "chair_500": ["a dog and a cat", "a cat"], "vqav2_1000": list(vqa_frame()["pred"])}


def write_bench_rows(path: Path, name: str, manifest: pd.DataFrame, preds: list[str], model_id: str) -> None:
    spec = B.BENCHMARKS[name]
    yesno = spec.kind == B.YESNO
    recs = []
    for (_, m), pred in zip(manifest.head(len(preds)).iterrows(), preds, strict=True):
        recs.append({**{c: "" for c in B.ROW_COLUMNS}, "benchmark": m["benchmark"], "split": m["split"],
                     "question_id": m["question_id"], "method": "greedy", "image_id": m["image_id"],
                     "kind": spec.kind, "question": m["question"], "gt_answer": m["answer"], "pred_answer": pred,
                     "p_yes": "0.5" if yesno else "", "n_new_tokens": "" if yesno else "3",
                     "stopped_on_eos": "" if yesno else "1", "method_applied": "1", "n_forwards": "1",
                     "runtime_s": "0.1", "n_visual_tokens": "4", "model": model_id, "dtype": "float32",
                     "prompt_template": "USER: <image>\nq?\nASSISTANT:"})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs, columns=list(B.ROW_COLUMNS)).to_csv(path, index=False, lineterminator="\n")


def test_analyze_bench_end_to_end(ab: ModuleType, tmp_path: Path) -> None:
    mdir, bench, out = tmp_path / "manifests", tmp_path / "bench_qwen", tmp_path / "out"
    mdir.mkdir()
    manifests = _manifests()
    for name, m in manifests.items():
        m.to_csv(mdir / f"{name}.csv", index=False, lineterminator="\n")
    for name, preds in PREDS.items():  # amber_gen has no folder: missing
        write_bench_rows(bench / name / "rows.csv", name, manifests[name], preds, "fixture/qwen")
    vqa_rows = bench / "vqav2_1000" / "rows.csv"
    (vqa_rows.parent / "scores.json").write_text(json.dumps(
        {"method": "greedy", "rows": {"sha256": sha256_file(vqa_rows), "n_rows_scored": 3},
         "scores": {"accuracy": 0.1}}), encoding="utf-8")  # fresh but wrong: status error
    (bench / "chair_500" / "scores.json").write_text(json.dumps(
        {"method": "greedy", "rows": {"sha256": "old", "n_rows_scored": 2}, "scores": {"chair_s": 0.9}}),
        encoding="utf-8")  # stale: ignored
    argv = ["--in", f"qwen={bench.as_posix()}", "--in", f"internvl={(tmp_path / 'nowhere').as_posix()}",
            "--manifest-dir", mdir.as_posix(), "--out", out.as_posix()]
    assert ab.main(argv, scoring=stand_in_scoring()) == 0
    for suffix in (".csv", ".md", ".meta.json"):
        assert (out / f"{ab.STEM}{suffix}").is_file()
    t = pd.read_csv(out / f"{ab.STEM}.csv", dtype=str, keep_default_na=False)
    assert len(t) == 3 * sum(len(v) for v in ab.HEADLINE.values())
    q = t[t["model"] == "qwen"].set_index(["benchmark", "metric"])
    assert q.loc[("mme_perception", "perception_total"), "status"] == "complete"
    assert float(q.loc[("mme_perception", "perception_total"), "estimate"]) == pytest.approx(225.0)
    hb = q.loc[("hallusionbench", "all_accuracy")]
    assert (hb["status"], hb["n_rows"], hb["n_manifest"]) == ("partial", "3", "5")
    assert float(hb["estimate"]) == pytest.approx(2 / 3)  # yes/yes, no/no, yes/no
    assert float(q.loc[("amber_disc", "f1"), "estimate"]) == pytest.approx(2 / 3)
    assert q.loc[("amber_gen", "chair"), "status"] == "missing" and q.loc[("amber_gen", "chair"), "estimate"] == ""
    ch = q.loc[("chair_500", "chair_i")]
    assert (ch["status"], ch["scores_json"]) == ("complete", "stale")
    assert float(ch["estimate"]) == pytest.approx(1 / 3)
    assert float(ch["ci_lo"]) <= float(ch["estimate"]) <= float(ch["ci_hi"])
    vq = q.loc[("vqav2_1000", "accuracy")]
    assert (vq["status"], vq["scores_json"]) == ("error", "mismatch")
    for model, reason in (("internvl", "not found"), ("llava", "no --in given")):
        rows = t[t["model"] == model]
        assert set(rows["status"]) == {"missing"} and rows["note"].str.contains(reason).all()
    md = (out / f"{ab.STEM}.md").read_text(encoding="utf-8")
    assert "| qwen |" in md and "*partial 3/5*" in md and "Flagged cells" in md
    meta = json.loads((out / f"{ab.STEM}.meta.json").read_text(encoding="utf-8"))
    assert meta["manifests"]["chair_500"]["n_rows"] == 2 and meta["command"].startswith(ab.SCRIPT)


# =========================================================================== analyze_rq4_repro: helpers

def test_parse_method(rq: ModuleType) -> None:
    assert rq.parse_method("vcd=a/rows.csv") == rq.MethodSpec("vcd", Path("a/rows.csv"), "vcd")
    assert rq.parse_method("pai_always=a/rows.csv:pai") == rq.MethodSpec("pai_always", Path("a/rows.csv"), "pai")
    assert rq.parse_method("vcd=C:/x/rows.csv") == rq.MethodSpec("vcd", Path("C:/x/rows.csv"), "vcd")
    assert rq.parse_method("vcd_sample=C:/x/rows.csv:vcd_sample").path == Path("C:/x/rows.csv")
    for bad in ("vcd", "=a.csv", "greedy=a.csv", "v cd=a.csv", "vcd="):
        with pytest.raises(ValueError):
            rq.parse_method(bad)


def _manifest(rq: ModuleType) -> pd.DataFrame:
    return rq.M.load_manifest(FIX / "pope_manifest.csv")


def test_load_input_flags_problems(rq: ModuleType, tmp_path: Path) -> None:
    man = _manifest(rq)
    assert rq.load_input("x", tmp_path / "none.csv", "vcd", man, need_gap=False).status == "missing"
    other = rq.load_input("x", FIX / "vcd_rows.csv", "zzz", man, need_gap=False)
    assert other.status == "missing" and other.note.endswith("the file holds condition(s) vcd, vcd_sample")
    g = rq.load_input("greedy", FIX / "greedy_rows.csv", "original", man, need_gap=True)
    assert (g.status, g.n_condition, len(g.rows)) == ("ok", 12, 12)  # the no_image rows are another condition
    rows = pd.read_csv(FIX / "greedy_rows.csv", dtype=str, keep_default_na=False)
    bad = rows.copy()
    bad.loc[0, "gt_answer"] = "no"
    bad.to_csv(tmp_path / "gt.csv", index=False)
    assert "gt_answer differs" in rq.load_input("g", tmp_path / "gt.csv", "original", man, need_gap=True).note
    bad = rows.copy()
    bad.loc[0, "yes_logit"] = "-4.0"  # pred yes, gap < 0
    bad.to_csv(tmp_path / "gap.csv", index=False)
    assert rq.load_input("g", tmp_path / "gap.csv", "original", man, need_gap=True).status == "error"
    pd.concat([rows, rows.head(1)]).to_csv(tmp_path / "dup.csv", index=False)
    assert "duplicate" in rq.load_input("g", tmp_path / "dup.csv", "original", man, need_gap=True).note
    rows.loc[0, "question"] = "Is there a giraffe in the image?"
    rows.to_csv(tmp_path / "q.csv", index=False)
    assert "question differs" in rq.load_input("g", tmp_path / "q.csv", "original", man, need_gap=True).note


def test_fixture_metrics_hand_computed(rq: ModuleType) -> None:
    man = _manifest(rq)
    g = rq.load_input("greedy", FIX / "greedy_rows.csv", "original", man, need_gap=True)
    v = rq.load_input("vcd", FIX / "vcd_rows.csv", "vcd", man, need_gap=False)
    d = rq.paired_frame(man, g, v)
    assert len(d) == 12
    exp_g = {"random": (0.75, 1.0, 0.5, 2 / 3, 0.25), "popular": (0.75, 2 / 3, 1.0, 0.8, 0.75),
             "adversarial": (0.5, 0.5, 1.0, 2 / 3, 1.0), "pooled": (8 / 12, 5 / 8, 5 / 6, 5 / 7, 8 / 12),
             "mean_of_splits": (2 / 3, (1 + 2 / 3 + 0.5) / 3, 5 / 6, (2 / 3 + 0.8 + 2 / 3) / 3, 2 / 3)}
    exp_v = {"random": (1.0, 1.0, 1.0, 1.0, 0.5), "adversarial": (0.75, 2 / 3, 1.0, 0.8, 0.75),
             "mean_of_splits": (11 / 12, (2 + 2 / 3) / 3, 1.0, 2.8 / 3, (0.5 + 0.5 + 0.75) / 3)}
    for scope, vals in exp_g.items():
        sub = d if scope == rq.MEAN else rq.in_scope(d, scope)
        assert [rq.metric_values(sub, scope)[k] for k in rq.METRICS] == pytest.approx(list(vals)), scope
    for scope, vals in exp_v.items():
        sub = d if scope == rq.MEAN else rq.in_scope(d, scope)
        assert [rq.metric_values(sub, scope, "pred_m")[k] for k in rq.METRICS] == pytest.approx(list(vals)), scope
    diffs = rq.scope_diffs(d, "random", 1000, 0, False)
    assert diffs["accuracy_diff"] == pytest.approx(0.25) and diffs["mcnemar_c"] == 0 and diffs["mcnemar_b"] == 1


def test_paired_mean_of_splits_diffs(rq: ModuleType) -> None:
    man = _manifest(rq)
    g = rq.load_input("greedy", FIX / "greedy_rows.csv", "original", man, need_gap=True)
    v = rq.load_input("vcd", FIX / "vcd_rows.csv", "vcd", man, need_gap=False)
    d = rq.paired_frame(man, g, v)
    args = (d["split"], d["gt"], d["pred_m"], d["pred"], d["item_key"])
    out = rq.paired_mean_of_splits_diffs(*args, n_boot=1000, seed=5)
    assert out["accuracy_diff"] == pytest.approx(11 / 12 - 2 / 3)
    assert out["f1_diff"] == pytest.approx(2.8 / 3 - (2 / 3 + 0.8 + 2 / 3) / 3)
    assert out["accuracy_diff_ci_lo"] <= out["accuracy_diff"] <= out["accuracy_diff_ci_hi"]
    assert out == rq.paired_mean_of_splits_diffs(*args, n_boot=1000, seed=5)
    same = rq.paired_mean_of_splits_diffs(d["split"], d["gt"], d["pred"], d["pred"], d["item_key"], n_boot=1000)
    assert (same["accuracy_diff"], same["accuracy_diff_ci_lo"], same["accuracy_diff_ci_hi"]) == (0.0, 0.0, 0.0)


def test_metric_cis_use_the_stats_bootstrap_draws(rq: ModuleType) -> None:
    man = _manifest(rq)
    g = rq.load_input("greedy", FIX / "greedy_rows.csv", "original", man, need_gap=True).rows
    correct = (g["gt"] == g["pred"]).to_numpy(dtype=float)
    adv = (g["split"] == "adversarial").to_numpy()
    lo, hi, und = rq.metric_cis(g, "adversarial", n_boot=1000, seed=4)["accuracy"]
    assert [lo, hi] == pytest.approx(rq.stats.bootstrap_ci(correct[adv], seed=4)["ci95"]) and und == 0
    lo, hi, _ = rq.metric_cis(g, "pooled", n_boot=1000, seed=4)["accuracy"]
    ref = rq.stats.bootstrap_ci(correct, seed=4, groups=g["item_key"].to_numpy(dtype=str))["ci95"]
    assert [lo, hi] == pytest.approx(ref)
    cis = rq.metric_cis(g, "mean_of_splits", n_boot=1000, seed=4)
    assert cis["resampling"] == rq.rq1.CLUSTER_JOINT and cis["accuracy"][0] <= 2 / 3 <= cis["accuracy"][1]
    assert cis == rq.metric_cis(g, "mean_of_splits", n_boot=1000, seed=4)


def test_greedy_reference(rq: ModuleType, tmp_path: Path) -> None:
    man = FIX / "pope_manifest.csv"
    assert rq.greedy_reference(FIX / "greedy_rows.csv", None, man) == (man, "--manifest (no greedy rows meta)")
    assert rq.greedy_reference(FIX / "greedy_rows.csv", tmp_path / "x.csv", man)[0] == tmp_path / "x.csv"
    rows = tmp_path / "rows.csv"
    rows.write_text("x\n", encoding="utf-8")
    meta = {"manifest": {"name": "pope_manifest", "sha256": sha256_file(man)}}
    (tmp_path / "rows.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    path, how = rq.greedy_reference(rows, None, man)
    assert path == man.parent / "pope_manifest.csv" and "sha256 checked" in how
    (tmp_path / "rows.meta.json").write_text(json.dumps({"manifest": {"name": "pope_manifest", "sha256": "0"}}),
                                             encoding="utf-8")
    path, how = rq.greedy_reference(rows, None, man)
    assert path == man and "not found with its sha256" in how


def test_scope_status(rq: ModuleType) -> None:
    want = {"random": 4, "popular": 4, "adversarial": 4}
    got = {"random": 4, "popular": 2, "adversarial": 0}
    assert [rq.scope_status(got, want, s) for s in rq.SCOPES] == ["complete", "partial", "missing", "partial",
                                                                  "missing"]
    assert rq.scope_status(want, want, rq.MEAN) == "complete" and rq.scope_status(want, want, rq.POOLED) == "complete"


def test_verdict_at_the_tolerance(rq: ModuleType) -> None:
    tol = Decimal("1.0")
    assert rq.to_points(0.75) == Decimal("75.00") and rq.dstr(rq.to_points(1.0)) == "100"
    assert rq.to_points("") is None and rq.to_points(float("nan")) is None
    ours = rq.to_points(0.75)
    assert rq.verdict(ours - Decimal("76.00"), tol) == "pass"  # exactly 1.00 point: within
    assert rq.verdict(ours - Decimal("76.01"), tol) == "fail"
    assert rq.verdict(ours - Decimal("74.00"), tol) == "pass"
    assert rq.verdict(ours - Decimal("73.99"), tol) == "fail"
    assert rq.verdict(None, tol) == "n/a"


def test_read_published_fixture(rq: ModuleType) -> None:
    pubs, info = rq.read_published(FIX / "published.csv", "llava")
    assert (len(pubs), info["n_model_found"], info["n_unrecognised"]) == (10, 10, 0)
    assert {(p.family, p.role) for p in pubs} == {("vcd", "method"), ("vcd", "baseline"), ("pai", "method"),
                                                  ("pai", "baseline")}
    vcd = [p for p in pubs if p.family == "vcd" and p.split == "random" and p.metric == "accuracy"]
    assert {p.role: p.value for p in vcd} == {"method": Decimal("100.50"), "baseline": Decimal("74.00")}
    assert len({p.block for p in vcd}) == 1 and "row " not in vcd[0].block and "printed" not in vcd[0].block
    assert [p.metric for p in rq.read_published(FIX / "published.csv", "qwen")[0]] == ["accuracy"]
    none, none_info = rq.read_published(FIX / "nope.csv", "llava")
    assert none == [] and none_info["status"] == "missing"


def test_real_published_file_is_cited_and_parseable(rq: ModuleType) -> None:
    with REAL_PUBLISHED.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "external" / "published_pope.csv").open(encoding="utf-8", newline="") as f:
        assert list(rows[0]) == next(csv.reader(f))  # same columns as published_pope.csv
    found = [r for r in rows if r["status"] == "found"]
    assert len(found) == 32 and len(rows) - len(found) == 12
    for r in found:
        assert r["url"].startswith("https://arxiv.org/html/") and r["location"] and r["retrieved_utc"]
        printed = r["location"].split('cell printed "', 1)[1].rstrip('"')
        assert printed.startswith(r["value"]) and Decimal(r["value"]) > 0, r["location"]
    for r in rows:
        if r["status"] != "found":
            assert r["value"] == "" and r["location"]
    pubs, info = rq.read_published(REAL_PUBLISHED, "llava")
    assert len(pubs) == 32 and info["n_unrecognised"] == 0
    for p in (q for q in pubs if q.role == "method"):  # every method value has its paper's baseline
        assert any(b.role == "baseline" and b.block == p.block and b.split == p.split and b.metric == p.metric
                   for b in pubs), p.location
    assert {p.split for p in pubs if p.family == "pai"} == {"average"}
    assert {p.split for p in pubs if p.family == "vcd"} == set(rq.SPLITS)


# =========================================================================== analyze_rq4_repro end to end

@pytest.fixture(scope="module")
def rq_run(rq: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("rq4")
    f = FIX.as_posix()
    argv = ["--model", "llava", "--greedy-rows", f"{f}/greedy_rows.csv", "--method", f"vcd={f}/vcd_rows.csv",
            "--method", f"vcd_sample={f}/vcd_rows.csv", "--method", f"pai={f}/pai_rows.csv",
            "--method", f"pai_always={f}/missing_rows.csv:pai", "--manifest", f"{f}/pope_manifest.csv",
            "--published", f"{f}/published.csv", "--out", out.as_posix(), "--limit", "12", "--n-boot", "200"]
    assert rq.main(argv) == 0
    table = pd.read_csv(out / f"{rq.STEM}.csv", dtype=str, keep_default_na=False)
    meta = json.loads((out / f"{rq.STEM}.meta.json").read_text(encoding="utf-8"))
    return {"out": out, "table": table, "meta": meta, "md": (out / f"{rq.STEM}.md").read_text(encoding="utf-8")}


def test_rq4_outputs_and_partial_inputs(rq: ModuleType, rq_run: dict[str, Any]) -> None:
    t, meta = rq_run["table"], rq_run["meta"]
    assert meta["inputs"]["pai_always"]["status"] == "missing" and meta["manifest"]["name"] == "pope_manifest"
    alone, met = t[t["section"] == "alone"], t[t["section"] == "paired"]

    def row(method: str, scope: str, metric: str, frame: pd.DataFrame = met) -> pd.Series:
        hit = frame[(frame["method"] == method) & (frame["scope"] == scope) & (frame["metric"] == metric)]
        assert len(hit) == 1
        return hit.iloc[0]

    g = row("greedy", "pooled", "f1", alone)
    assert g["value"] == repr(5 / 7) and float(g["ci_lo"]) <= 5 / 7 <= float(g["ci_hi"])
    assert row("vcd_sample", "random", "accuracy", alone)[["status", "n_rows", "n_manifest"]].tolist() == [
        "complete", "4", "4"]
    assert row("vcd_sample", "pooled", "accuracy", alone)[["status", "n_rows", "n_manifest"]].tolist() == [
        "partial", "4", "12"]
    assert row("vcd", "random", "accuracy")[["greedy", "value", "diff"]].tolist() == ["0.75", "1.0", "0.25"]
    assert row("vcd", "random", "accuracy")["basis"] == "paired on n=4"
    assert row("vcd_sample", "random", "accuracy")[["status", "n_paired"]].tolist() == ["complete", "4"]
    assert row("vcd_sample", "pooled", "accuracy")[["status", "n_paired"]].tolist() == ["partial", "4"]
    assert row("vcd_sample", "popular", "accuracy")["status"] == "missing"
    assert row("vcd_sample", "mean_of_splits", "accuracy")["status"] == "missing"
    assert set(t.loc[t["method"] == "pai_always", "status"]) - {""} == {"missing"}
    ctrl = row("vcd", "random", "accuracy")
    assert ctrl["control_target_yes_ratio"] == ctrl["control_achieved_yes_ratio"] == "0.5"
    assert float(ctrl["minus_control"]) == pytest.approx(float(ctrl["value"]) - float(ctrl["control_value"]))
    assert row("vcd", "mean_of_splits", "accuracy")["control_value"] == ""
    assert "no published vcd value for adversarial" in row("vcd", "adversarial", "accuracy")["published_reason"]
    assert "Table 1" in row("vcd", "random", "accuracy")["published_reason"]
    md = rq_run["md"]
    for head in ("## Inputs", "## Each input alone", "## Each method vs greedy on the questions both cover",
                 "## Matched rebalancing control (R4.3)", "## Published comparison", "## Scope summary (R4.7 input)"):
        assert head in md


def test_rq4_published_verdicts_on_both_sides(rq_run: dict[str, Any]) -> None:
    pub = rq_run["table"]
    pub = pub[pub["section"] == "published"].set_index(["method", "scope", "metric"])
    cols = ["abs_gap_pts", "verdict_absolute", "published_gain", "ours_gain_pts", "gain_gap_pts", "verdict_gain"]
    assert pub.loc[("vcd", "random", "accuracy"), cols].tolist() == ["-0.50", "pass", "26.50", "25", "-1.50", "fail"]
    assert pub.loc[("vcd", "random", "f1"), ["abs_gap_pts", "verdict_absolute", "verdict_gain"]].tolist() == [
        "1.01", "fail", "pass"]
    assert pub.loc[("vcd", "popular", "accuracy"), cols].tolist() == ["1.00", "pass", "24.00", "25", "1.00",
                                                                      "pass"]  # exactly at the tolerance
    assert pub.loc[("vcd", "popular", "f1"), ["verdict_absolute", "verdict_gain", "published_gain"]].tolist() == [
        "fail", "n/a", ""]
    pai = pub.loc[("pai", "mean_of_splits", "accuracy")]
    assert (pai["abs_gap_pts"], pai["verdict_absolute"], pai["verdict_gain"]) == ("-0.40", "pass", "fail")
    assert pub.loc[("vcd_sample", "popular", "accuracy"), ["abs_status", "verdict_absolute"]].tolist() == [
        "missing", "n/a"]
    assert pub.loc[("vcd", "random", "accuracy"), ["abs_n", "abs_status", "gain_n", "gain_status"]].tolist() == [
        "4", "complete", "4", "complete"]
    summary = {(s["method"], s["criterion"]): s for s in rq_run["meta"]["scope_summary"]}
    assert summary[("vcd", "absolute")]["result"] == "fail" and summary[("vcd", "absolute")]["n_pass"] == 2
    assert summary[("vcd", "gain")]["result"] == "fail" and summary[("vcd", "gain")]["n_na"] == 1
    assert summary[("pai", "absolute")]["result"] == "pass" and not summary[("pai", "absolute")]["provisional"]
    assert summary[("vcd_sample", "absolute")]["provisional"]
    assert summary[("pai_always", "gain")]["result"] == "incomplete"


def test_rq4_no_published_values_for_the_model(rq: ModuleType, tmp_path: Path) -> None:
    f = FIX.as_posix()
    argv = ["--model", "internvl", "--greedy-rows", f"{f}/greedy_rows.csv", "--method", f"pai={f}/pai_rows.csv",
            "--manifest", f"{f}/pope_manifest.csv", "--published", f"{f}/published.csv", "--out",
            tmp_path.as_posix(), "--limit", "6", "--n-boot", "200"]
    assert rq.main(argv) == 0
    t = pd.read_csv(tmp_path / f"{rq.STEM}.csv", dtype=str, keep_default_na=False)
    assert "published" not in set(t["section"])
    reasons = set(t.loc[(t["method"] == "pai") & (t["section"] == "paired"), "published_reason"])
    assert len(reasons) == 1 and "no published values for internvl" in reasons.pop()
    alone = t[(t["method"] == "pai") & (t["section"] == "alone")]
    pai = alone.drop_duplicates("scope").set_index("scope")["status"]  # --limit 6: the selection is 6 questions
    assert pai.to_dict() == {"random": "missing", "popular": "complete", "adversarial": "complete",
                             "pooled": "complete", "mean_of_splits": "missing"}
    assert "No published values to compare" in (tmp_path / f"{rq.STEM}.md").read_text(encoding="utf-8")


def test_rq4_method_complete_greedy_on_a_frozen_subset(rq: ModuleType, tmp_path: Path) -> None:
    """PAI has all 12 questions; greedy only the 9 of a frozen subset (question ids 1-3 per split), found through
    its rows' meta. absolute uses PAI on all 12 (hand-computed); gain and pairing use the 9, not provisional."""
    mdir, gdir = tmp_path / "manifests", tmp_path / "greedy"
    mdir.mkdir()
    gdir.mkdir()
    man = pd.read_csv(FIX / "pope_manifest.csv", dtype=str, keep_default_na=False)
    man.to_csv(mdir / "pope_manifest.csv", index=False, lineterminator="\n")
    man[man["question_id"].isin(["1", "2", "3"])].to_csv(mdir / "pope_subset.csv", index=False, lineterminator="\n")
    rows = pd.read_csv(FIX / "greedy_rows.csv", dtype=str, keep_default_na=False)
    rows = rows[(rows["condition"] == "original") & rows["question_id"].isin(["1", "2", "3"])]
    rows.to_csv(gdir / "rows.csv", index=False, lineterminator="\n")
    (gdir / "rows.meta.json").write_text(json.dumps(
        {"manifest": {"name": "pope_subset", "sha256": sha256_file(mdir / "pope_subset.csv")}}), encoding="utf-8")
    out = tmp_path / "out"
    argv = ["--model", "llava", "--greedy-rows", (gdir / "rows.csv").as_posix(), "--method",
            f"pai={FIX.as_posix()}/pai_rows.csv", "--manifest", (mdir / "pope_manifest.csv").as_posix(),
            "--published", (FIX / "published.csv").as_posix(), "--out", out.as_posix(), "--limit", "12",
            "--n-boot", "200"]
    assert rq.main(argv) == 0
    t = pd.read_csv(out / f"{rq.STEM}.csv", dtype=str, keep_default_na=False)
    meta = json.loads((out / f"{rq.STEM}.meta.json").read_text(encoding="utf-8"))
    assert meta["greedy_subset"] == "pope_subset" and "sha256 checked" in meta["greedy_manifest"]["found_by"]

    def get(section: str, method: str, scope: str, metric: str) -> pd.Series:
        hit = t[(t["section"] == section) & (t["method"] == method) & (t["scope"] == scope) & (t["metric"] == metric)]
        assert len(hit) == 1
        return hit.iloc[0]

    g = get("alone", "greedy", "pooled", "accuracy")
    assert (g["status"], g["n_rows"], g["n_manifest"], g["basis"]) == ("complete", "9", "9",
                                                                       "pope_subset (greedy subset)")
    # PAI alone on its 12 rows: random 4/4, popular 3/4, adversarial 2/4 right -> mean 0.75; pooled tp 6, fp 3, tn 3
    pai = {k: get("alone", "pai", "mean_of_splits", k) for k in ("accuracy", "f1")}
    assert (pai["accuracy"]["status"], pai["accuracy"]["n_rows"]) == ("complete", "12")
    assert float(pai["accuracy"]["value"]) == pytest.approx(0.75)
    assert float(pai["f1"]["value"]) == pytest.approx((1 + 0.8 + 2 / 3) / 3)
    assert float(get("alone", "pai", "pooled", "f1")["value"]) == pytest.approx(0.8)
    assert float(get("alone", "pai", "pooled", "accuracy")["value"]) == pytest.approx(9 / 12)
    # paired on the 9 subset questions: PAI (1 + 2/3 + 2/3) / 3 vs greedy (2/3 + 2/3 + 2/3) / 3
    p = get("paired", "pai", "mean_of_splits", "accuracy")
    assert (p["status"], p["n_paired"], p["basis"]) == ("complete", "9", "paired on n=9 (greedy subset pope_subset)")
    assert float(p["value"]) == pytest.approx(7 / 9) and float(p["greedy"]) == pytest.approx(2 / 3)
    assert get("paired", "pai", "random", "accuracy")["basis"] == "paired on n=3 (greedy subset pope_subset)"
    c = get("published", "pai", "mean_of_splits", "accuracy")
    assert (c["ours_pts"], c["abs_n"], c["abs_status"], c["abs_gap_pts"], c["verdict_absolute"]) == (
        "75", "12", "complete", "-0.40", "pass")
    assert (c["gain_n"], c["gain_status"], c["verdict_gain"]) == ("9", "complete", "fail")
    assert float(c["ours_gain_pts"]) == pytest.approx(100 * (7 / 9 - 2 / 3))
    assert c["gain_basis"] == "paired on n=9 (greedy subset pope_subset)" and c["note"] == ""
    summary = {(s["method"], s["criterion"]): s for s in meta["scope_summary"]}
    assert not summary[("pai", "absolute")]["provisional"] and not summary[("pai", "gain")]["provisional"]
    md = (out / f"{rq.STEM}.md").read_text(encoding="utf-8")
    assert "greedy subset pope_subset" in md and "### pai alone" in md
