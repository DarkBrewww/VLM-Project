"""scripts/analyze_rq4_full.py (P4-4: R4.5, R4.6, H9 recheck) and baseline_table's greedy-rows option.

Tiny fixtures with hand-computed answers: tests/fixtures/phase4 (POPE manifests and rows; 9 of 12 questions are
outside the tuning manifest) plus synthetic benchmark manifests and rows written here. No model, no network.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.test_rq1 import make_manifest, make_rows
from vlmhall import bench as B
from vlmhall import bench_metrics as BM
from vlmhall import manifests as M

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "phase4"
SPLITS = ("random", "popular", "adversarial")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def af() -> ModuleType:
    return _load("analyze_rq4_full")


# =========================================================================== pure helpers

def test_pope_selection_is_the_8500_non_tuning_questions(af: ModuleType) -> None:
    full, tune = M.load_manifest(M.MANIFEST_DIR / "pope_full_9000.csv"), M.load_manifest(M.MANIFEST_DIR /
                                                                                         "pope_tune_500.csv")
    sel = af.pope_selection(full, tune)
    assert len(sel) == 8500
    assert sel.groupby("split").size().to_dict() == {"adversarial": 2833, "popular": 2833, "random": 2834}
    keys = set(zip(tune["split"], tune["question_id"], strict=True))
    assert not any(k in keys for k in zip(sel["split"], sel["question_id"], strict=True))
    assert list(af.pope_selection(full, tune, limit=5)["question_id"]) == list(sel["question_id"].head(5))


def test_pope_selection_fixture(af: ModuleType) -> None:
    sel = af.pope_selection(M.load_manifest(FIX / "manifests" / "pope_full_9000.csv"),
                            M.load_manifest(FIX / "manifests" / "pope_tune_500.csv"))
    assert list(sel["question_id"]) == ["1", "2", "3", "5", "6", "7", "9", "10", "11"]


def test_control_predictions_hand_computed(af: ModuleType) -> None:
    gap = np.array([2.0, 1.0, -1.0, 3.0, -2.0, 0.5, 1.5, -3.0, -0.5])  # the fixture's 9 greedy gaps
    c = af.control_predictions(gap, 6 / 9)  # 6 yes: threshold between 0.5... -0.5 and -1
    assert c["delta"] == pytest.approx(0.75) and c["k"] == 6 and c["achieved"] == pytest.approx(6 / 9)
    assert c["pred"].tolist() == [True, True, False, True, False, True, True, False, True]
    assert af.control_predictions(gap[:3], 1.0)["delta"] == pytest.approx(2.0)  # 1 - min gap: all yes


def _disc_units(af: ModuleType, preds: list[str]) -> Any:
    frame = pd.DataFrame({"amber_type": "x", "answer": ["yes", "no", "no", "yes", "no"], "pred": preds})
    return af.ab.amber_disc_units(frame)


def test_paired_unit_diffs(af: ModuleType) -> None:
    a, b = _disc_units(af, ["yes", "no", "yes", "no", "no"]), _disc_units(af, ["yes", "no", "no", "yes", "no"])
    same = af.paired_unit_diffs(a, a, n_boot=1000, seed=0)["accuracy"]
    assert (same["diff"], same["ci_lo"], same["ci_hi"]) == (0.0, 0.0, 0.0)
    res = af.paired_unit_diffs(a, b, n_boot=1000, seed=0)
    assert res["accuracy"]["diff"] == pytest.approx(0.6 - 1.0) and res["accuracy"]["n_units"] == 5
    assert res["accuracy"]["value_a"] == pytest.approx(0.6) and res["accuracy"]["value_b"] == pytest.approx(1.0)
    assert res["accuracy"]["ci_lo"] <= res["accuracy"]["diff"] <= res["accuracy"]["ci_hi"] <= 0.0
    assert res == af.paired_unit_diffs(a, b, n_boot=1000, seed=0)  # seeded
    with pytest.raises(ValueError):
        af.paired_unit_diffs(a, b, n_boot=10, seed=0)
    assert af.paired_unit_diffs(a, b, n_boot=10, seed=0, allow_small=True)["f1"]["n_units"] == 5
    short = af.ab.Units(a.counts.iloc[:4], a.metrics, a.resampling)
    with pytest.raises(ValueError):
        af.paired_unit_diffs(a, short)


def test_regression_flag_bounds(af: ModuleType) -> None:
    assert af.regression_flag("mme_perception", 20.0) == "pass"
    assert af.regression_flag("mme_perception", -20.000001) == "fail"
    assert af.regression_flag("vqav2_1000", 0.01) == "pass" and af.regression_flag("vqav2_1000", -0.01) == "pass"
    assert af.regression_flag("vqav2_1000", 0.0100001) == "fail"
    assert af.regression_flag("vqav2_1000", "") == "n/a" and af.regression_flag("vqav2_1000", math.nan) == "n/a"


def test_machine_of_and_same_machine(af: ModuleType, tmp_path: Path) -> None:
    rows = tmp_path / "rows.csv"
    assert af.machine_of(rows) is None
    (tmp_path / "rows.meta.json").write_text(json.dumps({"runs": [{"gpu_name": "T4"}, {"gpu_name": "T4"}]}))
    assert af.machine_of(rows) == "T4"
    (tmp_path / "rows.meta.json").write_text(json.dumps({"runs": [], "env": {"gpu_name": "5070"}}))
    assert af.machine_of(rows) == "5070"
    assert af.same_machine("T4", "T4")[0] and not af.same_machine("T4", "5070")[0]
    assert not af.same_machine(None, "T4")[0] and not af.same_machine("A; B", "A; B")[0]


# =========================================================================== end to end on fixtures

MME = [("existence", "A", "yes"), ("existence", "A", "no"), ("existence", "B", "yes"), ("existence", "B", "no"),
       ("count", "C", "yes"), ("count", "C", "no"), ("count", "D", "yes"), ("count", "D", "no")]
MME_GREEDY_GAPS = [2.0, -2.0, 1.0, 0.5, 3.0, -1.0, -0.5, 1.5]  # preds yes no | yes yes | yes no | no yes: 225
CHAIR_GT = {1: {"dog"}, 2: {"cat"}}


class WordNLP:
    def nouns(self, text: str) -> list[str]:
        return text.split()

    def similarity(self, a: str, b: str) -> float:
        return 1.0 if a == b else 0.0


def stand_in_scoring() -> B.ScoringResources:
    return B.ScoringResources(chair_vocab=BM.read_chair_synonyms(), chair_lemmatize=lambda c: c.lower().split(),
                              chair_ground_truth=lambda ids: {int(i): CHAIR_GT[int(i)] for i in ids},
                              amber_annotations=[], amber_resources=BM.AmberResources(association={}, safe_words=[]),
                              amber_nlp=WordNLP())


def bench_manifests() -> dict[str, pd.DataFrame]:
    mme = pd.DataFrame([{"benchmark": "mme", "split": s, "question_id": f"{i}{k}", "image_id": i, "question": "q?",
                         "answer": a} for k, (s, i, a) in enumerate(MME)])
    hb_rows = [("VS", "chart", "0", "0", "0", "yes"), ("VS", "chart", "0", "1", "0", "no")]
    hb = pd.DataFrame([{"benchmark": "hallusionbench", "split": "image", "question_id": f"q{k}", "image_id": "img",
                        "question": "q?", "answer": a, "category": c, "subcategory": sc, "set_id": si,
                        "figure_id": f, "hb_question_id": q, "visual_input": "1"}
                       for k, (c, sc, si, f, q, a) in enumerate(hb_rows)])
    ad = pd.DataFrame({"benchmark": "amber", "split": "existence", "question_id": ["101", "102", "103", "104"],
                       "image_id": "AMBER_1", "question": "q?", "answer": ["yes", "no", "no", "yes"],
                       "amber_type": "discriminative-hallucination"})
    ag = pd.DataFrame({"benchmark": "amber", "split": "generative", "question_id": ["1", "2"],
                       "image_id": ["AMBER_1", "AMBER_2"], "question": "Describe this image.", "answer": "",
                       "amber_type": "generative"})
    ch = pd.DataFrame({"benchmark": "chair", "split": "val2014", "question_id": ["1", "2"],
                       "image_id": ["COCO_val2014_000000000001", "COCO_val2014_000000000002"],
                       "question": "Please help me describe the image in detail.", "answer": "", "coco_id": ["1", "2"]})
    vq = pd.DataFrame({"benchmark": "vqav2", "split": "val2014", "question_id": ["11", "12", "13"],
                       "image_id": "COCO_val2014_000000000001", "question": "q?", "answer": ["yes", "2", "dog"],
                       "answer_type": "other",
                       "answers": [json.dumps(["yes"] * 10), json.dumps(["2"] * 10), json.dumps(["dog"] * 10)]})
    return {"mme_perception": mme, "hallusionbench": hb, "amber_disc": ad, "amber_gen": ag, "chair_500": ch,
            "vqav2_1000": vq}


def write_bench_rows(root: Path, name: str, manifest: pd.DataFrame, method: str, preds: list[str],
                     gaps: list[float] | None, runtime: float, gpu: str) -> None:
    spec = B.BENCHMARKS[name]
    yesno = spec.kind == B.YESNO
    recs = []
    for k, ((_, m), pred) in enumerate(zip(manifest.iterrows(), preds, strict=True)):
        gap = (gaps[k] if gaps is not None else (1.0 if pred == "yes" else -1.0)) if yesno else None
        recs.append({**{c: "" for c in B.ROW_COLUMNS}, "benchmark": m["benchmark"], "split": m["split"],
                     "question_id": m["question_id"], "method": method, "image_id": m["image_id"],
                     "kind": spec.kind, "question": m["question"], "gt_answer": m["answer"], "pred_answer": pred,
                     "yes_logit": gap if yesno else "", "no_logit": 0.0 if yesno else "",
                     "p_yes": 1 / (1 + math.exp(-gap)) if yesno else "", "n_new_tokens": "" if yesno else "3",
                     "stopped_on_eos": "" if yesno else "1", "method_applied": "1", "n_forwards": "1",
                     "runtime_s": runtime, "n_visual_tokens": "4", "model": "fixture/qwen", "dtype": "float32",
                     "prompt_template": "USER: <image>\nq?\nASSISTANT:"})
    d = root / "qwen" / "bench" / B.output_dir_name(name, method)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs, columns=list(B.ROW_COLUMNS)).to_csv(d / "rows.csv", index=False, lineterminator="\n")
    (d / "rows.meta.json").write_text(json.dumps({"runs": [{"gpu_name": gpu}]}), encoding="utf-8")


def published_csv(path: Path, bt: ModuleType) -> Path:
    base = {"scale": "percent", "url": "https://example.org", "location": "Table 1", "protocol_notes": "fixture",
            "retrieved_utc": "2026-11-15T00:00Z", "status": "found", "source_title": "Fixture source"}
    rows = [{**base, "model": "qwen", "checkpoint": "Qwen/Qwen2.5-VL-3B-Instruct", "split": "average",
             "metric": "accuracy", "value": "60.0", "source_type": "leaderboard", "eval_tool": "VLMEvalKit"},
            {**base, "model": "llava", "checkpoint": "liuhaotian/llava-v1.5-7b", "split": "random", "metric": "f1",
             "value": "87.3", "source_type": "paper", "eval_tool": "LLaVA official eval scripts (own code)"}]
    pd.DataFrame(rows, columns=list(bt.PUBLISHED_COLUMNS)).to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.fixture(scope="module")
def run(af: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("p4_4")
    results, mdir, out = tmp / "results", tmp / "manifests", tmp / "out"
    shutil.copytree(FIX / "results", results)
    shutil.copytree(FIX / "manifests", mdir)
    mans = bench_manifests()
    for name, m in mans.items():
        m.to_csv(mdir / f"{name}.csv", index=False, lineterminator="\n")
    greedy_mme = ["yes" if g > 0 else "no" for g in MME_GREEDY_GAPS]
    write_bench_rows(results, "mme_perception", mans["mme_perception"], "greedy", greedy_mme, MME_GREEDY_GAPS, 0.1,
                     "GPU A")
    write_bench_rows(results, "mme_perception", mans["mme_perception"], "vcd", [a for *_, a in MME], None, 0.5,
                     "GPU A")
    write_bench_rows(results, "mme_perception", mans["mme_perception"], "pai", greedy_mme, None, 0.2, "GPU A")
    write_bench_rows(results, "vqav2_1000", mans["vqav2_1000"], "greedy", ["yes", "two", "cat"], None, 0.1, "GPU A")
    write_bench_rows(results, "vqav2_1000", mans["vqav2_1000"], "vcd", ["yes", "2", "dog"], None, 0.4, "GPU A")
    write_bench_rows(results, "vqav2_1000", mans["vqav2_1000"], "pai", ["yes", "two", "cat"], None, 0.3, "GPU A")
    write_bench_rows(results, "chair_500", mans["chair_500"], "greedy", ["a dog and a cat", "a cat"], None, 1.0,
                     "GPU A")
    write_bench_rows(results, "chair_500", mans["chair_500"], "vcd", ["a dog", "a cat"], None, 2.0, "GPU A")
    write_bench_rows(results, "amber_disc", mans["amber_disc"], "greedy", ["yes", "no", "yes", "yes"],
                     [1.0, -1.0, 2.0, 0.5], 0.1, "GPU A")
    published = published_csv(tmp / "published.csv", af.bt)
    argv = ["--model", "qwen", "--model", "llava", "--results", results.as_posix(), "--manifest-dir",
            mdir.as_posix(), "--published", published.as_posix(), "--out", out.as_posix()]
    assert af.main(argv, scoring=stand_in_scoring()) == 0
    t = pd.read_csv(out / f"{af.STEM}.csv", dtype=str, keep_default_na=False)
    return {"out": out, "results": results, "t": t, "md": (out / f"{af.STEM}.md").read_text(encoding="utf-8"),
            "meta": json.loads((out / f"{af.STEM}.meta.json").read_text(encoding="utf-8"))}


def _get(t: pd.DataFrame, **kw: str) -> pd.DataFrame:
    m = pd.Series(True, index=t.index)
    for k, v in kw.items():
        m &= t[k] == v
    return t[m]


def _one(t: pd.DataFrame, **kw: str) -> dict[str, str]:
    rows = _get(t, **kw)
    assert len(rows) == 1, (kw, len(rows))
    return rows.iloc[0].to_dict()


def _val(t: pd.DataFrame, col: str = "value", **kw: str) -> float:
    return float(_one(t, **kw)[col])


def test_pope_values_hand_computed(run: dict[str, Any]) -> None:
    t = run["t"]
    exp = {"greedy": {"adversarial": (1 / 3, 0.5, 2 / 3), "popular": (1.0, 1.0, 2 / 3), "random": (2 / 3, 2 / 3, 1 / 3),
                      "pooled": (2 / 3, 8 / 11, 5 / 9)},
           "vcd": {"adversarial": (1.0, 1.0, 2 / 3), "popular": (2 / 3, 2 / 3, 1 / 3), "random": (2 / 3, 0.8, 1.0),
                   "pooled": (7 / 9, 5 / 6, 2 / 3)}}
    for method, scopes in exp.items():
        for scope, vals in scopes.items():
            for metric, v in zip(("accuracy", "f1", "yes_ratio"), vals, strict=True):
                r = _one(t, section="value", model="qwen", benchmark="pope", method=method, scope=scope, metric=metric)
                assert float(r["value"]) == pytest.approx(v), (method, scope, metric)
                assert r["status"] == "complete" and r["n"] == r["n_manifest"] == ("9" if scope == "pooled" else "3")
                assert float(r["ci_lo"]) <= float(r["value"]) <= float(r["ci_hi"])


def test_pope_values_equal_an_independent_pandas_computation(run: dict[str, Any]) -> None:
    """Acceptance 4 on the fixture: vcd's table values = plain pandas on its rows minus the tuning questions."""
    t = run["t"]
    rows = pd.read_csv(FIX / "results" / "qwen" / "rq4" / "vcd" / "rows.csv", dtype=str, keep_default_na=False)
    tune = pd.read_csv(FIX / "manifests" / "pope_tune_500.csv", dtype=str, keep_default_na=False)
    d = rows[rows["condition"] == "vcd"].merge(tune[["split", "question_id"]], how="left", indicator=True)
    d = d[d["_merge"] == "left_only"]
    for scope in (*SPLITS, "pooled"):
        s = d if scope == "pooled" else d[d["split"] == scope]
        gt, pred = s["gt_answer"] == "yes", s["pred_answer"] == "yes"
        tp, fp, fn = (gt & pred).sum(), (~gt & pred).sum(), (gt & ~pred).sum()
        ind = {"accuracy": (gt == pred).mean(), "f1": 2 * tp / (2 * tp + fp + fn), "yes_ratio": pred.mean()}
        for metric, v in ind.items():
            assert _val(t, section="value", model="qwen", benchmark="pope", method="vcd", scope=scope,
                        metric=metric) == pytest.approx(v, abs=1e-12)


def test_pope_partial_input_and_paired(run: dict[str, Any]) -> None:
    t = run["t"]
    pai = _get(t, section="value", model="qwen", benchmark="pope", method="pai", metric="accuracy")
    assert dict(zip(pai["scope"], pai["status"], strict=True)) == {"adversarial": "complete", "popular": "missing",
                                                                   "random": "missing", "pooled": "partial"}
    vg = _one(t, section="vs_greedy", model="qwen", benchmark="pope", method="vcd", scope="pooled", metric="accuracy")
    assert float(vg["diff"]) == pytest.approx(1 / 9) and vg["n"] == "9" and "n=9" in vg["basis"]
    assert (vg["mcnemar_b"], vg["mcnemar_c"], float(vg["mcnemar_p"])) == ("3", "2", 1.0)
    pg = _one(t, section="vs_greedy", model="qwen", benchmark="pope", method="pai", scope="pooled", metric="accuracy")
    assert pg["status"] == "partial" and pg["n"] == "3" and float(pg["diff"]) == pytest.approx(1 / 3)


def test_pope_matched_rebalancing_control(run: dict[str, Any]) -> None:
    t = run["t"]
    exp = {"adversarial": (1 / 3, 0.0), "popular": (2 / 3, -1.75), "random": (2 / 3, 4.0), "pooled": (7 / 9, 0.75)}
    for scope, (acc, delta) in exp.items():
        r = _one(t, section="value", model="qwen", benchmark="pope", method="rebalance_vcd", scope=scope,
                 metric="accuracy")
        assert float(r["value"]) == pytest.approx(acc) and float(r["control_delta"]) == pytest.approx(delta), scope
        assert float(r["control_achieved_yes_ratio"]) == pytest.approx(float(r["control_target_yes_ratio"]))
    vr = _one(t, section="vs_rebalance", model="qwen", benchmark="pope", method="vcd", scope="pooled",
              metric="accuracy")
    assert vr["compared_to"] == "rebalance_vcd" and float(vr["diff"]) == pytest.approx(0.0) and vr["n"] == "9"
    adv = _one(t, section="vs_rebalance", model="qwen", benchmark="pope", method="vcd", scope="adversarial",
               metric="accuracy")
    assert float(adv["diff"]) == pytest.approx(2 / 3)


def test_bench_values_paired_and_control(run: dict[str, Any]) -> None:
    t = run["t"]
    kw = {"model": "qwen", "benchmark": "mme_perception", "metric": "perception_total"}
    assert _val(t, section="value", method="greedy", **kw) == pytest.approx(225.0)
    assert _val(t, section="value", method="vcd", **kw) == pytest.approx(400.0)
    rb = _one(t, section="value", method="rebalance_vcd", **kw)
    assert float(rb["value"]) == pytest.approx(300.0) and float(rb["control_delta"]) == pytest.approx(-0.75)
    vg = _one(t, section="vs_greedy", method="vcd", **kw)
    assert float(vg["diff"]) == pytest.approx(175.0) and vg["n"] == "8" and "n=8" in vg["basis"]
    assert (vg["mcnemar_b"], vg["mcnemar_c"], float(vg["mcnemar_p"])) == ("3", "0", 0.25)
    vr = _one(t, section="vs_rebalance", method="vcd", **kw)
    assert float(vr["diff"]) == pytest.approx(100.0) and (vr["mcnemar_b"], vr["mcnemar_c"]) == ("2", "0")
    assert _val(t, "diff", section="vs_greedy", method="rebalance_vcd", **kw) == pytest.approx(75.0)
    assert _val(t, "diff", section="vs_greedy", method="pai", **kw) == 0.0
    assert _val(t, "diff", section="vs_greedy", method="rebalance_pai", **kw) == 0.0
    ch = {"model": "qwen", "benchmark": "chair_500", "metric": "chair_s"}
    assert _val(t, section="value", method="greedy", **ch) == pytest.approx(0.5)
    assert _val(t, "diff", section="vs_greedy", method="vcd", **ch) == pytest.approx(-0.5)
    assert _one(t, section="vs_greedy", method="vcd", **ch)["mcnemar_p"] == ""
    assert _val(t, section="value", method="greedy", model="qwen", benchmark="amber_disc",
                metric="accuracy") == pytest.approx(0.75)


def test_rebalancing_is_na_on_generative_benchmarks(run: dict[str, Any]) -> None:
    t = run["t"]
    for bench in ("chair_500", "amber_gen", "vqav2_1000"):
        for model in ("qwen", "llava"):
            rows = t[(t["benchmark"] == bench) & (t["model"] == model) & (t["section"].isin(
                ["value", "vs_greedy", "vs_rebalance"])) & ((t["method"].str.startswith("rebalance_"))
                                                            | (t["section"] == "vs_rebalance"))]
            assert len(rows) and set(rows["status"]) == {"n/a"}, (bench, model)
            assert rows["note"].str.startswith("N/A: the R4.3 control").all()
    assert "N/A (yes/no only)" in run["md"]


def test_regression_flags(run: dict[str, Any]) -> None:
    t = run["t"]
    reg = {(r["benchmark"], r["method"]): r for r in _get(t, section="regression", model="qwen").to_dict("records")}
    assert reg[("mme_perception", "vcd")]["regression_flag"] == "fail"
    assert float(reg[("mme_perception", "vcd")]["diff"]) == pytest.approx(175.0)
    assert reg[("mme_perception", "rebalance_vcd")]["regression_flag"] == "fail"
    assert reg[("mme_perception", "pai")]["regression_flag"] == "pass"
    assert reg[("vqav2_1000", "vcd")]["regression_flag"] == "fail"
    assert float(reg[("vqav2_1000", "vcd")]["diff"]) == pytest.approx(1 / 3)
    assert reg[("vqav2_1000", "pai")]["regression_flag"] == "pass"
    assert reg[("vqav2_1000", "rebalance_vcd")]["regression_flag"] == "n/a"
    assert {r["regression_flag"] for r in _get(t, section="regression", model="llava").to_dict("records")} == {"n/a"}


def test_latency_same_machine_only(run: dict[str, Any]) -> None:
    t = run["t"]
    v = _one(t, section="latency", model="qwen", benchmark="pope", method="vcd")
    assert v["status"] == "complete" and float(v["diff"]) == pytest.approx(0.2) and v["machine"] == "GPU A"
    assert float(v["diff_ci_lo"]) == pytest.approx(0.2) and float(v["diff_ci_hi"]) == pytest.approx(0.2)
    p = _one(t, section="latency", model="qwen", benchmark="pope", method="pai")
    assert p["status"] == "n/a" and p["diff"] == "" and "different machines" in p["note"]
    assert _val(t, "diff", section="latency", model="qwen", benchmark="mme_perception",
                method="vcd") == pytest.approx(0.4)
    assert _one(t, section="latency", model="qwen", benchmark="pope", method="rebalance_vcd")["status"] == "n/a"


def test_every_paired_result_states_n_and_basis(run: dict[str, Any]) -> None:
    t = run["t"]
    paired = t[t["section"].isin(["vs_greedy", "vs_rebalance"]) & t["status"].isin(["complete", "partial"])]
    assert len(paired) > 0
    for r in paired.to_dict("records"):
        assert int(r["n"]) > 0 and f"n={r['n']}" in r["basis"], r


def test_missing_inputs_are_listed_never_dropped(run: dict[str, Any]) -> None:
    t, meta = run["t"], run["meta"]
    inputs = {(i["model"], i["benchmark"], i["method"]): i for i in meta["inputs"]}
    assert len(inputs) == 2 * 7 * 3
    assert inputs[("llava", "pope", "greedy")]["status"] == "missing"
    assert "rq4/greedy/rows.csv not found" in inputs[("llava", "pope", "greedy")]["note"]
    assert inputs[("qwen", "pope", "pai")]["status"] == "partial"
    assert inputs[("qwen", "hallusionbench", "greedy")]["status"] == "missing"
    llava = t[(t["model"] == "llava") & (t["section"] == "value")]
    assert set(llava["benchmark"]) == {"pope", *B.BENCHMARKS} and set(llava["status"]) <= {"missing", "n/a"}
    assert meta["pope_selection"]["n"] == 9 and meta["pope_selection"]["by_split"] == {s: 3 for s in SPLITS}
    assert meta["command"].startswith("scripts/analyze_rq4_full.py") and meta["manifest"]["name"] == "pope_full_9000"
    assert "| llava | pope | greedy |" in run["md"] and "## Regression check (R4.6)" in run["md"]


def test_h9_recheck_from_greedy_rows(run: dict[str, Any]) -> None:
    h9 = run["out"] / "baselines_phase4"
    rows = pd.read_csv(h9 / "pope_vs_published.csv", dtype=str, keep_default_na=False)
    q = _one(rows, model="qwen", metric="accuracy")
    # H9 is on the greedy rows' own manifest (all 12 fixture questions): TP 4, FP 3, FN 2, TN 3
    assert q["status"] == "ok" and q["definition"] == "pooled" and q["our_n"] == "12"
    assert float(q["our_value_pct"]) == pytest.approx(700 / 12) and q["our_manifest"] == "pope_full_9000"
    assert _one(rows, model="llava")["status"] == "pending"
    meta = json.loads((h9 / "pope_vs_published.meta.json").read_text(encoding="utf-8"))
    assert meta["script"] == "scripts/analyze_rq4_full.py" and meta["inputs"]["our_baselines"][0]["source"] == \
        "greedy rows"
    assert "Written by `scripts/analyze_rq4_full.py`" in (h9 / "pope_vs_published.md").read_text(encoding="utf-8")


# =========================================================================== baseline_table greedy-rows option

def _published(bt: ModuleType) -> list[dict[str, str]]:
    base = {"checkpoint": "OpenGVLab/InternVL3-2B", "scale": "percent", "url": "u", "location": "l",
            "protocol_notes": "p", "retrieved_utc": "r", "status": "found", "source_title": "t", "row": "1"}
    return [{**base, "model": "internvl", "split": "average", "metric": "f1", "value": "89.6",
             "source_type": "tech_report", "eval_tool": "VLMEvalKit (stated for most benchmarks)"},
            {**base, "model": "internvl", "split": "average", "metric": "accuracy", "value": "90.3",
             "source_type": "leaderboard", "eval_tool": "VLMEvalKit"}]


def test_baseline_from_rows_equals_the_analyze_rq1_path(af: ModuleType, tmp_path: Path) -> None:
    bt = af.bt
    analyze = _load("analyze_rq1")
    manifest = make_manifest(n_yes=6, n_no=6)
    mpath = tmp_path / "manifests" / "pope_analysis_1500.csv"
    mpath.parent.mkdir()
    manifest.to_csv(mpath, index=False, lineterminator="\n")
    rpath = tmp_path / "rows.csv"
    make_rows(manifest).to_csv(rpath, index=False, lineterminator="\n")
    assert analyze.main(["--rows", str(rpath), "--manifest", str(mpath), "--out",
                         str(tmp_path / "results" / "internvl" / "rq1")]) == 0
    via_rq1 = bt.load_our_baseline(tmp_path / "results", "internvl", "pope_analysis_1500")
    via_rows = bt.baseline_from_rows("internvl", rpath, mpath)
    assert via_rows.status == via_rq1.status == "ok" and via_rows.source == "greedy rows"
    a, b = bt.build_rows(_published(bt), [via_rq1]), bt.build_rows(_published(bt), [via_rows])
    cols = ("definition", "our_value_pct", "our_ci_lo_pct", "our_ci_hi_pct", "our_n", "gap_pts", "status")
    assert [{c: r[c] for c in cols} for r in a] == [{c: r[c] for c in cols} for r in b]
    assert len(a) == 2 and all(r["our_value_pct"] for r in a)


def test_baseline_table_cli_greedy_rows(af: ModuleType, tmp_path: Path) -> None:
    bt = af.bt
    published = published_csv(tmp_path / "published.csv", bt)
    out = tmp_path / "out"
    rows, man = FIX / "results" / "qwen" / "rq1" / "rows.csv", FIX / "manifests" / "pope_full_9000.csv"
    assert bt.main(["--greedy-rows", f"qwen={rows.as_posix()}", "--greedy-manifest", f"qwen={man.as_posix()}",
                    "--results", (tmp_path / "none").as_posix(), "--published", published.as_posix(),
                    "--out", out.as_posix(), "--limit", "1"]) == 0
    r = pd.read_csv(out / "pope_vs_published.csv", dtype=str, keep_default_na=False).iloc[0]
    assert (r["model"], r["status"], r["our_n"]) == ("qwen", "ok", "12")
    assert float(r["our_value_pct"]) == pytest.approx(700 / 12)
    for bad in (["--greedy-manifest", "qwen=x.csv"], ["--greedy-rows", "gpt=x.csv"], ["--greedy-rows", "qwen"]):
        with pytest.raises(SystemExit):
            bt.parse_args(bad)
    missing = bt.baseline_from_rows("llava", tmp_path / "nope.csv", man)
    assert missing.status == "pending" and "not found" in missing.notes[0]


# =========================================================================== real rows (skipped when absent)

REAL_METHODS = {m: ROOT / "results" / "llava" / "rq4" / m / "rows.csv" for m in ("vcd", "pai")}


@pytest.mark.skipif(not all(p.is_file() for p in REAL_METHODS.values()), reason="llava rq4 vcd/pai rows absent")
def test_real_llava_method_rows_match_pandas_on_8500(af: ModuleType) -> None:
    """Acceptance 4 on the existing llava rows (read only): the script's POPE values = plain pandas, n = 8,500."""
    full = M.load_manifest(M.MANIFEST_DIR / "pope_full_9000.csv")
    tune = M.load_manifest(M.MANIFEST_DIR / "pope_tune_500.csv")
    sel = af.pope_selection(full, tune)
    st = af.Settings(n_boot=1000, seed=0, allow_small=False, limit=None)
    tune_keys = set(zip(tune["split"], tune["question_id"], strict=True))
    for method, path in REAL_METHODS.items():
        inp = af.rq.load_input(method, path, method, sel, need_gap=False)
        af.rq.set_universe(inp, sel, None, "sel")
        recs = {(r["scope"], r["metric"]): r for r in af.pope_value_records("llava", inp, "sel", st)}
        assert recs[("pooled", "accuracy")]["n"] == 8500 and recs[("pooled", "accuracy")]["status"] == "complete"
        raw = pd.read_csv(path, usecols=["split", "question_id", "condition", "gt_answer", "pred_answer"], dtype=str,
                          keep_default_na=False)
        raw = raw[raw["condition"] == method]
        raw = raw[[k not in tune_keys for k in zip(raw["split"], raw["question_id"], strict=True)]]
        assert len(raw) == 8500
        for scope in (*SPLITS, "pooled"):
            s = raw if scope == "pooled" else raw[raw["split"] == scope]
            gt, pred = s["gt_answer"].str.lower() == "yes", s["pred_answer"].str.strip().str.lower() == "yes"
            tp, fp, fn = (gt & pred).sum(), (~gt & pred).sum(), (gt & ~pred).sum()
            ind = {"accuracy": (gt == pred).mean(), "f1": 2 * tp / (2 * tp + fp + fn), "yes_ratio": pred.mean()}
            for metric, v in ind.items():
                assert recs[(scope, metric)]["value"] == pytest.approx(v, abs=1e-12), (method, scope, metric)
