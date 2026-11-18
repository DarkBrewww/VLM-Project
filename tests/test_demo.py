"""D2 demo (vlmhall/demo.py, demo/demo.py) on tiny fixtures: a tiny random-weight LLaVA, a fake POPE split and a
synthetic results tree. No downloads, network or GPU."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.datasets import make_classification
from torch import nn

from tests.fixtures.fake_pope import make_fake_pope
from tests.test_attention import _build
from tests.test_decoding import TinyBundle
from vlmhall import decoding as dec
from vlmhall import demo as D
from vlmhall import manifests as M
from vlmhall.conditions import RandomImagePool
from vlmhall.data import pope
from vlmhall.decoding import pai, vcd
from vlmhall.detector import fit_detector, make_model, standardized_coefficients
from vlmhall.features import FEATURE_SETS, build_features, h3a_split
from vlmhall.io import sha256_file
from vlmhall.scoring import kl_two_way, p_yes, yes_no_logits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "demo" / "demo.py"
MODEL = "llava"  # the tiny stand-in reports the llava registry id
N_IMAGES = 16


# --------------------------------------------------------------------------- fixtures

class DemoBundle(TinyBundle):
    """TinyBundle plus the plain argmax greedy_generate of ModelBundle (cache-free, up to 3 tokens)."""

    def greedy_generate(self, inputs: Any, max_new_tokens: int = 3) -> tuple[list[int], str]:
        res = dec.decode(self.next_token_logits(inputs),
                         lambda toks: self.next_token_logits(dec.extend_inputs(inputs, toks)), dec.argmax_token,
                         max_new_tokens, [self.tokenizer.eos_token_id])
        return res.tokens, self.tokenizer.decode(res.tokens, skip_special_tokens=True)


@pytest.fixture(scope="module")
def tiny() -> nn.Module:
    return _build("llava").model


@pytest.fixture(scope="module")
def fake_ds() -> datasets.Dataset:
    return make_fake_pope(N_IMAGES)


@pytest.fixture(scope="module")
def full_manifest(fake_ds: datasets.Dataset) -> pd.DataFrame:
    return M.build_full(M.source_table(fake_ds), n=None)


def _pool(full_manifest: pd.DataFrame, fake_ds: datasets.Dataset) -> tuple[RandomImagePool, Any]:
    return RandomImagePool.from_manifest(full_manifest, source="fake"), D.image_provider(fake_ds, full_manifest)


def _record(full_manifest: pd.DataFrame, fake_ds: datasets.Dataset, split: str = "adversarial",
            qid: str = "4") -> dict[str, Any]:
    return next(pope.iter_records(D.select_pope_rows(full_manifest, [(split, qid)]), fake_ds))


def _write_csv(df: pd.DataFrame, path: Path, fmt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=fmt, lineterminator="\n")
    return path


def make_results_tree(root: Path, manifest: pd.DataFrame, name: str = "pope_full_9000", seed: int = 0) -> dict:
    """root/manifests/<name>.csv + partition, root/results/llava/rq1/rows.csv (synthetic original rows) and the
    detector_final_* files train_detector.py would write for them (fp/all and the other tasks of the cheap set)."""
    rng = np.random.default_rng(seed)
    man_path = _write_csv(manifest, root / "manifests" / f"{name}.csv")
    partition = M.build_h3a_partition(manifest)
    part_path = _write_csv(partition, root / "manifests" / "pope_h3a_partition.csv")
    yes = rng.normal(1.0, 2.0, len(manifest))
    no = rng.normal(0.0, 2.0, len(manifest))
    p = [p_yes(float(a), float(b)) for a, b in zip(yes, no, strict=True)]
    rows = pd.DataFrame({
        "benchmark": "pope", "split": manifest["split"], "question_id": manifest["question_id"],
        "image_id": manifest["image_id"], "condition": "original", "gt_answer": manifest["answer"],
        "pred_answer": ["yes" if v > 0.5 else "no" for v in p], "yes_logit": yes, "no_logit": no, "p_yes": p,
        "yes_no_mass": rng.uniform(0.5, 1.0, len(manifest)), "model": "llava-hf/llava-1.5-7b-hf",
        "dtype": "float16"})
    rows_path = root / "results" / MODEL / "rq1" / "rows.csv"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(rows_path, index=False, lineterminator="\n")  # full repr precision, as the csv module writes
    (rows_path.with_name("rows.meta.json")).write_text(json.dumps({"seed": 0}), encoding="utf-8")

    rq3 = root / "results" / MODEL / "rq3"
    feats = build_features(pd.read_csv(rows_path, dtype={"question_id": str}),
                           pd.read_csv(man_path, dtype={"question_id": str}),
                           pd.read_csv(part_path, dtype=str), counterfactuals=())
    train, test = h3a_split(feats)
    metrics, coefs, preds = [], [], []
    fits = {}
    for label, pop in (("fp", "all"), ("error", "all")):
        for fs in ("confidence", "cheap"):
            tr = train if pop == "all" else train[train["pred_yes"] == 1]
            fit = fit_detector(tr, FEATURE_SETS[fs], label, seed=0)
            fits[(label, pop, fs)] = fit
            metrics.append({"test_set": "pope_h3a_test", "label": label, "population": pop, "feature_set": fs,
                            "C": fit["C"], "n_train": len(tr)})
            coefs.append(standardized_coefficients(fit["model"], FEATURE_SETS[fs]).assign(
                label=label, population=pop, feature_set=fs))
            preds.append(test[["split", "question_id", "image_id", "outcome"]].assign(
                test_set="pope_h3a_test", label=label, population=pop, test_population=pop, feature_set=fs,
                y=test[label].to_numpy(),
                score=fit["model"].predict_proba(test[list(FEATURE_SETS[fs])].to_numpy(float))[:, 1]))
    _write_csv(pd.DataFrame(metrics), rq3 / f"detector_final_{name}.csv", "%.6g")
    _write_csv(pd.concat(coefs), rq3 / f"detector_final_coefficients_{name}.csv", "%.6g")
    _write_csv(pd.concat(preds), rq3 / f"detector_final_predictions_{name}.csv", "%.17g")
    rels = {"rows": "results/llava/rq1/rows.csv", "manifest": f"manifests/{name}.csv",
            "partition": "manifests/pope_h3a_partition.csv"}
    meta = {"model": "llava-hf/llava-1.5-7b-hf", "manifest_name": name, "limit": None, "seed": 0,
            "inputs": {rel: sha256_file(root / rel) for rel in rels.values()}}
    (rq3 / f"detector_final_{name}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (rq3 / f"detector_final_clipped_{name}.meta.json").write_text("{}", encoding="utf-8")  # must be ignored
    return {"rq3": rq3, "manifest": man_path, "rows": rows_path, "test": test, "fits": fits, "meta": meta}


# --------------------------------------------------------------------------- parsing and items

def test_parse_pope_ref_methods_and_conditions() -> None:
    assert D.parse_pope_ref("adversarial:556") == ("adversarial", "556")
    assert D.parse_pope_ref(" random : 7 ") == ("random", "7")
    for bad in ("adversarial", "adversarial:", "train:3", ":3"):
        with pytest.raises(ValueError):
            D.parse_pope_ref(bad)
    assert D.parse_methods("all") == ["greedy", "vcd", "pai"]
    assert D.parse_methods("pai,greedy") == ["greedy", "pai"]
    for bad in ("dola", "vcd,vcd", "all,vcd", ""):
        with pytest.raises(ValueError):
            D.parse_methods(bad)
    assert D.demo_conditions(["no_image", "gray"]) == ["original", "gray", "no_image"]
    assert D.demo_conditions(list(D.DEMO_CONDITIONS)) == list(D.DEMO_CONDITIONS)
    with pytest.raises(ValueError):
        D.demo_conditions(["sharpen"])
    assert D.expected_conditions(["original", "gray"], ["greedy", "vcd", "pai"]) == ["original", "gray", "vcd", "pai"]
    assert D.method_settings("greedy", None, 0) is None
    assert D.method_settings("vcd", vcd.POPE, 3)["seed"] == 3 and "seed" not in D.method_settings("pai", pai.POPE, 3)


def test_custom_record_ids_are_stable() -> None:
    a = Image.new("RGB", (20, 10), (10, 20, 30))
    b = Image.new("RGB", (20, 10), (10, 20, 31))
    r = D.custom_record(a, " Is there a dog in the image? ", "a.png")
    assert r["benchmark"] == r["split"] == D.CUSTOM and r["answer"] == "" and r["image_id"] == "custom:a.png"
    assert r["question"] == "Is there a dog in the image?" and len(r["question_id"]) == 16
    assert D.custom_record(a.copy(), "Is there a dog in the image?")["question_id"] == r["question_id"]
    assert D.custom_record(b, "Is there a dog in the image?")["question_id"] != r["question_id"]
    assert D.custom_record(a, "Is there a cat in the image?")["question_id"] != r["question_id"]
    with pytest.raises(ValueError):
        D.custom_record(a, "  ")


def test_select_pope_rows_and_image_provider(full_manifest: pd.DataFrame, fake_ds: datasets.Dataset) -> None:
    sel = D.select_pope_rows(full_manifest, [("random", "2"), ("adversarial", "4")])
    assert list(zip(sel["split"], sel["question_id"], strict=True)) == [("random", "2"), ("adversarial", "4")]
    with pytest.raises(KeyError, match="popular:999"):
        D.select_pope_rows(full_manifest, [("popular", "999")])
    with pytest.raises(ValueError):
        D.select_pope_rows(full_manifest, [("random", "2"), ("random", "2")])
    provide = D.image_provider(fake_ds, full_manifest)
    img_id = str(full_manifest["image_id"].iloc[0])
    idx = int(full_manifest.loc[full_manifest["image_id"] == img_id, "row_index"].min())
    assert np.array_equal(np.asarray(provide(img_id)), np.asarray(fake_ds[idx]["image"]))
    with pytest.raises(KeyError):
        provide("COCO_nope")


# --------------------------------------------------------------------------- reliance and detector math

def _row(cond: str, yes: float, no: float) -> dict[str, str]:
    p = p_yes(yes, no)
    return {"condition": cond, "yes_logit": repr(yes), "no_logit": repr(no), "p_yes": repr(p),
            "pred_answer": "yes" if p > 0.5 else "no"}


def test_reliance_table_matches_the_rq1_metrics() -> None:
    rows = {"original": _row("original", 2.0, 0.5), "gray": _row("gray", 0.1, 1.0),
            "no_image": _row("no_image", 3.0, 0.0), "blur_low": _row("blur_low", 2.0, 0.5)}
    table = D.reliance_table(rows, ["original", "gray", "blur_low", "shuffle4", "no_image"])
    assert [r["condition"] for r in table] == ["gray", "blur_low", "no_image"]  # shuffle4 has no row
    gray, blur, noimg = table
    assert gray["flip"] == 1 and gray["answer"] == "no" and blur["flip"] == 0 and noimg["flip"] == 0
    assert math.isclose(gray["kl"], float(kl_two_way(2.0, 0.5, 0.1, 1.0)[0]), rel_tol=1e-12)
    assert blur["kl"] == pytest.approx(0.0, abs=1e-15) and gray["kl"] > 0
    assert math.isclose(gray["gap_shift"], (0.1 - 1.0) - (2.0 - 0.5)) and math.isclose(noimg["gap_shift"], 1.5)
    assert math.isclose(gray["p_yes"], p_yes(0.1, 1.0))
    with pytest.raises(KeyError):
        D.reliance_table({"gray": rows["gray"]}, ["original", "gray"])


def test_linear_detector_equals_the_sklearn_pipeline() -> None:
    x, y = make_classification(n_samples=200, n_features=5, random_state=0)
    x[:, 2] = 1.0 + 1e-6 * x[:, 2]  # a near-constant feature (as yes_no_mass): tiny scale
    feats = [f"f{i}" for i in range(5)]
    model = make_model(0.5).fit(x, y)
    det = D.LinearDetector.from_pipeline(model, feats, 0.5)
    df = pd.DataFrame(x, columns=feats)
    assert np.allclose(det.score_frame(df), model.predict_proba(x)[:, 1], rtol=0, atol=1e-12)
    desc = det.describe()
    assert desc["features"] == feats and desc["C"] == 0.5 and desc["extra_passes"] == 0


def test_answer_features_of_one_row_match_build_features() -> None:
    row = {"split": "adversarial", "question_id": "4", "image_id": "img", "condition": "original",
           "gt_answer": "no", **_row("original", 1.25, 0.75), "yes_no_mass": "0.9"}
    f = D.answer_feature_frame(row)
    gap = 0.5
    p = 1 / (1 + math.exp(-gap))
    assert f["gap"].iloc[0] == gap and math.isclose(f["p_yes"].iloc[0], p) and f["pred_yes"].iloc[0] == 1
    assert math.isclose(f["top1"].iloc[0], p) and f["abs_gap"].iloc[0] == gap and f["yes_no_mass"].iloc[0] == 0.9
    assert math.isclose(f["entropy"].iloc[0], -(p * math.log(p) + (1 - p) * math.log(1 - p)))
    assert f["fp"].iloc[0] == 1  # gt no, answered yes


def test_refit_final_detector_reproduces_the_saved_detector(tmp_path: Path, full_manifest: pd.DataFrame) -> None:
    tree = make_results_tree(tmp_path, full_manifest)
    det = D.refit_final_detector(tree["rq3"], tmp_path)
    fit = tree["fits"][("fp", "all", "cheap")]
    test = tree["test"]
    assert det.features == tuple(FEATURE_SETS["cheap"]) and det.C == fit["C"]
    assert np.allclose(det.score_frame(test), fit["model"].predict_proba(test[list(det.features)].to_numpy(float))
                       [:, 1], rtol=0, atol=1e-12)
    pred = pd.read_csv(tree["rq3"] / "detector_final_predictions_pope_full_9000.csv", dtype={"question_id": str})
    pred = pred[(pred["label"] == "fp") & (pred["feature_set"] == "cheap")]
    assert np.allclose(det.score_frame(test), pred["score"].to_numpy(float), rtol=0, atol=1e-12)
    metrics = pd.read_csv(tree["rq3"] / "detector_final_pope_full_9000.csv")
    saved = metrics[(metrics["label"] == "fp") & (metrics["feature_set"] == "cheap")].iloc[0]
    assert det.source["n_train"] == int(saved["n_train"]) and det.source["max_abs_coef_diff_vs_saved"] < 1e-5
    conf = D.refit_final_detector(tree["rq3"], tmp_path, feature_set="confidence", label="error")
    assert conf.features == ("top1",) and conf.label == "error"
    with pytest.raises(ValueError, match="needs more"):
        D.refit_final_detector(tree["rq3"], tmp_path, feature_set="full")

    coef_path = tree["rq3"] / "detector_final_coefficients_pope_full_9000.csv"
    good = coef_path.read_bytes()
    coefs = pd.read_csv(coef_path)
    hit = (coefs["feature_set"] == "cheap") & (coefs["label"] == "fp") & (coefs["feature"] == "gap")
    coefs.loc[hit, "coef"] += 1e-3
    _write_csv(coefs, coef_path, "%.6g")
    with pytest.raises(ValueError, match="coefficients differ"):
        D.refit_final_detector(tree["rq3"], tmp_path)
    coef_path.write_bytes(good)

    rows = pd.read_csv(tree["rows"], dtype=str, keep_default_na=False)
    rows.loc[0, "yes_logit"] = "9.0"
    rows.to_csv(tree["rows"], index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="sha256"):
        D.refit_final_detector(tree["rq3"], tmp_path)
    with pytest.raises(FileNotFoundError):
        D.refit_final_detector(tmp_path / "nowhere", tmp_path)


# --------------------------------------------------------------------------- scoring on a tiny model

def test_score_item_matches_the_run_pope_code_paths(tiny: nn.Module, full_manifest: pd.DataFrame,
                                                    fake_ds: datasets.Dataset) -> None:
    bundle = DemoBundle(tiny, "float32", [])
    pool, provide = _pool(full_manifest, fake_ds)
    ctx = D.make_context(bundle, 0, provide, pool)
    rec = _record(full_manifest, fake_ds)
    params = {"vcd": vcd.POPE, "pai": pai.POPE}
    rows, ok = D.score_item(bundle, rec, list(D.DEMO_CONDITIONS), list(D.METHODS), params, 0, ctx)
    assert ok and [r["condition"] for r in rows] == [*D.DEMO_CONDITIONS, "vcd", "pai"]
    by = {r["condition"]: r for r in rows}
    assert all(set(r) == set(D.ROW_COLUMNS) for r in rows)
    # original: the plain logit scoring of the letterbox canvas
    logits = bundle.next_token_logits(bundle.build_inputs(rec["question"], D.shown_image(rec, "original", ctx)))
    y, n = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
    assert by["original"]["yes_logit"] == y and by["original"]["p_yes"] == p_yes(y, n)
    assert by["no_image"]["n_visual_tokens"] == 0 and by["original"]["n_visual_tokens"] == 4
    # greedy decoding only on original and the method rows
    assert by["original"]["greedy_text"] != "" and by["gray"]["greedy_text"] == ""
    assert by["vcd"]["greedy_text"] != "" and by["pai"]["greedy_text"] != ""
    # VCD: the per-item noise generator of run_pope
    inputs = bundle.build_inputs(rec["question"], D.shown_image(rec, "original", ctx))
    step = vcd.first_token(bundle, inputs, vcd.POPE, dec.item_generator(0, rec, "vcd", "noise"), dec.Forwarder(bundle))
    yn = dec.masked_yes_no(step.scores, step.diffs, bundle.yes_ids, bundle.no_ids)
    assert by["vcd"]["yes_logit"] == yn.yes_logit and by["vcd"]["n_forwards"] == 2
    pstep = pai.first_token(bundle, inputs, bundle.build_inputs(rec["question"], None), pai.POPE,
                            dec.Forwarder(bundle))
    pyn = dec.masked_yes_no(pstep.scores, pstep.unmasked, bundle.yes_ids, bundle.no_ids)
    assert by["pai"]["p_yes"] == p_yes(pyn.yes_logit, pyn.no_logit) and by["pai"]["method"] == "pai"
    # deterministic, seeded conditions; another seed changes shuffle4 / random_image / vcd only
    again, _ = D.score_item(bundle, rec, list(D.DEMO_CONDITIONS), list(D.METHODS), params, 0, ctx)
    cols = [c for c in D.ROW_COLUMNS if c != "runtime_s"]
    assert [[r[c] for c in cols] for r in again] == [[r[c] for c in cols] for r in rows]
    other, _ = D.score_item(bundle, rec, list(D.DEMO_CONDITIONS), ["greedy", "vcd"], params, 5,
                            D.make_context(bundle, 5, provide, pool), greedy=False)
    ob = {r["condition"]: r for r in other}
    assert ob["original"]["p_yes"] == by["original"]["p_yes"] and ob["gray"]["p_yes"] == by["gray"]["p_yes"]
    assert ob["vcd"]["yes_logit"] != by["vcd"]["yes_logit"]  # other noise
    # skip: only the missing rows are scored
    part, _ = D.score_item(bundle, rec, list(D.DEMO_CONDITIONS), list(D.METHODS), params, 0, ctx,
                           skip=[*D.DEMO_CONDITIONS, "vcd"])
    assert [r["condition"] for r in part] == ["pai"]


def test_score_item_reports_nonfinite_logits(tiny: nn.Module, full_manifest: pd.DataFrame,
                                             fake_ds: datasets.Dataset) -> None:
    class NaNBundle(DemoBundle):
        def next_token_logits(self, inputs: Any) -> torch.Tensor:
            out = super().next_token_logits(inputs).clone()
            out[0] = float("nan")
            return out

    bundle = NaNBundle(tiny, "float16", [])
    rec = _record(full_manifest, fake_ds)
    rows, ok = D.score_item(bundle, rec, ["original", "gray"], ["greedy", "vcd"], {"vcd": vcd.POPE}, 0,
                            D.make_context(bundle))
    assert rows == [] and ok is False


# --------------------------------------------------------------------------- summary and stored comparison

def _summary_rows(tiny: nn.Module, rec: dict[str, Any], full_manifest: pd.DataFrame,
                  fake_ds: datasets.Dataset) -> list[dict[str, str]]:
    bundle = DemoBundle(tiny, "float32", [])
    pool, provide = _pool(full_manifest, fake_ds)
    rows, _ = D.score_item(bundle, rec, list(D.DEMO_CONDITIONS), list(D.METHODS), {"vcd": vcd.POPE, "pai": pai.POPE},
                           0, D.make_context(bundle, 0, provide, pool))
    return [{k: str(v) for k, v in r.items()} for r in rows]  # as read back from rows.csv


def test_item_summary_stored_comparison_and_report(tiny: nn.Module, tmp_path: Path, full_manifest: pd.DataFrame,
                                                   fake_ds: datasets.Dataset) -> None:
    tree = make_results_tree(tmp_path, full_manifest)
    det = D.refit_final_detector(tree["rq3"], tmp_path)
    test = tree["test"]
    split, qid = str(test["split"].iloc[0]), str(test["question_id"].iloc[0])
    rec = _record(full_manifest, fake_ds, split, qid)
    rows = _summary_rows(tiny, rec, full_manifest, fake_ds)
    s = D.item_summary(rec, rows, list(D.DEMO_CONDITIONS), list(D.METHODS), det)
    orig = next(r for r in rows if r["condition"] == "original")
    assert s["answer"] == orig["pred_answer"] and s["p_yes"] == float(orig["p_yes"])
    assert s["outcome"] in ("TP", "FP", "TN", "FN") and s["item"]["gt_answer"] == rec["answer"]
    assert [r["condition"] for r in s["reliance"]] == list(D.DEMO_CONDITIONS[1:])
    assert [m["method"] for m in s["methods"]] == ["greedy", "vcd", "pai"]
    assert s["methods"][0]["p_yes"] == s["p_yes"] and isinstance(s["greedy_agrees"], bool)
    expect = det.score_frame(D.answer_feature_frame(orig))[0]
    assert s["detector"]["fp_score"] == expect and s["detector"]["feature_set"] == "cheap"
    no_det = D.item_summary(rec, rows, list(D.DEMO_CONDITIONS), ["greedy"], None, "FileNotFoundError: x")
    assert no_det["detector"] == {"fp_score": None, "error": "FileNotFoundError: x"} and len(no_det["methods"]) == 1

    # stored values: synthetic rq1 row (seed 0), a vcd row with the demo's settings, a pai row with other settings
    for m, settings in (("vcd", D.method_settings("vcd", vcd.POPE, 0)),
                        ("pai", D.method_settings("pai", pai.PAIParams(alpha=0.5), 0))):
        d = tmp_path / "results" / MODEL / "rq4" / m
        _write_csv(pd.DataFrame([{"split": split, "question_id": qid, "condition": m, "p_yes": 0.25,
                                  "pred_answer": "no", "dtype": "float16"}]), d / "rows.csv")
        (d / "rows.meta.json").write_text(json.dumps({"method_settings": settings}), encoding="utf-8")
    stored = D.stored_values(tmp_path / "results", MODEL, split, qid, detector=det.describe())
    assert set(stored["rq1"]["rows"]) == {"original"} and stored["rq1"]["seed"] == 0
    cmp_ = {c["quantity"]: c for c in D.compare_stored(s, stored, 0, {"vcd": D.method_settings("vcd", vcd.POPE, 0),
                                                                      "pai": D.method_settings("pai", pai.POPE, 0)})}
    assert set(cmp_) == {"p_yes original", "p_yes vcd", "p_yes pai", "detector fp score"}
    assert cmp_["p_yes original"]["comparable"] and cmp_["p_yes vcd"]["comparable"]
    assert not cmp_["p_yes pai"]["comparable"] and "settings" in cmp_["p_yes pai"]["note"]
    assert math.isclose(cmp_["p_yes vcd"]["abs_diff"], abs(s["methods"][1]["p_yes"] - 0.25))
    # the demo row comes from the tiny model, the stored score from the synthetic row of the same item
    assert math.isclose(cmp_["detector fp score"]["abs_diff"], abs(s["detector"]["fp_score"]
                                                                   - stored["detector"]["score"]))
    stored_feats = test[(test["split"] == split) & (test["question_id"] == qid)]
    assert math.isclose(stored["detector"]["score"], det.score_frame(stored_feats)[0], rel_tol=1e-12)
    later = {c["quantity"]: c for c in D.compare_stored(s, stored, 1, {})}
    assert not later["p_yes original"]["comparable"] and "seed" in later["p_yes original"]["note"]
    s["stored_comparison"] = list(cmp_.values())
    text = D.format_summary(s)
    for part in ("Answer:", "Reliance under the RQ1 counterfactuals", "random_image", "Detector FP score:",
                 "Methods", "vcd", "pai", "Frozen results", "not comparable"):
        assert part in text
    assert json.loads(json.dumps(D.json_clean({"a": float("nan"), "b": np.float64(1.5), "c": np.arange(2)}))) == {
        "a": None, "b": 1.5, "c": [0, 1]}


# --------------------------------------------------------------------------- the CLI end to end

@pytest.fixture(scope="module")
def cli() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("demo_cli_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


def _main(cli: ModuleType, tiny: nn.Module, root: Path, ds: Any, manifest: Path, *extra: str,
          loads: list[str] | None = None) -> int:
    loads = [] if loads is None else loads

    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> DemoBundle:
        assert name == MODEL and image_mode == "letterbox"
        loads.append(dtype)
        return DemoBundle(tiny, dtype, loads)

    argv = ["--model", MODEL, "--device", "cpu", "--dtype", "float32", "--fallback-dtype", "float32", *extra]
    return cli.main(argv, loader=loader, dataset=ds, manifest=manifest, root=root)


def test_cli_pope_item_outputs_resume_and_settings_guard(cli: ModuleType, tiny: nn.Module, tmp_path: Path,
                                                         full_manifest: pd.DataFrame,
                                                         fake_ds: datasets.Dataset) -> None:
    tree = make_results_tree(tmp_path, full_manifest)
    test = tree["test"]
    refs = [f"{s}:{q}" for s, q in zip(test["split"].head(2), test["question_id"].head(2), strict=True)]
    loads: list[str] = []
    argv = ("--pope", *refs, "--method", "all", "--out", "out1")
    assert _main(cli, tiny, tmp_path, fake_ds, tree["manifest"], *argv, loads=loads) == 0
    out = tmp_path / "out1"
    rows = pd.read_csv(out / "rows.csv", dtype=str, keep_default_na=False)
    assert len(rows) == 2 * 9 and list(rows.columns) == list(D.ROW_COLUMNS) and loads == ["float32"]
    report = json.loads((out / "demo.json").read_text(encoding="utf-8"))
    assert [f"{i['item']['split']}:{i['item']['question_id']}" for i in report["items"]] == refs
    item = report["items"][0]
    assert item["detector"]["fp_score"] is not None and item["detector"]["source"]["meta"].startswith("detector_final")
    assert [m["method"] for m in item["methods"]] == ["greedy", "vcd", "pai"] and len(item["reliance"]) == 6
    assert {c["quantity"] for c in item["stored_comparison"]} == {"p_yes original", "detector fp score"}
    orig = rows[(rows["split"] == item["item"]["split"]) & (rows["question_id"] == item["item"]["question_id"])
                & (rows["condition"] == "original")].iloc[0]
    assert item["p_yes"] == float(orig["p_yes"])
    meta = json.loads((out / "demo.meta.json").read_text(encoding="utf-8"))
    assert meta["dtype"] == "float32" and meta["manifest"]["sha256"] == sha256_file(tree["manifest"])
    assert meta["s_per_forward"]["image"]["n"] > 0 and meta["method_params"]["pai"]["boosted_layers"] == [2, 3]
    assert meta["condition_params"]["random_image"]["pool_manifest"] == "pope_full_9000"
    assert meta["random_image_pool"]["pool_size"] == N_IMAGES and meta["greedy_check"]["n"] == 2 * 3
    assert meta["command"].startswith("demo/demo.py --model llava") and meta["n_rows_written_this_run"] == 18
    assert "Detector FP score" in (out / "demo.txt").read_text(encoding="utf-8")

    # resume: nothing missing -> no model load, same rows and report
    before = (out / "rows.csv").read_bytes()
    assert _main(cli, tiny, tmp_path, fake_ds, tree["manifest"], *argv, loads=loads) == 0
    assert loads == ["float32"] and (out / "rows.csv").read_bytes() == before
    again = json.loads((out / "demo.json").read_text(encoding="utf-8"))
    assert again["items"] == report["items"]
    meta2 = json.loads((out / "demo.meta.json").read_text(encoding="utf-8"))
    assert [r["n_rows_written"] for r in meta2["runs"]] == [18, 0] and meta2["runs"][1]["dtype"] is None
    assert meta2["model_info"] == meta["model_info"] and meta2["model_info_source"].startswith("an earlier run")
    # --limit and a subset of conditions: only the missing rows of the first item are scored
    assert _main(cli, tiny, tmp_path, fake_ds, tree["manifest"], "--pope", *refs, "--limit", "1", "--conditions",
                 "gray,no_image", "--out", "out1", loads=loads) == 0
    assert loads == ["float32"]
    # another seed into the same --out is refused
    assert _main(cli, tiny, tmp_path, fake_ds, tree["manifest"], *argv[:-2], "--seed", "1", "--out", "out1") == 1
    # PAI never in bfloat16
    assert _main(cli, tiny, tmp_path, fake_ds, tree["manifest"], "--pope", refs[0], "--method", "pai", "--dtype",
                 "bfloat16", "--out", "out_bf") == 1


def test_rows_provenance_and_header() -> None:
    this = {"device": "cpu", "dtype": "bfloat16", "gpu": None, "s_per_forward": {"gate": {}},
            "started_at_utc": "2026-11-18T13:19:24+00:00"}
    gpu_run = {"device": "cuda", "dtype": "float16", "gpu": {"name": "RTX"}, "n_rows_written": 9,
               "s_per_forward": {"image": {"mean_s": 0.116}, "text": {"mean_s": 0.028}},
               "started_at_utc": "2026-11-18T13:17:48+00:00"}
    assert D.rows_dtype(["float16", "float32", "float16", ""]) == "float16+float32" and D.rows_dtype([]) is None
    own = D.rows_provenance({**this, "device": "cuda", "dtype": "float16", "gpu": {"name": "RTX"},
                             "s_per_forward": gpu_run["s_per_forward"]}, True, {"device": "cuda"}, ["float16"])
    assert own["source"] == D.THIS_RUN and own["device"] == "cuda" and own["dtype"] == "float16"
    head = D.format_header("qwen", "Qwen/X", own, "cuda")
    assert head == "Model: qwen (Qwen/X)  device cuda, dtype float16, GPU RTX, 0.116 s per image forward, 0.028 s " \
                   "per text forward"
    # resumed on CPU: device from the recorded model_info, dtype from the rows, GPU / timing from the earlier run
    res = D.rows_provenance(this, False, {"device": "cuda", "dtype": "float16"}, ["float16"] * 9,
                            D.previous_provenance({"runs": [gpu_run, {**this, "n_rows_written": 0}]}))
    assert (res["source"], res["device"], res["dtype"]) == (D.EARLIER_RUN, "cuda", "float16")
    assert res["gpu"] == {"name": "RTX"}
    head = D.format_header("qwen", "Qwen/X", res, "cpu")
    assert "device cuda, dtype float16, GPU RTX, 0.116 s per image forward" in head and "device cpu" not in head
    assert head.endswith("(the run that wrote these rows, started 2026-11-18T13:17:48+00:00; this run loaded no "
                         "model and ran on cpu)")
    # a meta from before rows_provenance existed: model_info and the rows only
    legacy = D.rows_provenance(this, False, {"device": "cuda", "dtype": "float16"}, ["float16"],
                               D.previous_provenance({"runs": [{**this, "n_rows_written": 0}]}))
    assert (legacy["device"], legacy["dtype"]) == ("cuda", "float16")
    assert legacy["gpu"] is None and legacy["s_per_forward"] is None
    assert D.format_header("qwen", "Qwen/X", legacy, "cpu").startswith("Model: qwen (Qwen/X)  device cuda, dtype "
                                                                        "float16  (the run that wrote these rows;")
    assert D.previous_provenance({"rows_provenance": {"device": "mps"}, "runs": [gpu_run]}) == {"device": "mps"}
    assert D.previous_provenance({}) is None


def test_cli_resume_reports_the_device_that_wrote_the_rows(cli: ModuleType, tiny: nn.Module, tmp_path: Path,
                                                           full_manifest: pd.DataFrame,
                                                           fake_ds: datasets.Dataset) -> None:
    man = _write_csv(full_manifest, tmp_path / "manifests" / "pope_full_9000.csv")
    argv = ("--pope", "adversarial:4", "--conditions", "original,no_image", "--out", "resume")
    loads: list[str] = []
    assert _main(cli, tiny, tmp_path, fake_ds, man, *argv, loads=loads) == 0
    out = tmp_path / "resume"
    meta_path = out / "demo.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["device_source"] == D.THIS_RUN and meta["device"] == meta["device_this_run"] == "cpu"
    assert meta["dtype"] == meta["dtype_this_run"] == "float32" and meta["rows_provenance"]["source"] == D.THIS_RUN
    # the rows were computed on a (pretend) CUDA GPU; this rerun resumes on CPU and loads no model
    meta["rows_provenance"].update(device="cuda", gpu={"name": "Fake GPU"}, s_per_forward={"image": {"mean_s": 0.5}})
    meta["model_info"]["device"] = "cuda"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert _main(cli, tiny, tmp_path, fake_ds, man, *argv, loads=loads) == 0
    assert loads == ["float32"]  # no second load
    head = (out / "demo.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "device cuda, dtype float32, GPU Fake GPU, 0.500 s per image forward" in head
    assert "(the run that wrote these rows" in head and "ran on cpu)" in head and "device cpu" not in head
    m2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (m2["device"], m2["dtype"], m2["device_source"]) == ("cuda", "float32", D.EARLIER_RUN)
    assert (m2["device_this_run"], m2["dtype_this_run"], m2["gpu"]) == ("cpu", None, {"name": "Fake GPU"})
    # a second resume keeps the provenance (it is carried in the meta)
    assert _main(cli, tiny, tmp_path, fake_ds, man, *argv, loads=loads) == 0
    assert json.loads(meta_path.read_text(encoding="utf-8"))["rows_provenance"]["device"] == "cuda"
    # a meta written before rows_provenance existed (as checks/p5_2_demo): model_info's device, the rows' dtype
    legacy = json.loads(meta_path.read_text(encoding="utf-8"))
    del legacy["rows_provenance"]
    legacy["runs"] = [{"device": "cpu", "dtype": None, "n_rows_written": 0}]
    meta_path.write_text(json.dumps(legacy), encoding="utf-8")
    assert _main(cli, tiny, tmp_path, fake_ds, man, *argv, loads=loads) == 0
    head = (out / "demo.txt").read_text(encoding="utf-8").splitlines()[0]
    want = "device cuda, dtype float32  (the run that wrote these rows; this run loaded no model and ran on cpu)"
    assert want in head


def test_cli_custom_image_without_detector(cli: ModuleType, tiny: nn.Module, tmp_path: Path,
                                           full_manifest: pd.DataFrame) -> None:
    img = tmp_path / "photo.png"
    Image.new("RGB", (40, 24), (200, 30, 30)).save(img)
    man = _write_csv(full_manifest, tmp_path / "manifests" / "pope_full_9000.csv")
    argv = ("--image", str(img), "--question", "Is there a dog in the image?", "--conditions", "original,gray,no_image",
            "--method", "greedy,vcd", "--out", "custom")
    assert _main(cli, tiny, tmp_path, None, man, *argv) == 0
    report = json.loads((tmp_path / "custom" / "demo.json").read_text(encoding="utf-8"))
    item = report["items"][0]
    assert item["item"]["benchmark"] == "custom" and item["outcome"] is None and item["item"]["gt_answer"] is None
    assert [r["condition"] for r in item["reliance"]] == ["gray", "no_image"]
    assert item["detector"]["fp_score"] is None and "FileNotFoundError" in item["detector"]["error"]
    assert "stored_comparison" not in item
    meta = json.loads((tmp_path / "custom" / "demo.meta.json").read_text(encoding="utf-8"))
    assert meta["manifest"] is None and meta["dataset"] is None
    with pytest.raises(SystemExit):
        cli.parse_args(["--model", MODEL, "--image", str(img)])  # no --question
    with pytest.raises(SystemExit):
        cli.parse_args(["--model", MODEL, "--pope", "adversarial:1", "--question", "x?"])
    with pytest.raises(SystemExit):
        cli.parse_args(["--model", MODEL, "--pope", "train:1"])
