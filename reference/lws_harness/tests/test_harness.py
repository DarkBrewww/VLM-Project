"""Offline tests: no downloads, CPU only, about a minute.

    pytest -q tests

The tiny models are random, so their answers are noise; the integration tests check the
plumbing (loading, image-token counts, conditions, CSV, resume, shards, analysis), not accuracy.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyze  # noqa: E402
import run_pope  # noqa: E402
from lws import conditions as C  # noqa: E402
from lws import stats as S  # noqa: E402
from lws.data import load_pope, question_object, sample_split  # noqa: E402
from lws.results import read_results  # noqa: E402

SMOKE_CSV = ROOT / "reference" / "smoke_results" / "smoke_qwen25vl3b.csv"
SMOKE_SUMMARY = ROOT / "reference" / "smoke_results" / "smoke_summary.json"


@pytest.fixture(scope="session")
def fake_pope(tmp_path_factory):
    import fake_pope
    out = tmp_path_factory.mktemp("pope") / "pope"
    fake_pope.build(str(out))
    return str(out)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    import tiny_models
    out = tmp_path_factory.mktemp("tiny")
    tiny_models.main(str(out))
    return out


# --------------------------------------------------------------------------- conditions

def _canvas(side=448):
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (side, side, 3), dtype=np.uint8))


def test_letterbox_keeps_whole_image():
    img = Image.new("RGB", (640, 320), (255, 0, 0))
    out = C.letterbox(img, 448, (1, 2, 3))
    assert out.size == (448, 448)
    a = np.asarray(out)
    assert (a[224, :, 0] == 255).all()          # full width is image
    assert tuple(a[0, 0]) == (1, 2, 3)          # top band is padding


def test_gray_is_uniform_mean():
    ctx = C.ConditionContext(key="k", side=448, fill=(123, 117, 104))
    out = np.asarray(C.CONDITIONS["gray"](_canvas(), ctx))
    assert (out == np.array([123, 117, 104])).all()


def test_patch_shuffle_is_a_deterministic_permutation():
    canvas = _canvas()
    ctx = C.ConditionContext(key="adversarial:7", side=448, fill=(0, 0, 0))
    a = C.CONDITIONS["patch_shuffle"](canvas, ctx)
    b = C.CONDITIONS["patch_shuffle"](canvas, ctx)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(canvas))
    t = 448 // C.SHUFFLE_GRID
    tiles = lambda im: sorted(np.asarray(im)[r:r + t, c:c + t].tobytes()  # noqa: E731
                              for r in range(0, 448, t) for c in range(0, 448, t))
    assert tiles(a) == tiles(canvas)
    other = C.CONDITIONS["patch_shuffle"](canvas, C.ConditionContext(key="adversarial:8", side=448, fill=(0, 0, 0)))
    assert not np.array_equal(np.asarray(a), np.asarray(other))


def test_blur_strengths_order():
    canvas = _canvas()
    ctx = C.ConditionContext(key="k", side=448, fill=(0, 0, 0))
    base = np.asarray(canvas, float).std()
    mild = np.asarray(C.CONDITIONS["blur_mild"](canvas, ctx), float).std()
    strong = np.asarray(C.CONDITIONS["blur_strong"](canvas, ctx), float).std()
    assert base > mild > strong


def test_random_image_uses_swap():
    ctx = C.ConditionContext(key="k", side=336, fill=(0, 0, 0), swap=lambda: Image.new("RGB", (100, 50), (9, 9, 9)))
    out = np.asarray(C.CONDITIONS["random_image"](_canvas(336), ctx))
    assert out.shape == (336, 336, 3) and tuple(out[168, 168]) == (9, 9, 9)


def test_presets():
    assert C.parse_conditions("rq1") == list(C.CONDITIONS)
    assert C.parse_conditions("baseline") == ["with_image"]
    assert C.parse_conditions("smoke,gray") == ["with_image", "no_image", "gray"]


# --------------------------------------------------------------------------- data

def test_question_object():
    assert question_object("Is there a dining table in the image?") == "dining table"
    assert question_object("Is there an apple in the image?") == "apple"


def test_sampling_matches_smoke_test(fake_pope, monkeypatch):
    """The harness must draw exactly the smoke test's sample (same rows, same order)."""
    sys.path.insert(0, str(ROOT / "reference"))
    import smoke_test
    import datasets
    ds = datasets.load_from_disk(fake_pope)
    monkeypatch.setattr(smoke_test, "load_dataset", lambda *a, **k: ds)
    for split in ("adversarial", "popular"):
        ref = smoke_test.load_pope(split, 10, 0)
        ours = ds.select(sample_split(ds, split, 10, 0))
        assert list(ref["question_id"]) == list(ours["question_id"])
        assert list(ref["image_source"]) == list(ours["image_source"])


def test_swap_never_own_image_or_known_object(fake_pope):
    pope = load_pope(["adversarial", "random"], 8, 0, fake_pope)
    for rows in pope.questions.values():
        for r in rows:
            s = pope.swap_source(r)
            assert s != r["image_source"]
            assert question_object(r["question"]) not in pope._present.get(s, set())
            assert s == pope.swap_source(r)  # deterministic


# --------------------------------------------------------------------------- statistics

def test_ported_stats_reproduce_smoke_summary():
    """Re-summarizing the smoke test's own CSV must give the smoke test's numbers."""
    ref = json.loads(SMOKE_SUMMARY.read_text())
    df = read_results(SMOKE_CSV)
    s = S.summarize(df, seed=0)
    for cond in ("with_image", "no_image"):
        mine, theirs = s["by_split"]["adversarial"]["per_condition"][cond], ref["per_condition"][cond]
        for k in ("n", "accuracy", "precision", "recall", "f1", "yes_ratio", "tp", "fp", "fn", "tn"):
            assert mine[k] == pytest.approx(theirs[k]), (cond, k)
    p_mine = s["by_split"]["adversarial"]["paired"]["with_image_vs_no_image"]
    p_ref = ref["paired"]["with_image_vs_no_image"]
    assert p_mine["flip_rate"] == pytest.approx(p_ref["flip_rate"])
    assert p_mine["kl_fp_minus_tn"]["diff"] == pytest.approx(p_ref["kl_fp_minus_tn"]["diff"])
    assert p_mine["mcnemar"] == pytest.approx(p_ref["mcnemar"])
    for g in ("correct", "false_positive", "true_negative"):
        assert p_mine["kl_by_ref_outcome"][g]["mean"] == pytest.approx(p_ref["kl_by_ref_outcome"][g]["mean"])


def test_kl_and_mcnemar():
    assert np.allclose(S.kl_two_way([1, 2], [0, 0], [1, 2], [0, 0]), 0)
    assert S.kl_two_way([3], [0], [-3], [0])[0] > 0
    assert S.mcnemar(10, 0)["p_exact"] == pytest.approx(2 / 1024)


def test_contrast_recovers_planted_difference():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.3, 0.05, 400), rng.normal(0.5, 0.05, 400)
    r = S.contrast(a, b, np.random.default_rng(1))
    assert r["diff"] == pytest.approx(-0.2, abs=0.01)
    assert r["diff_ci95"][0] < -0.2 < r["diff_ci95"][1]
    assert r["rel_reduction"] == pytest.approx(0.4, abs=0.03)


def test_stratified_diff_removes_confound():
    # Values depend only on the stratum; group a sits mostly in the low stratum, so the raw
    # difference is large, but within each stratum the groups are equal.
    strata = np.array([0] * 100 + [1] * 100)
    a = np.array([True] * 50 + [False] * 50 + [True] * 10 + [False] * 90)
    v = np.where(strata == 0, 0.2, 0.8)
    raw = v[a].mean() - v[~a].mean()
    r = S.stratified_diff(v, a, ~a, strata, np.random.default_rng(0), 200)
    assert raw < -0.2 and r["diff"] == pytest.approx(0.0)


def _synthetic_results(n=600, seed=0) -> pd.DataFrame:
    """Results with a planted effect: absent-object questions the model says 'yes' to (FP)
    were answered from the prior, so their answers barely move under any counterfactual."""
    rng = np.random.default_rng(seed)
    strength = {"gray": .9, "blur_mild": .2, "blur_strong": .6, "patch_shuffle": .7, "random_image": .9, "no_image": 1.}
    rows = []
    for i in range(n):
        gt = "yes" if i % 2 == 0 else "no"
        s = rng.beta(2, 2)                         # how much this answer uses the image
        prior = 1.5
        ev = 3.0 if gt == "yes" else -3.0
        d_ref = s * ev + (1 - s) * prior + rng.normal(0, .3)
        for c, a in [("with_image", 0.0), *strength.items()]:
            d = d_ref if c == "with_image" else (1 - a * s) * d_ref + a * s * prior + rng.normal(0, .3)
            p = 1 / (1 + math.exp(-d))
            pred = "yes" if p > .5 else "no"
            rows.append({"question_id": str(i), "image_id": f"img{i % 50}", "split": ["adversarial", "popular",
                         "random"][i % 3], "condition": c, "question": "Is there a dog in the image?",
                         "gt_answer": gt, "pred_answer": pred, "yes_logit": d, "no_logit": 0.0, "p_yes": p,
                         "correct": int(pred == gt), "model": "synthetic", "prompt_template": "", "dtype": "float16",
                         "runtime_s": 0.1, "yes_no_mass": 0.99, "top_token": "Yes" if pred == "yes" else "No",
                         "n_visual_tokens": 0 if c == "no_image" else 256, "greedy_text": "",
                         "swap_image_id": "", "device": "test"})
    return pd.DataFrame(rows)


def test_reliance_detects_planted_effect():
    df = _synthetic_results()
    t = S.reliance_table(df)
    assert len(t) == 600 and {"reliance_flip_all6", "reliance_kl_visual5", "prior_agree"} <= set(t.columns)
    r = S.reliance_summary(t, np.random.default_rng(0), 300)
    c = r["contrasts"]["fp_vs_tn"]["reliance_kl_all6"]
    assert r["group_counts"]["hallucinated (FP)"] > 10
    assert c["diff"] < 0 and c["diff_ci95"][1] < 0
    tp = r["contrasts"]["fp_vs_tp"]["reliance_kl_all6"]
    fp_m, tp_m = t["outcome"].eq("FP"), t["outcome"].eq("TP")
    assert tp["n_a"] == fp_m.sum() and tp["n_b"] == tp_m.sum()
    assert tp["diff"] == pytest.approx(t.loc[fp_m, "reliance_kl_all6"].mean() - t.loc[tp_m, "reliance_kl_all6"].mean())
    q = r["robustness"]["reliance_kl_visual5"]
    assert {"fp_minus_tp_within_confidence_quintiles", "fp_minus_tn_within_prior_agreement"} <= set(q)
    assert "fp_minus_tp_within_confidence_quintiles" in r["robustness"]["flip_blur_mild"]


# --------------------------------------------------------------------------- end to end

@pytest.mark.parametrize("family", ["qwen2_5_vl", "internvl", "llava"])
def test_end_to_end(tiny, fake_pope, tmp_path, family):
    common = ["--model", str(tiny / family), "--dataset", fake_pope, "--n", "6", "--conditions", "rq1",
              "--device", "cpu", "--dtype", "float32", "--greedy-check", "1", "--out-dir", str(tmp_path / "pope")]
    csv_path = run_pope.main(common)
    df = read_results(csv_path)
    assert len(df) == 3 * 6 * 7
    vis = df.groupby("condition")["n_visual_tokens"].unique()
    expected = 576 if family == "llava" else 256
    assert all(list(v) == [expected] for c, v in vis.items() if c != "no_image")
    assert list(vis["no_image"]) == [0]
    assert (df[df.condition == "random_image"]["swap_image_id"] != "").all()
    assert (df[df.condition == "random_image"]["swap_image_id"] != df[df.condition == "random_image"]["image_id"]).all()
    # resume: a second run has nothing to do and changes nothing
    before = csv_path.read_bytes()
    run_pope.main(common)
    assert csv_path.read_bytes() == before
    # shards cover the same questions as the single run, and analysis merges them
    shard_dir = tmp_path / "sharded"
    for i in (1, 2):
        run_pope.main([*common[:-1], str(shard_dir), "--shard", f"{i}/2"])
    merged = read_results(sorted(shard_dir.glob("*.csv")))
    key = ["split", "question_id", "condition"]
    assert set(map(tuple, merged[key].values)) == set(map(tuple, df[key].values))
    m = merged.set_index(key).sort_index()
    d = df.set_index(key).sort_index()
    assert np.allclose(m["p_yes"], d["p_yes"], atol=1e-5)
    out = analyze.main(["--results-dir", str(shard_dir), "--out-dir", str(tmp_path / "an"), "--n-boot", "50"])
    assert (out / "report.md").exists() and (out / "pope_baseline.csv").exists()


def test_analyze_on_synthetic_and_smoke(tmp_path):
    res = tmp_path / "pope"
    res.mkdir()
    syn = _synthetic_results(300)
    syn.to_csv(res / "synthetic.csv", index=False)
    smoke = read_results(SMOKE_CSV)
    smoke.to_csv(res / "qwen2.5-vl-3b.csv", index=False)
    out = analyze.main(["--results-dir", str(res), "--out-dir", str(tmp_path / "an"), "--n-boot", "100",
                        "--compare-smoke", str(SMOKE_CSV)])
    report = (out / "report.md").read_text()
    assert "| qwen2.5-vl-3b | adversarial | 500 | 0.832" in report
    assert "answer agreement" in report and "| with_image | 500 | 1.000 |" in report
    for f in ("fig_rq1_flip.png", "fig_rq1_kl.png", "fig_conditions_accuracy.png", "fig_conditions_yes_ratio.png"):
        assert (out / f).stat().st_size > 10_000


# --------------------------------------------------------------------------- other benchmarks

def _hf_fake(rows: list[dict]):
    import datasets
    feats = {k: datasets.Image() if k == "image" else datasets.Value("string") for k in rows[0]}
    return datasets.Dataset.from_list(rows, features=datasets.Features(feats))


def test_benchmark_loaders(monkeypatch, tmp_path):
    """Fake datasets with the schemas from the dataset cards (Oct 2026) and the AMBER repo."""
    from lws import benchmarks as B
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    hb = {"category": "VS", "subcategory": "chart", "visual_input": "1", "set_id": "2", "figure_id": "1",
          "sample_note": "x", "question_id": "0", "question": "Is it?", "gt_answer_details": "d", "gt_answer": "0",
          "filename": "./VS/chart/2_1.png", "image": img}
    mme = [{"question_id": "artwork/1.jpg", "question": "Q? Please answer yes or no.", "answer": a, "category": c,
            "image": img} for a, c in [("Yes", "artwork"), ("No", "existence"), ("Yes", "code_reasoning")]]

    class Stream:
        def __init__(self, rows): self.rows = rows
        def shuffle(self, seed, buffer_size): return self
        def take(self, n): return iter(self.rows[:n])

    vqa = [{"question_id": 1, "question": "What?", "answers": [{"answer": "dog", "answer_confidence": "yes",
            "answer_id": 1}] * 10, "multiple_choice_answer": "dog", "answer_type": "other", "question_type": "what",
            "image_id": 1, "image": img}] * 3

    def fake(dataset_id, split, **kw):
        if dataset_id == B.HALLUSION_ID:
            return _hf_fake([hb | ({"visual_input": "0"} if split == "non_image" else {})])
        if dataset_id == B.MME_ID:
            return _hf_fake(mme)
        return Stream(vqa)

    monkeypatch.setattr(B, "_load_hf", fake)
    h = B.hallusionbench()
    assert [i.answer for i in h] == ["no", "no"] and h[0].load_image().size == (64, 48) and h[1].image is None
    m = B.mme()
    assert [i.meta["category"] for i in m] == ["artwork", "existence"] and m[0].answer == "yes"
    v = B.vqav2(2)
    assert len(v) == 2 and v[0].answer[0] == "dog"

    root = tmp_path / "AMBER"
    (root / "data" / "query").mkdir(parents=True)
    (root / "image").mkdir()
    img.save(root / "image" / "AMBER_1.jpg")
    (root / "data" / "query" / "query_generative.json").write_text(
        json.dumps([{"id": 1, "image": "AMBER_1.jpg", "query": "Describe this image."}]))
    (root / "data" / "query" / "query_discriminative.json").write_text(
        json.dumps([{"id": 2, "image": "AMBER_1.jpg", "query": "Is the sky sunny in this image?"}]))
    (root / "data" / "annotations.json").write_text(json.dumps(
        [{"id": 1, "type": "generative", "truth": ["sky"], "hallu": ["sun"]},
         {"id": 2, "type": "discriminative-attribute-state", "truth": "yes"}]))
    d = B.amber(root)
    assert d[0].answer == "yes" and d[0].load_image().size == (64, 48)
    g = B.amber(root, "generative")
    assert g[0].answer is None and g[0].meta["truth_objects"] == ["sky"]

    coco = tmp_path / "coco"
    (coco / "annotations").mkdir(parents=True)
    (coco / "annotations" / "instances_val2014.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "dog"}, {"id": 2, "name": "cat"}],
        "images": [{"id": i, "file_name": f"COCO_val2014_{i:012d}.jpg"} for i in range(1, 5)],
        "annotations": [{"image_id": i, "category_id": 1 + i % 2} for i in range(1, 5)]}))
    c = B.coco_chair(coco, n=2, exclude={"COCO_val2014_000000000001"})
    assert len(c) == 2 and all(i.meta["file_name"] != "COCO_val2014_000000000001.jpg" for i in c)
