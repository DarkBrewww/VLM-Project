"""Offline tests for scripts/analyze_confidence_matched.py and scripts/check_random_image_swaps.py (synthetic data)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlmhall.conditions import RandomImagePool
from vlmhall.stats import unpaired_bootstrap_diff

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cm = _load("analyze_confidence_matched")
rs = _load("check_random_image_swaps")


def _groups(n, k, rng):
    return np.array([f"g{i:03d}" for i in rng.integers(0, k, n)])


def test_raw_ci_equals_unpaired_bootstrap_diff():
    """The matched CI reuses the raw replicates, so the raw CI must be exactly the harness's."""
    rng = np.random.default_rng(1)
    fp = pd.DataFrame({"gap": rng.uniform(0, 2, 40), "x": rng.normal(0, 1, 40), "item_key": _groups(40, 15, rng)})
    tp = pd.DataFrame({"gap": rng.uniform(0, 6, 90), "x": rng.normal(0.5, 1, 90), "item_key": _groups(90, 30, rng)})
    r = cm.contrast(fp, tp, "x", np.quantile(fp.gap, np.linspace(0, 1, 6)), n_boot=1000, seed=0)
    ref = unpaired_bootstrap_diff(fp.x, tp.x, n_boot=1000, seed=0, groups_a=fp.item_key, groups_b=tp.item_key)
    assert r["raw_diff"] == pytest.approx(ref["diff"], abs=1e-12)
    assert [r["raw_ci_lo"], r["raw_ci_hi"]] == pytest.approx(ref["ci95"], abs=1e-12)


def test_matching_removes_a_pure_confidence_effect():
    """If the metric depends only on the starting gap, FP and TP differ raw but not after matching."""
    rng = np.random.default_rng(2)
    gap_fp = rng.uniform(0, 2, 400)
    gap_tp = rng.uniform(0, 6, 2000)
    f = lambda g: np.exp(-g) + rng.normal(0, 0.01, len(g))  # noqa: E731  bigger change near the boundary
    fp = pd.DataFrame({"gap": gap_fp, "x": f(gap_fp), "item_key": _groups(400, 200, rng)})
    tp = pd.DataFrame({"gap": gap_tp, "x": f(gap_tp), "item_key": _groups(2000, 800, rng)})
    edges = np.quantile(fp.gap, np.linspace(0, 1, 11))
    r = cm.contrast(fp, tp, "x", edges, n_boot=1000, seed=0)
    assert r["raw_diff"] > 0.2
    assert abs(r["matched_diff"]) < 0.03
    assert r["matched_ci_lo"] < 0 < r["matched_ci_hi"]


def test_matching_keeps_a_real_group_effect():
    rng = np.random.default_rng(3)
    gap_fp, gap_tp = rng.uniform(0, 2, 400), rng.uniform(0, 6, 2000)
    fp = pd.DataFrame({"gap": gap_fp, "x": 0.5 + rng.normal(0, 0.05, 400), "item_key": _groups(400, 200, rng)})
    tp = pd.DataFrame({"gap": gap_tp, "x": 0.2 + rng.normal(0, 0.05, 2000), "item_key": _groups(2000, 800, rng)})
    edges = np.quantile(fp.gap, np.linspace(0, 1, 6))
    r = cm.contrast(fp, tp, "x", edges, n_boot=1000, seed=0)
    assert r["matched_diff"] == pytest.approx(0.3, abs=0.02)
    assert r["matched_ci_excludes_0"]


def test_bin_balance_reports_counts_and_mean_gaps():
    fp = pd.DataFrame({"gap": [0.1, 0.2, 1.0, 1.2]})
    tp = pd.DataFrame({"gap": [0.15, 1.1, 1.2, 9.0]})  # 9.0 is above the top edge: not used
    b = cm.bin_balance(fp, tp, np.array([0.1, 0.6, 1.2]))
    assert [x["n_fp"] for x in b] == [2, 2] and [x["n_tp"] for x in b] == [1, 2]
    assert b[1]["tp_mean_gap"] == pytest.approx(1.15)


def test_output_stem_marks_non_default_bins_and_limit():
    assert cm.output_stem("pope_full_9000", 5, None) == "pope_full_9000"
    assert cm.output_stem("pope_full_9000", 10, None) == "pope_full_9000_bins10"
    assert cm.output_stem("pope_full_9000", 5, 20) == "pope_full_9000_limit20"


def test_rebuilt_swaps_are_the_harness_choice_and_flag_contamination():
    images = [f"COCO_val2014_{i:012d}" for i in range(1, 7)]
    pool_df = pd.DataFrame({"image_id": images, "question": ["Is there a cat in the image?"] * 6,
                            "answer": ["yes", "no", "no", "no", "no", "no"]})
    pool = RandomImagePool.from_manifest(pool_df)
    gt = {img: ({"cat"} if i in (0, 2) else {"dog"}) for i, img in enumerate(images)}  # image 3 has an unlisted cat
    man = pd.DataFrame({"split": ["random"] * 6, "question_id": [str(i) for i in range(6)],
                        "item_key": [f"k{i}" for i in range(6)], "image_id": images,
                        "question": ["Is there a cat in the image?"] * 6, "answer": pool_df.answer})
    sw = rs.rebuild_swaps(man, pool, gt, seed=0)
    assert list(sw.swap_image_id) == [pool.choose(r, 0) for r in man.to_dict(orient="records")]
    assert (sw.swap_has_object == sw.swap_image_id.isin({images[0], images[2]})).all()
    assert images[0] not in set(sw.swap_image_id)  # POPE says "yes, cat" there, so the rule excludes it


def test_load_gt_reads_jsonl(tmp_path: Path):
    p = tmp_path / "gt.json"
    p.write_text('{"image_id": 1, "image": "COCO_val2014_000000000001.jpg", "objects": ["cup", "Person"]}\n')
    assert rs.load_gt(p) == {"COCO_val2014_000000000001": {"cup", "person"}}


def test_confidence_matched_end_to_end_with_limit(tmp_path: Path):
    """Tiny rows + manifest: --limit writes suffixed outputs with LF line endings and a write_meta meta.json."""
    rng = np.random.default_rng(4)
    n = 60
    man = pd.DataFrame({"split": "random", "question_id": [str(i) for i in range(n)],
                        "item_key": [f"img{i % 20}|q{i}" for i in range(n)],
                        "answer": ["yes" if i % 2 == 0 else "no" for i in range(n)]})
    recs = []
    for i, gt in enumerate(man.answer):
        for c in ("original", *cm.COUNTERFACTUALS):
            y, no = rng.normal(1.0 if c == "original" else 0.0, 1.0), 0.0
            recs.append({"split": "random", "question_id": str(i), "condition": c, "gt_answer": gt,
                         "pred_answer": "yes" if y > no else "no", "yes_logit": y, "no_logit": no, "model": "toy"})
    rows_path, man_path = tmp_path / "rows.csv", tmp_path / "toy.csv"
    pd.DataFrame(recs).to_csv(rows_path, index=False)
    man.to_csv(man_path, index=False)
    assert cm.main(["--rows", str(rows_path), "--manifest", str(man_path), "--out", str(tmp_path),
                    "--limit", "50", "--n-bins", "2"]) == 0
    out = tmp_path / "rq1_confidence_matched_toy_bins2_limit50.csv"
    assert b"\r\n" not in out.read_bytes()
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["limit"] == 50 and meta["n_questions"] == 50 and meta["raw_ci_check_stats"]["passed"]
    assert "git_commit" in meta and len(meta["bin_balance"]) == 2
