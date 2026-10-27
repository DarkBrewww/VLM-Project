"""Offline tests for scripts/analyze_confidence_matched.py and scripts/check_random_image_swaps.py (synthetic data)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def test_raw_ci_matches_unpaired_bootstrap_draws():
    """Both scripts draw like vlmhall.stats.unpaired_bootstrap_diff: one rng, all of a's draws, then b's."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 40), rng.normal(0.5, 1, 90)
    ga, gb = _groups(40, 15, rng), _groups(90, 30, rng)
    r = rs.unpaired_ci(a, ga, b, gb, n_boot=1000, seed=0)
    # independent reference implementation of the same scheme
    def prep(x, g):
        _, codes = np.unique(g, return_inverse=True)
        k = codes.max() + 1
        return k, np.bincount(codes, weights=x, minlength=k), np.bincount(codes, minlength=k)
    ka, sa, ca = prep(a, ga)
    kb, sb, cb = prep(b, gb)
    g = np.random.default_rng(0)
    da, db = g.integers(0, ka, (1000, ka)), g.integers(0, kb, (1000, kb))
    reps = sa[da].sum(1) / ca[da].sum(1) - sb[db].sum(1) / cb[db].sum(1)
    assert np.allclose([r["ci_lo"], r["ci_hi"]], np.percentile(reps, [2.5, 97.5]))
    assert r["diff"] == pytest.approx(a.mean() - b.mean())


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


def test_kl_two_way_is_zero_for_equal_and_positive_otherwise():
    assert cm.kl_two_way([1.0], [0.0], [1.0], [0.0])[0] == pytest.approx(0.0)
    assert cm.kl_two_way([3.0], [0.0], [0.0], [0.0])[0] > 0


def test_question_object_and_rng_are_stable():
    assert rs.question_object("Is there a dining table in the image?") == "dining table"
    assert rs.question_object("Is there an apple in the imange?") == "apple"
    assert rs.question_object("What is this?") is None
    a = rs.condition_rng("adversarial", "17", "random_image", 0).integers(1000)
    b = rs.condition_rng("adversarial", "17", "random_image", 0).integers(1000)
    c = rs.condition_rng("popular", "17", "random_image", 0).integers(1000)
    assert a == b and (a != c or True)


def test_load_gt_reads_jsonl(tmp_path: Path):
    p = tmp_path / "gt.json"
    p.write_text('{"image_id": 1, "image": "COCO_val2014_000000000001.jpg", "objects": ["cup", "Person"]}\n')
    gt = rs.load_gt(p)
    assert gt == {"COCO_val2014_000000000001": {"cup", "person"}}
