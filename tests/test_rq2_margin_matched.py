"""scripts/analyze_rq2_margin_matched.py and vlmhall.matching on tiny synthetic RQ2 rows (no model, no network)."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from tests.test_rq2 import _row, logp, make_manifest
from vlmhall import models, rq2

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen"
N_BOOT = 1000


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mm() -> ModuleType:
    return _load("analyze_rq2_margin_matched")


def make_rows(manifest: pd.DataFrame, shift: Sequence[float], fp_extra: Sequence[float] | None = None,
              seed: int = 0) -> pd.DataFrame:
    """Every yes question is a TP and half the no questions are FP, with overlapping starting gaps (0.3 .. 3.1).

    Knockout at layer l moves every answer's yes-no gap by shift[l] (+ fp_extra[l] for FP) + 0.01 * noise, so with
    fp_extra None the layer treats FP and TP the same in logit space.
    """
    rng = np.random.default_rng(seed)
    n_layers = len(shift)
    extra = fp_extra or [0.0] * n_layers
    recs = []
    for _, m in manifest.iterrows():
        k = int("".join(ch for ch in m["question"] if ch.isdigit()))
        if m["answer"] == "yes":
            g0, is_fp = 0.3 + 0.25 * k, False
        elif k % 2 == 0:
            g0, is_fp = 0.3 + 0.5 * (k // 2) + 0.05 * (int(m["question_id"]) % 3), True
        else:
            g0, is_fp = -2.0, False
        recs.append(_row(m, rq2.UNMASKED, "", g0, n_layers, models.model_id(MODEL), "", [0.1] * n_layers))
        lp0 = logp(g0, m["answer"])
        for lay in range(n_layers):
            g = g0 + shift[lay] + (extra[lay] if is_fp else 0.0) + 0.01 * rng.normal()
            recs.append(_row(m, rq2.knockout_condition(lay), lay, g, n_layers, models.model_id(MODEL),
                             logp(g, m["answer"]) - lp0, None))
    return pd.DataFrame(recs)


def write_inputs(tmp: Path, rows: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, Path]:
    d = tmp / "in"
    d.mkdir(parents=True, exist_ok=True)
    paths = {"rows": d / "rows.csv", "manifest": d / "fake_rq2.csv", "contrasts": d / "rq2_contrasts_by_layer.csv"}
    rows.to_csv(paths["rows"], index=False)
    manifest.to_csv(paths["manifest"], index=False)
    data = rq2.prepare(rows.astype(str), manifest)
    rq2.layer_contrasts(data, n_boot=N_BOOT, seed=0, allow_small=True).to_csv(paths["contrasts"], index=False)
    return paths


def run(mm: ModuleType, paths: dict[str, Path], out: Path, *extra: str) -> int:
    return mm.main(["--model", MODEL, "--rows", str(paths["rows"]), "--manifest", str(paths["manifest"]),
                    "--contrasts", str(paths["contrasts"]), "--out", str(out), "--n-bins", "3", *extra])


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return make_manifest(n_yes=12, n_no=12)


def test_same_logit_shift_gives_a_drop_contrast_but_no_gap_shift_contrast(mm, manifest, tmp_path) -> None:
    """A layer that moves every "yes" toward "no" by the same amount: the drop contrast (signed by gt) is far from
    zero, the gap-shift contrast is not (raw and matched)."""
    paths = write_inputs(tmp_path, make_rows(manifest, shift=(0.0, -1.0, 0.5)), manifest)
    assert run(mm, paths, tmp_path / "out") == 0
    t = pd.read_csv(tmp_path / "out" / "rq2_margin_matched_fake_rq2_bins3.csv")
    gs = t[(t.metric == "gap_shift") & (t.layer == 1)].iloc[0]
    dr = t[(t.metric == "drop") & (t.layer == 1)].iloc[0]
    assert abs(gs.matched_diff) < 0.02 and gs.matched_ci_lo < 0 < gs.matched_ci_hi
    assert abs(gs.raw_diff) < 0.02
    assert dr.matched_ci_hi < 0 and dr.raw_ci_hi < 0  # FP drop negative (p(no) up), TP drop positive
    assert dr.raw_diff == pytest.approx(-1.0, abs=0.35)  # drop_FP - drop_TP ~ the common gap shift
    meta = json.loads((tmp_path / "out" / "rq2_margin_matched_fake_rq2_bins3.meta.json").read_text())
    assert meta["raw_drop_check"]["passed"] and meta["outcome_counts"]["FP"] > 0
    assert meta["summary"]["gap_shift"]["matched_ci_excludes_0"] == 0


def test_fp_specific_shift_is_found_after_matching(mm, manifest, tmp_path) -> None:
    paths = write_inputs(tmp_path, make_rows(manifest, shift=(0.0, 0.0, 0.0), fp_extra=(0.0, 0.0, -0.8)), manifest)
    assert run(mm, paths, tmp_path / "out") == 0
    t = pd.read_csv(tmp_path / "out" / "rq2_margin_matched_fake_rq2_bins3.csv")
    gs = t[t.metric == "gap_shift"].set_index("layer")
    assert gs.loc[2, "matched_diff"] == pytest.approx(-0.8, abs=0.05) and gs.loc[2, "matched_ci_hi"] < 0
    assert gs.loc[0, "matched_ci_lo"] < 0 < gs.loc[0, "matched_ci_hi"]


def test_raw_drop_contrast_must_match_the_registered_file(mm, manifest, tmp_path) -> None:
    paths = write_inputs(tmp_path, make_rows(manifest, shift=(0.0, -1.0, 0.5)), manifest)
    ref = pd.read_csv(paths["contrasts"])
    ref.loc[(ref.contrast == "FP_vs_TP") & (ref.metric == "drop") & (ref.layer == 1), "diff"] += 0.01
    ref.to_csv(paths["contrasts"], index=False)
    assert run(mm, paths, tmp_path / "out") == 1


def test_gap_shift_is_knockout_gap_minus_unmasked_gap(mm, manifest) -> None:
    rows = make_rows(manifest, shift=(0.3, -0.2)).astype(str)
    data = rq2.prepare(rows, manifest)
    q, k = mm.knockout_table(rows, data)
    r = rows.set_index(["split", "question_id", "condition"])
    one = k.iloc[5]
    um = r.loc[(one.split, one.question_id, rq2.UNMASKED)]
    ko = r.loc[(one.split, one.question_id, rq2.knockout_condition(int(one.layer)))]
    g0 = float(um.yes_logit) - float(um.no_logit)
    assert one.gap == pytest.approx(g0)
    assert one.gap_shift == pytest.approx(float(ko.yes_logit) - float(ko.no_logit) - g0)
    assert one["drop"] == pytest.approx(-float(ko.delta_logp_gt))
    assert len(q) == len(manifest) and set(k.layer) == {0, 1}
