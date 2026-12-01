"""scripts/make_figures.py on synthetic analyze_rq1 / analyze_rq2 outputs in a tmp dir (llava missing; one degenerate
RQ2 model); no GPU or network."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from PIL import Image

from tests.test_analyze_rq2 import INTERNVL_OVERLAP, QWEN_PROFILE
from tests.test_rq1 import make_manifest, make_rows
from tests.test_rq2 import make_manifest as make_rq2_manifest
from tests.test_rq2 import make_rows as make_rq2_rows
from vlmhall import models, rq1, rq2
from vlmhall.io import GIT_FIELDS, sha256_file

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf"}
INTERNVL_SHIFT = {"TP": -0.3, "FP": -2.0, "TN": 0.3, "FN": 0.8}
KINDS = ("rq1_reliance", "rq1_fp_vs_tp", "rq1_fp_vs_tn", "pope_baseline")
MANIFESTS = ("pope_analysis_1500", "pope_full_9000")
TABLE_OF_KIND = {"rq1_reliance": "condition_metrics", "rq1_fp_vs_tp": "contrasts", "rq1_fp_vs_tn": "contrasts",
                 "pope_baseline": "pope_baseline"}
RQ1_IDS = [f"{k}_{m}" for k in KINDS for m in MANIFESTS]
RQ2_IDS = ["rq2_knockout", "rq2_knockout_fp_vs_tp", "rq2_attention_fp_vs_tp", "rq2_cross_family"]
RQ2_KINDS_OF = {"rq2_knockout": ["rq2_band"], "rq2_knockout_fp_vs_tp": ["rq2_knockout", "rq2_contrasts", "rq2_band"],
                "rq2_attention_fp_vs_tp": ["rq2_attention", "rq2_contrasts"], "rq2_cross_family": ["rq2_band"]}
P34_IDS = ["bench_baselines", "rq1_confidence_matched", "rq3_detector_final", "rq4_vs_greedy"]
# slide versions: B7 (rq4_vs_greedy, rq1_confidence_matched) and B9 (rq2_cross_family, rq2_knockout_fp_vs_tp,
# bench_baselines, rq3_detector_final)
# and B13 (slide_qualitative: run_rq1 rows plus POPE pixels)
SLIDE_IDS = ["slide_rq4", "slide_rq1", "slide_rq2_depth", "slide_rq2_fp", "slide_bench", "slide_rq3_pope",
             "slide_qualitative"]
SLIDE_RQ2_IDS = ["slide_rq2_depth", "slide_rq2_fp"]  # analyze_rq2 inputs
SLIDE_QUAL_IDS = ["slide_qualitative"]  # run_rq1 rows (tests: fake rows and a fake image loader)
SLIDE_P34_IDS = [f for f in SLIDE_IDS if f not in SLIDE_RQ2_IDS + SLIDE_QUAL_IDS]  # Phase 3-4 inputs (fixtures)
P34_SOURCES = {"bench_baselines": "analyze_bench", "rq1_confidence_matched": "analyze_confidence_matched",
               "rq3_detector_final": "train_detector", "rq4_vs_greedy": "analyze_rq4_full",
               "slide_rq4": "analyze_rq4_full", "slide_rq1": "analyze_confidence_matched",
               "slide_rq2_depth": "analyze_rq2", "slide_rq2_fp": "analyze_rq2", "slide_bench": "analyze_bench",
               "slide_rq3_pope": "train_detector", "slide_qualitative": "run_rq1"}
P34_ROOT = ROOT / "tests" / "fixtures" / "figures" / "results"  # tests/fixtures/figures/make_fixtures.py


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mf() -> ModuleType:
    return _load("make_figures")


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """analyze_rq1 outputs of synthetic rows: qwen (pope_analysis_1500, pope_full_9000), internvl (1500); no llava."""
    analyze = _load("analyze_rq1")
    tmp = tmp_path_factory.mktemp("make_figures_inputs")
    manifest = make_manifest(n_yes=6, n_no=6)
    mdir = tmp / "manifests"
    mdir.mkdir()
    for name in MANIFESTS:
        manifest.to_csv(mdir / f"{name}.csv", index=False, lineterminator="\n")
    root = tmp / "results"
    for model, name, seed, shift in (("qwen", "pope_analysis_1500", 0, None),
                                     ("internvl", "pope_analysis_1500", 1, INTERNVL_SHIFT),
                                     ("qwen", "pope_full_9000", 0, None)):
        rows = make_rows(manifest, seed=seed, shift=shift)
        rows["model"] = CHECKPOINTS[model]
        rpath = tmp / f"rows_{model}.csv"
        rows.to_csv(rpath, index=False, lineterminator="\n")
        assert analyze.main(["--rows", str(rpath), "--manifest", str(mdir / f"{name}.csv"),
                             "--out", str(root / model / "rq1")]) == 0
    return root


@pytest.fixture(scope="module")
def full_run(mf: ModuleType, results: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("make_figures_out") / "figures"
    assert mf.main(["--results", str(results), "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    return {"out": out, "manifest": manifest, "figures": {f["id"]: f for f in manifest["figures"]}}


def _manifest(out: Path) -> dict[str, Any]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- registry and pure helpers


def test_registry_order_ids_and_style(mf: ModuleType) -> None:
    # RQ1, RQ2 unchanged; Phase 3-4 appended, then the slide versions (B7)
    assert [s.fig_id for s in mf.FIGURES] == RQ1_IDS + RQ2_IDS + P34_IDS + SLIDE_IDS
    for s in mf.FIGURES[:len(RQ1_IDS)]:
        assert s.models == (("qwen", "internvl", "llava") if s.manifest == "pope_analysis_1500" else ("qwen",))
        assert s.table == TABLE_OF_KIND[s.kind] and callable(s.load) and callable(s.render)
        assert s.source == "analyze_rq1" and s.extra_tables == ()
    for s in mf.FIGURES[len(RQ1_IDS):len(RQ1_IDS) + len(RQ2_IDS)]:
        assert s.models == ("qwen", "internvl", "llava") and s.manifest == "pope_rq2_300"
        assert s.source == "analyze_rq2" and [s.table, *s.extra_tables] == RQ2_KINDS_OF[s.fig_id]
    assert mf.MODEL_COLORS == {"qwen": "#0072B2", "internvl": "#E69F00", "llava": "#009E73"}  # Okabe-Ito
    assert len(set(mf.MODEL_MARKERS.values())) == len(set(mf.MODEL_OFFSETS.values())) == 3
    assert list(mf.CONDITION_ORDER) == ["gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image"]


def test_ordered_keeps_fixed_order_then_sorts_others(mf: ModuleType) -> None:
    assert mf.ordered(["pooled", "random", "adversarial", "random"], mf.SCOPE_ORDER) == ["adversarial", "random",
                                                                                        "pooled"]
    assert mf.ordered(["no_image", "zzz", "gray", "aaa"], mf.CONDITION_ORDER) == ["gray", "no_image", "aaa", "zzz"]


def test_aligned_fills_nan_and_rejects_duplicates(mf: ModuleType) -> None:
    df = pd.DataFrame({"counterfactual": ["no_image", "gray"], "diff": [2.0, 1.0], "ci_lo": [1.5, np.nan]})
    v = mf.aligned(df, "counterfactual", ["gray", "blur_low", "no_image"], ["diff", "ci_lo"])
    np.testing.assert_array_equal(v["diff"], [1.0, np.nan, 2.0])
    np.testing.assert_array_equal(v["ci_lo"], [np.nan, np.nan, 1.5])
    with pytest.raises(mf.FigureInputError, match="repeat"):
        mf.aligned(pd.concat([df, df]), "counterfactual", ["gray"], ["diff"])


def test_n_range(mf: ModuleType) -> None:
    assert mf.n_range([16.0, 16, "16"]) == "16"
    assert mf.n_range([15, 16, np.nan]) == "15–16"
    assert mf.n_range([np.nan, ""]) == "n/a"
    assert mf.n_range([]) == "n/a"


def test_ci_masks_and_draw_points_handle_undefined_values(mf: ModuleType) -> None:
    est, lo, hi = np.array([1.0, np.nan, 2.0, 0.5]), np.array([0.0, 0.0, np.nan, 0.7]), np.array([2.0, 1.0, 3.0, 0.9])
    point, bar = mf.ci_masks(est, lo, hi)
    assert point.tolist() == [True, False, True, True] and bar.tolist() == [True, False, False, True]
    ax = Figure().subplots()
    # the last CI does not bracket its estimate (possible for percentile CIs): drawn as is, no error
    assert mf.draw_points(ax, np.arange(4.0), est, lo, hi, "llava") == (1, 1)


def test_small_group_mask_and_cells(mf: ModuleType) -> None:
    assert mf.MIN_GROUP_N == 10
    mask = mf.small_group_mask([1, 40, 9, 10, np.nan, np.nan], [182, 182, 205, 10, 5, 300])
    assert mask.tolist() == [True, False, True, False, True, False]  # either group < 10; NaN alone is not small
    assert mf.small_group_mask([5], [182], min_n=5).tolist() == [False]
    t = pd.DataFrame({"split": ["random", "pooled", "random", "adversarial", "popular"],
                      "diff": [0.1, 0.2, np.nan, 0.3, 0.4], "n_a": [1, 6, 1, 40, 6], "n_b": [182, 546, 182, 182, 9]})
    assert mf.small_n_cells(t) == {"popular": 1, "random": 1, "pooled": 1}  # undrawn (NaN) point not counted
    assert mf.small_n_cells(t[t["split"] == "adversarial"]) == {}


def _markers(ax: Axes) -> list[Line2D]:
    return [ln for ln in ax.get_lines() if ln.get_marker() not in (None, "None", "")]


def _solid(c: LineCollection) -> bool:
    return all(dashes is None for _, dashes in c.get_linestyle())


def test_draw_points_hollow_points_have_open_markers_and_dotted_bars_without_caps(mf: ModuleType) -> None:
    est, lo, hi = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, np.nan]), np.array([1.5, 2.5, 3.5])
    ax = Figure().subplots()
    assert mf.draw_points(ax, np.arange(3.0), est, lo, hi, "qwen", hollow=[False, True, True]) == (0, 1)
    filled, empty = _markers(ax)
    assert filled.get_xydata()[:, 1].tolist() == [1.0] and empty.get_xydata()[:, 1].tolist() == [2.0, 3.0]
    assert to_rgba(filled.get_markerfacecolor()) == to_rgba(mf.MODEL_COLORS["qwen"])
    assert to_rgba(empty.get_markerfacecolor()) == to_rgba("white")
    assert to_rgba(empty.get_markeredgecolor()) == to_rgba(mf.MODEL_COLORS["qwen"])
    bars = [c for c in ax.collections if isinstance(c, LineCollection)]
    solid = [c for c in bars if _solid(c)]
    dotted = [c for c in bars if not _solid(c)]
    assert len(solid) == 3 and all(len(c.get_segments()) == 1 for c in solid)  # bar + 2 caps for point 0 only
    assert len(dotted) == 1 and len(dotted[0].get_segments()) == 1  # point 1's bar, no caps; point 2 has no CI
    plain, none_hollow = Figure().subplots(), Figure().subplots()
    mf.draw_points(plain, np.arange(3.0), est, lo, hi, "qwen")
    mf.draw_points(none_hollow, np.arange(3.0), est, lo, hi, "qwen", hollow=[False] * 3)
    for a in (plain, none_hollow):  # hollow all False draws exactly as without it
        assert len(a.collections) == 3 and len(_markers(a)) == 1 and all(_solid(c) for c in a.collections)
    with pytest.raises(ValueError, match="shape"):
        mf.draw_points(Figure().subplots(), np.arange(3.0), est, lo, hi, "qwen", hollow=[True])


def contrast_inputs(mf: ModuleType, n_fp: dict[str, int], tmp_path: Path, n_tp: int = 182) -> Any:
    """FigureInputs with one synthetic analyze_rq1 FP_vs_TP table for qwen: per split in n_fp, n_FP questions."""
    rows = [{"model": CHECKPOINTS["qwen"], "manifest": "pope_analysis_1500", "split": split, "resampling": "iid",
             "n_boot": 1000.0, "partial": False, "counterfactual": cf, "contrast": "FP_vs_TP", "group_a": "FP",
             "group_b": "TP", "metric": metric, "diff": 0.1 * i, "ci_lo": 0.1 * i - 0.05, "ci_hi": 0.1 * i + 0.05,
             "n_a": float(n_a), "n_b": float(n_tp), "n_fp": float(n_a)}
            for split, n_a in n_fp.items() for i, cf in enumerate(rq1.COUNTERFACTUALS) for metric in rq1.METRICS]
    path = tmp_path / "rq1_contrasts_pope_analysis_1500.csv"
    table = mf.ModelTable(model="qwen", manifest="pope_analysis_1500", kind="contrasts", table=pd.DataFrame(rows),
                          checkpoint=CHECKPOINTS["qwen"], not_reportable=False,
                          files=[mf.InputFile("qwen", "pope_analysis_1500", "contrasts", path, "0" * 64)])
    return mf.FigureInputs(tables={"qwen": table})


def test_contrast_figure_draws_small_n_points_hollow(mf: ModuleType, tmp_path: Path) -> None:
    spec = _spec(mf, "rq1_fp_vs_tp_pope_analysis_1500")
    rendered = spec.render(contrast_inputs(mf, {"adversarial": 40, "random": 1}, tmp_path), spec)
    n_points = len(rq1.COUNTERFACTUALS)
    assert rendered.record == {"small_n": {"min_group_n": 10, "style": mf.SMALL_N_STYLE,
                                           "hollow_points": {"qwen": {"random": n_points * len(rq1.METRICS)}}}}
    assert mf.SMALL_N_SENTENCE == "Hollow markers: n < 10 in a group; the bootstrap CI is not meaningful."
    assert mf.SMALL_N_SENTENCE in rendered.caption and "Hollow (n < 10 in a group) per model: qwen: random." in (
        rendered.caption)
    assert any(mf.SMALL_N_SENTENCE in t.replace("\n", " ") for t in _texts(rendered.fig))  # in the figure footnote
    assert any(n.startswith("qwen: 18 point(s) with n < 10 in a group drawn hollow") for n in rendered.notes)
    axes = rendered.fig.axes  # rows = metrics, columns = adversarial (n_FP = 40), random (n_FP = 1)
    assert len(axes) == 2 * len(rq1.METRICS)
    color = to_rgba(mf.MODEL_COLORS["qwen"])
    for adversarial, random in zip(axes[0::2], axes[1::2], strict=True):
        (big,), (small,) = _markers(adversarial), _markers(random)
        assert len(big.get_xydata()) == len(small.get_xydata()) == n_points
        assert to_rgba(big.get_markerfacecolor()) == color  # n_FP = 40: filled, solid bars with caps
        assert len(adversarial.collections) == 3 and all(_solid(c) for c in adversarial.collections)
        assert to_rgba(small.get_markerfacecolor()) == to_rgba("white")  # n_FP = 1: hollow, dotted bar, no caps
        assert to_rgba(small.get_markeredgecolor()) == color
        assert len(random.collections) == 1 and not _solid(random.collections[0])
        assert len(random.collections[0].get_segments()) == n_points
    rendered = spec.render(contrast_inputs(mf, {"adversarial": 40}, tmp_path), spec)
    assert rendered.record["small_n"]["hollow_points"] == {} and mf.SMALL_N_SENTENCE not in rendered.caption
    assert not any(mf.SMALL_N_SENTENCE in t.replace("\n", " ") for t in _texts(rendered.fig))


def test_resampling_text_groups_scopes_by_method(mf: ModuleType) -> None:
    t = pd.DataFrame({"split": ["pooled", "random", "adversarial", "random"],
                      "resampling": ["cluster:item_key", "iid", "iid", "iid"]})
    assert mf.resampling_text([t]) == "adversarial, random: iid; pooled: cluster:item_key"


def test_parse_bool_column(mf: ModuleType) -> None:
    assert mf.parse_bool_column(pd.Series([True, "False", " true "]), "x").tolist() == [True, False, True]
    with pytest.raises(mf.FigureInputError, match="partial"):
        mf.parse_bool_column(pd.Series(["True", "maybe"]), "x")


# --------------------------------------------------------------------------- end to end


def test_renders_every_figure_with_one_model_missing(full_run: dict[str, Any]) -> None:
    out, man, figs = full_run["out"], full_run["manifest"], full_run["figures"]
    assert man["n_rendered"] == 8 and man["n_skipped"] == 4 + len(P34_IDS) + len(SLIDE_IDS)
    assert man["stale_files"] == []
    assert man["registry"] == list(figs)
    for fid in RQ2_IDS:  # no analyze_rq2 outputs in this results root
        assert figs[fid]["status"] == "skipped"
        assert figs[fid]["reason"] == "no analyze_rq2 output for any selected model"
    for fid in RQ1_IDS:
        rec = figs[fid]
        assert rec["status"] == "rendered"
        png, pdf = out / rec["files"]["png"]["name"], out / rec["files"]["pdf"]["name"]
        assert png.name == f"{fid}.png" and pdf.name == f"{fid}.pdf"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and pdf.read_bytes()[:5] == b"%PDF-"
        assert rec["files"]["png"]["sha256"] == sha256_file(png) and rec["files"]["pdf"]["sha256"] == sha256_file(pdf)
        with Image.open(png) as im:
            assert im.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        if rec["manifest"] == "pope_analysis_1500":
            assert rec["models"] == ["qwen", "internvl"]
            assert list(rec["models_skipped"]) == ["llava"] and "not found" in rec["models_skipped"]["llava"]
            assert "Not shown (no analyze_rq1 output): llava." in rec["caption"]
        else:
            assert rec["models"] == ["qwen"] and rec["models_skipped"] == {}
    log = (out / "make_figures.log").read_text(encoding="utf-8")
    assert "llava skipped: no analyze_rq1 output" in log


def test_manifest_lists_inputs_with_sha256_command_and_git(full_run: dict[str, Any]) -> None:
    man = full_run["manifest"]
    assert set(GIT_FIELDS) <= set(man) and "make_figures.py" in man["command"]
    assert man["reportable_inputs"] is False  # tmp results root, not the project's results/
    for rec in (full_run["figures"][fid] for fid in RQ1_IDS):
        table = TABLE_OF_KIND[rec["kind"]]
        assert sorted((i["model"], i["kind"]) for i in rec["inputs"]) == sorted(
            (m, k) for m in rec["models"] for k in ("summary", table))
        for i in rec["inputs"]:
            path = Path(i["path"])
            assert path.exists() and i["sha256"] == sha256_file(path) and i["manifest"] == rec["manifest"]
            assert path.name.endswith(f"_{rec['manifest']}.json" if i["kind"] == "summary" else
                                      f"_{rec['manifest']}.csv")
        assert rec["command"] == man["command"]
        assert set(rec["git"]) == set(GIT_FIELDS) and all(rec["git"][k] == man[k] for k in GIT_FIELDS)
        assert rec["not_reportable"] is True
    assert set(man["pope_manifests_sha256"]) == {"qwen/pope_analysis_1500", "internvl/pope_analysis_1500",
                                                 "qwen/pope_full_9000"}


def test_captions_report_n_fp_per_column_and_the_s2_caveat(full_run: dict[str, Any], results: Path) -> None:
    figs = full_run["figures"]
    ct = pd.read_csv(results / "qwen" / "rq1" / "rq1_contrasts_pope_analysis_1500.csv")
    for name, fid in (("FP_vs_TP", "rq1_fp_vs_tp_pope_analysis_1500"), ("FP_vs_TN", "rq1_fp_vs_tn_pope_analysis_1500")):
        d = ct[ct["contrast"] == name]
        cells = [f"{s} {int(d.loc[d['split'] == s, 'n_a'].iloc[0])}/{int(d.loc[d['split'] == s, 'n_b'].iloc[0])}"
                 for s in ("adversarial", "popular", "random", "pooled")]
        group_b = name.split("_")[-1]
        assert f"n_FP / n_{group_b} per model and column (S3): qwen: " + ", ".join(cells) in figs[fid]["caption"]
    assert rq1.S2_CAVEAT in figs["rq1_fp_vs_tn_pope_analysis_1500"]["caption"]
    assert rq1.S2_CAVEAT not in figs["rq1_fp_vs_tp_pope_analysis_1500"]["caption"]
    assert "primary contrast" in figs["rq1_fp_vs_tp_pope_analysis_1500"]["caption"]
    assert "FP counts (S3): qwen: adversarial" in figs["rq1_reliance_pope_full_9000"]["caption"]


def test_manifest_records_min_group_n_and_hollow_points(mf: ModuleType, full_run: dict[str, Any],
                                                        results: Path) -> None:
    man, figs = full_run["manifest"], full_run["figures"]
    assert man["min_group_n"] == mf.MIN_GROUP_N == 10 and "n < 10" in man["style"]["small_n"]
    for fid in RQ1_IDS:
        rec = figs[fid]
        if rec["kind"] not in ("rq1_fp_vs_tp", "rq1_fp_vs_tn"):
            assert "small_n" not in rec and mf.SMALL_N_SENTENCE not in rec["caption"]  # other figures unchanged
            continue
        name = "FP_vs_TP" if rec["kind"] == "rq1_fp_vs_tp" else "FP_vs_TN"
        expected = {}
        for m in rec["models"]:
            ct = pd.read_csv(results / m / "rq1" / f"rq1_contrasts_{rec['manifest']}.csv")
            cells = mf.small_n_cells(ct[ct["contrast"] == name])
            if cells:
                expected[m] = cells
        assert expected  # the synthetic manifest has 6 yes / 6 no questions per split: every n_FP < 10
        assert rec["small_n"] == {"min_group_n": 10, "style": mf.SMALL_N_STYLE, "hollow_points": expected}
        assert mf.SMALL_N_SENTENCE in rec["caption"]


def test_limit_renders_first_k_and_output_is_deterministic(mf: ModuleType, results: Path, full_run: dict[str, Any],
                                                          tmp_path: Path) -> None:
    out = tmp_path / "figs"
    assert mf.main(["--results", str(results), "--out", str(out), "--limit", "1"]) == 0
    man = _manifest(out)
    first = mf.FIGURES[0].fig_id
    assert [f["id"] for f in man["figures"]] == [first] and man["n_rendered"] == 1 and man["limit"] == 1
    assert sorted(p.name for p in out.glob("*.p*")) == [f"{first}.pdf", f"{first}.png"]
    assert man["figures"][0]["files"] == full_run["figures"][first]["files"]  # same bytes as the full run


def test_models_selection_skips_and_lists_stale_files(mf: ModuleType, results: Path, tmp_path: Path) -> None:
    out = tmp_path / "figs"
    out.mkdir()
    (out / "pope_baseline_pope_full_9000.png").write_bytes(b"old")  # left from an earlier run
    assert mf.main(["--results", str(results), "--out", str(out), "--limit", "2", "--models", "internvl"]) == 0
    man = _manifest(out)
    a, b = man["figures"]
    assert a["status"] == "rendered" and a["models"] == ["internvl"]
    assert a["models_not_selected"] == ["qwen", "llava"] and a["models_skipped"] == {}
    assert [i["model"] for i in a["inputs"]] == ["internvl", "internvl"]
    assert b["status"] == "skipped" and b["reason"] == "no selected model is expected for this figure"
    assert man["models_selected"] == ["internvl"]
    assert man["stale_files"] == ["pope_baseline_pope_full_9000.png"]


def test_no_results_renders_nothing_and_exits_0(mf: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    out = tmp_path / "figs"
    assert mf.main(["--results", str(tmp_path / "results"), "--out", str(out)]) == 0
    man = _manifest(out)
    assert man["n_rendered"] == 0 and len(man["figures"]) == len(mf.FIGURES)
    assert all(f["status"] == "skipped" and f["reason"] == "no analyze_rq1 output for any selected model"
               for f in man["figures"][:len(RQ1_IDS)])
    assert all(f["status"] == "skipped" and f["reason"] == "no analyze_rq2 output for any selected model"
               for f in man["figures"][len(RQ1_IDS):len(RQ1_IDS) + len(RQ2_IDS)])
    for f in man["figures"][len(RQ1_IDS) + len(RQ2_IDS):]:
        assert f["status"] == "skipped" and f["reason"] == f"no {P34_SOURCES[f['id']]} output for any selected model"
    assert not list(out.glob("*.png")) and not list(out.glob("*.pdf"))
    assert "no figure rendered" in (out / "make_figures.log").read_text(encoding="utf-8")


def test_malformed_input_exits_1(mf: ModuleType, results: Path, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(results, root)
    p = root / "internvl" / "rq1" / "rq1_condition_metrics_pope_analysis_1500.csv"
    pd.read_csv(p, dtype=str, keep_default_na=False).drop(columns=["ci_hi"]).to_csv(p, index=False)
    out = tmp_path / "figs"
    assert mf.main(["--results", str(root), "--out", str(out), "--limit", "1"]) == 1
    assert "lacks column(s) ['ci_hi']" in (out / "make_figures.log").read_text(encoding="utf-8")


def test_partial_input_is_flagged_not_reportable(mf: ModuleType, results: Path, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(results, root)
    p = root / "internvl" / "rq1" / "rq1_condition_metrics_pope_analysis_1500.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df["partial"] = "True"
    df.to_csv(p, index=False)
    out = tmp_path / "figs"
    assert mf.main(["--results", str(root), "--out", str(out), "--limit", "1"]) == 0
    rec = _manifest(out)["figures"][0]
    assert "internvl: analyze_rq1 output flagged partial (not reportable)" in rec["notes"]
    assert "NOT REPORTABLE: internvl: analyze_rq1 output flagged partial" in rec["caption"]
    assert not any(n.startswith("qwen: analyze_rq1") for n in rec["notes"])


def test_undefined_estimates_are_not_drawn_and_noted(mf: ModuleType, results: Path, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(results, root)
    p = root / "qwen" / "rq1" / "rq1_contrasts_pope_analysis_1500.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    hit = (df["contrast"] == "FP_vs_TP") & (df["split"] == "random") & (df["counterfactual"] == "gray")
    assert hit.sum() == len(rq1.METRICS)
    df.loc[hit, ["diff", "ci_lo", "ci_hi"]] = ""  # as analyze_rq1 writes an undefined value (e.g. no FP)
    df.to_csv(p, index=False)
    spec = next(s for s in mf.FIGURES if s.fig_id == "rq1_fp_vs_tp_pope_analysis_1500")
    inputs = spec.load(root, ["qwen", "llava"], spec)
    assert list(inputs.tables) == ["qwen"] and list(inputs.skipped) == ["llava"]
    rendered = spec.render(inputs, spec)
    assert any(n.startswith(f"qwen: {len(rq1.METRICS)} point(s) without an estimate") for n in rendered.notes)
    assert isinstance(rendered.fig, Figure) and rendered.caption.startswith("RQ1 primary contrast")


# --------------------------------------------------------------------------- RQ2 figures (P2-5b)


def write_rq2_matched(d: Path, model: str, seed: int) -> None:
    """A synthetic analyze_rq2_margin_matched CSV for the analyze_rq2 output in `d` (its counts and layers): the
    script needs TP in the FP margin bins, which the small synthetic RQ2 sets do not have."""
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    counts, n_layers = summary["outcome_counts"], summary["n_layers"]
    rng = np.random.default_rng(seed)
    rows = []
    for metric in ("gap_shift", "drop"):
        for layer in range(n_layers):
            fp, tp = rng.normal(0.0, 0.2, 2)
            diff = fp - tp
            lo, hi = (diff - 0.05, diff + 0.05) if layer % 3 == 0 else (diff - 1.0, diff + 1.0)
            rows.append({"model": model, "manifest": summary["manifest_name"], "layer": layer, "metric": metric,
                         "n_fp": counts["FP"], "n_tp": counts["TP"], "fp_mean": fp, "tp_mean": tp,
                         "matched_diff": diff, "matched_ci_lo": lo, "matched_ci_hi": hi,
                         "matched_ci_excludes_0": bool(lo > 0 or hi < 0), "n_boot": 1000,
                         "resampling": "cluster:item_key", "n_bins": 5})
    pd.DataFrame(rows).to_csv(d / f"rq2_margin_matched_{summary['manifest_name']}.csv", index=False,
                              lineterminator="\n")


@pytest.fixture(scope="module")
def rq2_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """analyze_rq2 outputs of synthetic RQ2 rows on a manifest named pope_rq2_300. 'full': qwen and internvl complete
    (bands 2-3 of 8 and 2 of 6 layers overlap: consistent), llava missing. 'degenerate': internvl alone with --limit 1
    (one question, no FP or TP; like the 1-question check)."""
    analyze = _load("analyze_rq2")
    tmp = tmp_path_factory.mktemp("make_figures_rq2_inputs")
    manifest = make_rq2_manifest()
    mpath = tmp / "manifests" / "pope_rq2_300.csv"
    mpath.parent.mkdir()
    manifest.to_csv(mpath, index=False, lineterminator="\n")
    rows: dict[str, Path] = {}
    for m, profile, seed in (("qwen", QWEN_PROFILE, 0), ("internvl", INTERNVL_OVERLAP, 1)):
        rows[m] = tmp / "rows" / m / "rows.csv"
        rows[m].parent.mkdir(parents=True)
        make_rq2_rows(manifest, profile, models.model_id(m), seed=seed).to_csv(rows[m], index=False,
                                                                               lineterminator="\n")
    none = tmp / "rows" / "missing.csv"  # no RQ1 rows: analyze_rq2 skips the outcome cross-check
    assert analyze.main(["--models", "qwen,internvl", "--manifest", str(mpath), "--rows", f"qwen={rows['qwen']}",
                         "--rows", f"internvl={rows['internvl']}", "--rq1-rows", f"qwen={none}", "--rq1-rows",
                         f"internvl={none}", "--out", str(tmp / "full")]) == 0
    assert analyze.main(["--models", "internvl", "--manifest", str(mpath), "--rows", f"internvl={rows['internvl']}",
                         "--rq1-rows", f"internvl={none}", "--limit", "1", "--out", str(tmp / "degenerate")]) == 0
    for m in ("qwen", "internvl"):  # the slide_rq2_fp input, next to the analyze_rq2 outputs
        write_rq2_matched(tmp / "full" / m / "rq2", m, seed=len(m))
    return {"full": tmp / "full", "degenerate": tmp / "degenerate"}


@pytest.fixture(scope="module")
def rq2_run(mf: ModuleType, rq2_results: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("make_figures_rq2_out") / "figures"
    assert mf.main(["--results-root", str(rq2_results["full"]), "--out", str(out)]) == 0
    manifest = _manifest(out)
    return {"out": out, "manifest": manifest, "figures": {f["id"]: f for f in manifest["figures"]}}


def _spec(mf: ModuleType, fid: str) -> Any:
    return next(s for s in mf.FIGURES if s.fig_id == fid)


def _texts(fig: Figure) -> list[str]:
    return [t.get_text() for t in fig.findobj(match=Text)]


def _cross(consistent: bool | None, reason: str | None) -> dict[str, Any]:
    return {"cross_family": {"consistent": consistent, "reason": reason}}


def test_rq2_pure_helpers(mf: ModuleType) -> None:
    assert mf.runs_text([[0, 0], [2, 3], [10, 12]]) == "0, 2–3, 10–12" and mf.runs_text([]) == ""
    assert mf.band_label({"runs": [[2, 3]], "layers": [2, 3], "reason": None}) == "R2.3 band: layers 2–3"
    assert mf.band_label({"runs": [[5, 5]], "layers": [5], "reason": None}) == "R2.3 band: layer 5"
    assert mf.band_label({"runs": [], "layers": [], "reason": "no layer meets both conditions"}) == (
        "no R2.3 band (no layer meets both conditions)")
    assert mf.verdict_text(_cross(True, None)) == "consistent"
    assert mf.verdict_text(_cross(False, "no two families' bands overlap")) == (
        "not consistent (no two families' bands overlap)")
    assert mf.verdict_text(_cross(None, "fewer than 2 families analysed (1)")) == (
        "undetermined (fewer than 2 families analysed (1))")
    assert mf.verdict_text(None) == "verdict n/a (no rq2_cross_model.json)"
    assert mf.rq2_flags(False, None, 5) == []
    flags = mf.rq2_flags(True, 1, 1)
    assert flags[:2] == ["partial analyze_rq2 output", "analyze_rq2 --limit 1"] and "CIs are points" in flags[2]
    assert len(mf.rq2_flags(False, None, None)) == 1  # an unknown cluster count counts as degenerate
    assert 1.0 < mf.headroom_factor(1, 1.2) < mf.headroom_factor(2, 1.2) and mf.headroom_factor(50, 1.2) == 3.0


def test_int_layers_rejects_non_integer_or_out_of_range(mf: ModuleType) -> None:
    assert mf.int_layers(pd.DataFrame({"layer": [0.0, 1.0, 2.0]}), 3, "x")["layer"].tolist() == [0, 1, 2]
    for bad in ([0.0, 3.0], [0.5], [np.nan], [-1.0]):
        with pytest.raises(mf.FigureInputError, match="not integers"):
            mf.int_layers(pd.DataFrame({"layer": bad}), 3, "x")


def test_rq2_figures_render_with_one_model_missing(rq2_run: dict[str, Any], rq2_results: dict[str, Path]) -> None:
    out, man, figs = rq2_run["out"], rq2_run["manifest"], rq2_run["figures"]
    assert man["n_rendered"] == len(RQ2_IDS) + len(SLIDE_RQ2_IDS) and man["stale_files"] == []
    assert all(figs[f]["reason"] == "no analyze_rq1 output for any selected model" for f in RQ1_IDS)
    cross = json.loads((rq2_results["full"] / "rq2_cross_model.json").read_text(encoding="utf-8"))
    for fid in RQ2_IDS:
        rec = figs[fid]
        assert rec["status"] == "rendered" and rec["models"] == ["qwen", "internvl"]
        assert list(rec["models_skipped"]) == ["llava"] and "no analyze_rq2 output" in rec["models_skipped"]["llava"]
        assert rec["manifest"] == "pope_rq2_300" and rec["manifests_found"] == ["pope_rq2_300"]
        png, pdf = out / rec["files"]["png"]["name"], out / rec["files"]["pdf"]["name"]
        assert png.name == f"{fid}.png" and pdf.read_bytes()[:5] == b"%PDF-"
        assert rec["files"]["png"]["sha256"] == sha256_file(png) and rec["files"]["pdf"]["sha256"] == sha256_file(pdf)
        with Image.open(png) as im:
            assert im.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        expected = [(m, k) for m in ("qwen", "internvl") for k in ("summary", *RQ2_KINDS_OF[fid])]
        expected += [("cross-model", "cross_model")] if fid == "rq2_cross_family" else []
        assert sorted((i["model"], i["kind"]) for i in rec["inputs"]) == sorted(expected)
        for i in rec["inputs"]:
            path = Path(i["path"])
            assert path.exists() and i["sha256"] == sha256_file(path) and i["manifest"] == "pope_rq2_300"
        assert rec["command"] == man["command"] and all(rec["git"][k] == man[k] for k in GIT_FIELDS)
        assert rec["not_reportable"] is True  # tmp results root; the inputs themselves are complete
        assert not any("not reportable" in n or "degenerate" in n for n in rec["notes"])
        assert rq2.R2_5_STATEMENT in rec["caption"] and "Not shown (no analyze_rq2 output): llava." in rec["caption"]
        assert "NOT REPORTABLE" not in rec["caption"]
    counts = "qwen: L = 8, n = 36, FP = 6, TP = 12; internvl: L = 6, n = 36, FP = 6, TP = 12"
    assert counts in figs["rq2_knockout"]["caption"] and counts in figs["rq2_cross_family"]["caption"]
    assert "qwen: R2.3 band: layers 2–3; internvl: R2.3 band: layer 2" in figs["rq2_knockout"]["caption"]
    for fid in ("rq2_knockout_fp_vs_tp", "rq2_attention_fp_vs_tp"):
        assert "(S3): qwen: n_FP = 6, n_TP = 12; internvl: n_FP = 6, n_TP = 12" in figs[fid]["caption"]
    assert "descriptive (R2.5)" in figs["rq2_attention_fp_vs_tp"]["caption"]
    assert "Verdict: consistent." in figs["rq2_cross_family"]["caption"]
    assert cross["summary_text"] in figs["rq2_cross_family"]["caption"]


def test_rq2_degenerate_input_renders_with_visible_note(mf: ModuleType, rq2_results: dict[str, Path],
                                                        tmp_path: Path) -> None:
    root, out = rq2_results["degenerate"], tmp_path / "figs"
    assert mf.main(["--results-root", str(root), "--out", str(out)]) == 0
    figs = {f["id"]: f for f in _manifest(out)["figures"]}
    for fid in RQ2_IDS:
        rec = figs[fid]
        assert rec["status"] == "rendered" and rec["models"] == ["internvl"]
        assert sorted(rec["models_skipped"]) == ["llava", "qwen"]
        assert "internvl: analyze_rq2 ran with --limit 1 (not reportable)" in rec["notes"]
        assert any(n.startswith("internvl: degenerate band input") for n in rec["notes"])
        assert "NOT REPORTABLE: internvl: analyze_rq2 ran with --limit 1" in rec["caption"]
        assert "Degenerate / partial inputs: internvl: analyze_rq2 --limit 1; fewer than 2" in rec["caption"]
        spec = _spec(mf, fid)
        rendered = spec.render(spec.load(root, list(mf.MODELS), spec), spec)
        texts = _texts(rendered.fig)
        assert any(t.startswith(mf.FLAG_HEAD) for t in texts)  # the visible note in the panel
        assert any("[NOT REPORTABLE" in t for t in texts)  # and in the title
    assert any("no FP questions with a value" in n for n in figs["rq2_knockout_fp_vs_tp"]["notes"])
    assert "undetermined (fewer than 2 families analysed (1))" in figs["rq2_cross_family"]["caption"]
    assert "rq2_cross_model.json made with --limit 1 (not reportable)" in figs["rq2_cross_family"]["notes"]


def test_rq2_cross_model_json_from_another_run_or_missing(mf: ModuleType, rq2_results: dict[str, Path],
                                                          tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(rq2_results["full"], root)
    shutil.rmtree(root / "internvl")
    shutil.copytree(rq2_results["degenerate"] / "internvl", root / "internvl")  # from another analyze_rq2 run
    spec = _spec(mf, "rq2_cross_family")
    inputs = spec.load(root, list(mf.MODELS), spec)
    assert inputs.cross is not None and inputs.not_reportable
    assert any(n.startswith("internvl: internvl's summary.json and rq2_cross_model.json are not from the same")
               for n in inputs.notes)
    assert not any(n.startswith("qwen:") for n in inputs.notes)
    assert "NOT REPORTABLE" in spec.render(inputs, spec).caption
    (root / "rq2_cross_model.json").unlink()
    inputs = spec.load(root, ["qwen"], spec)
    assert inputs.cross is None and inputs.flagged and "not found" in inputs.notes[0]
    assert [f.kind for f in inputs.files] == ["summary", "rq2_band"]
    rendered = spec.render(inputs, spec)
    assert "No rq2_cross_model.json: no verdict." in rendered.caption
    assert any("verdict n/a" in t for t in _texts(rendered.fig))


def _bar_spans(fig: Figure, gid: str) -> list[tuple[float, float]]:
    """(x start, x end) of each bar of the broken_barh collection(s) with this gid, sorted."""
    return sorted((float(p.vertices[:, 0].min()), float(p.vertices[:, 0].max()))
                  for c in _gid_artists(fig, gid) for p in c.get_paths())


def test_rq2_cross_family_marks_the_all_family_overlap(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    """REVIEW 32 (B6): with 3 families analysed, figure 8 marks the rq2_cross_model.json overlap regions that list
    all 3 families in their own strip row (black) and as darker top-panel columns, apart from the >= 2 row."""
    spec = _spec(mf, "rq2_cross_family")
    inputs = spec.load(rq2_results["full"], list(mf.MODELS), spec)
    bands = {m: {"family": t.family, "n_layers": t.n_layers, "runs": t.summary["band"]["runs"]}
             for m, t in inputs.tables.items()}  # qwen layers 2-3 of 8, internvl layer 2 of 6
    bands["llava"] = {"family": "LLaVA-1.5", "n_layers": 32, "runs": [[0, 0], [13, 13]]}
    source = rq2.cross_family_consistency(bands)  # the overlap_regions as analyze_rq2 writes them
    inputs.cross = {**inputs.cross, "cross_family": source}
    want = [tuple(r["relative_depth"]) for r in source["overlap_regions"] if len(r["families"]) == 3]
    assert want == [(13 / 32, 14 / 32)] and len(source["overlap_regions"]) == 3  # 2-family regions on either side
    assert mf.all_family_regions(inputs.cross) == (3, want)
    rendered = spec.render(inputs, spec)
    fig = rendered.fig
    np.testing.assert_allclose(_bar_spans(fig, "rq2_cross_family|strip|all_families"), want, rtol=1e-12)
    np.testing.assert_allclose(_bar_spans(fig, "rq2_cross_family|strip|overlap"),
                               [r["relative_depth"] for r in source["overlap_regions"]], rtol=1e-12)
    (column,) = _gid_artists(fig, "rq2_cross_family|top|all_families")
    np.testing.assert_allclose([column.get_x(), column.get_x() + column.get_width()], want[0], rtol=1e-12)
    strip = fig.axes[1]
    assert [t.get_text() for t in strip.get_yticklabels()][:2] == ["all 3 families overlap", "≥ 2 families overlap"]
    assert rendered.record == {"all_family_overlap": {"n_families_analysed": 3, "marked": True,
                                                      "relative_depth": [list(w) for w in want]}}
    assert "the regions where the bands of all 3 families overlap" in rendered.caption
    two = spec.render(spec.load(rq2_results["full"], list(mf.MODELS), spec), spec)  # 2 families: no extra row
    assert _gid_artists(two.fig, "rq2_cross_family|strip|all_families") == []
    assert _gid_artists(two.fig, "rq2_cross_family|top|all_families") == []
    assert "≥ 2 families overlap" in [t.get_text() for t in two.fig.axes[1].get_yticklabels()]
    assert not any("all 2 families" in t for t in _texts(two.fig))
    assert two.record["all_family_overlap"]["marked"] is False


def _drawn(mf: ModuleType, rendered: Any) -> Any:
    """The renderer after a full draw of the rendered figure (constrained layout applied) in the figure style."""
    with matplotlib.rc_context(mf.STYLE):
        canvas = FigureCanvasAgg(rendered.fig)
        canvas.draw()
        return canvas.get_renderer()


def test_rq2_attention_left_ylabels_fit_their_panels(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    """REVIEW 31 (B6): the left-column y label of figure 10 fits its panel's height, so labels of stacked panels do
    not overlap; the full wording moved to the footnote. Figure 6 (same renderer, knockout) keeps its label."""
    spec = _spec(mf, "rq2_attention_fp_vs_tp")
    with matplotlib.rc_context(mf.STYLE):
        rendered = spec.render(spec.load(rq2_results["full"], list(mf.MODELS), spec), spec)
    renderer = _drawn(mf, rendered)
    left = rendered.fig.axes[0::2]  # rows of (left, right) panels, one row per model
    assert len(left) == 2 and all(ax.get_ylabel() == mf.RQ2_METRICS[rq2.ATTN_IMAGE][4] for ax in left)
    boxes = [ax.yaxis.label.get_window_extent(renderer) for ax in left]
    for ax, box in zip(left, boxes, strict=True):
        assert box.height <= ax.get_window_extent(renderer).height
    for upper, lower in zip(boxes, boxes[1:], strict=False):
        assert upper.y0 > lower.y1  # no vertical overlap between stacked left-column labels
    assert any("attention mass from the answer position to the image tokens (mean over heads) per layer" in
               t.replace("\n", " ") for t in _texts(rendered.fig))  # the footnote keeps the full wording
    assert mf.RQ2_METRICS[rq2.DROP][4] == mf.DROP_LABEL == "knockout drop (nats)\n−mean Δ log p(gt)"


@pytest.mark.parametrize(("change", "message"), [
    ("drop_column", "lacks column(s) ['in_band']"),
    ("band_flags", "differ from the band layers"),
    ("summary_model", "is for model 'internvl', expected 'qwen'"),
])
def test_rq2_malformed_input_exits_1(mf: ModuleType, rq2_results: dict[str, Path], tmp_path: Path, change: str,
                                     message: str) -> None:
    root = tmp_path / "results"
    shutil.copytree(rq2_results["full"], root)
    band = root / "qwen" / "rq2" / "rq2_band.csv"
    if change == "summary_model":
        sp = root / "qwen" / "rq2" / "summary.json"
        summary = json.loads(sp.read_text(encoding="utf-8"))
        summary["model"] = "internvl"
        sp.write_text(json.dumps(summary), encoding="utf-8")
    else:
        df = pd.read_csv(band, dtype=str, keep_default_na=False)
        df = df.drop(columns=["in_band"]) if change == "drop_column" else df.assign(in_band="True")
        df.to_csv(band, index=False)
    out = tmp_path / "figs"
    assert mf.main(["--results-root", str(root), "--out", str(out)]) == 1
    assert message in (out / "make_figures.log").read_text(encoding="utf-8")


def test_rq1_figures_unchanged_when_rq2_outputs_are_present(mf: ModuleType, results: Path,
                                                            rq2_results: dict[str, Path], full_run: dict[str, Any],
                                                            tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(results, root)
    for m in ("qwen", "internvl"):
        shutil.copytree(rq2_results["full"] / m / "rq2", root / m / "rq2")
    shutil.copy2(rq2_results["full"] / "rq2_cross_model.json", root / "rq2_cross_model.json")
    out = tmp_path / "figs"
    assert mf.main(["--results-root", str(root), "--out", str(out)]) == 0
    figs = {f["id"]: f for f in _manifest(out)["figures"]}
    assert [f for f in RQ1_IDS + RQ2_IDS if figs[f]["status"] == "rendered"] == RQ1_IDS + RQ2_IDS
    for fid in RQ1_IDS:
        assert figs[fid]["files"] == full_run["figures"][fid]["files"]  # byte-identical RQ1 outputs


# --------------------------------------------------------------------------- Phase 3-4 figures (P5-1)


def _p34_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(P34_ROOT / rel, dtype=str, keep_default_na=False)


def _floats(values: Any) -> np.ndarray:
    return np.array([float(v) for v in values], dtype=float)


def _gid_artists(fig: Figure, gid: str) -> list[Any]:
    return [a for a in fig.findobj() if a.get_gid() == gid]


def _all_gids(fig: Figure) -> list[str]:
    return [g for a in fig.findobj() if (g := a.get_gid())]


def plotted(fig: Figure, key: str, horizontal: bool = False) -> tuple[np.ndarray, ...]:
    """(category positions, estimates, CI low, CI high) that draw_tagged drew under gid `key`, by position."""
    xy = np.concatenate([ln.get_xydata() for ln in _gid_artists(fig, f"{key}|marker")])
    if horizontal:
        xy = xy[:, ::-1]
    xy = xy[np.argsort(xy[:, 0])]
    segs = np.array([s for c in _gid_artists(fig, f"{key}|ci") for s in c.get_segments()], dtype=float)
    if horizontal:
        segs = segs[:, :, ::-1]
    segs = segs[np.argsort(segs[:, 0, 0])]
    np.testing.assert_array_equal(segs[:, 0, 0], xy[:, 0])  # one bar per point, at the point's position
    return xy[:, 0], xy[:, 1], segs[:, 0, 1], segs[:, 1, 1]


def _cell_texts(fig: Figure, key: str) -> list[str]:
    return [t.get_text() for t in _gid_artists(fig, f"{key}|cell")]


def _close(got: np.ndarray, want: Any) -> None:
    np.testing.assert_allclose(got, _floats(want), rtol=1e-12, atol=0)


def _render_p34(mf: ModuleType, fid: str, root: Path = P34_ROOT) -> tuple[Any, Any]:
    spec = _spec(mf, fid)
    inputs = spec.load(root, list(spec.models), spec)
    return inputs, spec.render(inputs, spec)


@pytest.fixture(scope="module")
def p34_run(mf: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("make_figures_p34_out") / "figures"
    assert mf.main(["--results", str(P34_ROOT), "--out", str(out)]) == 0
    manifest = _manifest(out)
    return {"out": out, "manifest": manifest, "figures": {f["id"]: f for f in manifest["figures"]}}


def test_p34_registry_entries(mf: ModuleType) -> None:
    specs = mf.FIGURES[len(RQ1_IDS) + len(RQ2_IDS):len(RQ1_IDS) + len(RQ2_IDS) + len(P34_IDS)]
    assert [s.fig_id for s in specs] == P34_IDS
    for s in specs:
        assert s.kind == s.fig_id and s.source == P34_SOURCES[s.fig_id] and s.extra_tables == ()
        assert s.models == (("qwen", "llava") if s.fig_id == "rq4_vs_greedy" else ("qwen", "internvl", "llava"))
    assert mf.P34_POPE_MANIFESTS == {"qwen": "pope_full_9000", "internvl": "pope_analysis_1500",
                                     "llava": "pope_analysis_1500"}
    assert list(mf.DET_FEATURE_SETS) == ["confidence", "cheap", "onepass", "full_v2"]
    assert [(b, m) for b, m, _ in mf.BENCH_PANELS] == [
        ("mme_perception", "perception_total"), ("hallusionbench", "all_accuracy"), ("hallusionbench", "pair_accuracy"),
        ("amber_disc", "accuracy"), ("amber_gen", "hal"), ("chair_500", "chair_s"), ("vqav2_1000", "accuracy")]
    assert [(b, sc, m) for b, sc, m, _ in mf.RQ4_PANELS] == [
        ("pope", "pooled", "accuracy"), ("mme_perception", "all", "perception_total"),
        ("hallusionbench", "all", "pair_accuracy"), ("amber_disc", "all", "accuracy"), ("amber_gen", "all", "hal"),
        ("chair_500", "all", "chair_s"), ("vqav2_1000", "all", "accuracy")]


def test_p34_pure_helpers(mf: ModuleType) -> None:
    assert [mf.status_label(s) for s in (None, "", "missing", "n/a", "partial")] == [
        "not run", "not run", "not run", "n/a", "partial: not drawn"]
    df = pd.DataFrame({"a": ["x", "x", "y"], "b": ["1", "2", "1"]})
    assert mf.one_row(df, "w", a="y")["b"] == "1" and mf.one_row(df, "w", a="z") is None
    with pytest.raises(mf.FigureInputError, match="2 rows"):
        mf.one_row(df, "w", a="x")
    assert mf.meta_path_of(Path("d/rq4_full.csv")) == Path("d/rq4_full.meta.json")
    reg = pd.DataFrame({"section": ["regression"] * 3 + ["vs_greedy"], "benchmark": ["mme", "mme", "vqa", "mme"],
                        "metric": ["total", "total", "acc", "total"], "threshold": ["20", "20", "0.01", "5"]})
    assert mf.regression_bounds(reg, "w") == {("mme", "total"): "20", ("vqa", "acc"): "0.01"}
    with pytest.raises(mf.FigureInputError, match="regression thresholds"):
        mf.regression_bounds(reg.assign(threshold=["20", "25", "0.01", "5"]), "w")
    fig = Figure()
    ax = fig.subplots()
    assert mf.draw_tagged(ax, [0.0, 1.0], [0.5, np.nan], [0.1, 0.2], [0.9, 0.8], "qwen", "g", horizontal=True) == (1, 0)
    (seg,) = [s for c in _gid_artists(fig, "g|ci") for s in c.get_segments()]
    np.testing.assert_array_equal(seg, [[0.1, 0.0], [0.9, 0.0]])  # horizontal bar at y = 0 from CI low to high


def test_display_unit_helpers(mf: ModuleType) -> None:
    """REVIEW 21 (B6): fraction values x 100 (percent; differences and bounds in points), score points x 1."""
    assert mf.DISPLAY_FACTORS == {"fraction": 100, "points": 1}
    assert mf.LEVEL_UNITS == {"fraction": "percent", "points": "points"}
    assert mf.DIFF_UNITS == {"fraction": "points", "points": "points"}
    values = [0.0085, -0.014235294117647124, np.nan]
    np.testing.assert_array_equal(mf.to_display(values, "fraction"), np.array(values) * 100.0)
    np.testing.assert_array_equal(mf.to_display(["-29.693577430972482"], "points"), [-29.693577430972482])
    assert mf.panel_scale(["fraction", "", "fraction"], "w", "x", needed=True) == "fraction"
    assert mf.panel_scale(["", ""], "w", "x", needed=False) is None
    for scales, needed, match in ((["fraction", "points"], False, "scales"), (["percent"], False, "has scale"),
                                  ([""], True, "no scale")):
        with pytest.raises(mf.FigureInputError, match=match):
            mf.panel_scale(scales, "w", "x", needed=needed)
    assert [mf.display_threshold(t, s) for t, s in (("0.01", "fraction"), ("20", "points"), ("0.005", "fraction"),
                                                    ("0.25", "points"))] == ["1", "20", "0.5", "0.25"]
    assert mf.bound_label("vqav2_1000", "accuracy", "0.01", "fraction") == "vqav2_1000 accuracy ±1 points (0.01 × 100)"
    assert mf.bound_label("mme_perception", "perception_total", "20", "points") == (
        "mme_perception perception_total ±20 points")
    assert mf.units_text([("A", "fraction"), ("M", "points"), ("B", "fraction"), ("C", None)], mf.LEVEL_UNITS) == (
        "percent (fraction × 100): A, B; points (score points as written): M")
    assert mf.display_record({("b", "m"): "fraction", ("c", "n"): None}) == {
        "b m": {"scale": "fraction", "factor": 100}, "c n": {"scale": None, "factor": None}}


def test_mixed_scales_in_a_panel_exit_1(mf: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(P34_ROOT, root)
    p = root / "rq4_full" / "rq4_full.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    hit = (df["section"] == "regression") & (df["benchmark"] == "vqav2_1000")
    df.loc[hit, "scale"] = "points"  # the bound's scale differs from the vs_greedy rows' (fraction)
    df.to_csv(p, index=False)
    out = tmp_path / "figs"
    assert mf.main(["--results", str(root), "--out", str(out)]) == 1
    assert "vqav2_1000 all accuracy (vs_greedy and regression) rows have scales ['fraction', 'points']" in (
        out / "make_figures.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(("change", "message"), [
    ("drop_ci_hi", "lacks column(s) ['ci_hi']"),
    ("text_estimate", "column 'estimate' is not numeric"),
    ("empty_benchmark", "column 'benchmark' has empty cells"),
])
def test_read_p34_table_rejects_malformed_tables(mf: ModuleType, tmp_path: Path, change: str, message: str) -> None:
    df = _p34_csv("bench_baselines/bench_baselines.csv")
    df = (df.drop(columns=["ci_hi"]) if change == "drop_ci_hi" else
          df.assign(estimate="high") if change == "text_estimate" else df.assign(benchmark=""))
    path = tmp_path / "bench_baselines.csv"
    df.to_csv(path, index=False)
    with pytest.raises(mf.FigureInputError) as e:
        mf.read_p34_table(path, "bench_baselines")
    assert message in str(e.value)


def test_read_p34_table_keeps_text_values(mf: ModuleType) -> None:
    df = mf.read_p34_table(P34_ROOT / "rq4_full" / "rq4_full.csv", "rq4_full")
    assert "n/a" in set(df["status"]) and "n/a" in set(df["regression_flag"])  # not parsed as missing values
    assert df["diff"].dtype == float and df.loc[df["status"] == "missing", "diff"].isna().all()
    assert set(df.loc[df["section"] == "regression", "threshold"]) == {"20", "0.01"}  # kept as written


def test_p34_figures_render_and_record_inputs(p34_run: dict[str, Any]) -> None:
    out, man, figs = p34_run["out"], p34_run["manifest"], p34_run["figures"]
    assert man["n_rendered"] == len(P34_IDS) + len(SLIDE_P34_IDS) and man["stale_files"] == []
    assert [f for f in figs if figs[f]["status"] == "rendered"] == P34_IDS + SLIDE_P34_IDS
    expected = {
        "bench_baselines": [("cross-model", "bench_baselines", "bench_baselines/bench_baselines.csv"),
                            ("cross-model", "meta", "bench_baselines/bench_baselines.meta.json")],
        "rq1_confidence_matched": [
            (m, k, f"{m}/rq1/rq1_confidence_matched_{n}{'.csv' if k == 'confidence_matched' else '.meta.json'}")
            for m, n in (("qwen", "pope_full_9000"), ("internvl", "pope_analysis_1500"))
            for k in ("confidence_matched", "meta")],
        "rq3_detector_final": [
            (m, k, f"{m}/rq3/detector_final_{n}{'.csv' if k == 'detector_final' else '.meta.json'}")
            for m, n in (("qwen", "pope_full_9000"), ("llava", "pope_analysis_1500"))
            for k in ("detector_final", "meta")],
        "rq4_vs_greedy": [("cross-model", "rq4_full", "rq4_full/rq4_full.csv"),
                          ("cross-model", "meta", "rq4_full/rq4_full.meta.json")],
    }
    expected["slide_rq4"] = expected["rq4_vs_greedy"]  # B7, B9: the same inputs as the report figures
    expected["slide_rq1"] = expected["rq1_confidence_matched"]
    expected["slide_bench"] = expected["bench_baselines"]
    expected["slide_rq3_pope"] = expected["rq3_detector_final"]
    prefix = "tests/fixtures/figures/results/"
    for fid in P34_IDS + SLIDE_P34_IDS:
        rec = figs[fid]
        png, pdf = out / rec["files"]["png"]["name"], out / rec["files"]["pdf"]["name"]
        assert png.name == f"{fid}.png" and pdf.read_bytes()[:5] == b"%PDF-"
        assert rec["files"]["png"]["sha256"] == sha256_file(png) and rec["files"]["pdf"]["sha256"] == sha256_file(pdf)
        with Image.open(png) as im:
            assert im.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        assert [(i["model"], i["kind"], i["path"]) for i in rec["inputs"]] == [
            (m, k, prefix + p) for m, k, p in expected[fid]]
        for i in rec["inputs"]:  # every input path with its sha256
            assert i["sha256"] == sha256_file(ROOT / i["path"])
        assert rec["not_reportable"] is True and "NOT REPORTABLE" not in rec["caption"]  # fixture root only
        assert rec["command"] == man["command"] and all(rec["git"][k] == man[k] for k in GIT_FIELDS)
    assert list(figs["rq1_confidence_matched"]["models_skipped"]) == ["llava"]
    assert "Not shown (no analyze_confidence_matched output): llava." in figs["rq1_confidence_matched"]["caption"]
    assert list(figs["rq3_detector_final"]["models_skipped"]) == ["internvl"]
    assert figs["rq4_vs_greedy"]["models"] == ["qwen", "llava"] and figs["rq4_vs_greedy"]["models_skipped"] == {}
    assert list(figs["slide_rq1"]["models_skipped"]) == ["llava"] and figs["slide_rq4"]["models_skipped"] == {}
    for fid in SLIDE_P34_IDS:
        assert figs[fid]["slide"]["slide_box_in"] == [7.15, 5.55] and figs[fid]["slide"]["min_font_pt"] == 14
    for fid in ("bench_baselines", "rq4_vs_greedy", "slide_rq4"):  # benchmark manifests from the meta; placeholders
        shas = figs[fid]["input_manifests_sha256"]
        assert "mme_perception" in shas and set(shas.values()) == {"0" * 64}
        assert any("manifest mme_perception sha256 differs from manifests/mme_perception.csv" in n
                   for n in figs[fid]["notes"])
    assert set(man["pope_manifests_sha256"]) == {"qwen/pope_full_9000", "internvl/pope_analysis_1500",
                                                 "llava/pope_analysis_1500"}  # no benchmark entries


# REVIEW 21 (B6): figures 11 and 13 draw fractions x 100 (percent; differences in points), score points as written
SCALE_FACTOR = {"fraction": 100.0, "points": 1.0}


def _scaled(values: Any, scale: str) -> np.ndarray:
    return _floats(values) * SCALE_FACTOR[scale]


def test_bench_baselines_plots_the_csv_values(mf: ModuleType) -> None:
    _, rendered = _render_p34(mf, "bench_baselines")
    fig, df = rendered.fig, _p34_csv("bench_baselines/bench_baselines.csv")
    drawn = 0
    panel_axes = dict(zip([(b, mt) for b, mt, _ in mf.BENCH_PANELS], fig.axes, strict=False))
    for bench, metric, _ in mf.BENCH_PANELS:
        rows = df[(df["benchmark"] == bench) & (df["metric"] == metric)]
        (scale,) = set(rows["scale"])
        assert scale == ("points" if bench == "mme_perception" else "fraction")
        assert panel_axes[(bench, metric)].get_ylabel() == ("points" if scale == "points" else "percent")
        for i, m in enumerate(mf.MODELS):
            row = rows[rows["model"] == m].iloc[0]
            key = f"bench_baselines|{bench}/{metric}|{m}"
            if row["status"] != "complete":  # llava chair_500: status missing
                assert (m, bench) == ("llava", "chair_500") and _cell_texts(fig, key) == ["not run"]
                assert _gid_artists(fig, f"{key}|marker") == []
                continue
            pos, est, lo, hi = plotted(fig, key)
            assert pos.tolist() == [float(i)]
            _close(est, _scaled([row["estimate"]], scale))  # the CSV value x 100 (fraction) or as written (points)
            _close(lo, _scaled([row["ci_lo"]], scale))
            _close(hi, _scaled([row["ci_hi"]], scale))
            drawn += 1
    assert drawn == 20 and sum(g.endswith("|marker") for g in _all_gids(fig)) == drawn  # amber_disc f1 not drawn
    assert "llava chair_500 chair_s: not run (status missing)" in rendered.caption
    assert ("Units: points (score points as written): MME perception total; percent (fraction × 100): "
            "HallusionBench all-question accuracy, ") in rendered.caption
    assert rendered.record["display_units"]["mme_perception perception_total"] == {"scale": "points", "factor": 1}
    assert rendered.record["display_units"]["chair_500 chair_s"] == {"scale": "fraction", "factor": 100}


def test_confidence_matched_plots_the_csv_values(mf: ModuleType) -> None:
    inputs, rendered = _render_p34(mf, "rq1_confidence_matched")
    fig = rendered.fig
    assert list(inputs.tables) == ["qwen", "internvl"] and list(inputs.skipped) == ["llava"]
    for cf, metric in mf.CM_PANELS:
        for m, manifest in (("qwen", "pope_full_9000"), ("internvl", "pope_analysis_1500")):
            df = _p34_csv(f"{m}/rq1/rq1_confidence_matched_{manifest}.csv")
            row = df[(df["counterfactual"] == cf) & (df["metric"] == metric)].iloc[0]
            key = f"rq1_confidence_matched|{cf}/{metric}|{m}"
            pos, est, lo, hi = plotted(fig, key)
            np.testing.assert_allclose(pos, np.array([0.0, 1.0]) + mf.MODEL_OFFSETS[m])
            _close(est, [row["raw_diff"], row["matched_diff"]])
            _close(lo, [row["raw_ci_lo"], row["matched_ci_lo"]])
            _close(hi, [row["raw_ci_hi"], row["matched_ci_hi"]])
            (link,) = _gid_artists(fig, f"{key}|link")
            _close(link.get_ydata(), [row["raw_diff"], row["matched_diff"]])
            (marker,) = _gid_artists(fig, f"{key}|marker")  # internvl n_FP = 8 < 10: hollow
            face = to_rgba(marker.get_markerfacecolor())
            assert face == (to_rgba("white") if m == "internvl" else to_rgba(mf.MODEL_COLORS[m]))
    assert sum(g.endswith("|marker") for g in _all_gids(fig)) == 2 * len(mf.CM_PANELS)  # other rows not drawn
    assert rendered.record["small_n"]["hollow_points"] == {"internvl": [f"{c} {m}" for c, m in mf.CM_PANELS]}
    assert "qwen 40/300 (TP used 210; pope_full_9000); internvl 8/90 (TP used 61; pope_analysis_1500)" in (
        rendered.caption)


def test_detector_final_plots_the_csv_values(mf: ModuleType) -> None:
    inputs, rendered = _render_p34(mf, "rq3_detector_final")
    fig = rendered.fig
    assert list(inputs.tables) == ["qwen", "llava"] and list(inputs.skipped) == ["internvl"]
    drawn = 0
    for label, population, _ in mf.DET_TASKS:
        for test_set, _ in mf.DET_TEST_SETS:
            panel = f"{label}/{population}/{test_set}"
            for m, manifest in (("qwen", "pope_full_9000"), ("llava", "pope_analysis_1500")):
                df = _p34_csv(f"{m}/rq3/detector_final_{manifest}.csv")
                d = df[(df["label"] == label) & (df["population"] == population) & (df["test_set"] == test_set)]
                d = d.set_index("feature_set").reindex([f for f in mf.DET_FEATURE_SETS if f in set(d["feature_set"])])
                key = f"rq3_detector_final|{panel}|{m}"
                pos, est, lo, hi = plotted(fig, key)
                want = [k + mf.MODEL_OFFSETS[m] for k, f in enumerate(mf.DET_FEATURE_SETS) if f in d.index]
                np.testing.assert_allclose(pos, want)
                _close(est, d["auroc"])
                _close(lo, d["auroc_ci_lo"])
                _close(hi, d["auroc_ci_hi"])
                drawn += len(d)
                faces = {to_rgba(ln.get_markerfacecolor()) for ln in _gid_artists(fig, f"{key}|marker")}
                assert faces == ({to_rgba("white")} if set(d["small_n"]) == {"True"} else
                                 {to_rgba(mf.MODEL_COLORS[m])})  # llava POPE FP: 10 positives, small_n
            if test_set == "amber_disc":  # full_v2 has no AMBER rows for any model
                assert _cell_texts(fig, f"rq3_detector_final|{panel}|full_v2") == ["not tested"]
    assert drawn == 2 * 2 * (4 + 3)
    assert sum(len(a.get_xydata()) for a in fig.findobj(Line2D) if (a.get_gid() or "").endswith("|marker")) == drawn
    assert not any("pred_yes" in g or "cheap_text" in g for g in _all_gids(fig))
    assert rendered.record["small_n"]["hollow_points"] == {
        "llava": ["fp/all/pope_h3a_test: confidence, cheap, onepass, full_v2"]}


def test_rq4_vs_greedy_plots_the_csv_values(mf: ModuleType) -> None:
    _, rendered = _render_p34(mf, "rq4_vs_greedy")
    fig, df = rendered.fig, _p34_csv("rq4_full/rq4_full.csv")
    ys = {"qwen": 1.0, "llava": 0.0}
    drawn = 0
    for bench, scope, metric, _ in mf.RQ4_PANELS:
        for method in mf.RQ4_METHODS:
            panel = f"{bench}/{scope}/{metric}/{method}"
            for m, y in ys.items():
                row = df[(df["section"] == "vs_greedy") & (df["compared_to"] == "greedy") & (df["model"] == m)
                         & (df["benchmark"] == bench) & (df["scope"] == scope) & (df["metric"] == metric)
                         & (df["method"] == method)].iloc[0]
                key = f"rq4_vs_greedy|{panel}|{m}"
                if row["status"] != "complete":  # llava AMBER disc / gen: status missing
                    assert m == "llava" and bench in ("amber_disc", "amber_gen")
                    assert _cell_texts(fig, key) == ["not run"] and _gid_artists(fig, f"{key}|marker") == []
                    continue
                pos, est, lo, hi = plotted(fig, key, horizontal=True)
                assert pos.tolist() == [y]
                _close(est, _scaled([row["diff"]], row["scale"]))  # fraction diffs x 100 (points); MME as written
                _close(lo, _scaled([row["diff_ci_lo"]], row["scale"]))
                _close(hi, _scaled([row["diff_ci_hi"]], row["scale"]))
                drawn += 1
            bounds = _gid_artists(fig, f"rq4_vs_greedy|{panel}|bound")
            reg = df[(df["section"] == "regression") & (df["benchmark"] == bench) & (df["metric"] == metric)]
            if bench in ("mme_perception", "vqav2_1000"):
                (thr,) = set(reg["threshold"])
                (scale,) = set(df.loc[(df["section"] == "vs_greedy") & (df["benchmark"] == bench), "scale"])
                bound = float(thr) * SCALE_FACTOR[scale]
                assert bound == (20.0 if bench == "mme_perception" else 1.0)  # ±20 points; ±1 point (0.01 x 100)
                assert sorted(b.get_xdata()[0] for b in bounds) == [-bound, bound]
            else:
                assert bounds == [] and reg.empty
    assert drawn == 2 * 7 * 2 - 4 and sum(g.endswith("|marker") for g in _all_gids(fig)) == drawn
    assert not any("rebalance" in g or "random" in g for g in _all_gids(fig))  # other methods and scopes not drawn
    assert ("mme_perception perception_total ±20 points; vqav2_1000 accuracy ±1 points (0.01 × 100)"
            in rendered.caption)
    assert "Units: points (fraction × 100): POPE pooled accuracy, " in rendered.caption
    assert "; points (score points as written): MME perception total." in rendered.caption
    assert {ax.get_xlabel() for ax in fig.axes if ax.get_xlabel()} == {"method − greedy (points)"}
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert "VCD − greedy: MME perception total (points)" in titles
    assert "PAI − greedy: CHAIR-500 CHAIR_s (points; lower is better)" in titles
    assert not any("fraction" in t for t in titles)
    assert rendered.record["display_units"]["vqav2_1000 accuracy"] == {"scale": "fraction", "factor": 100}
    assert "llava VCD amber_disc accuracy: not run (status missing: vcd input missing" in rendered.caption
    assert "qwen VCD mme_perception perception_total: fail" in rendered.caption


def test_p34_malformed_input_exits_1(mf: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(P34_ROOT, root)
    p = root / "bench_baselines" / "bench_baselines.csv"
    pd.read_csv(p, dtype=str, keep_default_na=False).drop(columns=["ci_hi"]).to_csv(p, index=False)
    out = tmp_path / "figs"
    assert mf.main(["--results", str(root), "--out", str(out)]) == 1
    assert "lacks column(s) ['ci_hi'] (expected analyze_bench bench_baselines output)" in (
        out / "make_figures.log").read_text(encoding="utf-8")


def test_p34_limit_runs_are_flagged_not_reportable(mf: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(P34_ROOT, root)
    for rel in ("qwen/rq1/rq1_confidence_matched_pope_full_9000.meta.json", "rq4_full/rq4_full.meta.json"):
        meta = json.loads((root / rel).read_text(encoding="utf-8"))
        meta["limit"] = 5
        (root / rel).write_text(json.dumps(meta), encoding="utf-8")
    inputs, rendered = _render_p34(mf, "rq1_confidence_matched", root)
    assert inputs.not_reportable and not inputs.tables["internvl"].not_reportable
    assert "NOT REPORTABLE: qwen: analyze_confidence_matched ran with --limit 5 (not reportable)" in rendered.caption
    assert any("[NOT REPORTABLE" in t for t in _texts(rendered.fig))
    inputs, rendered = _render_p34(mf, "rq4_vs_greedy", root)
    assert inputs.flagged and "NOT REPORTABLE: analyze_rq4_full ran with --limit 5" in rendered.caption
    inputs, _ = _render_p34(mf, "bench_baselines", root)
    assert not inputs.not_reportable


# --------------------------------------------------------------------------- slide figures (B7)

SLIDE_RQ4_METRICS = [("pope", "pooled", "accuracy"), ("chair_500", "all", "chair_s"),
                     ("hallusionbench", "all", "pair_accuracy"), ("vqav2_1000", "all", "accuracy")]
EMU_PER_IN = 914400


def _render_slide(mf: ModuleType, fid: str, root: Path = P34_ROOT) -> tuple[Any, Any]:
    """Load and render a slide figure under its own rcParams (as run() does) and draw it (layout and ticks applied)."""
    spec = _spec(mf, fid)
    with matplotlib.rc_context(spec.rc):
        inputs = spec.load(root, list(spec.models), spec)
        rendered = spec.render(inputs, spec)
        FigureCanvasAgg(rendered.fig).draw()
    return inputs, rendered


def _drawn_texts(fig: Figure) -> list[Text]:
    """The visible, non-empty texts a draw shows; tick labels only of ticks inside the axis view interval."""
    tick_ids: set[int] = set()
    texts: list[Text] = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_ids.update(id(t) for t in (tick.label1, tick.label2))
                if lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    texts += [t for t in (tick.label1, tick.label2) if t.get_visible() and t.get_text().strip()]
    return texts + [t for t in fig.findobj(match=Text)
                    if id(t) not in tick_ids and t.get_visible() and t.get_text().strip()]


def _pixels(mf: ModuleType, size_in: Any) -> tuple[int, int]:
    return round(size_in[0] * mf.DPI), round(size_in[1] * mf.DPI)


def test_slide_registry_entries(mf: ModuleType) -> None:
    specs = {s.fig_id: s for s in mf.FIGURES[-len(SLIDE_IDS):]}
    assert list(specs) == SLIDE_IDS
    assert all(s.kind == s.fig_id and s.source == P34_SOURCES[s.fig_id] for s in specs.values())
    assert all(s.style is mf.SLIDE_STYLE and s.rc == mf.SLIDE_STYLE for s in specs.values())
    assert all(s.style is None and s.rc == mf.STYLE for s in mf.FIGURES[:-len(SLIDE_IDS)])  # report figures as before
    rq4, rq1 = specs["slide_rq4"], specs["slide_rq1"]
    assert (rq4.models, rq4.table, rq4.load) == (("qwen", "llava"), "rq4_full", mf.load_shared_inputs)
    assert (rq1.models, rq1.table, rq1.load) == (mf.MODELS, "confidence_matched", mf.load_per_model_inputs)
    assert [(b, sc, m) for b, sc, m, _ in mf.SLIDE_RQ4_PANELS] == SLIDE_RQ4_METRICS
    assert {p[:3] for p in mf.SLIDE_RQ4_PANELS} <= {p[:3] for p in mf.RQ4_PANELS}
    assert mf.SLIDE_RQ1_CELL == ("no_image", "kl")
    assert mf.REPORT_POINTS == mf.PointStyle(4.5, 1.1, 0.9, mf.CAP_HALF_WIDTH, 0.5, 0.9)  # report figure sizes kept
    assert mf.slide_rq4_positions(("qwen", "llava")) == pytest.approx(
        {("vcd", "qwen"): 1.18, ("vcd", "llava"): 0.82, ("pai", "qwen"): 0.18, ("pai", "llava"): -0.18})
    for size in (mf.SLIDE_RQ4_SIZE_IN, mf.SLIDE_RQ1_SIZE_IN):  # never larger than the picture box: scale >= 1
        assert all(s <= b for s, b in zip(size, mf.SLIDE_BOX_IN, strict=True))
        assert mf.slide_record(size)["placed_scale"] >= 1.0


def test_slide_rq4_plots_the_csv_values(mf: ModuleType) -> None:
    _, rendered = _render_slide(mf, "slide_rq4")
    fig, df = rendered.fig, _p34_csv("rq4_full/rq4_full.csv")
    ys = mf.slide_rq4_positions(("qwen", "llava"))
    drawn = 0
    for bench, scope, metric in SLIDE_RQ4_METRICS:
        for method in ("vcd", "pai"):
            for m in ("qwen", "llava"):
                row = df[(df["section"] == "vs_greedy") & (df["compared_to"] == "greedy") & (df["model"] == m)
                         & (df["benchmark"] == bench) & (df["scope"] == scope) & (df["metric"] == metric)
                         & (df["method"] == method)].iloc[0]
                assert row["status"] == "complete" and row["scale"] == "fraction"
                pos, est, lo, hi = plotted(fig, f"slide_rq4|{bench}/{scope}/{metric}/{method}|{m}", horizontal=True)
                assert pos.tolist() == [ys[(method, m)]]
                _close(est, _scaled([row["diff"]], row["scale"]))  # fraction diffs x 100: points
                _close(lo, _scaled([row["diff_ci_lo"]], row["scale"]))
                _close(hi, _scaled([row["diff_ci_hi"]], row["scale"]))
                drawn += 1
    gids = _all_gids(fig)
    assert drawn == 16 and sum(g.endswith("|marker") for g in gids) == drawn
    assert not any(b in g for g in gids for b in ("mme", "amber", "rebalance", "|bound"))  # only the four metrics
    assert [ax.get_title() for ax in fig.axes] == [
        "POPE accuracy (pooled)\n(higher is better)", "CHAIR-500 CHAIR_s\n(lower is better)",
        "HallusionBench pair acc.\n(higher is better)", "VQAv2-1000 accuracy\n(higher is better)"]
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["VCD", "PAI"]
    assert fig.get_supxlabel() == "method − greedy (points)" and fig.legends[0].get_title().get_text() == ""
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["qwen", "llava", "paired 95% CI"]
    assert rendered.record["display_units"]["chair_500 chair_s"] == {"scale": "fraction", "factor": 100}
    assert ("Units: points (fraction × 100): POPE accuracy (pooled), CHAIR-500 CHAIR_s, HallusionBench pair acc., "
            "VQAv2-1000 accuracy.") in rendered.caption
    assert "n per cell: qwen VCD pope: " in rendered.caption and "Not drawn" not in rendered.caption


def test_slide_rq4_labels_missing_cells_and_flags_limit_runs(mf: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "results"
    shutil.copytree(P34_ROOT, root)
    p = root / "rq4_full" / "rq4_full.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    hit = ((df["section"] == "vs_greedy") & (df["compared_to"] == "greedy") & (df["model"] == "llava")
           & (df["benchmark"] == "chair_500") & (df["method"] == "vcd"))
    assert int(hit.sum()) == 1
    df.loc[hit, ["status", "diff", "diff_ci_lo", "diff_ci_hi", "note"]] = ["missing", "", "", "", "rows.csv not found"]
    df.to_csv(p, index=False)
    meta_path = root / "rq4_full" / "rq4_full.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["limit"] = 5
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    inputs, rendered = _render_slide(mf, "slide_rq4", root)
    fig = rendered.fig
    key = "slide_rq4|chair_500/all/chair_s/vcd|llava"
    assert _cell_texts(fig, key) == ["llava: not run"] and _gid_artists(fig, f"{key}|marker") == []
    assert [t.get_fontsize() for t in _gid_artists(fig, f"{key}|cell")] == [mf.SLIDE_MIN_FONT_PT]
    assert sum(g.endswith("|marker") for g in _all_gids(fig)) == 15
    assert "Not drawn: llava VCD chair_500 chair_s: not run (status missing: rows.csv not found)." in rendered.caption
    header = fig.legends[0].get_title()
    assert inputs.not_reportable and header.get_text() == mf.NOT_REPORTABLE_HEADER
    assert to_rgba(header.get_color()) == to_rgba(mf.FLAG_COLOR) and header.get_fontsize() == mf.SLIDE_MIN_FONT_PT
    assert "NOT REPORTABLE: analyze_rq4_full ran with --limit 5" in rendered.caption


def test_slide_rq1_plots_the_csv_values(mf: ModuleType) -> None:
    inputs, rendered = _render_slide(mf, "slide_rq1")
    fig = rendered.fig
    assert list(inputs.tables) == ["qwen", "internvl"] and list(inputs.skipped) == ["llava"]
    (ax,) = fig.axes  # one panel
    for m, manifest in (("qwen", "pope_full_9000"), ("internvl", "pope_analysis_1500")):
        df = _p34_csv(f"{m}/rq1/rq1_confidence_matched_{manifest}.csv")
        row = df[(df["counterfactual"] == "no_image") & (df["metric"] == "kl")].iloc[0]
        key = f"slide_rq1|no_image/kl|{m}"
        pos, est, lo, hi = plotted(fig, key)
        np.testing.assert_allclose(pos, np.array([0.0, 1.0]) + mf.MODEL_OFFSETS[m])
        _close(est, [row["raw_diff"], row["matched_diff"]])  # as written, no scaling
        _close(lo, [row["raw_ci_lo"], row["matched_ci_lo"]])
        _close(hi, [row["raw_ci_hi"], row["matched_ci_hi"]])
        (link,) = _gid_artists(fig, f"{key}|link")
        _close(link.get_ydata(), [row["raw_diff"], row["matched_diff"]])
        (marker,) = _gid_artists(fig, f"{key}|marker")  # internvl n_FP = 8 < 10: hollow
        face = to_rgba(marker.get_markerfacecolor())
        assert face == (to_rgba("white") if m == "internvl" else to_rgba(mf.MODEL_COLORS[m]))
        assert marker.get_markersize() == mf.SLIDE_POINTS.markersize
    gids = _all_gids(fig)
    assert sum(g.endswith("|marker") for g in gids) == 2 and not any("shuffle4" in g or "flip" in g for g in gids)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["raw", "margin-matched"]
    assert ax.get_ylabel() == "FP − TP difference in KL (nats)"
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["qwen", "internvl", "95% CI", "n < 10"]
    assert fig.legends[0].get_title().get_text() == "Not shown: llava (no analyze_confidence_matched output)"
    assert rendered.record["small_n"]["hollow_points"] == {"internvl": ["no_image kl"]}
    assert "qwen 40/300 (TP used 210; pope_full_9000); internvl 8/90 (TP used 61; pope_analysis_1500)" in (
        rendered.caption)


@pytest.mark.parametrize("fid", SLIDE_P34_IDS)
def test_slide_figures_are_readable_where_build_slides_places_them(mf: ModuleType, fid: str) -> None:
    """B7: next to a text column (build_slides.plan_layout) a slide figure is placed at a scale >= 1, so every text is
    >= SLIDE_MIN_FONT_PT on the slide; all texts lie inside the canvas and none overlaps another."""
    _, rendered = _render_slide(mf, fid)
    _assert_readable_on_slide(mf, rendered)


def _assert_readable_on_slide(mf: ModuleType, rendered: Any) -> None:
    bs = _load("build_slides")
    fig = rendered.fig
    size_in = fig.get_size_inches()
    slide = bs.SlideSpec(index=2, line=1, title="t", blocks=[bs.Block("bullet", "x" * 300)] * 4,
                         images=[("figures/x.png", 1)])
    (wide,) = bs.plan_layout(slide, [(10**6, 1)]).images  # width-limited: the picture box width
    (tall,) = bs.plan_layout(slide, [(1, 10**6)]).images  # height-limited: the picture box height
    assert (round(wide[2] / EMU_PER_IN, 2), round(tall[3] / EMU_PER_IN, 2)) == mf.SLIDE_BOX_IN
    (box,) = bs.plan_layout(slide, [_pixels(mf, size_in)]).images
    scale = box[2] / EMU_PER_IN / size_in[0]
    assert scale >= 1.0
    texts = _drawn_texts(fig)
    assert min(t.get_fontsize() for t in texts) * scale >= mf.SLIDE_MIN_FONT_PT
    with matplotlib.rc_context(mf.SLIDE_STYLE):
        renderer = FigureCanvasAgg(fig).get_renderer()
        boxes = [t.get_window_extent(renderer) for t in texts]
    canvas = fig.bbox
    for t, b in zip(texts, boxes, strict=True):
        inside = canvas.x0 - 1 <= b.x0 and b.x1 <= canvas.x1 + 1 and canvas.y0 - 1 <= b.y0 and b.y1 <= canvas.y1 + 1
        assert inside, t.get_text()
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            overlap = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
            assert overlap <= 1.0, (texts[i].get_text(), texts[j].get_text())


def test_deck_places_the_slide_figures_at_full_size(mf: ModuleType) -> None:
    """reports/final/slides.md (B13, 6 slides) shows the slide figures it uses once each, from figures/, where
    build_slides places them at a scale >= 1 (so their texts stay >= SLIDE_MIN_FONT_PT): slide_qualitative on the
    title slide (its picture area), slide_rq1 and slide_rq4 on content slides. The other slide figures stay in the
    registry and are not on the 6-slide deck."""
    bs = _load("build_slides")
    slides = bs.parse_slides((ROOT / "reports" / "final" / "slides.md").read_text(encoding="utf-8"))
    sizes = {"slide_qualitative": mf.SLIDE_QUAL_SIZE_IN, "slide_rq1": mf.SLIDE_RQ1_SIZE_IN,
             "slide_rq4": mf.SLIDE_RQ4_SIZE_IN}
    used = [src for s in slides for src, _ in s.images]
    assert sorted(used) == sorted(f"figures/{fid}.png" for fid in sizes)
    for fid, size in sizes.items():
        (slide,) = [s for s in slides if any(src == f"figures/{fid}.png" for src, _ in s.images)]
        assert len(slide.images) == 1, fid
        if slide.is_title_slide:
            area = bs.title_slide_boxes(slide)["pictures"]
            assert area[2] / EMU_PER_IN >= mf.SLIDE_QUAL_BOX_IN[0] and area[3] / EMU_PER_IN >= mf.SLIDE_QUAL_BOX_IN[1]
            (box,) = bs.arrange_images([_pixels(mf, size)], area)
        else:
            (box,) = bs.plan_layout(slide, [_pixels(mf, size)]).images
        assert box[2] / EMU_PER_IN / size[0] >= 1.0, fid


# --------------------------------------------------------------------------- qualitative slide figure (B13)

QUAL_CHECKPOINT = "Qwen/Qwen2.5-VL-3B-Instruct"


def _qual_rows() -> pd.DataFrame:
    """Fake run_rq1 rows: FP p(yes) 0.55, 0.70 (adversarial and popular: a tie), 0.95, so the lower median is
    adversarial question 2 on image B; TP on B in adversarial 0.97 and 0.99 (popular 0.999 is another split)."""
    orig = [("adversarial", "1", "A", "no", "yes", 0.55), ("adversarial", "2", "B", "no", "yes", 0.70),
            ("popular", "2", "B", "no", "yes", 0.70), ("random", "5", "C", "no", "yes", 0.95),
            ("adversarial", "3", "B", "yes", "yes", 0.97), ("adversarial", "4", "B", "yes", "yes", 0.99),
            ("popular", "6", "B", "yes", "yes", 0.999), ("adversarial", "7", "B", "no", "no", 0.10),
            ("adversarial", "8", "B", "yes", "no", 0.40)]
    rows = []
    for split, qid, img, gt, pred, p in orig:
        q = f"Is there a thing{qid} in the image?"
        for cond, v in (("original", p), ("no_image", round(p / 2, 4)), ("gray", 0.5)):
            rows.append({"split": split, "question_id": qid, "image_id": img, "condition": cond, "question": q,
                         "gt_answer": gt, "pred_answer": pred, "p_yes": v, "model": QUAL_CHECKPOINT})
    return pd.DataFrame(rows)


def test_select_qualitative_follows_the_rule(mf: ModuleType) -> None:
    fp, tp = mf.select_qualitative(_qual_rows())
    assert (fp.role, fp.split, fp.question_id, fp.image_id, fp.p_yes, fp.p_yes_cf) == (
        "FP", "adversarial", "2", "B", 0.70, 0.35)
    assert (tp.role, tp.split, tp.question_id, tp.image_id, tp.p_yes, tp.p_yes_cf) == (
        "TP", "adversarial", "4", "B", 0.99, 0.495)
    assert fp.record()["p_yes_no_image"] == 0.35 and mf.question_object(fp.question) == "thing2"
    assert mf.question_object("Is there an apple in the imange?") == "apple"
    assert mf.question_object("What is this?") == "What is this?"
    rows = _qual_rows()
    with pytest.raises(mf.FigureInputError, match="no FP"):
        mf.select_qualitative(rows[rows["pred_answer"] == "no"])
    with pytest.raises(mf.FigureInputError, match="no TP on image B"):
        mf.select_qualitative(rows[~((rows["gt_answer"] == "yes") & (rows["pred_answer"] == "yes"))])
    no_cf = rows[~((rows["condition"] == "no_image") & (rows["question_id"] == "4"))]
    with pytest.raises(mf.FigureInputError, match="no no_image row for TP"):
        mf.select_qualitative(no_cf)


def _qual_root(tmp_path: Path, rows: pd.DataFrame, manifest: str = "pope_full_9000") -> Path:
    root = tmp_path / "results"
    d = root / "qwen" / "rq1"
    d.mkdir(parents=True)
    rows.to_csv(d / "rows.csv", index=False, lineterminator="\n")
    meta = {"manifest": {"name": manifest, "sha256": "not-the-frozen-one"}, "limit": None}
    (d / "rows.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def _fake_pope_images(calls: list[Any]) -> Any:
    from PIL import Image

    def fake(manifest_csv: Path, keys: Any) -> Any:
        calls.append((Path(manifest_csv).name, sorted(keys)))
        return ({k: Image.new("RGB", (64, 48), (200, 120, 40)) for k in keys},
                {"dataset": "fake", "row_index": {f"{s}/{q}": 0 for s, q in keys}})
    return fake


def test_slide_qualitative_draws_the_rows_and_records_the_pixels(mf: ModuleType, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(mf, "pope_images", _fake_pope_images(calls))
    root = _qual_root(tmp_path, _qual_rows())
    spec = _spec(mf, "slide_qualitative")
    assert (spec.style, spec.models, spec.source) == (mf.SLIDE_STYLE, ("qwen",), "run_rq1")
    assert mf.QUAL_RULE in spec.description and mf.QUAL_D4_NOTE in spec.description
    with matplotlib.rc_context(spec.rc):
        inputs = spec.load(root, ["qwen"], spec)
        rendered = spec.render(inputs, spec)
        rendered.fig.canvas.draw()
    assert calls == [("pope_full_9000.csv", [("adversarial", "2"), ("adversarial", "4")])]  # the frozen manifest
    fig = rendered.fig
    for role, orig, cf in (("FP", 0.70, 0.35), ("TP", 0.99, 0.495)):
        (bar_o,) = _gid_artists(fig, f"slide_qualitative|{role}|qwen|original")
        (bar_c,) = _gid_artists(fig, f"slide_qualitative|{role}|qwen|no_image")
        assert bar_o.get_width() == pytest.approx(orig) and bar_c.get_width() == pytest.approx(cf)  # as written
        (label,) = _gid_artists(fig, f"slide_qualitative|{role}|qwen|original|label")
        assert label.get_text() == f"{orig:.3f}" and label.get_fontsize() >= mf.SLIDE_MIN_FONT_PT
    assert _gid_artists(fig, "slide_qualitative|image") and _gid_artists(fig, "slide_qualitative|boundary")
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["thing2?\nabsent: FP", "thing4?\npresent: TP"]
    rec = rendered.record
    assert rec["selection_rule"] == mf.QUAL_RULE and rec["d4_note"] == mf.QUAL_D4_NOTE
    assert rec["pixels"]["dataset"] == "fake" and [e["question_id"] for e in rec["examples"]] == ["2", "4"]
    assert rec["slide"]["placed_scale"] >= 1.0
    assert all(s <= b for s, b in zip(mf.SLIDE_QUAL_SIZE_IN, mf.SLIDE_QUAL_BOX_IN, strict=True))
    assert "chosen by rule, not by hand" in rendered.caption and "0.7 original" in rendered.caption
    assert [f.kind for f in inputs.files] == ["run_rq1_rows", "meta", "pope_manifest"]
    assert any("manifest sha256 differs" in n for n in inputs.tables["qwen"].notes)  # fake meta, frozen manifest


def test_slide_qualitative_in_a_full_run_and_its_input_checks(mf: ModuleType, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mf, "pope_images", _fake_pope_images([]))
    root = _qual_root(tmp_path, _qual_rows())
    out = tmp_path / "figs"
    assert mf.main(["--results", str(root), "--out", str(out)]) == 0
    rec = next(f for f in _manifest(out)["figures"] if f["id"] == "slide_qualitative")
    assert rec["status"] == "rendered" and rec["d4_note"] == mf.QUAL_D4_NOTE and rec["pixels"]["dataset"] == "fake"
    assert [i["path"].rsplit("/", 1)[-1] for i in rec["inputs"]] == ["rows.csv", "rows.meta.json",
                                                                       "pope_full_9000.csv"]
    assert (out / "slide_qualitative.png").exists()
    spec = _spec(mf, "slide_qualitative")
    bad = _qual_root(tmp_path / "bad", _qual_rows(), manifest="pope_analysis_1500")
    with pytest.raises(mf.FigureInputError, match="expected 'pope_full_9000'"):
        spec.load(bad, ["qwen"], spec)
    assert spec.load(tmp_path / "none", ["qwen"], spec).skipped["qwen"].startswith("no run_rq1 output")
    assert spec.load(root, ["internvl"], spec).tables == {}


# --------------------------------------------------------------------------- slide figures (B9)

B9_SIZES = {"slide_rq2_depth": "SLIDE_RQ2_DEPTH_SIZE_IN", "slide_rq2_fp": "SLIDE_RQ2_FP_SIZE_IN",
            "slide_bench": "SLIDE_BENCH_SIZE_IN", "slide_rq3_pope": "SLIDE_RQ3_SIZE_IN"}


def _render_rq2_slide(mf: ModuleType, fid: str, root: Path) -> tuple[Any, Any]:
    """Load and render an RQ2 slide figure from an analyze_rq2 results root under its rcParams, drawn."""
    spec = _spec(mf, fid)
    with matplotlib.rc_context(spec.rc):
        inputs = spec.load(root, list(spec.models), spec)
        rendered = spec.render(inputs, spec)
        FigureCanvasAgg(rendered.fig).draw()
    return inputs, rendered


def _legend_titles(fig: Figure) -> list[str]:
    return [lg.get_title().get_text() for lg in fig.legends]


def test_b9_slide_registry_entries(mf: ModuleType) -> None:
    specs = {s.fig_id: s for s in mf.FIGURES if s.fig_id in B9_SIZES}
    assert list(specs) == SLIDE_IDS[2:6] and all(s.style is mf.SLIDE_STYLE for s in specs.values())
    depth, fp, bench, rq3 = (specs[f] for f in SLIDE_IDS[2:6])
    assert (depth.table, depth.load, depth.manifest) == ("rq2_band", mf.load_rq2_cross_inputs, "pope_rq2_300")
    assert (fp.table, fp.load, fp.select) == ("rq2_knockout", mf.load_rq2_matched_inputs, {"metric": rq2.DROP})
    assert (bench.table, bench.load, bench.models) == ("bench_baselines", mf.load_shared_inputs, mf.MODELS)
    assert (rq3.table, rq3.load, rq3.select) == ("detector_final", mf.load_per_model_inputs,
                                                 {"test_set": "pope_h3a_test"})
    assert [(b, m) for b, m, _ in mf.SLIDE_BENCH_PANELS] == [("amber_disc", "accuracy"), ("amber_gen", "hal"),
                                                             ("chair_500", "chair_s")]
    assert {p[:2] for p in mf.SLIDE_BENCH_PANELS} <= {p[:2] for p in mf.BENCH_PANELS}
    assert mf.SLIDE_RQ3_TEST_SETS["pope_h3a_test"][0] == mf.DET_FEATURE_SETS
    for name in B9_SIZES.values():  # never larger than the picture box: placed at a scale >= 1
        size = getattr(mf, name)
        assert all(a <= b for a, b in zip(size, mf.SLIDE_BOX_IN, strict=True))
        assert mf.slide_record(size)["placed_scale"] >= 1.0
    assert mf.depth_range_text(0.40625, 0.4166666666666667) == "0.406–0.417"


def test_slide_rq2_depth_plots_the_band_table(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    root = rq2_results["full"]
    inputs, rendered = _render_rq2_slide(mf, "slide_rq2_depth", root)
    fig = rendered.fig
    assert list(inputs.tables) == ["qwen", "internvl"]
    for m, t in inputs.tables.items():
        band = pd.read_csv(root / m / "rq2" / "rq2_band.csv").sort_values("layer")
        (line,) = _gid_artists(fig, f"slide_rq2_depth|top|{m}|line")
        np.testing.assert_allclose(line.get_xdata(), (band["rel_depth_start"] + band["rel_depth_end"]) / 2)
        np.testing.assert_allclose(line.get_ydata(), band["drop"], rtol=1e-12)  # as written
        np.testing.assert_allclose(_bar_spans(fig, f"slide_rq2_depth|strip|{m}"),
                                   t.summary["band"]["relative_runs"], rtol=1e-12)
    n_fam, want = mf.all_family_regions(inputs.cross)  # 2 families analysed: the regions both bands cover
    assert n_fam == 2 and want
    np.testing.assert_allclose(_bar_spans(fig, "slide_rq2_depth|strip|all_families"), want, rtol=1e-12)
    (label,) = _gid_artists(fig, "slide_rq2_depth|strip|all_families_label")
    assert label.get_text() == ", ".join(mf.depth_range_text(a, b) for a, b in want)
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["all 2 overlap", "internvl band", "qwen band"]
    assert rq2.R2_5_STATEMENT in rendered.caption and rendered.record["slide"]["min_font_pt"] == 14
    assert _legend_titles(fig) == ["Not shown: llava (no analyze_rq2 output)"]


def test_slide_rq2_depth_marks_the_three_family_overlap(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    """With 3 families, only the regions every family's band covers are drawn and labelled, as in figure 8."""
    spec = _spec(mf, "slide_rq2_depth")
    inputs = spec.load(rq2_results["full"], list(mf.MODELS), spec)
    bands = {m: {"family": t.family, "n_layers": t.n_layers, "runs": t.summary["band"]["runs"]}
             for m, t in inputs.tables.items()}
    bands["llava"] = {"family": "LLaVA-1.5", "n_layers": 32, "runs": [[0, 0], [13, 13]]}
    inputs.cross = {**inputs.cross, "cross_family": rq2.cross_family_consistency(bands)}
    with matplotlib.rc_context(spec.rc):
        rendered = spec.render(inputs, spec)
    want = [(13 / 32, 14 / 32)]
    np.testing.assert_allclose(_bar_spans(rendered.fig, "slide_rq2_depth|strip|all_families"), want, rtol=1e-12)
    (column,) = _gid_artists(rendered.fig, "slide_rq2_depth|top|all_families")
    np.testing.assert_allclose([column.get_x(), column.get_x() + column.get_width()], want[0], rtol=1e-12)
    (label,) = _gid_artists(rendered.fig, "slide_rq2_depth|strip|all_families_label")
    assert label.get_text() == "0.406–0.438"
    assert rendered.record["all_family_overlap"] == {"n_families_analysed": 3, "relative_depth": [list(want[0])]}


def test_slide_rq2_fp_plots_fp_and_tp_gap_shift(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    root = rq2_results["full"]
    inputs, rendered = _render_rq2_slide(mf, "slide_rq2_fp", root)
    fig = rendered.fig
    assert len(fig.axes) == len(inputs.tables) == 2  # one panel per drawn model
    assert not inputs.not_reportable
    for ax, (m, t) in zip(fig.axes, inputs.tables.items(), strict=True):
        mm = pd.read_csv(root / m / "rq2" / "rq2_margin_matched_pope_rq2_300.csv")
        mm = mm[mm["metric"] == "gap_shift"].sort_values("layer")
        for g, col, color in (("FP", "fp_mean", mf.MODEL_COLORS[m]), ("TP", "tp_mean", mf.TP_COLOR)):
            (line,) = _gid_artists(fig, f"slide_rq2_fp|{m}|{g}|line")
            np.testing.assert_allclose(line.get_xdata(), mm["layer"])
            np.testing.assert_allclose(line.get_ydata(), mm[col], rtol=1e-12)  # as written
            assert to_rgba(line.get_color()) == to_rgba(color)
        sig = mm.loc[mm["matched_ci_excludes_0"].astype(str) == "True", "layer"].to_numpy(dtype=float)
        marks = _gid_artists(fig, f"slide_rq2_fp|{m}|matched_sig")
        if len(sig):
            np.testing.assert_allclose(marks[0].get_xdata(), sig)
        else:
            assert not marks
        counts = t.summary["outcome_counts"]
        assert ax.get_title(loc="left") == (f"{m}: FP n = {counts['FP']}, TP n = {counts['TP']}; "
                                            f"{len(sig)}/{t.n_layers} differ")
    assert fig.get_supxlabel() == mf.SLIDE_FP_LAYER_LABEL
    assert "(S3): qwen: n_FP = 6, n_TP = 12; internvl: n_FP = 6, n_TP = 12" in rendered.caption
    assert "margin-matched FP − TP gap shift" in rendered.caption and rq2.R2_5_STATEMENT in rendered.caption
    kinds = {(f.model, f.kind) for f in inputs.files}
    assert {("qwen", "rq2_margin_matched"), ("internvl", "rq2_margin_matched")} <= kinds


def test_slide_rq2_fp_without_matched_output_is_not_reportable(mf: ModuleType, rq2_results: dict[str, Path]) -> None:
    inputs, rendered = _render_rq2_slide(mf, "slide_rq2_fp", rq2_results["degenerate"])  # no matched output there
    assert inputs.not_reportable and "no analyze_rq2_margin_matched output" in rendered.caption
    assert not _gid_artists(rendered.fig, "slide_rq2_fp|internvl|FP|line")


@pytest.mark.parametrize("fid", SLIDE_RQ2_IDS)
def test_rq2_slide_figures_are_readable_and_flag_degenerate_input(mf: ModuleType, rq2_results: dict[str, Path],
                                                                   fid: str) -> None:
    _, rendered = _render_rq2_slide(mf, fid, rq2_results["full"])
    _assert_readable_on_slide(mf, rendered)
    inputs, degenerate = _render_rq2_slide(mf, fid, rq2_results["degenerate"])  # --limit 1, no FP or TP
    assert inputs.not_reportable and "NOT REPORTABLE" in degenerate.caption
    assert _legend_titles(degenerate.fig)[0].startswith(mf.NOT_REPORTABLE_HEADER)


def test_slide_bench_plots_the_csv_values_in_percent(mf: ModuleType) -> None:
    _, rendered = _render_slide(mf, "slide_bench")
    fig, df = rendered.fig, _p34_csv("bench_baselines/bench_baselines.csv")
    ys = {"qwen": 2.0, "internvl": 1.0, "llava": 0.0}
    drawn = 0
    for bench, metric, _ in mf.SLIDE_BENCH_PANELS:
        for m, y in ys.items():
            row = df[(df["model"] == m) & (df["benchmark"] == bench) & (df["metric"] == metric)].iloc[0]
            key = f"slide_bench|{bench}/{metric}|{m}"
            if row["status"] != "complete":
                assert _gid_artists(fig, f"{key}|marker") == [] and _cell_texts(fig, key)
                continue
            pos, est, lo, hi = plotted(fig, key, horizontal=True)
            assert pos.tolist() == [y]
            _close(est, _scaled([row["estimate"]], row["scale"]))  # fraction x 100: percent
            _close(lo, _scaled([row["ci_lo"]], row["scale"]))
            _close(hi, _scaled([row["ci_hi"]], row["scale"]))
            drawn += 1
    assert drawn >= 6
    assert not any(b in g for g in _all_gids(fig) for b in ("mme", "hallusion", "vqav2"))  # only the three panels
    assert [ax.get_title(loc="left") for ax in fig.axes] == [
        "AMBER yes/no accuracy, percent (higher is better)", "AMBER caption Hal, percent (lower is better)",
        "CHAIR-500 CHAIR_s, percent (lower is better)"]
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["qwen", "internvl", "llava"]
    assert [to_rgba(t.get_color()) for t in fig.axes[0].get_yticklabels()] == [
        to_rgba(mf.MODEL_COLORS[m]) for m in ys]
    assert rendered.record["display_units"]["chair_500 chair_s"] == {"scale": "fraction", "factor": 100}


def test_slide_rq3_pope_plots_the_csv_values(mf: ModuleType) -> None:
    inputs, rendered = _render_slide(mf, "slide_rq3_pope")
    fig = rendered.fig
    assert list(inputs.tables) == ["qwen", "llava"] and list(inputs.skipped) == ["internvl"]
    (ax,) = fig.axes
    for m, manifest in (("qwen", "pope_full_9000"), ("llava", "pope_analysis_1500")):
        df = _p34_csv(f"{m}/rq3/detector_final_{manifest}.csv")
        d = df[(df["test_set"] == "pope_h3a_test") & (df["label"] == "fp") & (df["population"] == "all")]
        d = d.set_index("feature_set").loc[list(mf.DET_FEATURE_SETS)]
        key = f"slide_rq3_pope|fp/all/pope_h3a_test|{m}"
        pos, est, lo, hi = plotted(fig, key)
        np.testing.assert_allclose(pos, np.arange(4) + mf.MODEL_OFFSETS[m])
        _close(est, d["auroc"])  # as written
        _close(lo, d["auroc_ci_lo"])
        _close(hi, d["auroc_ci_hi"])
        faces = [to_rgba(ln.get_markerfacecolor()) for ln in _gid_artists(fig, f"{key}|marker")]
        assert (to_rgba("white") in faces) == (d["small_n"].str.lower() == "true").any()
    assert [t.get_text() for t in ax.get_xticklabels()] == list(mf.DET_FEATURE_SETS)
    assert not any("amber" in g or "error" in g for g in _all_gids(fig))  # one test set, one task
    assert ax.get_title() == mf.SLIDE_RQ3_TEST_SETS["pope_h3a_test"][1]
    assert "Positives/n test per model (S3): qwen 55/1500" in rendered.caption
