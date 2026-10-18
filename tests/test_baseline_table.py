"""scripts/baseline_table.py (H9): pure helpers, and end to end on tiny synthetic analyze_rq1 outputs in a tmp dir."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from tests.test_rq1 import make_manifest, make_rows
from vlmhall import rq1
from vlmhall.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
REAL_PUBLISHED = ROOT / "external" / "published_pope.csv"
LLAVA_TOOL = "LLaVA official eval scripts (own code)"
INTERNVL_REPORT_TOOL = "VLMEvalKit (stated for most benchmarks, not for POPE specifically)"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bt() -> ModuleType:
    return _load("baseline_table")


# --------------------------------------------------------------------------- fixtures

def pub(model: str, split: str, metric: str, value: str, source_type: str, eval_tool: str, checkpoint: str = "",
        status: str = "found", title: str = "Fixture source") -> dict[str, str]:
    return {"model": model, "checkpoint": checkpoint, "split": split, "metric": metric, "value": value,
            "scale": "percent", "source_type": source_type, "source_title": title, "url": "https://example.org",
            "location": "Table 1 | row x", "protocol_notes": "fixture", "eval_tool": eval_tool,
            "retrieved_utc": "2026-10-18T00:00Z", "status": status}


PUBLISHED = [
    pub("qwen", "average", "f1", "85.9", "leaderboard", "VLMEvalKit", "Qwen/Qwen2.5-VL-3B-Instruct"),
    pub("qwen", "random", "f1", "", "search", "", "Qwen/Qwen2.5-VL-3B-Instruct", status="not found",
        title="(no source found)"),
    pub("internvl", "average", "f1", "89.6", "tech_report", INTERNVL_REPORT_TOOL, "OpenGVLab/InternVL3-2B"),
    pub("internvl", "average", "f1", "90.1", "leaderboard", "VLMEvalKit", "OpenGVLab/InternVL3-2B"),
    pub("internvl", "average", "accuracy", "90.3", "leaderboard", "VLMEvalKit", "OpenGVLab/InternVL3-2B"),
    pub("internvl", "average", "precision", "91.9", "leaderboard", "VLMEvalKit", "OpenGVLab/InternVL3-2B"),
    pub("llava", "random", "f1", "87.3", "paper", LLAVA_TOOL, "liuhaotian/llava-v1.5-7b"),
    pub("llava", "popular", "f1", "86.1", "paper", LLAVA_TOOL, "liuhaotian/llava-v1.5-7b"),
    pub("llava", "adversarial", "f1", "84.2", "paper", LLAVA_TOOL, "liuhaotian/llava-v1.5-7b"),
    pub("llava", "average", "f1", "85.9", "paper", LLAVA_TOOL, "liuhaotian/llava-v1.5-7b"),
    pub("llava", "average", "f1", "85.87", "lmms-eval", "lmms-eval", "liuhaotian/llava-v1.5-7b"),
]


def _scope(n: int, f1: tuple[str, str, str], acc: tuple[str, str, str], pooled: bool = False) -> dict[str, Any]:
    return {"n": n, "f1": f1[0], "f1_ci_lo": f1[1], "f1_ci_hi": f1[2], "accuracy": acc[0], "accuracy_ci_lo": acc[1],
            "accuracy_ci_hi": acc[2], "resampling": "cluster:item_key" if pooled else "iid",
            "n_groups": 1000 if pooled else ""}


INTERNVL = {  # mean F1 of splits 89 vs 89.6 (within); pooled F1 80 vs 90.1 (gap > 3); pooled acc 90 vs 90.3
    "adversarial": _scope(500, ("0.87", "0.84", "0.9"), ("0.88", "0.85", "0.91")),
    "popular": _scope(500, ("0.89", "0.86", "0.92"), ("0.9", "0.87", "0.93")),
    "random": _scope(500, ("0.91", "0.88", "0.94"), ("0.92", "0.89", "0.95")),
    "pooled": _scope(1500, ("0.8", "0.78", "0.82"), ("0.9", "0.88", "0.92"), pooled=True),
}
LLAVA = {  # per-split gaps 0.0 / -1.1 / -4.2; mean 84.1 vs 85.9; pooled 86 vs 85.87
    "adversarial": _scope(500, ("0.8", "0.76", "0.84"), ("0.82", "0.79", "0.85")),
    "popular": _scope(500, ("0.85", "0.81", "0.89"), ("0.86", "0.83", "0.89")),
    "random": _scope(500, ("0.873", "0.84", "0.9"), ("0.88", "0.85", "0.91")),
    "pooled": _scope(1500, ("0.86", "0.84", "0.88"), ("0.85", "0.83", "0.87"), pooled=True),
}


def _frozen_sha(manifest: str) -> str:
    p = ROOT / "manifests" / f"{manifest}.csv"
    return sha256_file(p) if p.exists() else "0" * 64


def write_baseline(root: Path, model: str, checkpoint: str, scopes: Mapping[str, Mapping[str, Any]],
                   manifest: str = "pope_analysis_1500", partial: bool = False, limit: int | None = None) -> None:
    """pope_baseline_<m>.csv + summary_<m>.json in the layout and columns analyze_rq1 writes."""
    d = root / model / "rq1"
    d.mkdir(parents=True, exist_ok=True)
    cols = ["model", "manifest", *rq1.POPE_BASELINE_COLUMNS, "partial"]
    recs = []
    for split, vals in scopes.items():
        rec: dict[str, Any] = {c: "" for c in cols}
        rec.update(model=checkpoint, manifest=manifest, split=split, n_boot=1000, seed=0, partial=partial, **vals)
        recs.append(rec)
    with (d / f"pope_baseline_{manifest}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(recs)
    summary = {"script": "scripts/analyze_rq1.py", "model": checkpoint, "manifest_name": manifest, "limit": limit,
               "partial": partial, "pope_baseline": recs,
               "manifest": {"name": manifest, "sha256": _frozen_sha(manifest)}}
    (d / f"summary_{manifest}.json").write_text(json.dumps(summary), encoding="utf-8")


def write_published(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture()
def setup(bt: ModuleType, tmp_path: Path) -> dict[str, Path]:
    results = tmp_path / "results"
    write_baseline(results, "internvl", "OpenGVLab/InternVL3-2B-hf", INTERNVL)
    write_baseline(results, "llava", "llava-hf/llava-1.5-7b-hf", LLAVA)  # qwen: missing model
    published = write_published(tmp_path / "published.csv", PUBLISHED, bt.PUBLISHED_COLUMNS)
    readme = tmp_path / "README.md"
    readme.write_text("# fixture protocol notes\n", encoding="utf-8")
    return {"results": results, "published": published, "readme": readme, "out": tmp_path / "out"}


def _args(s: Mapping[str, Path], *extra: str) -> list[str]:
    return ["--results", str(s["results"]), "--published", str(s["published"]), "--readme", str(s["readme"]),
            "--out", str(s["out"]), *extra]


def _read_out(out: Path) -> list[dict[str, str]]:
    with (out / "pope_vs_published.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row(rows: list[dict[str, str]], model: str, metric: str, split: str, definition: str,
         value: str | None = None, manifest: str = "pope_analysis_1500") -> dict[str, str]:
    hit = [r for r in rows if r["model"] == model and r["metric"] == metric and r["published_split"] == split
           and r["definition"] == definition and r["our_manifest"] == manifest
           and (value is None or r["published_value"] == value)]
    assert len(hit) == 1, (model, metric, split, definition, value, hit)
    return hit[0]


# --------------------------------------------------------------------------- pure helpers

@pytest.mark.parametrize(("written", "pct"), [("0.873", "87.3"), ("1.0", "100"), ("0.95", "95"), ("0", "0"),
                                              ("0.888888888888889", "88.8888888888889"),
                                              ("0.5714285714285715", "57.14285714285715"), ("1e-05", "0.001")])
def test_to_percent_is_an_exact_decimal_shift(bt: ModuleType, written: str, pct: str) -> None:
    assert bt.to_percent(written) == pct


def test_to_percent_none_and_bad(bt: ModuleType) -> None:
    assert bt.to_percent(None) is None
    with pytest.raises(bt.BaselineInputError):
        bt.to_percent("abc")
    with pytest.raises(bt.BaselineInputError):
        bt.to_percent("nan")


def test_compare_gap_flags_and_boundary(bt: ModuleType) -> None:
    assert bt.compare("87.3", "84", "90", "87.3") == {"gap_pts": "0.0", "abs_gap_le_3pts": "True",
                                                      "published_in_our_ci": "True"}
    assert bt.compare("81.9", "80", "84", "84.9") == {"gap_pts": "-3.0", "abs_gap_le_3pts": "True",
                                                      "published_in_our_ci": "False"}
    assert bt.compare("81.8", "80", "84", "84.9")["abs_gap_le_3pts"] == "False"
    assert bt.compare("88.9", "86", "92", "85.87")["gap_pts"] == "3.03"
    assert bt.compare("88.9", None, None, "85.9")["published_in_our_ci"] == ""
    assert bt.compare(None, None, None, "85.9") == {"gap_pts": "", "abs_gap_le_3pts": "", "published_in_our_ci": ""}


def test_fmt1_display_rounding(bt: ModuleType) -> None:
    assert bt.fmt1("87.25") == "87.2"  # half to even
    assert bt.fmt1("87.35") == "87.4"
    assert bt.fmt1("-0.04", signed=True) == "0.0"
    assert bt.fmt1("2.96", signed=True) == "+3.0"
    assert bt.fmt1("") == ""


@pytest.mark.parametrize(("row", "definition"), [
    (pub("llava", "random", "f1", "87.3", "paper", LLAVA_TOOL), "per_split"),
    (pub("llava", "average", "f1", "85.9", "paper", LLAVA_TOOL), "mean_of_splits"),
    (pub("llava", "average", "f1", "85.9", "github_readme", LLAVA_TOOL), "mean_of_splits"),
    (pub("llava", "average", "f1", "85.90", "lmms-eval", "LLaVA official (as reported), relayed by lmms-eval sheet"),
     "mean_of_splits"),
    (pub("internvl", "average", "f1", "89.6", "tech_report", INTERNVL_REPORT_TOOL), "mean_of_splits"),
    (pub("internvl", "average", "f1", "89.6", "model_card", INTERNVL_REPORT_TOOL), "mean_of_splits"),
    (pub("llava", "average", "f1", "85.87", "lmms-eval", "lmms-eval"), "pooled"),
    (pub("qwen", "average", "accuracy", "87.2", "leaderboard", "VLMEvalKit"), "pooled"),
    (pub("qwen", "average", "f1", "80.0", "blog", "own code"), "unmatched"),
    (pub("qwen", "overall", "f1", "80.0", "leaderboard", "VLMEvalKit"), "unmatched"),
])
def test_match_definition(bt: ModuleType, row: dict[str, str], definition: str) -> None:
    assert bt.match_definition(row) == definition


def test_our_value_definitions(bt: ModuleType) -> None:
    scopes = {s: {k: str(v) for k, v in {**vals, "split": s, "n_boot": 1000}.items()} for s, vals in LLAVA.items()}
    v = bt.our_value(scopes, "f1", "per_split", "random")
    assert (v.value, v.ci_lo, v.ci_hi, v.n) == ("87.3", "84", "90", 500)
    v = bt.our_value(scopes, "f1", "pooled", "average")
    assert (v.value, v.ci_lo, v.ci_hi, v.n) == ("86", "84", "88", 1500)
    assert "item_key" in v.ci_method
    v = bt.our_value(scopes, "f1", "mean_of_splits", "average")
    assert math.isclose(float(v.value), (80 + 85 + 87.3) / 3, abs_tol=1e-9)
    assert math.isclose(float(v.ci_lo), (76 + 81 + 84) / 3, abs_tol=1e-9)
    assert math.isclose(float(v.ci_hi), (84 + 89 + 90) / 3, abs_tol=1e-9)
    assert v.n == 1500 and v.ci_method.startswith("fallback, approximate") and "predates" in v.ci_method
    # joint CI from the summary's pope_mean_of_splits block; the value is still the mean of the split rows
    joint = {"f1": {"metric": "f1", "estimate": math.fsum((0.8, 0.85, 0.873)) / 3, "ci_lo": 0.825, "ci_hi": 0.856,
                    "n_boot": 1000, "n_adversarial": 500, "n_popular": 500, "n_random": 500,
                    "n_item_keys": 916, "resampling": "cluster_item_key_joint"}}
    j = bt.our_value(scopes, "f1", "mean_of_splits", "average", joint)
    assert (j.value, j.ci_lo, j.ci_hi, j.n) == (v.value, "82.5", "85.6", 1500)
    assert "joint" in j.ci_method and "n_boot=1000" in j.ci_method and "popular 500" in j.ci_method
    assert "cluster_item_key_joint" in j.ci_method and "n_item_keys=916" in j.ci_method
    a = bt.our_value(scopes, "accuracy", "mean_of_splits", "average", joint)  # metric absent from the block
    assert a.ci_method.startswith("fallback") and "no accuracy record" in a.ci_method
    assert bt.our_value(scopes, "f1", "per_split", "random", joint) == bt.our_value(scopes, "f1", "per_split", "random")
    for bad in ({"estimate": 0.9}, {"n_popular": 499}, {"ci_lo": math.nan}):
        with pytest.raises(bt.BaselineInputError):
            bt.our_value(scopes, "f1", "mean_of_splits", "average", {"f1": {**joint["f1"], **bad}})
    undefined_ci = bt.our_value(scopes, "f1", "mean_of_splits", "average",
                                {"f1": {**joint["f1"], "ci_lo": None, "ci_hi": None}})
    assert undefined_ci.value == v.value and undefined_ci.ci_lo is None and "joint" in undefined_ci.ci_method
    del scopes["popular"]
    for definition, split in (("per_split", "popular"), ("pooled", "average"), ("mean_of_splits", "average")):
        v = bt.our_value(scopes, "f1", definition, split)
        assert v.value is None and "popular" in v.problem
    scopes["random"]["f1"] = ""  # analyze_rq1 writes '' for an undefined F1
    assert bt.our_value(scopes, "f1", "per_split", "random").problem


@pytest.mark.skipif(not REAL_PUBLISHED.exists(), reason="external/published_pope.csv not present")
def test_every_real_published_row_has_a_definition_and_protocol_note(bt: ModuleType) -> None:
    published = bt.load_published(REAL_PUBLISHED)
    compared = [p for p in published if p["status"] == "found" and p["metric"] in bt.COMPARED_METRICS]
    assert compared
    for p in compared:
        assert bt.source_family(p) != bt.UNKNOWN, p["row"]
        assert bt.match_definition(p) != bt.UNMATCHED, p["row"]
        base = bt.OurBaseline(model=p["model"], manifest="pope_analysis_1500", status=bt.PENDING, checkpoint="")
        note = bt.protocol_differences(p["model"], p, base)
        assert "not classified" not in note and "external/README.md" in note
        if p["split"] in ("adversarial", "popular", "random"):
            assert bt.match_definition(p) == bt.PER_SPLIT
        elif p["source_type"] == "leaderboard" or p["eval_tool"] == "lmms-eval":
            assert bt.match_definition(p) == bt.POOLED
        else:
            assert bt.match_definition(p) == bt.MEAN_OF_SPLITS


# --------------------------------------------------------------------------- end to end

def test_end_to_end_definitions_gaps_and_pending(bt: ModuleType, setup: dict[str, Path]) -> None:
    assert bt.main(_args(setup)) == 0
    out = setup["out"]
    for name in ("pope_vs_published.csv", "pope_vs_published.md", "pope_vs_published.meta.json",
                 "pope_vs_published.log"):
        assert (out / name).exists(), name
    rows = _read_out(out)
    assert list(rows[0].keys()) == list(bt.OUTPUT_COLUMNS)
    # 2 qwen (1 published F1 x 2 manifests) + 3 internvl (precision skipped) + 5 llava
    assert len(rows) == 10
    assert all(r["definition_text"] and r["protocol_differences"] for r in rows)

    # missing model: listed as pending for both expected manifests, not dropped
    qwen = [r for r in rows if r["model"] == "qwen"]
    assert {r["our_manifest"] for r in qwen} == {"pope_analysis_1500", "pope_full_9000"}
    assert all(r["status"] == "pending" and r["our_value_pct"] == "" and r["gap_pts"] == "" for r in qwen)
    assert all("native dynamic resolution" in r["protocol_differences"] for r in qwen)
    assert all("not found" in r["notes"] for r in qwen)

    # per_split (LLaVA paper)
    r = _row(rows, "llava", "f1", "random", "per_split")
    assert (r["our_value_pct"], r["our_ci_lo_pct"], r["our_ci_hi_pct"], r["our_n"]) == ("87.3", "84", "90", "500")
    assert (r["gap_pts"], r["abs_gap_le_3pts"], r["published_in_our_ci"], r["status"]) == ("0.0", "True", "True",
                                                                                           "ok")
    assert _row(rows, "llava", "f1", "popular", "per_split")["gap_pts"] == "-1.1"
    adv = _row(rows, "llava", "f1", "adversarial", "per_split")
    assert (adv["gap_pts"], adv["abs_gap_le_3pts"], adv["published_in_our_ci"]) == ("-4.2", "False", "False")
    # mean of splits (LLaVA paper combined value, InternVL3 report)
    r = _row(rows, "llava", "f1", "average", "mean_of_splits")
    assert math.isclose(float(r["gap_pts"]), (80 + 85 + 87.3) / 3 - 85.9, abs_tol=1e-9)
    assert "presumed" in r["definition_text"] and r["our_n"] == "1500"
    r = _row(rows, "internvl", "f1", "average", "mean_of_splits")
    assert math.isclose(float(r["our_value_pct"]), 89.0, abs_tol=1e-9)
    assert math.isclose(float(r["gap_pts"]), -0.6, abs_tol=1e-9)
    assert (r["abs_gap_le_3pts"], r["published_in_our_ci"]) == ("True", "True")
    assert "InternVL2.5" in r["definition_text"] and "approximate" in r["our_ci_method"]
    assert r["our_ci_method"].startswith("fallback") and "predates" in r["our_ci_method"]  # older summary
    # pooled (lmms-eval, VLMEvalKit) incl. a gap > 3
    r = _row(rows, "llava", "f1", "average", "pooled")
    assert (r["our_value_pct"], r["published_value"], r["gap_pts"]) == ("86", "85.87", "0.13")
    big = _row(rows, "internvl", "f1", "average", "pooled")
    assert (big["our_value_pct"], big["gap_pts"], big["abs_gap_le_3pts"]) == ("80", "-10.1", "False")
    assert "tiling" in big["protocol_differences"] and "VLMEvalKit" in big["definition_text"]
    acc = _row(rows, "internvl", "accuracy", "average", "pooled")
    assert (acc["our_value_pct"], acc["gap_pts"], acc["abs_gap_le_3pts"]) == ("90", "-0.3", "True")
    assert "precision" not in {r["metric"] for r in rows}

    # acceptance: every gap > 3 points has a protocol note; definition stated on every row
    for r in rows:
        if r["abs_gap_le_3pts"] == "False":
            assert len(r["protocol_differences"]) > 50

    md = (out / "pope_vs_published.md").read_text(encoding="utf-8")
    assert "formatted to 1 decimal" in md and "## qwen" in md and "pending" in md
    assert "-10.1" in md and "-4.2" in md and "Gaps over 3 points" in md
    assert "Published values not found" in md and "(no source found)" in md
    assert "Table 1 \\| row x" in md  # pipes in source text are escaped
    meta = json.loads((out / "pope_vs_published.meta.json").read_text(encoding="utf-8"))
    assert meta["command"] and meta["device"].startswith("cpu") and meta["counts"]["abs_gap_gt_3"] == 2
    assert meta["counts"]["pending"] == 2
    assert meta["inputs"]["published"]["sha256"] and meta["inputs"]["readme"]["sha256"]


def test_deterministic(bt: ModuleType, setup: dict[str, Path], tmp_path: Path) -> None:
    assert bt.main(_args(setup)) == 0
    first = (setup["out"] / "pope_vs_published.csv").read_bytes()
    assert bt.main(_args(setup)) == 0
    assert (setup["out"] / "pope_vs_published.csv").read_bytes() == first


def test_no_results_lists_every_model_pending(bt: ModuleType, setup: dict[str, Path], tmp_path: Path) -> None:
    setup = {**setup, "results": tmp_path / "empty"}
    assert bt.main(_args(setup)) == 0
    rows = _read_out(setup["out"])
    pairs = {(r["model"], r["our_manifest"]) for r in rows}
    assert pairs == {(m, man) for m, mans in bt.EXPECTED_MANIFESTS.items() for man in mans}
    assert all(r["status"] == "pending" for r in rows)


def test_limit_selects_first_models(bt: ModuleType, setup: dict[str, Path]) -> None:
    assert bt.main(_args(setup, "--limit", "2")) == 0
    assert {r["model"] for r in _read_out(setup["out"])} == {"qwen", "internvl"}
    assert "--limit 2" in (setup["out"] / "pope_vs_published.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        bt.parse_args(["--limit", "0"])


def test_malformed_mean_of_splits_block_exits_1(bt: ModuleType, setup: dict[str, Path]) -> None:
    p = setup["results"] / "internvl" / "rq1" / "summary_pope_analysis_1500.json"
    summary = json.loads(p.read_text(encoding="utf-8"))
    for block in ("not a list", [{"metric": "f1"}],
                  [{"metric": "f1", "estimate": 0.5, "ci_lo": 0.4, "ci_hi": 0.6, "n_boot": 1000,
                    "n_adversarial": 500, "n_popular": 500, "n_random": 500, "n_item_keys": 916,
                    "resampling": "cluster_item_key_joint"}]):  # estimate != mean of splits
        p.write_text(json.dumps({**summary, "pope_mean_of_splits": block}), encoding="utf-8")
        assert bt.main(_args(setup)) == 1, block


def test_partial_and_incomplete_inputs_are_flagged(bt: ModuleType, setup: dict[str, Path]) -> None:
    write_baseline(setup["results"], "internvl", "OpenGVLab/InternVL3-2B-hf", INTERNVL, partial=True)
    write_baseline(setup["results"], "llava", "llava-hf/llava-1.5-7b-hf",
                   {k: v for k, v in LLAVA.items() if k != "popular"})
    assert bt.main(_args(setup)) == 0
    rows = _read_out(setup["out"])
    assert {r["status"] for r in rows if r["model"] == "internvl"} == {"partial"}
    assert _row(rows, "llava", "f1", "random", "per_split")["status"] == "ok"
    for definition, split in (("per_split", "popular"), ("mean_of_splits", "average"), ("pooled", "average")):
        r = _row(rows, "llava", "f1", split, definition)
        assert r["status"] == "incomplete" and r["our_value_pct"] == "" and "popular" in r["notes"]
    assert "(partial)" in (setup["out"] / "pope_vs_published.md").read_text(encoding="utf-8")


def test_malformed_baseline_exits_1(bt: ModuleType, setup: dict[str, Path]) -> None:
    p = setup["results"] / "llava" / "rq1" / "pope_baseline_pope_analysis_1500.csv"
    pd.read_csv(p, dtype=str, keep_default_na=False).drop(columns=["f1"]).to_csv(p, index=False)
    assert bt.main(_args(setup)) == 1


def test_reads_real_analyze_rq1_outputs(bt: ModuleType, tmp_path: Path) -> None:
    """Schema check: analyze_rq1's own outputs (synthetic rows) feed baseline_table unchanged."""
    analyze = _load("analyze_rq1")
    manifest = make_manifest(n_yes=6, n_no=6)
    mpath = tmp_path / "manifests" / "pope_analysis_1500.csv"
    mpath.parent.mkdir()
    manifest.to_csv(mpath, index=False, lineterminator="\n")
    rpath = tmp_path / "rows.csv"
    make_rows(manifest).to_csv(rpath, index=False, lineterminator="\n")
    rq1_dir = tmp_path / "results" / "internvl" / "rq1"
    assert analyze.main(["--rows", str(rpath), "--manifest", str(mpath), "--out", str(rq1_dir)]) == 0
    published = write_published(tmp_path / "published.csv", PUBLISHED, bt.PUBLISHED_COLUMNS)
    out = tmp_path / "out"
    assert bt.main(["--results", str(tmp_path / "results"), "--published", str(published), "--out", str(out),
                    "--limit", "2"]) == 0
    rows = [r for r in _read_out(out) if r["model"] == "internvl"]
    assert {r["status"] for r in rows} == {"ok"}
    pb = pd.read_csv(rq1_dir / "pope_baseline_pope_analysis_1500.csv", dtype=str, keep_default_na=False)
    pb = pb.set_index("split")
    pooled = _row(rows, "internvl", "f1", "average", "pooled")
    assert pooled["our_value_pct"] == bt.to_percent(pb.loc["pooled", "f1"])
    assert pooled["our_ci_lo_pct"] == bt.to_percent(pb.loc["pooled", "f1_ci_lo"])
    assert pooled["our_n"] == pb.loc["pooled", "n"]
    mean = _row(rows, "internvl", "f1", "average", "mean_of_splits")
    expected = sum(float(pb.loc[s, "f1"]) for s in ("adversarial", "popular", "random")) / 3 * 100
    assert math.isclose(float(mean["our_value_pct"]), expected, rel_tol=1e-12)
    # its CI is analyze_rq1's joint bootstrap (summary block), not the mean of the per-split bounds
    summary = json.loads((rq1_dir / "summary_pope_analysis_1500.json").read_text(encoding="utf-8"))
    joint = {r["metric"]: r for r in summary["pope_mean_of_splits"]}["f1"]
    assert (mean["our_ci_lo_pct"], mean["our_ci_hi_pct"]) == (bt.to_percent(repr(joint["ci_lo"])),
                                                              bt.to_percent(repr(joint["ci_hi"])))
    assert mean["our_ci_method"].startswith("analyze_rq1 summary 'pope_mean_of_splits': joint")
    assert "adversarial 12, popular 12, random 12" in mean["our_ci_method"] and mean["our_n"] == "36"
    meta = json.loads((out / "pope_vs_published.meta.json").read_text(encoding="utf-8"))
    ours = {b["model"]: b for b in meta["inputs"]["our_baselines"]}
    assert ours["internvl"]["mean_of_splits_ci"].startswith("joint") and ours["qwen"]["mean_of_splits_ci"] is None
