"""scripts/analyze_rq1.py and scripts/analyze_resolution.py end to end on tiny synthetic files in a tmp dir."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from tests.test_rq1 import SPLITS, make_manifest, make_rows
from vlmhall import rq1
from vlmhall.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_KINDS = ("summary", "pope_baseline", "pope_mean_of_splits", "condition_metrics", "contrasts", "log")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reject_constant(name: str) -> None:
    raise AssertionError(f"summary is not strict JSON: {name}")  # NaN / Infinity must be written as null


@pytest.fixture(scope="module")
def analyze() -> ModuleType:
    return _load("analyze_rq1")


@pytest.fixture(scope="module")
def resolution() -> ModuleType:
    return _load("analyze_resolution")


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    manifest = make_manifest(n_yes=6, n_no=6)
    mpath = tmp_path / "manifests" / "fake_manifest_36.csv"
    mpath.parent.mkdir()
    manifest.to_csv(mpath, index=False, lineterminator="\n")
    rows = make_rows(manifest)
    rpath = tmp_path / "results" / "fake" / "rq1" / "rows.csv"
    rpath.parent.mkdir(parents=True)
    rows.to_csv(rpath, index=False, lineterminator="\n")
    return {"manifest": mpath, "rows": rpath, "dir": tmp_path}


def test_analyze_rq1_writes_all_outputs(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = analyze.main(["--rows", str(files["rows"]), "--manifest", str(files["manifest"]), "--out", str(out)])
    assert code == 0
    paths = analyze.output_paths(out, "fake_manifest_36")
    assert all(paths[k].exists() for k in OUTPUT_KINDS)
    assert paths["summary"].name == "summary_fake_manifest_36.json"
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert summary["manifest"]["name"] == "fake_manifest_36"
    assert summary["manifest"]["sha256"] == sha256_file(files["manifest"])
    assert summary["input"]["sha256"] == sha256_file(files["rows"])
    assert "analyze_rq1.py" in summary["command"] and summary["env"]["device"] == "cpu"
    assert summary["partial"] is False and summary["n_boot"] == 1000 and summary["seed"] == 0
    assert set(summary["fp_counts"]) == {*SPLITS, rq1.POOLED} and summary["fp_counts"][rq1.POOLED] > 0
    assert summary["s2_caveat"].startswith("S2")
    assert all(r["contrast"] == "FP_vs_TP" for r in summary["primary_contrast_fp_vs_tp"])
    for kind in ("pope_baseline", "condition_metrics", "contrasts"):
        df = pd.read_csv(paths[kind])
        assert (df["model"] == "Fake/VLM-1B").all() and (df["manifest"] == "fake_manifest_36").all()
        assert not df["partial"].any()
        assert "fp" in df.columns if kind == "pope_baseline" else "n_fp" in df.columns
    ct = pd.read_csv(paths["contrasts"])
    assert set(ct["counterfactual"]) == set(rq1.COUNTERFACTUALS)
    assert set(ct["contrast"]) == {c[0] for c in rq1.CONTRASTS}
    pb = pd.read_csv(paths["pope_baseline"])
    assert int(pb.loc[pb["split"] == rq1.POOLED, "fp"].iloc[0]) == summary["fp_counts"][rq1.POOLED]
    assert rq1.MEAN_OF_SPLITS not in set(pb["split"])  # the per-split / pooled table is unchanged
    pm = pd.read_csv(paths["pope_mean_of_splits"])
    assert list(pm.columns) == ["model", "manifest", *rq1.MEAN_OF_SPLITS_COLUMNS, "partial"]
    assert pm["metric"].tolist() == list(rq1.MEAN_OF_SPLITS_METRICS)
    assert (pm["model"] == "Fake/VLM-1B").all() and not pm["partial"].any()
    assert all((pm[f"n_{s}"] == 12).all() for s in SPLITS) and (pm["n"] == 36).all()
    by_split = pb.set_index("split")
    block = {r["metric"]: r for r in summary["pope_mean_of_splits"]}
    for r in pm.to_dict(orient="records"):
        assert r["estimate"] == pytest.approx(sum(by_split.loc[s, r["metric"]] for s in SPLITS) / 3, abs=1e-12)
        assert r["ci_lo"] <= r["estimate"] <= r["ci_hi"]
        rec = block[r["metric"]]
        assert [rec["estimate"], rec["ci_lo"], rec["ci_hi"]] == pytest.approx(
            [r["estimate"], r["ci_lo"], r["ci_hi"]], abs=1e-12)
        assert rec["n_random"] == r["n_random"] == 12 and rec["n_boot"] == 1000
    assert "mean_of_splits" in summary["definitions"]


def test_analyze_rq1_is_deterministic(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    for d in ("a", "b"):
        assert analyze.main(["--rows", str(files["rows"]), "--manifest", str(files["manifest"]), "--out",
                             str(tmp_path / d), "--seed", "7"]) == 0
    for kind in ("pope_baseline", "pope_mean_of_splits", "condition_metrics", "contrasts"):
        a = analyze.output_paths(tmp_path / "a", "fake_manifest_36")[kind].read_bytes()
        b = analyze.output_paths(tmp_path / "b", "fake_manifest_36")[kind].read_bytes()
        assert a == b


def test_analyze_rq1_missing_condition_errors_unless_partial(analyze: ModuleType, files: dict[str, Path],
                                                            tmp_path: Path) -> None:
    rows = pd.read_csv(files["rows"], dtype=str, keep_default_na=False)
    part = files["dir"] / "partial_rows.csv"
    rows[rows["condition"].isin(["original", "no_image"])].to_csv(part, index=False, lineterminator="\n")
    out = tmp_path / "strict"
    assert analyze.main(["--rows", str(part), "--manifest", str(files["manifest"]), "--out", str(out)]) == 1
    paths = analyze.output_paths(out, "fake_manifest_36")
    assert not paths["summary"].exists() and not paths["contrasts"].exists()
    log_text = paths["log"].read_text(encoding="utf-8")
    assert "gray" in log_text and "shuffle4" in log_text and "--allow-partial" in log_text

    out = tmp_path / "partial"
    assert analyze.main(["--rows", str(part), "--manifest", str(files["manifest"]), "--out", str(out),
                         "--allow-partial"]) == 0
    paths = analyze.output_paths(out, "fake_manifest_36")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["partial"] is True and summary["allow_partial"] is True
    assert summary["coverage"]["conditions_missing_entirely"] == ["gray", "blur_low", "blur_high", "shuffle4",
                                                                  "random_image"]
    ct = pd.read_csv(paths["contrasts"])
    assert set(ct["counterfactual"]) == {"no_image"} and ct["partial"].all()


def test_analyze_rq1_limit(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "lim"
    assert analyze.main(["--rows", str(files["rows"]), "--manifest", str(files["manifest"]), "--out", str(out),
                         "--limit", "12"]) == 0
    summary = json.loads(analyze.output_paths(out, "fake_manifest_36")["summary"].read_text(encoding="utf-8"))
    assert summary["coverage"]["n_expected_keys"] == 12 and summary["limit"] == 12 and not summary["partial"]
    assert summary["outcome_counts"][rq1.POOLED]["n"] == 12
    # the first 12 manifest keys are all adversarial: no mean of the 3 splits (null in JSON, '' in the CSV)
    assert all(r["estimate"] is None and r["ci_lo"] is None and r["n_adversarial"] == 12 and r["n_popular"] == 0
               for r in summary["pope_mean_of_splits"])


def test_analyze_rq1_rejects_small_n_boot(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        analyze.main(["--rows", str(files["rows"]), "--manifest", str(files["manifest"]), "--out",
                      str(tmp_path / "nb"), "--n-boot", "100"])


def test_analyze_resolution(resolution: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    canvas = pd.read_csv(files["rows"], dtype=str, keep_default_na=False)
    canvas = canvas[canvas["condition"] == "original"]
    native = canvas.iloc[:20].copy()
    yes_no = native.index[(native["gt_answer"] == "yes") & (native["pred_answer"] == "no")]
    native.loc[yes_no, "pred_answer"] = "yes"  # every FN becomes TP at native resolution
    npath = files["dir"] / "native" / "rows.csv"
    npath.parent.mkdir()
    native.to_csv(npath, index=False, lineterminator="\n")
    out = tmp_path / "res" / "resolution.json"
    assert resolution.main(["--native", str(npath), "--canvas", str(files["rows"]), "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert res["n"] == 20 and res["inputs"]["native"]["sha256"] == sha256_file(npath)
    assert res["mcnemar_yes"]["b"] == 0 and res["mcnemar_yes"]["c"] == len(yes_no) > 0
    assert res["recall"]["native"] == 1.0 and res["recall"]["diff_native_minus_canvas"] > 0
    assert "p_exact" in res["mcnemar_yes"] and out.with_suffix(".log").exists()

    gone = canvas[canvas["question_id"] != native.iloc[0]["question_id"]]
    gpath = files["dir"] / "canvas_missing.csv"
    gone.to_csv(gpath, index=False, lineterminator="\n")
    out2 = tmp_path / "res2"
    assert resolution.main(["--native", str(npath), "--canvas", str(gpath), "--out", str(out2)]) == 1
    assert not (out2 / "resolution.json").exists()
    assert f"{native.iloc[0]['split']}/{native.iloc[0]['question_id']}" in (out2 / "resolution.log").read_text(
        encoding="utf-8")
