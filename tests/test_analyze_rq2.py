"""scripts/analyze_rq2.py end to end on tiny synthetic RQ2 rows of two models in a tmp dir (no model, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from tests.test_rq2 import make_manifest, make_rows
from vlmhall import models, rq2
from vlmhall.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
QWEN_PROFILE = (0.0, 0.0, 2.0, 1.5, 0.0, 0.1, 0.0, 0.0)  # 8 layers: band 2-3 = relative depth [0.25, 0.5)
INTERNVL_OVERLAP = (0.0, 0.0, 1.8, 0.0, 0.0, 0.0)  # 6 layers: band 2 = [1/3, 1/2), overlaps qwen
INTERNVL_DISJOINT = (0.0, 0.0, 0.0, 0.0, 0.0, 1.8)  # band 5 = [5/6, 1), no overlap


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reject_constant(name: str) -> None:
    raise AssertionError(f"output is not strict JSON: {name}")  # NaN / Infinity must be written as null


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


@pytest.fixture(scope="module")
def analyze() -> ModuleType:
    return _load("analyze_rq2")


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    manifest = make_manifest()
    manifest["outcome_qwen"] = ""  # filled from the qwen rows below (as P2-3a does from RQ1)
    rows_q = make_rows(manifest, QWEN_PROFILE, models.model_id("qwen"))
    rows_i = make_rows(manifest, INTERNVL_OVERLAP, models.model_id("internvl"), seed=1)
    unmasked = rows_q[rows_q["condition"] == rq2.UNMASKED]
    oc = rq2.prepare(rows_q, manifest).questions["outcome"].tolist()
    assert len(unmasked) == len(oc)
    manifest["outcome_qwen"] = oc
    rq1 = unmasked.assign(condition="original")[["benchmark", "split", "question_id", "condition", "gt_answer",
                                                  "pred_answer", "model"]]
    return {"manifest": _write(manifest, tmp_path / "manifests" / "fake_rq2_36.csv"),
            "qwen": _write(rows_q, tmp_path / "in" / "qwen" / "rq2" / "rows.csv"),
            "internvl": _write(rows_i, tmp_path / "in" / "internvl" / "rq2" / "rows.csv"),
            "internvl_disjoint": _write(make_rows(manifest, INTERNVL_DISJOINT, models.model_id("internvl")),
                                        tmp_path / "in" / "internvl_d" / "rows.csv"),
            "qwen_rq1": _write(rq1, tmp_path / "in" / "qwen" / "rq1" / "rows.csv"),
            "none": tmp_path / "in" / "missing.csv"}


def _argv(files: dict[str, Path], out: Path, internvl: str = "internvl", *extra: str) -> list[str]:
    return ["--models", "qwen,internvl", "--manifest", str(files["manifest"]), "--out", str(out),
            "--rows", f"qwen={files['qwen']}", "--rows", f"internvl={files[internvl]}",
            "--rq1-rows", f"qwen={files['qwen_rq1']}", "--rq1-rows", f"internvl={files['none']}", *extra]


def test_constants_match_the_runner() -> None:
    run_rq2 = _load("run_rq2")
    assert rq2.UNMASKED == run_rq2.UNMASKED and rq2.KNOCKOUT_PREFIX == run_rq2.KNOCKOUT_PREFIX
    assert [rq2.knockout_condition(i) for i in range(12)] == run_rq2.rq2_conditions(12)[1:]
    assert set(rq2.REQUIRED_COLUMNS) <= set(run_rq2.ROW_COLUMNS)


def test_analyze_rq2_writes_all_outputs(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze.main(_argv(files, out)) == 0
    for name, runs, n_layers in (("qwen", [[2, 3]], 8), ("internvl", [[2, 2]], 6)):
        paths = analyze.model_output_paths(out, name)
        assert all(p.exists() for p in paths.values())
        assert paths["summary"] == out / name / "rq2" / "summary.json"
        s = _json(paths["summary"])
        assert s["model"] == name and s["model_id"] == models.model_id(name) and s["family"] == rq2.FAMILIES[name]
        assert s["partial"] is False and s["n_boot"] == 1000 and s["seed"] == 0 and s["n_layers"] == n_layers
        assert s["manifest"]["name"] == "fake_rq2_36" and s["manifest"]["sha256"] == sha256_file(files["manifest"])
        assert s["input"]["sha256"] == sha256_file(files[name])
        assert "analyze_rq2.py" in s["command"] and s["env"]["device"] == "cpu"
        assert s["band"]["runs"] == runs and s["band"]["group"] == "all"
        assert s["outcome_counts"] == {"n": 36, "TP": 12, "FP": 6, "TN": 12, "FN": 6, "correct": 24,
                                       "incorrect": 12}
        assert s["fp_count"] == 6
        assert s["interpretation"] == rq2.R2_5_STATEMENT and rq2.R2_5_STATEMENT in s["summary_text"]
        assert s["sign_convention"] == rq2.SIGN_CONVENTION and "drop = -mean(delta_logp_gt)" in s["sign_convention"]
        assert set(s["group_bands"]) == {"TP", "FP", "TN", "FN", "correct", "incorrect"}
        for kind, n_rows in (("knockout", n_layers * 7), ("attention", n_layers * 7), ("contrasts", n_layers * 4),
                             ("band", n_layers)):
            df = pd.read_csv(paths[kind])
            assert len(df) == n_rows and (df["model"] == name).all() and not df["partial"].any()
            assert "n_fp" in df.columns and ("n" in df.columns or {"n_a", "n_b"} <= set(df.columns))
        band = pd.read_csv(paths["band"])
        assert band.loc[band["in_band"], "layer"].tolist() == [lay for a, b in runs for lay in range(a, b + 1)]
    sq = _json(analyze.model_output_paths(out, "qwen")["summary"])
    chk = sq["outcome_crosscheck"]
    assert chk["rq1"]["n_compared"] == 36 and chk["rq1"]["n_disagree"] == 0
    assert chk["manifest"]["n_compared"] == 36 and chk["manifest"]["n_disagree"] == 0
    si = _json(analyze.model_output_paths(out, "internvl")["summary"])
    assert si["outcome_crosscheck"]["rq1"]["exists"] is False and si["outcome_crosscheck"]["manifest"] is None

    cross = _json(out / "rq2_cross_model.json")
    assert cross["models_analysed"] == ["qwen", "internvl"] and cross["partial"] is False
    cf = cross["cross_family"]
    assert cf["consistent"] is True and cf["rule"] == rq2.CROSS_FAMILY_RULE
    assert cf["overlap_regions"] == [{"relative_depth": [1 / 3, 0.5], "families": ["Qwen2.5-VL", "InternVL3"]}]
    assert cross["per_model"]["qwen"]["relative_runs"] == [[0.25, 0.5]]
    assert cross["per_model"]["internvl"]["n_fp"] == 6 and cross["per_model"]["qwen"]["n_questions"] == 36
    assert rq2.R2_5_STATEMENT in cross["summary_text"] and cross["interpretation"] == rq2.R2_5_STATEMENT
    assert cross["manifest"]["sha256"] == sha256_file(files["manifest"])
    assert (out / "rq2_cross_model.log").exists()


def test_disjoint_bands_are_not_consistent(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze.main(_argv(files, out, "internvl_disjoint")) == 0
    cf = _json(out / "rq2_cross_model.json")["cross_family"]
    assert cf["consistent"] is False and cf["overlap_regions"] == []
    assert _json(out / "internvl" / "rq2" / "summary.json")["band"]["runs"] == [[5, 5]]


def test_missing_rows_file(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze.main(_argv(files, out, "none")) == 1
    assert not (out / "rq2_cross_model.json").exists()
    assert analyze.main(_argv(files, out, "none", "--allow-partial")) == 0
    cross = _json(out / "rq2_cross_model.json")
    assert cross["models_analysed"] == ["qwen"] and cross["models_missing"][0]["model"] == "internvl"
    assert cross["partial"] is True and cross["cross_family"]["consistent"] is None
    assert "fewer than 2 families" in cross["cross_family"]["reason"]


def test_partial_rows(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    rows = pd.read_csv(files["qwen"], dtype=str, keep_default_na=False)
    rows = rows[~((rows["split"] == "popular") & (rows["question_id"] == "3") & (rows["condition"] == "knockout_L02"))]
    files = {**files, "qwen": _write(rows, tmp_path / "partial" / "rows.csv")}
    out = tmp_path / "out"
    assert analyze.main(_argv(files, out)) == 1
    assert analyze.main(_argv(files, out, "internvl", "--allow-partial")) == 0
    s = _json(out / "qwen" / "rq2" / "summary.json")
    assert s["partial"] is True and s["coverage"]["per_knockout_layer"]["knockout_L02"]["n_missing"] == 1
    kc = pd.read_csv(out / "qwen" / "rq2" / "rq2_knockout_by_layer.csv")
    assert kc["partial"].all()
    assert kc.loc[(kc["layer"] == 2) & (kc["group"] == "all"), "n"].item() == 35
    assert _json(out / "rq2_cross_model.json")["partial"] is True


def test_wrong_model_in_rows(analyze: ModuleType, files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    argv = _argv(files, out)
    argv[argv.index(f"internvl={files['internvl']}")] = f"internvl={files['qwen']}"
    assert analyze.main(argv) == 1


@pytest.mark.parametrize("extra", [
    ["--rows", "qwen"],
    ["--rows", "llava=x.csv"],
    ["--rows", "qwen=a.csv", "--rows", "qwen=b.csv"],
    ["--models", "qwen,gpt"],
    ["--n-boot", "100"],
    ["--limit", "0"],
])
def test_bad_arguments(analyze: ModuleType, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as e:
        analyze.parse_args(["--models", "qwen,internvl", *extra] if extra[0] != "--models" else extra)
    assert e.value.code == 2
