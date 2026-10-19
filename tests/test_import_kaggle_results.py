"""scripts/import_kaggle_results.py on synthetic Kaggle results zips in tmp_path (P1-10).

Each case builds a tiny manifest (tmp_path/manifests/<name>.csv), a rows.csv in the runner's format (ROW_COLUMNS of
scripts/run_pope.py or scripts/run_rq2.py, a multi-line prompt_template field as in the real files), a rows.meta.json
with the keys the importer reads, and a rows.log, zipped like kaggle/run_llava_rq1.sh does (no directory entries,
kaggle_env.txt at the root). The last test lays out the real pope_analysis_1500 manifest (read only) x 7 conditions
like the real R7 zip and dry-runs it. Nothing is written outside tmp_path; no model, no GPU, no network.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import io
import json
import sys
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from vlmhall import manifests as M
from vlmhall.io import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "import_kaggle_results.py"
LLAVA_ID = "llava-hf/llava-1.5-7b-hf"
SOURCE_NOTE = "test notebook, Version 1"
ENV_TXT = b"python 3.11 | Linux\nGPU 0: Tesla T4\n"
N_LAYERS = 3  # rq2 fixtures: rq2_unmasked + 3 knockout layers


@pytest.fixture(scope="module")
def cli() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("import_kaggle_results", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


# --------------------------------------------------------------------------- fixtures

def tiny_manifest(n_per_split: int = 2) -> pd.DataFrame:
    rows = []
    for s_i, split in enumerate(M.POPE_SPLITS):
        for j in range(n_per_split):
            qid = str(100 + j)  # question ids repeat across splits, as in POPE
            image_id = f"COCO_val2014_{s_i:06d}{j:06d}"
            question = f"Is there a thing{j} in the image?"
            rows.append({"benchmark": "pope", "split": split, "question_id": qid, "image_id": image_id,
                         "question": question, "answer": "yes" if j % 2 == 0 else "no",
                         "item_key": M.make_item_key(image_id, question), "row_index": str(s_i * 10 + j)})
    return pd.DataFrame(rows, columns=list(M.MANIFEST_COLUMNS))


def write_manifest(manifest_dir: Path, name: str, df: pd.DataFrame) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{name}.csv"
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    return path


def rq1_rows(cli: ModuleType, manifest: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for r in sel.itertuples(index=False):
        for k, cond in enumerate(cli.RQ1_CONDITIONS):
            image = cond != "no_image"
            out.append({
                "benchmark": r.benchmark, "question_id": r.question_id, "image_id": r.image_id, "split": r.split,
                "condition": cond, "question": r.question, "gt_answer": r.answer, "pred_answer": "yes",
                "yes_logit": f"{1.5 + k / 10}", "no_logit": "0.25", "p_yes": "0.75", "correct": "1",
                "model": LLAVA_ID,
                "prompt_template": f"USER: {'<image>' if image else ''}\n{r.question} ASSISTANT:",
                "dtype": "float16", "runtime_s": "0.46", "yes_no_mass": "0.99", "top_token": "Yes",
                "n_visual_tokens": "576" if image else "0", "greedy_text": repr("Yes") if k == 0 else "",
            })
    return out


def rq2_rows(cli: ModuleType, manifest: pd.DataFrame, n_layers: int = N_LAYERS) -> list[dict[str, Any]]:
    out = []
    for r in manifest.itertuples(index=False):
        for cond in cli.r2.rq2_conditions(n_layers):
            unmasked = cond == cli.r2.UNMASKED
            out.append({
                "benchmark": r.benchmark, "split": r.split, "question_id": r.question_id, "condition": cond,
                "image_id": r.image_id, "item_key": r.item_key,
                "layer": "" if unmasked else str(cli.r2.knockout_layer(cond)), "n_layers": str(n_layers),
                "question": r.question, "gt_answer": r.answer, "pred_answer": "yes", "yes_logit": "2.0",
                "no_logit": "1.0", "p_yes": "0.73", "correct": "1", "logp_gt": "-0.31",
                "delta_logp_gt": "" if unmasked else "-0.01",
                "attn_image_mass": json.dumps([0.1] * n_layers) if unmasked else "",
                "attn_text_mass": json.dumps([0.9] * n_layers) if unmasked else "",
                "n_visual_tokens": "576", "n_input_tokens": "600", "attn_implementation": "eager",
                "rq1_p_yes": "", "rq1_abs_diff_p_yes": "", "model": LLAVA_ID, "dtype": "float16",
                "runtime_s": "0.5", "yes_no_mass": "0.98", "top_token": "Yes",
            })
    return out


def csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")  # as vlmhall.io.ResumableCSV
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def meta_dict(name: str, manifest_file: Path, experiment: str = "rq1", limit: int | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "script": "scripts/run_rq1.py" if experiment == "rq1" else "scripts/run_rq2.py",
        "experiment": experiment if limit is None else f"{experiment}_limit{limit}",
        "model": "llava", "model_id": LLAVA_ID, "limit": limit,
        "manifest": {"name": name, "path": f"/tmp/vlmhall_kaggle/manifests/{name}.csv",
                     "sha256": sha256_file(manifest_file)},
        "counts": {"complete": True},
    }
    if experiment == "rq1":
        meta["greedy_check"] = {"n": 10, "agree": 10, "passed": True, "rule": ">= 9/10 agree", "n_items": 10}
    else:
        meta["n_layers"] = N_LAYERS
    return meta


def run_files(rows: bytes, meta: dict[str, Any]) -> dict[str, bytes]:
    log = b"2026-10-19 12:00:00 INFO vlmhall.run_pope: start\r\nrows: done\n"  # CRLF kept byte for byte
    return {"rows.csv": rows, "rows.meta.json": (json.dumps(meta, indent=2) + "\n").encode("utf-8"), "rows.log": log}


def make_zip(path: Path, folder: str, files: dict[str, bytes], env: bool = True) -> Path:
    """A zip laid out like kaggle/run_llava_rq1.sh's results.zip: <folder>/<file>, kaggle_env.txt at the root."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(f"{folder}/{name}", data)
        if env:
            z.writestr("kaggle_env.txt", ENV_TXT)
    return path


class Case:
    """A tmp_path with manifests/, a source zip, and the argv to import it into tmp_path/results."""

    def __init__(self, cli: ModuleType, tmp_path: Path, experiment: str = "rq1",
                 mutate_rows: Callable[[list[dict[str, Any]]], None] | None = None,
                 mutate_meta: Callable[[dict[str, Any]], None] | None = None,
                 folder: str | None = None, limit: int | None = None) -> None:
        self.tmp = tmp_path
        self.experiment = experiment
        self.name = M.ANALYSIS_NAME if experiment == "rq1" else M.RQ2_NAME
        self.manifest_dir = tmp_path / "manifests"
        self.manifest = tiny_manifest()
        manifest_file = write_manifest(self.manifest_dir, self.name, self.manifest)
        rows = rq1_rows(cli, self.manifest, limit) if experiment == "rq1" else rq2_rows(cli, self.manifest)
        if mutate_rows is not None:
            mutate_rows(rows)
        meta = meta_dict(self.name, manifest_file, experiment, limit)
        if mutate_meta is not None:
            mutate_meta(meta)
        self.files = run_files(csv_bytes(rows, cli.ROW_COLUMNS[experiment]), meta)
        run_dir = cli.run_dir_name(experiment, limit)
        self.folder = folder or f"results/llava/{run_dir}"
        self.zip = make_zip(tmp_path / "results.zip", self.folder, self.files)
        self.out = tmp_path / "results"
        self.dest = self.out / "llava" / run_dir
        self.limit = limit

    def argv(self, *extra: str, source: list[str] | None = None) -> list[str]:
        argv = [*(source or ["--zip", str(self.zip)]), "--model", "llava", "--experiment", self.experiment,
                "--manifest", self.name, "--source-note", SOURCE_NOTE, "--out", str(self.out)]
        if self.limit is not None:
            argv += ["--limit", str(self.limit)]
        return [*argv, *extra]

    def run(self, cli: ModuleType, *extra: str, source: list[str] | None = None) -> int:
        return cli.main(self.argv(*extra, source=source), manifest_dir=self.manifest_dir)


def assert_nothing_written(case: Case) -> None:
    assert not case.dest.exists() or not any(case.dest.iterdir())


# --------------------------------------------------------------------------- pure helpers

def test_find_run_files_any_leading_path(cli: ModuleType) -> None:
    for prefix in ("results/", "kaggle/working/results/", ""):
        names = [f"{prefix}llava/rq1/{f}" for f in cli.RUN_FILES] + ["kaggle_env.txt", f"{prefix}llava/rq2/rows.csv"]
        folder, members = cli.find_run_files(names, "llava", "rq1")
        assert folder == f"{prefix}llava/rq1"
        assert members == {f: f"{prefix}llava/rq1/{f}" for f in cli.RUN_FILES}
    names = [f"results\\llava\\rq1\\{f}" for f in cli.RUN_FILES]  # Windows separators
    assert cli.find_run_files(names, "llava", "rq1")[0] == "results/llava/rq1"


def test_find_run_files_refusals(cli: ModuleType) -> None:
    with pytest.raises(cli.ImportRefused, match="no llava/rq1/rows.csv"):
        cli.find_run_files(["results/llava/rq1_limit5/rows.csv", "results/qwen/rq1/rows.csv"], "llava", "rq1")
    with pytest.raises(cli.ImportRefused, match="several"):
        cli.find_run_files([f"{p}/llava/rq1/{f}" for p in ("a", "b") for f in cli.RUN_FILES], "llava", "rq1")
    with pytest.raises(cli.ImportRefused, match="rows.log"):
        cli.find_run_files(["results/llava/rq1/rows.csv", "results/llava/rq1/rows.meta.json"], "llava", "rq1")


def test_expected_conditions_and_keys(cli: ModuleType) -> None:
    assert cli.expected_conditions("rq1") == ["original", "gray", "blur_low", "blur_high", "shuffle4",
                                              "random_image", "no_image"]
    assert cli.expected_conditions("rq2", 3) == ["rq2_unmasked", "knockout_L00", "knockout_L01", "knockout_L02"]
    keys = cli.expected_keys(tiny_manifest(), ["original", "no_image"], limit=3)
    assert keys == [("pope", "adversarial", "100", "original"), ("pope", "adversarial", "100", "no_image"),
                    ("pope", "adversarial", "101", "original"), ("pope", "adversarial", "101", "no_image"),
                    ("pope", "popular", "100", "original"), ("pope", "popular", "100", "no_image")]
    assert cli.expected_visual_tokens(576, "no_image") == 0
    assert cli.expected_visual_tokens(576, "knockout_L05") == 576
    assert cli.run_dir_name("rq1", None) == "rq1" and cli.run_dir_name("rq2", 5) == "rq2_limit5"


# --------------------------------------------------------------------------- valid imports

def test_valid_rq1_zip_imports_byte_exact(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path, folder="kaggle/working/results/llava/rq1")
    assert case.run(cli) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("IMPORTED llava/rq1 <- results.zip: 42 rows of 42 expected")
    assert "greedy 10/10 PASS" in out[0]
    assert sorted(p.name for p in case.dest.iterdir()) == ["import.json", "rows.csv", "rows.log", "rows.meta.json"]
    for name, data in case.files.items():
        assert (case.dest / name).read_bytes() == data
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["source"]["kind"] == "zip" and rec["source"]["name"] == "results.zip"
    assert rec["source"]["sha256"] == sha256_file(case.zip)
    assert rec["source"]["run_folder_in_source"] == "kaggle/working/results/llava/rq1"
    assert rec["source_note"] == SOURCE_NOTE
    for name, data in case.files.items():
        assert rec["files"][name]["sha256"] == sha256_file(case.dest / name) == cli.sha256_bytes(data)
        assert rec["files"][name]["bytes"] == len(data) and rec["files"][name]["verified"] is True
    v = rec["validation"]
    assert v["passed"] is True and v["rows"]["n_rows"] == 42 and v["rows"]["n_missing_keys"] == 0
    assert v["meta"]["greedy_check"]["passed"] is True
    assert rec["manifest"]["sha256"] == sha256_file(case.manifest_dir / f"{M.ANALYSIS_NAME}.csv")
    assert rec["command"].startswith("scripts/import_kaggle_results.py --zip")
    for k in ("git_commit", "git_dirty", "git_dirty_paths", "started_at_utc", "imported_at_utc", "env"):
        assert k in rec
    assert not list(case.dest.glob(f"*{cli.TMP_SUFFIX}"))


def test_valid_rq1_dir_source(cli: ModuleType, tmp_path: Path) -> None:
    case = Case(cli, tmp_path)
    unzipped = tmp_path / "unzipped"
    with zipfile.ZipFile(case.zip) as z:
        z.extractall(unzipped)
    assert case.run(cli, source=["--dir", str(unzipped)]) == 0
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["source"]["kind"] == "dir" and rec["source"]["sha256"] is None
    assert (case.dest / "rows.csv").read_bytes() == case.files["rows.csv"]


def test_dry_run_writes_nothing(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path)
    assert case.run(cli, "--dry-run") == 0
    assert capsys.readouterr().out.startswith("DRY RUN OK llava/rq1")
    assert not case.out.exists()


def test_limit_check_run(cli: ModuleType, tmp_path: Path) -> None:
    case = Case(cli, tmp_path, folder="results_check/llava/rq1_limit2", limit=2)
    assert case.run(cli) == 0
    assert case.dest.name == "rq1_limit2"
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["validation"]["rows"]["n_rows"] == 14 and rec["limit"] == 2


def test_valid_rq2_without_greedy_check(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path, experiment="rq2")
    assert case.run(cli) == 0
    line = capsys.readouterr().out
    assert "24 rows of 24 expected (6 questions x 4 conditions)" in line and "greedy n/a" in line
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["validation"]["meta"]["n_layers"] == N_LAYERS and rec["validation"]["meta"]["greedy_check"] is None


# --------------------------------------------------------------------------- refusals

def _drop_one(rows: list[dict[str, Any]]) -> None:
    del rows[3]


def _nan_p_yes(rows: list[dict[str, Any]]) -> None:
    rows[5]["p_yes"] = "nan"


def _inf_yes_logit(rows: list[dict[str, Any]]) -> None:
    rows[0]["yes_logit"] = "inf"


def _empty_no_logit(rows: list[dict[str, Any]]) -> None:
    rows[1]["no_logit"] = ""


def _duplicate(rows: list[dict[str, Any]]) -> None:
    rows.append(copy.deepcopy(rows[2]))


def _image_tokens_575(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_visual_tokens"] = "575"


def _no_image_tokens_576(rows: list[dict[str, Any]]) -> None:
    rows[6]["n_visual_tokens"] = "576"  # rows[6] is the first question's no_image row


def _extra_key(rows: list[dict[str, Any]]) -> None:
    extra = copy.deepcopy(rows[0])
    extra["question_id"] = "999"
    rows.append(extra)


def _wrong_row_model(rows: list[dict[str, Any]]) -> None:
    rows[4]["model"] = "Qwen/Qwen2.5-VL-3B-Instruct"


def _greedy_fail(meta: dict[str, Any]) -> None:
    meta["greedy_check"].update({"agree": 8, "passed": False})


def _greedy_missing(meta: dict[str, Any]) -> None:
    del meta["greedy_check"]


def _model_id(meta: dict[str, Any]) -> None:
    meta["model_id"] = "llava-hf/llava-1.5-13b-hf"


def _manifest_sha(meta: dict[str, Any]) -> None:
    meta["manifest"]["sha256"] = "0" * 64


def _limit(meta: dict[str, Any]) -> None:
    meta["limit"] = 5


@pytest.mark.parametrize(("mutate_rows", "mutate_meta", "message"), [
    (_drop_one, None, "1 missing key(s): pope/adversarial/100/blur_high"),
    (_nan_p_yes, None, "non-finite (NaN, inf, empty or not a number) p_yes"),
    (_inf_yes_logit, None, "non-finite (NaN, inf, empty or not a number) yes_logit"),
    (_empty_no_logit, None, "non-finite (NaN, inf, empty or not a number) no_logit"),
    (_duplicate, None, "1 duplicate key(s): pope/adversarial/100/blur_low"),
    (_image_tokens_575, None, "wrong n_visual_tokens: pope/adversarial/100/original='575' (expected 576)"),
    (_no_image_tokens_576, None, "pope/adversarial/100/no_image='576' (expected 0)"),
    (_extra_key, None, "1 extra key(s)"),
    (_wrong_row_model, None, "model is not llava-hf/llava-1.5-7b-hf"),
    (None, _greedy_fail, "greedy check failed: 8/10 agree"),
    (None, _greedy_missing, "no greedy_check"),
    (None, _model_id, "meta model_id is 'llava-hf/llava-1.5-13b-hf'"),
    (None, _manifest_sha, "differs from the local manifests/pope_analysis_1500.csv"),
    (None, _limit, "meta limit is 5, not None"),
], ids=["missing_key", "nan_p_yes", "inf_yes_logit", "empty_no_logit", "duplicate", "image_tokens",
        "no_image_tokens", "extra_key", "row_model", "greedy_fail", "greedy_missing", "model_id", "manifest_sha",
        "limit"])
def test_rq1_validation_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture,
                                mutate_rows: Any, mutate_meta: Any, message: str) -> None:
    case = Case(cli, tmp_path, mutate_rows=mutate_rows, mutate_meta=mutate_meta)
    assert case.run(cli) == 1
    captured = capsys.readouterr()
    assert message in captured.err
    assert "REFUSED llava/rq1" in captured.err and captured.out == ""
    assert not case.out.exists()


def test_torn_last_row_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path)
    torn = case.files["rows.csv"].rstrip(b"\n").rsplit(b",", 3)[0]  # the last record cut mid-row
    make_zip(case.zip, case.folder, {**case.files, "rows.csv": torn})
    assert case.run(cli) == 1
    err = capsys.readouterr().err
    assert "torn or malformed record" in err and "1 missing key(s)" in err
    assert not case.out.exists()


def test_rq2_missing_knockout_and_bad_n_layers(cli: ModuleType, tmp_path: Path,
                                                capsys: pytest.CaptureFixture) -> None:
    def drop_l02(rows: list[dict[str, Any]]) -> None:
        rows[:] = [r for r in rows if not (r["split"] == "random" and r["condition"] == "knockout_L02")]
        rows[0]["n_layers"] = "4"

    case = Case(cli, tmp_path, experiment="rq2", mutate_rows=drop_l02)
    assert case.run(cli) == 1
    err = capsys.readouterr().err
    assert "2 missing key(s): pope/random/100/knockout_L02, pope/random/101/knockout_L02" in err
    assert "1 row(s) whose n_layers is not 3" in err
    assert not case.out.exists()


def test_rq2_meta_without_n_layers_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path, experiment="rq2", mutate_meta=lambda m: m.pop("n_layers"))
    assert case.run(cli) == 1
    assert "meta n_layers is None" in capsys.readouterr().err


@pytest.mark.parametrize("existing", ["rows.csv", "rows.log", "import.json"])
def test_destination_exists_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture,
                                    existing: str) -> None:
    case = Case(cli, tmp_path)
    case.dest.mkdir(parents=True)
    (case.dest / existing).write_bytes(b"earlier output\n")
    assert case.run(cli) == 1
    err = capsys.readouterr().err
    assert "destination already has" in err and f"llava/rq1/{existing}" in err and "never overwrites" in err
    assert (case.dest / existing).read_bytes() == b"earlier output\n"
    assert sorted(p.name for p in case.dest.iterdir()) == [existing]
    assert case.run(cli, "--dry-run") == 1  # a dry run refuses too


def test_missing_source_and_manifest_refuse(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path)
    assert case.run(cli, source=["--zip", str(tmp_path / "nope.zip")]) == 1
    assert "no such file" in capsys.readouterr().err
    (tmp_path / "not_a.zip").write_bytes(b"not a zip")
    assert case.run(cli, source=["--zip", str(tmp_path / "not_a.zip")]) == 1
    assert "not a zip archive" in capsys.readouterr().err
    rq2 = Case(cli, tmp_path / "rq2", experiment="rq2")
    (rq2.manifest_dir / f"{M.RQ2_NAME}.csv").unlink()  # pope_rq2_300 not frozen yet
    assert rq2.run(cli) == 1
    err = capsys.readouterr().err
    assert f"manifest {(rq2.manifest_dir / M.RQ2_NAME).as_posix()}.csv not found" in err
    assert_nothing_written(case)
    assert_nothing_written(rq2)


def test_copy_failure_leaves_nothing(cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture) -> None:
    case = Case(cli, tmp_path)
    real = cli.sha256_file

    def flaky(path: Any) -> str:  # rows.log (the last file renamed) fails its post-rename check
        return "bad" if Path(path).name == "rows.log" else real(path)

    monkeypatch.setattr(cli, "sha256_file", flaky)
    assert case.run(cli) == 1
    assert "copy check failed for rows.log" in capsys.readouterr().err
    assert_nothing_written(case)


def test_import_json_failure_leaves_nothing(cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = Case(cli, tmp_path)

    def fail(path: Path, obj: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "write_json_new", fail)
    assert case.run(cli) == 1
    assert_nothing_written(case)


def test_cli_args(cli: ModuleType) -> None:
    base = ["--zip", "x.zip", "--model", "llava", "--experiment", "rq1", "--manifest", "pope_analysis_1500",
            "--source-note", "n"]
    assert cli.parse_args(base).out == "results"
    for bad in (["--limit", "0"], ["--model", "qwen"], ["--experiment", "rq3"], ["--dir", "d"]):
        with pytest.raises(SystemExit):
            cli.parse_args([*base, *bad])
    with pytest.raises(SystemExit):
        cli.parse_args(base[:-2])  # --source-note is required


# --------------------------------------------------------------------------- real-layout dry run

def test_real_layout_dry_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The real pope_analysis_1500 manifest (read only) x 7 conditions, zipped like the R7 results.zip."""
    manifest_file = M.manifest_path(M.ANALYSIS_NAME)
    manifest = M.load_manifest(manifest_file)
    rows = rq1_rows(cli, manifest)
    files = run_files(csv_bytes(rows, cli.ROW_COLUMNS["rq1"]), meta_dict(M.ANALYSIS_NAME, manifest_file))
    zpath = make_zip(tmp_path / "results.zip", "results/llava/rq1", files)
    out = tmp_path / "results"
    argv = ["--zip", str(zpath), "--model", "llava", "--experiment", "rq1", "--manifest", M.ANALYSIS_NAME,
            "--source-note", SOURCE_NOTE, "--out", str(out), "--dry-run"]
    assert cli.main(argv) == 0
    line = capsys.readouterr().out
    assert "10500 rows of 10500 expected (1500 questions x 7 conditions)" in line
    assert not out.exists()
