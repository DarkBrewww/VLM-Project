"""scripts/import_kaggle_results.py on synthetic Kaggle results zips in tmp_path (P1-10).

Each case builds a tiny manifest (tmp_path/manifests/<name>.csv), a rows.csv in the runner's format (ROW_COLUMNS /
METHOD_ROW_COLUMNS of scripts/run_pope.py or ROW_COLUMNS of scripts/run_rq2.py, a multi-line prompt_template field
as in the real files), a rows.meta.json with the keys the importer reads, and a rows.log, zipped like
kaggle/run_llava_rq1.sh does (no directory entries, kaggle_env.txt at the root). rq4 (VCD / PAI, R15 / R16) metas
carry the method_settings run_pope.py records for the method flags in kaggle/run_llava_rq4repro.sh, so the Kaggle
script and the importer cannot drift apart. The real-layout tests lay out the real pope_analysis_1500 (x 7 conditions,
like the R7 zip) and pope_full_9000 (x vcd, vcd_sample) manifests, read only, and dry-run them. bench (P3-3) cases use
fixture benchmark manifests (tests/fixtures/bench) and rows in scripts/run_bench.py's format
(vlmhall.bench.ROW_COLUMNS); the real chair_500 manifest is dry-run too. Nothing is written outside tmp_path; no
model, no GPU, no network.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import io
import json
import re
import shlex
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
RUN_SH_RQ4 = PROJECT_ROOT / "kaggle" / "run_llava_rq4repro.sh"
MANIFEST_OF = {"rq1": M.ANALYSIS_NAME, "rq2": M.RQ2_NAME, "rq4": M.FULL_NAME}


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


def rq4_rows(cli: ModuleType, manifest: pd.DataFrame, method: str, limit: int | None = None) -> list[dict[str, Any]]:
    """run_pope.py --method rows: every other question has no_logit = -inf because the method's plausibility set holds
    no "no" variant (no_plausible 0), as VCD / PAI scores do."""
    run_method = cli.RQ4_METHODS[method][0]
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for i, r in enumerate(sel.itertuples(index=False)):
        masked = i % 2 == 0
        for k, cond in enumerate(cli.rp.METHOD_CONDITIONS[run_method]):
            sampled = cond == "vcd_sample"
            out.append({
                "benchmark": r.benchmark, "question_id": r.question_id, "image_id": r.image_id, "split": r.split,
                "condition": cond, "question": r.question, "gt_answer": r.answer, "pred_answer": "yes",
                "yes_logit": "3.5", "no_logit": "-inf" if masked else "1.25", "p_yes": "1.0" if masked else "0.92",
                "correct": "1" if r.answer == "yes" else "0", "model": LLAVA_ID,
                "prompt_template": f"USER: <image>\n{r.question} ASSISTANT:", "dtype": "float16",
                "runtime_s": "1.2", "yes_no_mass": "0.97", "top_token": "Yes", "n_visual_tokens": "576",
                "greedy_text": repr("Yes") if k == 0 else "", "method": run_method, "yes_plausible": "1",
                "no_plausible": "0" if masked else "1", "two_way_fallback": "0",
                "generated_text": repr("Yes") if sampled else "", "n_new_tokens": "2" if sampled else "",
                "n_forwards": "4" if sampled else "2",
            })
    return out


def kaggle_rq4_flags() -> dict[str, list[str]]:
    """METHOD entry -> run_pope.py's method flags, read from kaggle/run_llava_rq4repro.sh (method_args)."""
    text = RUN_SH_RQ4.read_text(encoding="utf-8")
    return {m: shlex.split(f) for m, f in re.findall(r"^\s+(\w+)\) MARGS=\((.*)\);;$", text, re.MULTILINE)}


def run_pope_settings(cli: ModuleType, method: str, seed: int = 0) -> tuple[str, dict[str, Any]]:
    """(--method, method_settings) that run_pope.py records for the Kaggle script's flags of METHOD entry `method`."""
    rp = cli.rp
    args = rp.parse_args(["--model", "llava", "--manifest", M.FULL_NAME, "--seed", str(seed),
                          *kaggle_rq4_flags()[method]])
    return args.method, rp.method_settings(args.method, rp.method_params(args), args.seed)


def csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")  # as vlmhall.io.ResumableCSV
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def meta_dict(name: str, manifest_file: Path, experiment: str = "rq1", limit: int | None = None,
              rq4: tuple[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """`rq4`: (--method, method_settings) of a run_pope.py method run (rq4 only)."""
    meta: dict[str, Any] = {
        "script": {"rq1": "scripts/run_rq1.py", "rq2": "scripts/run_rq2.py", "rq4": "scripts/run_pope.py"}[experiment],
        "experiment": experiment if limit is None else f"{experiment}_limit{limit}",
        "model": "llava", "model_id": LLAVA_ID, "limit": limit,
        "manifest": {"name": name, "path": f"/tmp/vlmhall_kaggle/manifests/{name}.csv",
                     "sha256": sha256_file(manifest_file)},
        "counts": {"complete": True},
    }
    if experiment in ("rq1", "rq4"):
        meta["greedy_check"] = {"n": 10, "agree": 10, "passed": True, "rule": ">= 9/10 agree", "n_items": 10}
    else:
        meta["n_layers"] = N_LAYERS
    if experiment == "rq4":
        assert rq4 is not None
        meta.update({"method": rq4[0], "method_settings": rq4[1], "seed": 0, "image_mode": "letterbox"})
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
                 folder: str | None = None, limit: int | None = None, method: str | None = None,
                 run_as: str | None = None) -> None:
        """rq4: `method` is the importer's --method; `run_as` the METHOD entry whose Kaggle flags made the rows
        (default `method`)."""
        self.tmp = tmp_path
        self.experiment = experiment
        self.method = method
        self.name = MANIFEST_OF[experiment]
        self.manifest_dir = tmp_path / "manifests"
        self.manifest = tiny_manifest()
        manifest_file = write_manifest(self.manifest_dir, self.name, self.manifest)
        rq4 = None
        if experiment == "rq1":
            rows = rq1_rows(cli, self.manifest, limit)
        elif experiment == "rq2":
            rows = rq2_rows(cli, self.manifest)
        else:
            assert method is not None
            rows = rq4_rows(cli, self.manifest, run_as or method, limit)
            rq4 = run_pope_settings(cli, run_as or method)
        if mutate_rows is not None:
            mutate_rows(rows)
        meta = meta_dict(self.name, manifest_file, experiment, limit, rq4)
        if mutate_meta is not None:
            mutate_meta(meta)
        self.files = run_files(csv_bytes(rows, cli.ROW_COLUMNS[experiment]), meta)
        run_dir = cli.run_dir_name(experiment, limit, method)
        self.folder = folder or f"results/llava/{run_dir}"
        self.zip = make_zip(tmp_path / "results.zip", self.folder, self.files)
        self.out = tmp_path / "results"
        self.dest = self.out / "llava" / run_dir
        self.limit = limit

    def argv(self, *extra: str, source: list[str] | None = None) -> list[str]:
        argv = [*(source or ["--zip", str(self.zip)]), "--model", "llava", "--experiment", self.experiment,
                "--manifest", self.name, "--source-note", SOURCE_NOTE, "--out", str(self.out)]
        if self.method is not None:
            argv += ["--method", self.method]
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


# --------------------------------------------------------------------------- rq4: VCD / PAI (R15, R16)

def test_rq4_helpers(cli: ModuleType) -> None:
    assert cli.run_dir_name("rq4", None, "vcd") == "rq4/vcd"
    assert cli.run_dir_name("rq4", 1, "pai_always") == "rq4_limit1/pai_always"
    assert cli.expected_conditions("rq4", method="vcd") == ["vcd", "vcd_sample"]
    for method in ("pai", "pai_always"):
        assert cli.expected_conditions("rq4", method=method) == ["pai"]
    for bad in (None, "greedy", "pai_official"):
        with pytest.raises(ValueError, match="rq4 needs a method"):
            cli.expected_conditions("rq4", method=bad)
    assert cli.rq4_run_method("pai_always") == "pai" and cli.rq4_run_method("vcd") == "vcd"
    assert cli.expected_visual_tokens(576, "vcd_sample") == 576 and cli.expected_visual_tokens(576, "pai") == 576
    # the published settings; pai_always differs from pai in first_token only
    vcd, pai, always = (cli.expected_method_settings(m, 0) for m in ("vcd", "pai", "pai_always"))
    assert vcd == {"method": "vcd", **cli.vcd.POPE.settings(), "seed": 0} and vcd["alpha"] == 1.0
    assert pai == {"method": "pai", **cli.pai.POPE.settings()} and pai["first_token"] == "official"
    assert {k: v for k, v in always.items() if v != pai[k]} == {"first_token": "always"}
    assert cli.expected_method_settings("vcd", 7)["seed"] == 7


def test_find_run_files_one_folder_per_method(cli: ModuleType) -> None:
    names = [f"results/llava/rq4/{m}/{f}" for m in ("pai", "pai_always", "vcd") for f in cli.RUN_FILES]
    names += ["results_check/llava/rq4_limit1/pai/rows.csv", "kaggle_env.txt"]
    for m in ("pai", "pai_always", "vcd"):
        folder, members = cli.find_run_files(names, "llava", cli.run_dir_name("rq4", None, m))
        assert folder == f"results/llava/rq4/{m}"
        assert members == {f: f"results/llava/rq4/{m}/{f}" for f in cli.RUN_FILES}
    with pytest.raises(cli.ImportRefused, match="no llava/rq4/rows.csv"):  # rows sit one level below rq4/
        cli.find_run_files(names, "llava", "rq4")
    with pytest.raises(cli.ImportRefused, match="rows.meta.json"):
        cli.find_run_files(names, "llava", "rq4_limit1/pai")


@pytest.mark.parametrize("method", ["vcd", "pai", "pai_always"])
def test_valid_rq4_imports_into_its_method_folder(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture,
                                                 method: str) -> None:
    case = Case(cli, tmp_path, experiment="rq4", method=method, folder=f"kaggle/working/results/llava/rq4/{method}")
    assert case.run(cli) == 0
    n_cond = 2 if method == "vcd" else 1
    line = capsys.readouterr().out
    assert line.startswith(f"IMPORTED llava/rq4/{method} <- results.zip: {6 * n_cond} rows of {6 * n_cond} expected "
                           f"(6 questions x {n_cond} conditions)")
    assert "non-finite 0" in line and "greedy 10/10 PASS" in line
    assert case.dest == tmp_path / "results" / "llava" / "rq4" / method
    for name, data in case.files.items():
        assert (case.dest / name).read_bytes() == data
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert (rec["experiment"], rec["method"], rec["run_folder"]) == ("rq4", method, f"rq4/{method}")
    assert rec["manifest"]["name"] == M.FULL_NAME
    v = rec["validation"]
    assert v["method"] == method and v["rows"]["n_wrong_method"] == 0
    assert v["rows"]["n_masked_neg_inf"] == {"yes_logit": 0, "no_logit": 3 * n_cond}  # -inf = masked, not NaN
    assert v["meta"]["method"] == ("vcd" if method == "vcd" else "pai")
    assert v["meta"]["method_settings"] == cli.expected_method_settings(method, 0)


def test_rq4_limit_check_run(cli: ModuleType, tmp_path: Path) -> None:
    case = Case(cli, tmp_path, experiment="rq4", method="vcd", limit=1,
                folder="results_check/llava/rq4_limit1/vcd")
    assert case.run(cli) == 0
    assert case.dest == tmp_path / "results" / "llava" / "rq4_limit1" / "vcd"
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["validation"]["rows"]["n_rows"] == 2 and rec["limit"] == 1


def test_rq4_official_pai_rows_are_refused_as_pai_always(cli: ModuleType, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture) -> None:
    """The ablation folder must hold --pai-first-token always rows, and the official folder official rows."""
    for method, run_as in (("pai_always", "pai"), ("pai", "pai_always")):
        case = Case(cli, tmp_path / method, experiment="rq4", method=method, run_as=run_as)
        assert case.run(cli) == 1
        err = capsys.readouterr().err
        assert f"meta method_settings differ from the published {method} settings" in err and "first_token" in err
        assert f"REFUSED llava/rq4/{method}" in err
        assert not case.out.exists()


def _vcd_neg_inf_while_plausible(rows: list[dict[str, Any]]) -> None:
    rows[2]["yes_logit"] = "-inf"  # yes_plausible is 1: a -inf here is not the method's mask


def _vcd_neg_inf_in_fallback(rows: list[dict[str, Any]]) -> None:
    rows[0]["two_way_fallback"] = "1"  # a two-way fallback row takes both logits from the unmasked scores


def _vcd_nan_masked(rows: list[dict[str, Any]]) -> None:
    rows[0]["no_logit"] = "nan"  # NaN is never a masked score


def _vcd_plus_inf(rows: list[dict[str, Any]]) -> None:
    rows[0]["no_logit"] = "inf"


def _vcd_nan_p_yes(rows: list[dict[str, Any]]) -> None:
    rows[1]["p_yes"] = "nan"


def _vcd_drop_sample(rows: list[dict[str, Any]]) -> None:
    del rows[1]  # the first question's vcd_sample row


def _vcd_row_method(rows: list[dict[str, Any]]) -> None:
    rows[3]["method"] = "pai"


def _vcd_alpha(meta: dict[str, Any]) -> None:
    meta["method_settings"]["alpha"] = 0.5


def _vcd_greedy_method(meta: dict[str, Any]) -> None:
    meta["method"] = "greedy"


def _vcd_no_seed(meta: dict[str, Any]) -> None:
    del meta["seed"]


def _vcd_no_settings(meta: dict[str, Any]) -> None:
    meta["method_settings"] = None


@pytest.mark.parametrize(("mutate_rows", "mutate_meta", "message"), [
    (_vcd_neg_inf_while_plausible, None, "1 non-finite (NaN, inf, empty or not a number) yes_logit"),
    (_vcd_neg_inf_in_fallback, None, "1 non-finite (NaN, inf, empty or not a number) no_logit"),
    (_vcd_nan_masked, None, "1 non-finite (NaN, inf, empty or not a number) no_logit"),
    (_vcd_plus_inf, None, "1 non-finite (NaN, inf, empty or not a number) no_logit"),
    (_vcd_nan_p_yes, None, "non-finite (NaN, inf, empty or not a number) p_yes: pope/adversarial/100/vcd_sample"),
    (_vcd_drop_sample, None, "1 missing key(s): pope/adversarial/100/vcd_sample"),
    (_vcd_row_method, None, "1 row(s) whose method is not vcd: pope/adversarial/101/vcd_sample"),
    (None, _greedy_missing, "no greedy_check (H5; required for rq4)"),
    (None, _vcd_alpha, "meta method_settings differ from the published vcd settings: {'alpha'"),
    (None, _vcd_greedy_method, "meta method is 'greedy', not 'vcd' (--method vcd)"),
    (None, _vcd_no_seed, "meta seed is None, not an integer"),
    (None, _vcd_no_settings, "meta method_settings is None, not the vcd settings"),
    (None, _manifest_sha, "differs from the local manifests/pope_full_9000.csv"),
], ids=["neg_inf_plausible", "neg_inf_fallback", "nan_masked", "plus_inf", "nan_p_yes", "missing_sample",
        "row_method", "greedy_missing", "alpha", "meta_method", "seed", "settings_none", "manifest_sha"])
def test_rq4_validation_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture,
                                mutate_rows: Any, mutate_meta: Any, message: str) -> None:
    case = Case(cli, tmp_path, experiment="rq4", method="vcd", mutate_rows=mutate_rows, mutate_meta=mutate_meta)
    assert case.run(cli) == 1
    captured = capsys.readouterr()
    assert message in captured.err
    assert "REFUSED llava/rq4/vcd" in captured.err and captured.out == ""
    assert not case.out.exists()


def test_rq4_cli_args(cli: ModuleType) -> None:
    base = ["--zip", "x.zip", "--model", "llava", "--manifest", M.FULL_NAME, "--source-note", "n"]
    args = cli.parse_args([*base, "--experiment", "rq4", "--method", "pai_always"])
    assert (args.experiment, args.method, args.manifest) == ("rq4", "pai_always", M.FULL_NAME)
    assert cli.parse_args([*base, "--experiment", "rq1"]).method is None
    for bad in (["--experiment", "rq4"], ["--experiment", "rq4", "--method", "greedy"],
                ["--experiment", "rq1", "--method", "vcd"], ["--experiment", "rq2", "--method", "pai"]):
        with pytest.raises(SystemExit):
            cli.parse_args([*base, *bad])


def test_rq4_methods_match_the_kaggle_script(cli: ModuleType) -> None:
    """Every METHOD entry of run_llava_rq4repro.sh is an importer --method, and the settings run_pope.py records for
    its flags are the ones the importer requires."""
    flags = kaggle_rq4_flags()
    assert set(flags) == set(cli.RQ4_METHODS)
    for method in flags:
        run_method, settings = run_pope_settings(cli, method)
        assert run_method == cli.rq4_run_method(method)
        assert settings == cli.expected_method_settings(method, 0)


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


def test_real_layout_rq4_vcd_dry_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The real pope_full_9000 manifest (read only) x vcd, vcd_sample, zipped like run_llava_rq4repro.sh's
    results.zip."""
    manifest_file = M.manifest_path(M.FULL_NAME)
    rows = rq4_rows(cli, M.load_manifest(manifest_file), "vcd")
    meta = meta_dict(M.FULL_NAME, manifest_file, "rq4", rq4=run_pope_settings(cli, "vcd"))
    files = run_files(csv_bytes(rows, cli.ROW_COLUMNS["rq4"]), meta)
    zpath = make_zip(tmp_path / "results.zip", "results/llava/rq4/vcd", files)
    out = tmp_path / "results"
    argv = ["--zip", str(zpath), "--model", "llava", "--experiment", "rq4", "--method", "vcd", "--manifest",
            M.FULL_NAME, "--source-note", SOURCE_NOTE, "--out", str(out), "--dry-run"]
    assert cli.main(argv) == 0
    line = capsys.readouterr().out
    assert line.startswith("DRY RUN OK llava/rq4/vcd")
    assert "18000 rows of 18000 expected (9000 questions x 2 conditions)" in line
    assert not out.exists()


# --------------------------------------------------------------------------- bench: llava benchmark baselines (P3-3)

def bench_manifest(name: str) -> pd.DataFrame:
    """A fixture manifest of a benchmark: hallusionbench (yes/no; its non_image rows have no image) or chair_500
    (generative), built from tests/fixtures/bench by the real builders."""
    from tests.fixtures.bench.fake_hf import make_fake_hallusionbench
    from vlmhall.data import coco, hallusionbench, read_json

    if name == "hallusionbench":
        tables = {s: hallusionbench.source_table(make_fake_hallusionbench(s), s) for s in hallusionbench.HF_SPLITS}
        return hallusionbench.build_manifest(tables)
    captions = Path(__file__).resolve().parent / "fixtures" / "bench" / "coco" / "captions_val2014.json"
    return coco.build_chair(coco.val2014_images(read_json(captions)), set(), n=4, seed=0)


def bench_rows(cli: ModuleType, manifest: pd.DataFrame, name: str, limit: int | None = None) -> list[dict[str, Any]]:
    """scripts/run_bench.py greedy rows (vlmhall.bench.ROW_COLUMNS) for the first `limit` manifest rows."""
    kind = cli.BENCH.BENCHMARKS[name].kind
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for r in sel.itertuples(index=False):
        row = {c: "" for c in cli.ROW_COLUMNS["bench"]}
        image = r.image_id != ""
        row.update({"benchmark": r.benchmark, "split": r.split, "question_id": r.question_id, "method": "greedy",
                    "image_id": r.image_id, "kind": kind, "question": r.question, "gt_answer": r.answer,
                    "method_applied": "1", "n_forwards": "1", "runtime_s": "0.41", "model": LLAVA_ID,
                    "dtype": "float16", "n_visual_tokens": "576" if image else "0",
                    "prompt_template": ("USER: <image>\n" if image else "USER: ") + f"{r.question} ASSISTANT:"})
        if kind == "yesno":
            row.update({"pred_answer": "yes", "correct": str(int(r.answer == "yes")), "yes_logit": "1.5",
                        "no_logit": "0.25", "p_yes": "0.78", "yes_no_mass": "0.99", "top_token": "Yes"})
        else:
            row.update({"pred_answer": "A dog on a sofa,\nnext to a cat.", "n_new_tokens": "12",
                        "stopped_on_eos": "1", "max_new_tokens": "64", "n_forwards": "12", "runtime_s": "1.9"})
        out.append(row)
    return out


class BenchCase:
    """A tmp_path with a fixture benchmark manifest and a results.zip laid out like run_llava_bench.sh's."""

    def __init__(self, cli: ModuleType, tmp_path: Path, name: str, limit: int | None = None,
                 mutate_rows: Callable[[list[dict[str, Any]]], None] | None = None,
                 mutate_meta: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.name, self.limit = name, limit
        self.manifest_dir = tmp_path / "manifests"
        manifest = bench_manifest(name)
        self.n = len(manifest) if limit is None else min(limit, len(manifest))
        manifest_file = self.manifest_dir / f"{name}.csv"
        M.write_bytes_atomic(manifest_file, M.manifest_csv_bytes(manifest))
        rows = bench_rows(cli, M.load_manifest(manifest_file), name, limit)
        if mutate_rows is not None:
            mutate_rows(rows)
        meta: dict[str, Any] = {
            "script": "scripts/run_bench.py", "experiment": "bench", "benchmark": name, "model": "llava",
            "model_id": LLAVA_ID, "method": "greedy", "method_settings": None, "limit": limit,
            "manifest": {"name": name, "path": f"/tmp/vlmhall_kaggle_bench/manifests/{name}.csv",
                         "sha256": sha256_file(manifest_file)},
            "greedy_check": ({"n": 10, "agree": 10, "passed": True, "rule": ">= 9/10 agree"}
                             if cli.BENCH.BENCHMARKS[name].kind == "yesno" else None),
            "counts": {"complete": True}}
        if mutate_meta is not None:
            mutate_meta(meta)
        run_dir = cli.run_dir_name("bench", limit, name)
        self.folder = f"results/llava/{run_dir}"
        self.files = run_files(csv_bytes(rows, cli.ROW_COLUMNS["bench"]), meta)
        self.zip = make_zip(tmp_path / "results.zip", self.folder, self.files)
        self.out = tmp_path / "results"
        self.dest = self.out / "llava" / run_dir

    def run(self, cli: ModuleType, *extra: str) -> int:
        argv = ["--zip", str(self.zip), "--model", "llava", "--experiment", "bench", "--manifest", self.name,
                "--source-note", SOURCE_NOTE, "--out", str(self.out), *extra]
        if self.limit is not None:
            argv += ["--limit", str(self.limit)]
        return cli.main(argv, manifest_dir=self.manifest_dir)


def test_bench_helpers_and_cli(cli: ModuleType) -> None:
    assert cli.EXPERIMENTS == ("rq1", "rq2", "rq4", "bench")
    assert cli.BENCH_MANIFESTS == ("mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500",
                                   "vqav2_1000")
    assert cli.sub_dir("bench", None, "chair_500") == "chair_500" and cli.sub_dir("rq4", "vcd", "x") == "vcd"
    assert cli.sub_dir("rq1", None, M.ANALYSIS_NAME) is None
    assert cli.run_dir_name("bench", None, "chair_500") == "bench/chair_500"
    assert cli.run_dir_name("bench", 5, "mme_perception") == "bench_limit5/mme_perception"
    assert [cli.bench_greedy_required(n) for n in cli.BENCH_MANIFESTS] == [True, True, True, False, False, False]
    keys = cli.expected_bench_keys(bench_manifest("chair_500"), limit=2)
    assert [k[3] for k in keys] == ["greedy", "greedy"] and keys[0][0] == "chair"
    base = ["--zip", "x.zip", "--model", "llava", "--source-note", "n"]
    assert cli.parse_args([*base, "--experiment", "bench", "--manifest", "chair_500"]).experiment == "bench"
    for bad in (["--experiment", "bench", "--manifest", M.ANALYSIS_NAME],
                ["--experiment", "rq1", "--manifest", "chair_500"],
                ["--experiment", "bench", "--manifest", "chair_500", "--method", "vcd"]):
        with pytest.raises(SystemExit):
            cli.parse_args([*base, *bad])


@pytest.mark.parametrize("name", ["hallusionbench", "chair_500"])
def test_valid_bench_imports_into_its_benchmark_folder(cli: ModuleType, tmp_path: Path,
                                                       capsys: pytest.CaptureFixture, name: str) -> None:
    case = BenchCase(cli, tmp_path, name)
    assert case.run(cli) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith(f"IMPORTED llava/bench/{name} <- results.zip: {case.n} rows of {case.n} expected")
    assert ("greedy 10/10 PASS" in line) == (name == "hallusionbench")
    for f in cli.RUN_FILES:
        assert (case.dest / f).read_bytes() == case.files[f]  # byte for byte
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert rec["experiment"] == "bench" and rec["run_folder"] == f"bench/{name}"
    assert rec["validation"]["rows"]["kind"] == cli.BENCH.BENCHMARKS[name].kind
    assert rec["validation"]["meta"]["benchmark"] == name
    assert case.run(cli) == 1  # never overwrites


def test_bench_limit_check_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    case = BenchCase(cli, tmp_path, "hallusionbench", limit=3)
    assert case.run(cli, "--dry-run") == 0
    assert capsys.readouterr().out.startswith("DRY RUN OK llava/bench_limit3/hallusionbench <- results.zip: 3 rows "
                                              "of 3 expected")
    assert not case.dest.exists()


def _bench_text_only_tokens(rows: list[dict[str, Any]]) -> None:
    next(r for r in rows if r["image_id"] == "")["n_visual_tokens"] = "576"


def _bench_image_tokens(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_visual_tokens"] = "0"


def _bench_nan(rows: list[dict[str, Any]]) -> None:
    rows[1]["p_yes"] = "nan"


def _bench_method(rows: list[dict[str, Any]]) -> None:
    rows[0]["method"] = "vcd"


def _bench_kind(rows: list[dict[str, Any]]) -> None:
    rows[0]["kind"] = "generative"


def _bench_drop(rows: list[dict[str, Any]]) -> None:
    rows.pop()


def _bench_no_tokens(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_new_tokens"] = ""


def _bench_greedy_fail(meta: dict[str, Any]) -> None:
    meta["greedy_check"] = {"n": 10, "agree": 7, "passed": False}


def _bench_greedy_missing(meta: dict[str, Any]) -> None:
    meta["greedy_check"] = None


def _bench_meta_benchmark(meta: dict[str, Any]) -> None:
    meta["benchmark"] = "amber_disc"


def _bench_meta_method(meta: dict[str, Any]) -> None:
    meta["method"] = "pai"


@pytest.mark.parametrize(("name", "mutate_rows", "mutate_meta", "message"), [
    ("hallusionbench", _bench_text_only_tokens, None, "wrong n_visual_tokens"),
    ("hallusionbench", _bench_image_tokens, None, "wrong n_visual_tokens"),
    ("hallusionbench", _bench_nan, None, "non-finite"),
    ("hallusionbench", _bench_method, None, "missing key"),
    ("hallusionbench", _bench_kind, None, "kind is not yesno"),
    ("hallusionbench", _bench_drop, None, "missing key"),
    ("chair_500", _bench_no_tokens, None, "without an n_new_tokens"),
    ("hallusionbench", None, _bench_greedy_fail, "greedy check failed"),
    ("hallusionbench", None, _bench_greedy_missing, "no greedy_check"),
    ("hallusionbench", None, _bench_meta_benchmark, "meta benchmark"),
    ("chair_500", None, _bench_meta_method, "meta method"),
])
def test_bench_validation_refuses(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture, name: str,
                                  mutate_rows: Callable[[list[dict[str, Any]]], None] | None,
                                  mutate_meta: Callable[[dict[str, Any]], None] | None, message: str) -> None:
    case = BenchCase(cli, tmp_path, name, mutate_rows=mutate_rows, mutate_meta=mutate_meta)
    assert case.run(cli) == 1
    err = capsys.readouterr().err
    assert message in err and "REFUSED" in err
    assert not case.dest.exists() or not any(case.dest.iterdir())


def test_real_layout_bench_chair_500_dry_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The real chair_500 manifest (read only) x greedy, zipped like run_llava_bench.sh's results.zip."""
    manifest_file = M.manifest_path("chair_500")
    rows = bench_rows(cli, M.load_manifest(manifest_file), "chair_500")
    meta = {"script": "scripts/run_bench.py", "experiment": "bench", "benchmark": "chair_500", "model": "llava",
            "model_id": LLAVA_ID, "method": "greedy", "method_settings": None, "limit": None, "greedy_check": None,
            "manifest": {"name": "chair_500", "sha256": sha256_file(manifest_file)}}
    zpath = make_zip(tmp_path / "results.zip", "results/llava/bench/chair_500",
                     run_files(csv_bytes(rows, cli.ROW_COLUMNS["bench"]), meta))
    out = tmp_path / "results"
    argv = ["--zip", str(zpath), "--model", "llava", "--experiment", "bench", "--manifest", "chair_500",
            "--source-note", SOURCE_NOTE, "--out", str(out), "--dry-run"]
    assert cli.main(argv) == 0
    assert capsys.readouterr().out.startswith("DRY RUN OK llava/bench/chair_500 <- results.zip: 500 rows of 500")
    assert not out.exists()
