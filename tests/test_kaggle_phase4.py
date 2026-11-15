"""P4-3 (run R20): the phase4 Kaggle bundle (scripts/make_kaggle_bundle.py --job phase4), kaggle/run_llava_phase4.sh
(JOB=greedy9000 | bench_vcd | bench_pai | features) and the Phase 4 imports of scripts/import_kaggle_results.py
(rq4/greedy, bench/<benchmark>_<method>, rq3_features/<manifest>).

Builder logic on synthetic trees in tmp_path; the real project tree (read only) for the contents check. The run
script is checked as text and, where a usable bash exists (Git Bash on Windows, bash on Linux), through its DRY_RUN
mode: the planned commands parse with the bundled CLIs, write exactly the folders the importer reads, and LIMIT runs
stay below results_check/. Import dry runs and imports use tiny fixture manifests and rows in each runner's format,
zipped like the script's results.zip, plus refusals (missing rows, NaN, wrong benchmark, wrong settings). Nothing is
written outside tmp_path; no model, no GPU, no network.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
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
BUILDER = PROJECT_ROOT / "scripts" / "make_kaggle_bundle.py"
IMPORTER = PROJECT_ROOT / "scripts" / "import_kaggle_results.py"
RUN_SH = PROJECT_ROOT / "kaggle" / "run_llava_phase4.sh"
RUN_SH_RQ1 = PROJECT_ROOT / "kaggle" / "run_llava_rq1.sh"
BENCH_NAMES = ("mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500", "vqav2_1000")
PHASE4_NAMES = ("pope_full_9000", "pope_analysis_1500", *BENCH_NAMES)
P41_CODE = ("vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py", "vlmhall/decoding/pai.py", "vlmhall/bench.py",
            "scripts/run_bench.py")
P42_CODE = ("vlmhall/rq3_features.py", "scripts/run_rq3_features.py")
KAGGLE_FILES = ("kaggle/README.md", "kaggle/run_llava_phase4.sh", "kaggle/requirements-kaggle.txt")
LLAVA_ID = "llava-hf/llava-1.5-7b-hf"
SOURCE_NOTE = "test notebook, Version 1"
ENV_TXT = b"python 3.11 | Linux\nGPU 0: Tesla T4\n"
N_LAYERS = 3  # rq3_features fixtures
# JOB -> (importer --experiment, --method, the runs in order)
JOBS: dict[str, tuple[str, str | None, tuple[str, ...]]] = {
    "greedy9000": ("rq4", "greedy", ("pope_full_9000",)),
    "bench_vcd": ("bench", "vcd", BENCH_NAMES),
    "bench_pai": ("bench", "pai", BENCH_NAMES),
    "features": ("rq3_features", None, ("pope_analysis_1500", "amber_disc")),
}
RUN_ENV_KEYS = ("JOB", "LIMIT", "BENCHMARK", "AMBER_IMAGES", "RESUME_FROM", "MAX_HOURS", "MIN_FREE_GB", "DRY_RUN",
                "WORK", "TMPDIR", "VLMHALL_DATA_CACHE")
QUANT = re.compile(r"bitsandbytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq", re.IGNORECASE)


def load_script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mk() -> Iterator[ModuleType]:
    try:
        yield load_script(BUILDER, "make_kaggle_bundle_p4")
    finally:
        sys.modules.pop("make_kaggle_bundle_p4", None)


@pytest.fixture(scope="module")
def cli() -> Iterator[ModuleType]:
    try:
        yield load_script(IMPORTER, "import_kaggle_results_p4")
    finally:
        sys.modules.pop("import_kaggle_results_p4", None)


@pytest.fixture(scope="module")
def runners() -> Iterator[dict[str, ModuleType]]:
    """The bundled run scripts (run_pope, run_bench, run_rq3_features), for parsing the planned commands."""
    names = {"pope": "run_pope_p4_check", "bench": "run_bench_p4_check", "rq3": "run_rq3_features_p4_check"}
    try:
        yield {"pope": load_script(PROJECT_ROOT / "scripts" / "run_pope.py", names["pope"]),
               "bench": load_script(PROJECT_ROOT / "scripts" / "run_bench.py", names["bench"]),
               "rq3": load_script(PROJECT_ROOT / "scripts" / "run_rq3_features.py", names["rq3"])}
    finally:
        for n in names.values():
            sys.modules.pop(n, None)


def write(root: Path, rel: str, data: bytes | str = b"x\n") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return p


# --------------------------------------------------------------------------- the bundle

@pytest.fixture()
def p4_tree(tmp_path: Path, mk: ModuleType) -> Path:
    """A tiny project tree: the phase4 bundle's files plus things that must stay out."""
    root = tmp_path / "proj"
    for rel in (*mk.PHASE4_JOB.required_code, "scripts/make_kaggle_bundle.py", "vlmhall/conditions.py"):
        write(root, rel, f"# {rel}\n")
    for name in PHASE4_NAMES:
        write(root, f"manifests/{name}.csv", f"benchmark,split,question_id\r\n{name},s,1\r\n")  # bytes kept as is
        write(root, f"manifests/{name}.meta.json", "{}\n")
    for rel in ("kaggle/README.md", "kaggle/requirements-kaggle.txt"):
        write(root, rel, f"# {rel}\n")
    write(root, "kaggle/run_llava_phase4.sh", b"#!/usr/bin/env bash\r\nset -e\r\necho p4\r\n")  # CRLF on purpose
    for rel in ("kaggle/run_llava_rq1.sh", "kaggle/run_llava_bench.sh", "manifests/pope_rq2_300.csv",
                "manifests/pope_tune_500.csv", "vlmhall/__pycache__/bench.cpython-312.pyc", "scripts/notes.txt",
                "tests/test_kaggle_phase4.py", "results/llava/rq4/greedy/rows.csv", "checks/p4_1/rows.csv",
                "docs/SPEC.md", "dist/kaggle_llava_bench.zip", "external/README.md"):
        write(root, rel)
    return root


def expected_entries(mk: ModuleType) -> list[str]:
    code = {*mk.PHASE4_JOB.required_code, "scripts/make_kaggle_bundle.py", "vlmhall/conditions.py"}
    manifests = [f"manifests/{n}{ext}" for n in PHASE4_NAMES for ext in (".csv", ".meta.json")]
    return sorted([*code, *KAGGLE_FILES, *manifests])


def test_job_phase4_holds_its_manifests_script_and_the_p4_1_p4_2_code(mk: ModuleType) -> None:
    from vlmhall import bench as B

    job = mk.JOBS["phase4"]
    assert job is mk.PHASE4_JOB and job.name == "phase4" and job.not_frozen_hint is None  # all frozen
    assert job.manifest_names == PHASE4_NAMES and job.run_manifest == "manifests/pope_full_9000.csv"
    assert tuple(job.manifest_names[2:]) == tuple(B.BENCHMARKS)  # the six benchmarks, in vlmhall.bench's order
    assert job.kaggle_files == KAGGLE_FILES and job.default_out == "dist/kaggle_llava_phase4.zip"
    assert {*P41_CODE, *P42_CODE, "scripts/run_pope.py", "vlmhall/models.py", "vlmhall/attention.py",
            "vlmhall/data/pope.py", "vlmhall/data/amber.py"} <= set(job.required_code)
    assert mk.parse_args(["--job", "phase4"]).out == "dist/kaggle_llava_phase4.zip"
    for ok in ("manifests/pope_full_9000.csv", "manifests/pope_analysis_1500.meta.json", "manifests/amber_disc.csv",
               "kaggle/run_llava_phase4.sh", "vlmhall/rq3_features.py", "scripts/run_rq3_features.py"):
        assert mk.is_bundled(ok, job), ok
    for bad in ("manifests/pope_rq2_300.csv", "manifests/pope_tune_500.csv", "kaggle/run_llava_bench.sh",
                "kaggle/run_llava_rq4repro.sh", "results/llava/rq4/greedy/rows.csv", "tests/test_kaggle_phase4.py",
                "external/README.md", "vlmhall/__pycache__/x.py"):
        assert not mk.is_bundled(bad, job), bad
    for other in ("rq1", "rq2", "rq4repro", "bench"):  # the other bundles stay as they were
        assert not mk.is_bundled("kaggle/run_llava_phase4.sh", mk.JOBS[other]), other
    assert mk.JOBS["bench"] is mk.BENCH_JOB and mk.JOBS["rq4repro"] is mk.RQ4REPRO_JOB


def test_select_files_phase4_keeps_only_its_files(mk: ModuleType, p4_tree: Path) -> None:
    entries = mk.select_files(p4_tree, mk.JOBS["phase4"])
    assert [e.arcname for e in entries] == expected_entries(mk)
    assert all(e.path == p4_tree / e.arcname for e in entries)


@pytest.mark.parametrize("missing", [*P41_CODE, *P42_CODE, "kaggle/run_llava_phase4.sh", "manifests/pope_full_9000.csv",
                                     "manifests/pope_analysis_1500.meta.json", "manifests/amber_disc.csv"])
def test_select_files_phase4_requires_every_listed_file(mk: ModuleType, p4_tree: Path, missing: str) -> None:
    (p4_tree / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        mk.select_files(p4_tree, mk.JOBS["phase4"])


def test_main_phase4_writes_a_deterministic_bundle(mk: ModuleType, p4_tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "dist" / "kaggle_llava_phase4.zip"
    assert mk.main(["--job", "phase4", "--out", str(out)], root=p4_tree) == 0
    want = expected_entries(mk)
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == want
        assert z.read("kaggle/run_llava_phase4.sh") == b"#!/usr/bin/env bash\nset -e\necho p4\n"  # LF
        for n in PHASE4_NAMES:  # byte exact: the manifests keep their sha256
            assert z.read(f"manifests/{n}.csv") == (p4_tree / "manifests" / f"{n}.csv").read_bytes()
        assert {i.filename: i.external_attr >> 16 for i in z.infolist()}["kaggle/run_llava_phase4.sh"] == 0o755
        assert z.comment.decode("utf-8").startswith("scripts/make_kaggle_bundle.py; git_commit=")
    meta = json.loads(out.with_name("kaggle_llava_phase4.meta.json").read_text(encoding="utf-8"))
    assert meta["job"] == "phase4" and meta["complete"] is True and meta["n_files"] == len(want) == len(meta["files"])
    assert meta["manifest"]["name"] == "pope_full_9000" and meta["zip_sha256"] == mk.sha256_path(out)
    assert {r["arcname"] for r in meta["files"]} >= {f"manifests/{n}.csv" for n in PHASE4_NAMES}  # every sha256
    mk.check_bundle(out, 50e6, want, mk.JOBS["phase4"])
    with pytest.raises(ValueError, match="outside the bundle list"):  # a phase4 zip is not a bench bundle
        mk.check_bundle(out, 50e6, job=mk.JOBS["bench"])
    again = tmp_path / "again" / "kaggle_llava_phase4.zip"
    assert mk.main(["--job", "phase4", "--out", str(again)], root=p4_tree) == 0
    assert again.read_bytes() == out.read_bytes()  # same sources -> same zip
    # an --out named like another job's bundle is refused both ways, and nothing is written
    for other in ("kaggle_llava_bench.zip", "kaggle_llava_rq4repro.zip", "kaggle_llava_rq1.zip"):
        assert mk.main(["--job", "phase4", "--out", str(tmp_path / "d1" / other)], root=p4_tree) == 1
    assert not (tmp_path / "d1").exists()
    assert mk.main(["--job", "bench", "--out", str(tmp_path / "d2" / "kaggle_llava_phase4.zip")], root=p4_tree) == 1
    assert not (tmp_path / "d2").exists()


def test_crlf_checkout_of_the_real_run_script_zips_as_lf(mk: ModuleType, p4_tree: Path, tmp_path: Path) -> None:
    lf = RUN_SH.read_bytes()
    assert b"\r" not in lf  # LF only in the working copy too (.gitattributes *.sh eol=lf)
    write(p4_tree, "kaggle/run_llava_phase4.sh", lf.replace(b"\n", b"\r\n"))  # a core.autocrlf=true checkout
    out = tmp_path / "dist" / "kaggle_llava_phase4.zip"
    assert mk.main(["--job", "phase4", "--out", str(out)], root=p4_tree) == 0
    with zipfile.ZipFile(out) as z:
        assert z.read("kaggle/run_llava_phase4.sh") == lf


def test_real_phase4_bundle_has_only_its_files_and_the_p4_1_p4_2_code(mk: ModuleType, tmp_path: Path) -> None:
    job = mk.JOBS["phase4"]
    out = tmp_path / "kaggle_llava_phase4.zip"
    entries = mk.select_files(PROJECT_ROOT, job)
    mk.write_bundle(entries, out, job=job)
    info = mk.check_bundle(out, 50e6, [e.arcname for e in entries], job)
    assert info["zip_bytes"] < 50e6
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        stored_sh = z.read("kaggle/run_llava_phase4.sh")
        stored = {n: z.read(f"manifests/{n}.csv") for n in PHASE4_NAMES}
        code = {n: z.read(n) for n in (*P41_CODE, *P42_CODE)}
    assert {n for n in names if not n.endswith(".py")} == {
        *KAGGLE_FILES, *[f"manifests/{n}{ext}" for n in PHASE4_NAMES for ext in (".csv", ".meta.json")]}
    assert {n.split("/", 1)[0] for n in names} == {"vlmhall", "scripts", "manifests", "kaggle"}
    for rel, data in code.items():  # P4-1's and P4-2's code, byte for byte
        assert data == (PROJECT_ROOT / rel).read_bytes(), rel
    for need in ("scripts/run_pope.py", "vlmhall/models.py", "vlmhall/conditions.py", "vlmhall/scoring.py",
                 "vlmhall/data/amber.py", "vlmhall/data/pope.py", "vlmhall/io.py", "vlmhall/device.py"):
        assert need in names, need
    assert stored_sh == RUN_SH.read_bytes() and b"\r" not in stored_sh
    assert all(stored[n] == M.manifest_path(n).read_bytes() for n in PHASE4_NAMES)  # byte exact
    assert not [n for n in names if "__pycache__" in n or n.startswith(("tests/", "results/", "checks/"))]


# --------------------------------------------------------------------------- run_llava_phase4.sh as text

def p4_script() -> str:
    raw = RUN_SH.read_bytes()
    assert b"\r" not in raw
    return raw.decode("utf-8")


def heredocs(text: str) -> list[str]:
    """The bodies of the <<'EOF' heredocs of a bash script, in order."""
    return re.findall(r"<<'EOF'[^\n]*\n(.*?)\nEOF\n", text, re.DOTALL)


def test_run_script_text() -> None:
    text = p4_script()
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    for needle in ("greedy9000|bench_vcd|bench_pai|features)", 'WORK="${WORK:-/kaggle/working}"',
                   'MAX_HOURS="${MAX_HOURS:-11}"', 'MIN_FREE_GB="${MIN_FREE_GB:-9}"', "RESULTS_NAME=results_check",
                   'RESULTS_DIR="$WORK/$RESULTS_NAME"', 'SUFFIX="_limit${LIMIT}"', '"$RESULTS_DIR"/llava/*) ;;',
                   'if [ -z "${LIMIT:-}" ]; then', "vlmhall_kaggle_phase4", '"$CODE/kaggle/run_llava_phase4.sh"',
                   "VLMHALL_DATA_CACHE", "AMBER_1.jpg", "pip install -q -r kaggle/requirements-kaggle.txt",
                   "timeout --signal=INT", "get_arch_list", "/kaggle/input", "RESUME_FROM", "{name}.zip",
                   'RUN+=(--limit "$LIMIT")', "--decode-cache on", "--no-score",
                   "--method greedy --conditions original",
                   "--ref-rows none", "DRY_RUN", "ALL_BENCHMARKS=(" + " ".join(BENCH_NAMES) + ")",
                   "FEATURE_MANIFESTS=(pope_analysis_1500 amber_disc)"):
        assert needle in text, needle
    run_lines = re.findall(r"^\s+RUN=\((.*)\);;$", text, re.MULTILINE)
    assert len(run_lines) == 3 and all("--dtype float16 " in r and "--device-map auto" in r for r in run_lines)
    assert not re.search(r"bfloat16|\bbf16\b", "\n".join(run_lines))  # PAI and the features: never bf16
    assert not QUANT.search(text)  # no quantization (I6)


def test_run_script_mirrors_the_rq1_environment_check_and_zip_step() -> None:
    rq1, p4 = heredocs(RUN_SH_RQ1.read_text(encoding="utf-8")), heredocs(p4_script())
    assert len(rq1) == len(p4) == 2
    assert p4[0] == rq1[0].replace("run_rq1.py will", "the run scripts will")  # pins, sm_75, fp16 matmul, VRAM

    def zip_block(body: str) -> str:
        return body[body.index("archive = work"):body.index('print(f"== wrote')]

    assert zip_block(p4[1]) == zip_block(rq1[1])  # the same results.zip of <WORK>/<results name>/
    assert "for out in outs:" in p4[1] and "decode_cache" in p4[1]  # one summary line per run


# --------------------------------------------------------------------------- run_llava_phase4.sh DRY_RUN

@pytest.fixture(scope="module")
def bash(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A bash that sees this machine's paths (Git Bash on Windows, bash on Linux); skip otherwise."""
    exe = shutil.which("bash")
    if exe is None:
        pytest.skip("no bash on PATH")
    probe = tmp_path_factory.mktemp("bash_probe")
    try:
        res = subprocess.run([exe, "-c", 'test -d "$1" && echo ok', "_", probe.as_posix()], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip(f"{exe} does not run")
    if res.stdout.strip() != "ok":
        pytest.skip(f"{exe} does not see {probe.as_posix()} (e.g. the WSL launcher)")
    return exe


def run_plan(bash: str, tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], Path,
                                                             list[tuple[str, str, list[str]]]]:
    """Run the script with DRY_RUN=1 (WORK, TMPDIR and AMBER_IMAGES in tmp_path); (process, WORK, [(run, rows.csv,
    command)])."""
    work = tmp_path / "work"
    amber = tmp_path / "amber_images"
    write(amber, "AMBER_1.jpg")
    base = {k: v for k, v in os.environ.items() if k not in RUN_ENV_KEYS}
    full = {**base, "WORK": work.as_posix(), "TMPDIR": (tmp_path / "tmp").as_posix(),
            "AMBER_IMAGES": amber.as_posix(), "DRY_RUN": "1", **env}
    proc = subprocess.run([bash, RUN_SH.as_posix()], capture_output=True, text=True, timeout=60, env=full,
                          cwd=tmp_path)
    plan: list[tuple[str, str, list[str]]] = []
    lines = proc.stdout.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("PLAN\t"):
            _, unit, out = line.split("\t")
            tag, cmd = lines[i + 1].split("\t", 1)
            assert tag == "CMD"
            plan.append((unit, out, shlex.split(cmd)))
    return proc, work, plan


def expected_rows_path(cli: ModuleType, work: Path, job: str, unit: str, limit: int | None) -> str:
    """The rows.csv the importer reads for `job`'s run `unit`, below <WORK>/results[_check]/."""
    experiment, method, _ = JOBS[job]
    run_dir = cli.run_dir_name(experiment, limit, cli.sub_dir(experiment, method, unit))
    return f"{work.as_posix()}/{'results' if limit is None else 'results_check'}/llava/{run_dir}/rows.csv"


@pytest.mark.parametrize("limit", [None, 5])
@pytest.mark.parametrize("job", list(JOBS))
def test_dry_run_plans_the_importers_folders_and_parses_with_the_bundled_clis(
        bash: str, cli: ModuleType, runners: dict[str, ModuleType], tmp_path: Path, job: str,
        limit: int | None) -> None:
    proc, work, plan = run_plan(bash, tmp_path, JOB=job, **({} if limit is None else {"LIMIT": str(limit)}))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DRY_RUN: nothing copied" in proc.stdout
    assert not work.exists() and not (tmp_path / "tmp").exists()  # nothing written
    experiment, method, units = JOBS[job]
    assert [u for u, _, _ in plan] == list(units)
    rp, rb, rf = runners["pope"], runners["bench"], runners["rq3"]
    for unit, out, cmd in plan:
        assert out == expected_rows_path(cli, work, job, unit, limit)
        if limit is not None:  # a check run writes below results_check/ only, never into results/
            assert out.startswith(f"{work.as_posix()}/results_check/llava/")
            assert not out.startswith(f"{work.as_posix()}/results/")
        assert cmd[0] == "python" and cmd[-2:] == (["--limit", str(limit)] if limit else cmd[-2:])
        assert not re.search(r"bfloat16|\bbf16\b", " ".join(cmd))
        if experiment == "rq4":
            assert cmd[1] == "scripts/run_pope.py"
            args = rp.parse_args(cmd[2:])
            assert (args.method, args.conditions, args.manifest) == ("greedy", "original", M.FULL_NAME)
            rows = rp.output_paths(args.out, "llava", "unused").rows
        elif experiment == "bench":
            assert cmd[1] == "scripts/run_bench.py"
            args = rb.parse_args(cmd[2:])
            assert (args.benchmark, args.method, args.decode_cache, args.no_score) == (unit, method, "on", True)
            assert rb.rp.method_params(args) == (rb.vcd.POPE if method == "vcd" else rb.pai.POPE)  # published
            rows = rb.bench_paths(rb.bench_root(args.out, "llava"), unit, args.method).rows
        else:
            assert cmd[1] == "scripts/run_rq3_features.py"
            args = rf.parse_args(cmd[2:])
            assert (args.manifest, args.ref_rows, args.fallback_dtype) == (unit, "none", "float32")
            rows = rp.output_paths(args.out, "llava", "unused").rows
        assert rows.as_posix() == out  # the CLI writes exactly the planned rows.csv
        assert (args.model, args.device, args.device_map, args.dtype) == ("llava", "cuda", "auto", "float16")
        assert (args.min_free_gb, args.limit) == (9.0, limit)
        if unit.startswith("amber_"):
            assert args.amber_images == (tmp_path / "amber_images").as_posix()
        elif experiment != "rq4":
            assert args.amber_images is None


def test_dry_run_benchmark_subset_needs_no_amber_images(bash: str, cli: ModuleType, tmp_path: Path) -> None:
    proc, work, plan = run_plan(bash, tmp_path, JOB="bench_pai", BENCHMARK="chair_500, vqav2_1000",
                                AMBER_IMAGES="")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [(u, o) for u, o, _ in plan] == [(u, expected_rows_path(cli, work, "bench_pai", u, None))
                                            for u in ("chair_500", "vqav2_1000")]


@pytest.mark.parametrize("env", [
    {}, {"JOB": "bench"}, {"JOB": "greedy9000", "LIMIT": "0"}, {"JOB": "features", "LIMIT": "x"},
    {"JOB": "greedy9000", "MAX_HOURS": "0"}, {"JOB": "greedy9000", "BENCHMARK": "chair_500"},
    {"JOB": "features", "BENCHMARK": "all"}, {"JOB": "bench_vcd", "BENCHMARK": "chair_500,pope"},
    {"JOB": "bench_vcd", "BENCHMARK": "chair_500,chair_500"}, {"JOB": "bench_vcd", "BENCHMARK": " , "},
], ids=["no_job", "bad_job", "limit_0", "limit_x", "max_hours_0", "benchmark_greedy", "benchmark_features",
        "unknown_benchmark", "duplicate_benchmark", "empty_benchmark"])
def test_dry_run_refuses_bad_settings_before_anything(bash: str, tmp_path: Path, env: dict[str, str]) -> None:
    proc, work, plan = run_plan(bash, tmp_path, **env)
    assert proc.returncode == 1 and "ERROR" in proc.stdout and plan == []
    assert not work.exists()


def test_dry_run_refuses_amber_runs_without_the_images(bash: str, tmp_path: Path) -> None:
    empty = tmp_path / "no_images"
    empty.mkdir()
    for job in ("features", "bench_vcd"):
        proc, work, plan = run_plan(bash, tmp_path, JOB=job, AMBER_IMAGES=empty.as_posix())
        assert proc.returncode == 1 and "no AMBER images" in proc.stdout and plan == [] and not work.exists()


# --------------------------------------------------------------------------- import fixtures

def csv_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")  # as vlmhall.io.ResumableCSV
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def pope_manifest() -> pd.DataFrame:
    rows = []
    for i, split in enumerate(["adversarial", "adversarial", "popular", "popular", "random", "random"]):
        img = f"COCO_val2014_{i:012d}"
        q = f"Is there a {['dog', 'cat'][i % 2]} in the image?"
        rows.append({"benchmark": "pope", "split": split, "question_id": str(100 + i), "image_id": img,
                     "question": q, "answer": ["yes", "no"][i % 2], "item_key": f"{img}|{q.lower()}", "row_index": i})
    return pd.DataFrame(rows)


def amber_manifest() -> pd.DataFrame:
    rows = [{"benchmark": "amber", "split": s, "question_id": str(1005 + i), "image_id": f"AMBER_{1 + i // 2}",
             "question": f"Is there a thing {i} in this image?", "answer": ["yes", "no"][i % 2],
             "amber_type": f"discriminative-{s}", "image_file": f"AMBER_{1 + i // 2}.jpg"}
            for i, s in enumerate(["attribute", "existence", "relation", "existence", "attribute"])]
    return pd.DataFrame(rows)


def bench_manifest(name: str) -> pd.DataFrame:
    """hallusionbench (yes/no; one item without an image) or chair_500 (generative)."""
    if name == "hallusionbench":
        return pd.DataFrame([{"benchmark": "hallusionbench", "split": s, "question_id": str(i),
                              "image_id": "" if s == "non_image" else f"hb_{i}", "question": f"Is claim {i} true?",
                              "answer": ["yes", "no"][i % 2]}
                             for i, s in enumerate(["vd", "vd", "vs", "non_image", "vs"])])
    return pd.DataFrame([{"benchmark": "chair", "split": "val2014", "question_id": str(i),
                          "image_id": f"COCO_val2014_{i:012d}", "question": "Describe this image.", "answer": ""}
                         for i in range(4)])


def write_manifest(manifest_dir: Path, name: str, df: pd.DataFrame) -> Path:
    path = manifest_dir / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def greedy_rows(cli: ModuleType, manifest: pd.DataFrame, limit: int | None) -> list[dict[str, Any]]:
    """scripts/run_pope.py --method greedy --conditions original rows (run_pope ROW_COLUMNS)."""
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for i, r in enumerate(sel.itertuples(index=False)):
        row = dict.fromkeys(cli.rp.ROW_COLUMNS, "")
        row.update({"benchmark": r.benchmark, "question_id": r.question_id, "image_id": r.image_id, "split": r.split,
                    "condition": "original", "question": r.question, "gt_answer": r.answer, "pred_answer": "yes",
                    "yes_logit": "2.5", "no_logit": "0.5", "p_yes": "0.88", "correct": str(int(r.answer == "yes")),
                    "model": LLAVA_ID, "prompt_template": f"USER: <image>\n{r.question} ASSISTANT:",
                    "dtype": "float16", "runtime_s": "0.6", "yes_no_mass": "0.97", "top_token": "Yes",
                    "n_visual_tokens": "576", "greedy_text": repr("Yes") if i < 10 else ""})
        out.append(row)
    return out


def bench_method_rows(cli: ModuleType, manifest: pd.DataFrame, name: str, method: str,
                      limit: int | None) -> list[dict[str, Any]]:
    """scripts/run_bench.py --method vcd | pai rows: every other yes/no item has no_logit -inf (no_plausible 0)."""
    kind = cli.BENCH.BENCHMARKS[name].kind
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for i, r in enumerate(sel.itertuples(index=False)):
        image = r.image_id != ""
        row = dict.fromkeys(cli.BENCH.ROW_COLUMNS, "")
        row.update({"benchmark": r.benchmark, "split": r.split, "question_id": r.question_id, "method": method,
                    "image_id": r.image_id, "kind": kind, "question": r.question, "gt_answer": r.answer,
                    "method_applied": "1" if image else "0", "runtime_s": "0.9", "model": LLAVA_ID,
                    "dtype": "float16", "n_visual_tokens": "576" if image else "0",
                    "prompt_template": ("USER: <image>\n" if image else "USER: ") + f"{r.question} ASSISTANT:"})
        if kind == "yesno":
            masked = image and i % 2 == 0
            row.update({"pred_answer": "yes", "correct": str(int(r.answer == "yes")), "yes_logit": "1.5",
                        "no_logit": "-inf" if masked else "0.25", "p_yes": "1.0" if masked else "0.78",
                        "yes_no_mass": "0.99", "top_token": "Yes", "n_forwards": "2",
                        "yes_plausible": "1" if image else "",
                        "no_plausible": ("0" if masked else "1") if image else "",
                        "two_way_fallback": "0" if image else "", "greedy_text": repr("Yes") if i < 10 else ""})
        else:
            row.update({"pred_answer": "A dog on a sofa,\nnext to a cat.", "n_new_tokens": "12",
                        "stopped_on_eos": "1", "max_new_tokens": "64", "n_forwards": "24"})
        out.append(row)
    return out


def rq3_rows(cli: ModuleType, manifest: pd.DataFrame, limit: int | None,
             n_layers: int = N_LAYERS) -> list[dict[str, Any]]:
    """scripts/run_rq3_features.py rows (vlmhall.rq3_features.row_columns)."""
    sel = manifest if limit is None else manifest.head(limit)
    out = []
    for i, r in enumerate(sel.itertuples(index=False)):
        row = dict.fromkeys(cli.F.row_columns(n_layers), "")
        row.update({"benchmark": r.benchmark, "split": r.split, "question_id": r.question_id, "condition": "original",
                    "image_id": r.image_id, "question": r.question, "gt_answer": r.answer, "pred_answer": "no",
                    "yes_logit": "0.1", "no_logit": "1.4", "p_yes": "0.21", "correct": str(int(r.answer == "no")),
                    "yes_no_mass": "0.95", "top_token": "No", "greedy_text": repr("No") if i < 10 else "",
                    "attn_mass_sum_err": "0.0004", "n_layers": str(n_layers), "n_visual_tokens": "576",
                    "n_input_tokens": "620", "attn_implementation": "eager", "model": LLAVA_ID, "dtype": "float16",
                    "runtime_s": "0.4", "lens_s": "0.05"})
        for layer in range(n_layers):
            row[f"attn_img_L{layer}"] = f"{0.1 + 0.01 * layer:.3f}"
            row[f"lens_gap_L{layer}"] = f"{-1.3 + 0.1 * layer:.3f}"
        out.append(row)
    return out


def script_bench_flags(benchmark: str, method: str) -> list[str]:
    """run_bench.py's flags in kaggle/run_llava_phase4.sh (unit_cmd) for one benchmark and method."""
    m = re.search(r"^      RUN=\(python scripts/run_bench\.py (.*)\);;$", p4_script(), re.MULTILINE)
    assert m is not None
    raw = (m.group(1).replace('"$(dirname "$(dirname "$2")")"', "/kaggle/working/results/llava/bench")
           .replace('"$1"', benchmark).replace('"$METHOD"', method))
    return shlex.split(raw)


def run_bench_records(benchmark: str, method: str, seed: int = 0) -> dict[str, Any]:
    """The method_settings, decode_cache and generation run_bench.py records for the Kaggle script's flags (as its
    make_plans computes them)."""
    rb = load_script(PROJECT_ROOT / "scripts" / "run_bench.py", "run_bench_p4_records")
    try:
        args = rb.parse_args([*script_bench_flags(benchmark, method), "--seed", str(seed)])
        B, spec = rb.B, rb.B.BENCHMARKS[benchmark]
        cache = B.decode_cache_used(spec, args.method, args.decode_cache)
        return {"method_settings": B.method_params_settings(args.method, rb.rp.method_params(args), args.seed, cache),
                "decode_cache": cache, "generation": B.generation_settings(spec, args.method, args.decode_cache)}
    finally:
        sys.modules.pop("run_bench_p4_records", None)


class P4Case:
    """A tmp_path with one fixture manifest and a results.zip laid out like run_llava_phase4.sh's, for one JOB's
    run; argv imports it into tmp_path/results."""

    def __init__(self, cli: ModuleType, tmp_path: Path, job: str, manifest_name: str, limit: int | None = None,
                 mutate_rows: Callable[[list[dict[str, Any]]], None] | None = None,
                 mutate_meta: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.cli, self.job, self.name, self.limit = cli, job, manifest_name, limit
        self.experiment, self.method, _ = JOBS[job]
        self.manifest_dir = tmp_path / "manifests"
        if job == "greedy9000":
            df = pope_manifest()
        elif job == "features":
            df = pope_manifest() if manifest_name == M.ANALYSIS_NAME else amber_manifest()
        else:
            df = bench_manifest(manifest_name)
        manifest_file = write_manifest(self.manifest_dir, manifest_name, df)
        manifest = M.load_manifest(manifest_file)
        self.n = len(manifest) if limit is None else min(limit, len(manifest))
        meta: dict[str, Any] = {
            "model": "llava", "model_id": LLAVA_ID, "limit": limit, "counts": {"complete": True},
            "manifest": {"name": manifest_name, "path": f"/tmp/vlmhall_kaggle_phase4/manifests/{manifest_name}.csv",
                         "sha256": sha256_file(manifest_file)},
            "greedy_check": {"n": min(10, self.n), "agree": min(10, self.n), "passed": True, "rule": ">= 9/10 agree"}}
        if job == "greedy9000":
            rows = greedy_rows(cli, manifest, limit)
            columns = cli.rp.ROW_COLUMNS
            meta.update({"script": "scripts/run_pope.py", "experiment": "greedy", "benchmark": "pope",
                         "conditions": ["original"], "method": "greedy", "seed": 0, "image_mode": "letterbox"})
        elif job == "features":
            rows = rq3_rows(cli, manifest, limit)
            columns = cli.F.row_columns(N_LAYERS)
            meta.update({"script": "scripts/run_rq3_features.py", "experiment": "rq3_features",
                         "benchmark": str(manifest["benchmark"].iloc[0]), "n_layers": N_LAYERS,
                         "condition": "original", "dtype": "float16"})
        else:
            assert self.method is not None
            rows = bench_method_rows(cli, manifest, manifest_name, self.method, limit)
            columns = cli.BENCH.ROW_COLUMNS
            if cli.BENCH.BENCHMARKS[manifest_name].kind != "yesno":
                meta["greedy_check"] = None
            meta.update({"script": "scripts/run_bench.py", "experiment": "bench", "benchmark": manifest_name,
                         "method": self.method, "seed": 0, **run_bench_records(manifest_name, self.method)})
        if mutate_rows is not None:
            mutate_rows(rows)
        if mutate_meta is not None:
            mutate_meta(meta)
        self.files = {"rows.csv": csv_bytes(rows, columns),
                      "rows.meta.json": (json.dumps(meta, indent=2) + "\n").encode("utf-8"),
                      "rows.log": b"2026-11-16 08:00:00 INFO vlmhall: start\r\nrows: done\n"}  # CRLF kept
        sub = cli.sub_dir(self.experiment, self.method, manifest_name)
        self.run_dir = cli.run_dir_name(self.experiment, limit, sub)
        self.folder = f"{'results' if limit is None else 'results_check'}/llava/{self.run_dir}"
        self.zip = tmp_path / "results.zip"
        with zipfile.ZipFile(self.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for fname, data in self.files.items():
                z.writestr(f"{self.folder}/{fname}", data)
            z.writestr("kaggle_env.txt", ENV_TXT)
        self.out = tmp_path / "results"
        self.dest = self.out / "llava" / self.run_dir

    def argv(self, *extra: str) -> list[str]:
        argv = ["--zip", str(self.zip), "--model", "llava", "--experiment", self.experiment, "--manifest", self.name,
                "--source-note", SOURCE_NOTE, "--out", str(self.out)]
        if self.method is not None:
            argv += ["--method", self.method]
        if self.limit is not None:
            argv += ["--limit", str(self.limit)]
        return [*argv, *extra]

    def run(self, *extra: str) -> int:
        return self.cli.main(self.argv(*extra), manifest_dir=self.manifest_dir)


# (JOB, manifest) of one run per kind: POPE greedy, a yes/no and a generative benchmark per method, both features
CASES: list[tuple[str, str]] = [("greedy9000", M.FULL_NAME), ("bench_vcd", "hallusionbench"),
                                ("bench_vcd", "chair_500"), ("bench_pai", "hallusionbench"), ("bench_pai", "chair_500"),
                                ("features", M.ANALYSIS_NAME), ("features", "amber_disc")]
CASE_IDS = [f"{j}-{n}" for j, n in CASES]


# --------------------------------------------------------------------------- import: helpers and CLI

def test_import_helpers_for_the_phase4_folders(cli: ModuleType) -> None:
    assert "rq3_features" in cli.EXPERIMENTS and cli.RQ3_MANIFESTS == (M.ANALYSIS_NAME, "amber_disc")
    assert cli.run_dir_name("rq4", None, cli.sub_dir("rq4", "greedy", M.FULL_NAME)) == "rq4/greedy"
    assert cli.run_dir_name("rq4", 5, cli.sub_dir("rq4", "greedy", M.FULL_NAME)) == "rq4_limit5/greedy"
    assert cli.sub_dir("bench", "vcd", "chair_500") == "chair_500_vcd" and cli.sub_dir("bench", None, "x") == "x"
    assert cli.run_dir_name("bench", 5, cli.sub_dir("bench", "pai", "amber_gen")) == "bench_limit5/amber_gen_pai"
    assert cli.run_dir_name("rq3_features", None, cli.sub_dir("rq3_features", None, "amber_disc")) == (
        "rq3_features/amber_disc")
    assert cli.run_dir_name("rq3_features", 5, M.ANALYSIS_NAME) == "rq3_features_limit5/pope_analysis_1500"
    assert cli.expected_conditions("rq4", method="greedy") == ["original"]
    assert cli.row_columns("rq4", "greedy") == cli.rp.ROW_COLUMNS
    assert cli.row_columns("rq4", "vcd") == cli.rp.METHOD_ROW_COLUMNS
    assert cli.row_columns("rq3_features", n_layers=2) == cli.F.row_columns(2)
    assert cli.layer_feature_columns(2) == ["attn_img_L0", "attn_img_L1", "lens_gap_L0", "lens_gap_L1"]
    assert [cli.bench_method(m) for m in (None, "greedy", "vcd", "pai")] == ["greedy", "greedy", "vcd", "pai"]
    with pytest.raises(ValueError):
        cli.bench_method("pai_always")
    assert cli.manifest_benchmark(amber_manifest()) == "amber"
    assert cli.manifest_benchmark(pd.concat([amber_manifest(), pope_manifest()])) is None
    keys = cli.expected_bench_keys(bench_manifest("chair_500"), 2, "pai")
    assert [k[3] for k in keys] == ["pai", "pai"] and keys[0][0] == "chair"


def test_expected_rq3_keys_follow_run_rq3_features_selection(cli: ModuleType, runners: dict[str, ModuleType]) -> None:
    df = amber_manifest()
    for limit in (None, 2):
        sel = runners["rq3"].select_rows(df, limit)
        assert cli.expected_rq3_keys(df, limit) == [(b, s, q, "original") for b, s, q in
                                                    zip(sel["benchmark"], sel["split"], sel["question_id"],
                                                        strict=True)]


@pytest.mark.parametrize("benchmark", BENCH_NAMES)
@pytest.mark.parametrize("method", ["vcd", "pai"])
def test_importer_bench_settings_are_what_run_bench_records_for_the_kaggle_flags(cli: ModuleType, benchmark: str,
                                                                                 method: str) -> None:
    for seed in (0, 3):
        assert cli.expected_bench_meta(benchmark, method, seed) == run_bench_records(benchmark, method, seed)
    cache = cli.expected_bench_meta(benchmark, method, 0)["decode_cache"]
    assert cache == ("on" if cli.BENCH.BENCHMARKS[benchmark].kind == "generative" else None)


def test_import_cli_args_for_phase4(cli: ModuleType) -> None:
    base = ["--zip", "x.zip", "--model", "llava", "--source-note", "n"]
    ok = [(["--experiment", "rq4", "--method", "greedy", "--manifest", M.FULL_NAME], ("rq4", "greedy")),
          (["--experiment", "bench", "--method", "vcd", "--manifest", "amber_gen"], ("bench", "vcd")),
          (["--experiment", "bench", "--method", "pai", "--manifest", "mme_perception"], ("bench", "pai")),
          (["--experiment", "bench", "--manifest", "chair_500"], ("bench", None)),
          (["--experiment", "rq3_features", "--manifest", "amber_disc"], ("rq3_features", None)),
          (["--experiment", "rq3_features", "--manifest", M.ANALYSIS_NAME], ("rq3_features", None))]
    for extra, want in ok:
        args = cli.parse_args([*base, *extra])
        assert (args.experiment, args.method) == want, extra
    for bad in (["--experiment", "bench", "--method", "pai_always", "--manifest", "chair_500"],
                ["--experiment", "rq3_features", "--method", "greedy", "--manifest", "amber_disc"],
                ["--experiment", "rq3_features", "--manifest", M.FULL_NAME],
                ["--experiment", "rq3_features", "--manifest", "chair_500"],
                ["--experiment", "rq1", "--method", "greedy", "--manifest", M.ANALYSIS_NAME],
                ["--experiment", "rq4", "--manifest", M.FULL_NAME],
                ["--experiment", "bench", "--method", "vcd", "--manifest", M.FULL_NAME]):
        with pytest.raises(SystemExit):
            cli.parse_args([*base, *bad])


# --------------------------------------------------------------------------- import: dry runs and imports

@pytest.mark.parametrize(("job", "name"), CASES, ids=CASE_IDS)
def test_dry_run_then_import_of_each_job(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                         job: str, name: str) -> None:
    case = P4Case(cli, tmp_path, job, name)
    assert case.run("--dry-run") == 0
    line = capsys.readouterr().out
    assert line.startswith(f"DRY RUN OK llava/{case.run_dir} <- results.zip: {case.n} rows of {case.n} expected")
    assert "missing 0, extra 0, duplicate 0, non-finite 0, wrong visual tokens 0" in line
    assert not case.out.exists()  # a dry run writes nothing
    assert case.run() == 0
    line = capsys.readouterr().out
    assert line.startswith(f"IMPORTED llava/{case.run_dir} <- results.zip")
    for f, data in case.files.items():
        assert (case.dest / f).read_bytes() == data  # byte for byte
    rec = json.loads((case.dest / "import.json").read_text(encoding="utf-8"))
    assert (rec["experiment"], rec["method"], rec["run_folder"]) == (case.experiment, case.method, case.run_dir)
    assert rec["manifest"]["name"] == name and rec["source"]["run_folder_in_source"] == case.folder
    v = rec["validation"]
    assert v["passed"] is True and v["rows"]["n_rows"] == case.n
    if job == "features":
        assert v["rows"]["n_nonfinite_features"] == 0 and v["rows"]["n_wrong_attn_or_dtype"] == 0
        assert v["meta"]["n_layers"] == N_LAYERS and v["meta"]["benchmark"] in ("pope", "amber")
    if job.startswith("bench_"):
        assert v["rows"]["n_wrong_method"] == 0 and v["meta"]["method"] == case.method
        if name == "hallusionbench":  # VCD / PAI scores: -inf where every "no" variant is masked (items 0, 2, 4)
            assert v["rows"]["n_masked_neg_inf"] == {"yes_logit": 0, "no_logit": 3}
    assert case.run() == 1  # never overwrites
    assert "never overwrites" in capsys.readouterr().err


@pytest.mark.parametrize(("job", "name"), CASES, ids=CASE_IDS)
def test_limit_check_run_dry_run_reads_only_results_check(cli: ModuleType, tmp_path: Path,
                                                          capsys: pytest.CaptureFixture[str], job: str,
                                                          name: str) -> None:
    case = P4Case(cli, tmp_path, job, name, limit=2)
    assert case.folder.startswith("results_check/llava/") and "_limit2/" in case.folder
    assert case.run("--dry-run") == 0
    assert capsys.readouterr().out.startswith(f"DRY RUN OK llava/{case.run_dir} <- results.zip: 2 rows of 2 expected")
    assert not case.out.exists()
    # a full-run import does not pick up the check run's folder
    full = [a for a in case.argv("--dry-run") if a not in ("--limit", "2")]
    assert cli.main(full, manifest_dir=case.manifest_dir) == 1
    assert "REFUSED" in capsys.readouterr().err


def _drop_last(rows: list[dict[str, Any]]) -> None:
    rows.pop()


def _nan_p_yes(rows: list[dict[str, Any]]) -> None:
    rows[1]["p_yes"] = "nan"


def _nan_lens(rows: list[dict[str, Any]]) -> None:
    rows[2]["lens_gap_L1"] = "nan"


def _empty_attn(rows: list[dict[str, Any]]) -> None:
    rows[0]["attn_img_L2"] = ""


def _rows_benchmark(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        r["benchmark"] = "amber" if r["benchmark"] != "amber" else "pope"


def _meta_benchmark(meta: dict[str, Any]) -> None:
    meta["benchmark"] = "amber" if meta["benchmark"] in ("pope", "hallusionbench", "chair_500") else "pope"


def _meta_bench_amber(meta: dict[str, Any]) -> None:
    meta["benchmark"] = "amber_disc"


def _meta_vcd(meta: dict[str, Any]) -> None:
    meta["method"] = "vcd"


def _meta_two_conditions(meta: dict[str, Any]) -> None:
    meta["conditions"] = ["original", "no_image"]


def _neg_inf_plain(rows: list[dict[str, Any]]) -> None:
    rows[0]["no_logit"] = "-inf"


def _neg_inf_plausible(rows: list[dict[str, Any]]) -> None:
    rows[1]["no_logit"] = "-inf"  # no_plausible is 1 on this row: a real non-finite value


def _row_method(rows: list[dict[str, Any]]) -> None:
    rows[0]["method"] = "greedy"


def _decode_cache_off(meta: dict[str, Any]) -> None:
    meta["method_settings"]["decode_cache"] = "off"
    meta["decode_cache"] = "off"


def _generation_off(meta: dict[str, Any]) -> None:
    meta["generation"]["decode_cache"] = "off"


def _pai_alpha(meta: dict[str, Any]) -> None:
    meta["method_settings"]["alpha"] = 0.5


def _greedy_failed(meta: dict[str, Any]) -> None:
    meta["greedy_check"] = {"n": 10, "agree": 7, "passed": False}


def _no_tokens(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_new_tokens"] = "0"


def _sdpa(rows: list[dict[str, Any]]) -> None:
    rows[0]["attn_implementation"] = "sdpa"


def _bf16(rows: list[dict[str, Any]]) -> None:
    rows[3]["dtype"] = "bfloat16"


def _row_layers(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_layers"] = "4"


def _meta_layers(meta: dict[str, Any]) -> None:
    meta["n_layers"] = 4  # the header has 3 layers


def _meta_no_layers(meta: dict[str, Any]) -> None:
    del meta["n_layers"]


def _tokens(rows: list[dict[str, Any]]) -> None:
    rows[0]["n_visual_tokens"] = "0"


def _manifest_sha(meta: dict[str, Any]) -> None:
    meta["manifest"]["sha256"] = "0" * 64


REFUSALS: list[tuple[str, str, Any, Any, str]] = [
    # (JOB, manifest, mutate_rows, mutate_meta, message)
    ("greedy9000", M.FULL_NAME, _drop_last, None, "1 missing key(s): pope/random/105/original"),
    ("greedy9000", M.FULL_NAME, _nan_p_yes, None, "1 non-finite (NaN, inf, empty or not a number) p_yes"),
    ("greedy9000", M.FULL_NAME, _neg_inf_plain, None, "1 non-finite (NaN, inf, empty or not a number) no_logit"),
    ("greedy9000", M.FULL_NAME, _rows_benchmark, None, "6 missing key(s)"),
    ("greedy9000", M.FULL_NAME, None, _meta_vcd, "meta method is 'vcd' with settings None, not 'greedy'"),
    ("greedy9000", M.FULL_NAME, None, _meta_two_conditions, "meta conditions are ['original', 'no_image']"),
    ("greedy9000", M.FULL_NAME, None, _greedy_failed, "greedy check failed: 7/10 agree"),
    ("greedy9000", M.FULL_NAME, _tokens, None, "wrong n_visual_tokens"),
    ("greedy9000", M.FULL_NAME, None, _manifest_sha, "differs from the local manifests/pope_full_9000.csv"),
    ("bench_vcd", "hallusionbench", _drop_last, None, "1 missing key(s): hallusionbench/vs/4/vcd"),
    ("bench_vcd", "hallusionbench", _nan_p_yes, None, "1 non-finite (NaN, inf, empty or not a number) p_yes"),
    ("bench_vcd", "hallusionbench", _neg_inf_plausible, None, "non-finite (NaN, inf, empty or not a number) no_logit"),
    ("bench_vcd", "hallusionbench", _row_method, None, "1 missing key(s)"),
    ("bench_vcd", "hallusionbench", None, _meta_bench_amber, "meta benchmark is 'amber_disc', not 'hallusionbench'"),
    ("bench_vcd", "hallusionbench", None, _greedy_failed, "greedy check failed"),
    ("bench_pai", "chair_500", None, _decode_cache_off, "meta method_settings differ from the published pai settings"),
    ("bench_pai", "chair_500", None, _generation_off, "meta generation is"),
    ("bench_pai", "chair_500", None, _pai_alpha, "differ from the published pai settings: {'alpha'"),
    ("bench_pai", "chair_500", None, _meta_vcd, "meta method is 'vcd', not 'pai' (--method pai)"),
    ("bench_pai", "chair_500", _no_tokens, None, "without an n_new_tokens >= 1"),
    ("bench_pai", "chair_500", _rows_benchmark, None, "4 extra key(s)"),
    ("features", M.ANALYSIS_NAME, _drop_last, None, "1 missing key(s): pope/random/105/original"),
    ("features", M.ANALYSIS_NAME, _nan_p_yes, None, "1 non-finite (NaN, inf, empty or not a number) p_yes"),
    ("features", M.ANALYSIS_NAME, _nan_lens, None, "1 row(s) with a non-finite per-layer feature"),
    ("features", "amber_disc", _empty_attn, None, "1 row(s) with a non-finite per-layer feature"),
    ("features", "amber_disc", None, _meta_benchmark, "meta benchmark is 'pope', not the manifest's 'amber'"),
    ("features", M.ANALYSIS_NAME, None, _meta_benchmark, "meta benchmark is 'amber', not the manifest's 'pope'"),
    ("features", "amber_disc", _rows_benchmark, None, "5 missing key(s)"),
    ("features", "amber_disc", _sdpa, None, "whose attn_implementation is not eager"),
    ("features", "amber_disc", _bf16, None, "whose attn_implementation is not eager or whose dtype is bfloat16"),
    ("features", "amber_disc", _row_layers, None, "whose n_layers is not 3"),
    ("features", "amber_disc", None, _meta_layers, "header is not the runner's ROW_COLUMNS"),
    ("features", "amber_disc", None, _meta_no_layers, "meta n_layers is None, not a positive integer"),
    ("features", "amber_disc", None, _greedy_failed, "greedy check failed"),
]


@pytest.mark.parametrize(("job", "name", "mutate_rows", "mutate_meta", "message"), REFUSALS,
                         ids=[f"{r[0]}-{r[1]}-{(r[2] or r[3]).__name__.strip('_')}" for r in REFUSALS])
def test_broken_runs_are_refused_and_nothing_is_written(cli: ModuleType, tmp_path: Path,
                                                        capsys: pytest.CaptureFixture[str], job: str, name: str,
                                                        mutate_rows: Any, mutate_meta: Any, message: str) -> None:
    case = P4Case(cli, tmp_path, job, name, mutate_rows=mutate_rows, mutate_meta=mutate_meta)
    for extra in (("--dry-run",), ()):
        assert case.run(*extra) == 1
        captured = capsys.readouterr()
        assert message in captured.err, captured.err
        assert f"REFUSED llava/{case.run_dir}" in captured.err and captured.out == ""
        assert not case.out.exists()


def test_wrong_folder_and_wrong_experiment_are_refused(cli: ModuleType, tmp_path: Path,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    case = P4Case(cli, tmp_path, "bench_vcd", "chair_500")
    pai = [a if a != "vcd" else "pai" for a in case.argv("--dry-run")]  # the vcd zip has no chair_500_pai folder
    assert cli.main(pai, manifest_dir=case.manifest_dir) == 1
    assert "no llava/bench/chair_500_pai/rows.csv" in capsys.readouterr().err
    greedy = [a for a in case.argv("--dry-run") if a not in ("--method", "vcd")]  # nor a greedy chair_500 folder
    assert cli.main(greedy, manifest_dir=case.manifest_dir) == 1
    assert "no llava/bench/chair_500/rows.csv" in capsys.readouterr().err


# --------------------------------------------------------------------------- import: real manifests

def test_real_layout_greedy9000_dry_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The real pope_full_9000 (read only) x original, zipped like run_llava_phase4.sh JOB=greedy9000's results.zip."""
    manifest_file = M.manifest_path(M.FULL_NAME)
    rows = greedy_rows(cli, M.load_manifest(manifest_file), None)
    meta = {"model": "llava", "model_id": LLAVA_ID, "limit": None, "method": "greedy", "conditions": ["original"],
            "manifest": {"name": M.FULL_NAME, "sha256": sha256_file(manifest_file)},
            "greedy_check": {"n": 10, "agree": 10, "passed": True}}
    zpath = tmp_path / "results.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("results/llava/rq4/greedy/rows.csv", csv_bytes(rows, cli.rp.ROW_COLUMNS))
        z.writestr("results/llava/rq4/greedy/rows.meta.json", json.dumps(meta))
        z.writestr("results/llava/rq4/greedy/rows.log", b"log\n")
    out = tmp_path / "results"
    argv = ["--zip", str(zpath), "--model", "llava", "--experiment", "rq4", "--method", "greedy", "--manifest",
            M.FULL_NAME, "--source-note", SOURCE_NOTE, "--out", str(out), "--dry-run"]
    assert cli.main(argv) == 0
    line = capsys.readouterr().out
    assert line.startswith("DRY RUN OK llava/rq4/greedy") and "9000 rows of 9000 expected (9000 questions x 1" in line
    assert not out.exists()


def test_real_layout_features_dry_run(cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The real pope_analysis_1500 (read only) with llava's 32 layers, as run_llava_phase4.sh JOB=features zips it."""
    manifest_file = M.manifest_path(M.ANALYSIS_NAME)
    rows = rq3_rows(cli, M.load_manifest(manifest_file), None, n_layers=32)
    meta = {"model": "llava", "model_id": LLAVA_ID, "limit": None, "benchmark": "pope", "n_layers": 32,
            "manifest": {"name": M.ANALYSIS_NAME, "sha256": sha256_file(manifest_file)},
            "greedy_check": {"n": 10, "agree": 10, "passed": True}}
    zpath = tmp_path / "results.zip"
    folder = "kaggle/working/results/llava/rq3_features/pope_analysis_1500"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{folder}/rows.csv", csv_bytes(rows, cli.F.row_columns(32)))
        z.writestr(f"{folder}/rows.meta.json", json.dumps(meta))
        z.writestr(f"{folder}/rows.log", b"log\n")
    out = tmp_path / "results"
    argv = ["--zip", str(zpath), "--model", "llava", "--experiment", "rq3_features", "--manifest", M.ANALYSIS_NAME,
            "--source-note", SOURCE_NOTE, "--out", str(out), "--dry-run"]
    assert cli.main(argv) == 0
    line = capsys.readouterr().out
    assert line.startswith("DRY RUN OK llava/rq3_features/pope_analysis_1500") and "1500 rows of 1500" in line
    assert not out.exists()
