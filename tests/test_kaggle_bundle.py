"""scripts/make_kaggle_bundle.py and the kaggle/ files: file selection, a deterministic zip with only the listed
files, LF shell scripts, the size limit, the pins, and that the run commands parse with the bundled CLIs.

Four jobs: rq1 (R7, the original bundle, unchanged), rq2 (R10: pope_rq2_300 + run_llava_rq2.sh; refused while the
manifest is not frozen), rq4repro (R15, R16: pope_full_9000 + run_llava_rq4repro.sh, which runs run_pope.py
--method vcd | pai per METHOD entry) and bench (P3-3: the six benchmark manifests + run_llava_bench.sh, which runs
run_bench.py per BENCHMARK entry). Synthetic trees in tmp_path for the builder logic, with a fixture
pope_rq2_300; the real project tree (read only, built into tmp_path) for the contents checks. No download, no
network, no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import shutil
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from vlmhall import manifests as M

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDER = PROJECT_ROOT / "scripts" / "make_kaggle_bundle.py"
RUN_SH = PROJECT_ROOT / "kaggle" / "run_llava_rq1.sh"
RUN_SH_RQ2 = PROJECT_ROOT / "kaggle" / "run_llava_rq2.sh"
RUN_SH_RQ4 = PROJECT_ROOT / "kaggle" / "run_llava_rq4repro.sh"
RUN_SH_BENCH = PROJECT_ROOT / "kaggle" / "run_llava_bench.sh"
BENCH_NAMES = ("mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500", "vqav2_1000")
REQS = PROJECT_ROOT / "kaggle" / "requirements-kaggle.txt"
PINS = {"transformers": "5.17.0", "accelerate": "1.15.0", "datasets": "5.0.1", "huggingface-hub": "1.33.0",
        "hf-xet": "1.6.0", "tokenizers": "0.23.2", "safetensors": "0.8.0"}
FULL_OUT = "/kaggle/working/results/llava/rq1/rows.csv"
FULL_OUT_RQ2 = "/kaggle/working/results/llava/rq2/rows.csv"
RQ4_METHODS = ("vcd", "pai", "pai_always")  # the METHOD entries of run_llava_rq4repro.sh
RQ2_CSV = b"benchmark,split,question_id,image_id,item_key\r\npope,adversarial,7,img_7,k7\r\n"  # fixture manifest


def load_script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mk() -> Iterator[ModuleType]:
    try:
        yield load_script(BUILDER, "make_kaggle_bundle")
    finally:
        sys.modules.pop("make_kaggle_bundle", None)


def write(root: Path, rel: str, data: bytes | str = b"x\n") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return p


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """A tiny project tree: the bundle's files plus things that must stay out."""
    root = tmp_path / "proj"
    for rel in ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/data/__init__.py", "vlmhall/data/pope.py",
                "scripts/run_pope.py", "scripts/run_rq1.py", "scripts/make_kaggle_bundle.py",
                "kaggle/README.md", "kaggle/requirements-kaggle.txt"):
        write(root, rel, f"# {rel}\n")
    write(root, "kaggle/run_llava_rq1.sh", b"#!/usr/bin/env bash\r\nset -e\r\necho hi\r\n")  # CRLF on purpose
    for name in ("pope_analysis_1500", "pope_full_9000"):
        write(root, f"manifests/{name}.csv", b"split,question_id\r\nadversarial,1\r\n")  # bytes kept as is
        write(root, f"manifests/{name}.meta.json", "{}\n")
    for rel in ("vlmhall/__pycache__/models.cpython-312.pyc", "scripts/__pycache__/run_pope.cpython-312.pyc",
                "scripts/notes.txt", "manifests/api_500.csv", "manifests/README.md", "tests/test_x.py",
                "results/qwen/rq1/rows.csv", "checks/x/rows.csv", "docs/SPEC.md", "kaggle/scratch.ipynb",
                "dist/old.zip"):
        write(root, rel)
    return root


EXPECTED = sorted([
    "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq1.sh",
    "manifests/pope_analysis_1500.csv", "manifests/pope_analysis_1500.meta.json",
    "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json",
    "scripts/make_kaggle_bundle.py", "scripts/run_pope.py", "scripts/run_rq1.py",
    "vlmhall/__init__.py", "vlmhall/data/__init__.py", "vlmhall/data/pope.py", "vlmhall/models.py",
])


@pytest.fixture()
def rq2_tree(tree: Path) -> Path:
    """`tree` plus the RQ2 code, run script and a fixture pope_rq2_300 (the rq1 files are there and must stay out)."""
    for rel in ("vlmhall/attention.py", "scripts/run_rq2.py"):
        write(tree, rel, f"# {rel}\n")
    write(tree, "kaggle/run_llava_rq2.sh", b"#!/usr/bin/env bash\r\nset -e\r\necho rq2\r\n")  # CRLF on purpose
    write(tree, "manifests/pope_rq2_300.csv", RQ2_CSV)
    write(tree, "manifests/pope_rq2_300.meta.json", '{"name": "pope_rq2_300"}\n')
    return tree


EXPECTED_RQ2 = sorted([
    "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq2.sh",
    "manifests/pope_rq2_300.csv", "manifests/pope_rq2_300.meta.json",
    "scripts/make_kaggle_bundle.py", "scripts/run_pope.py", "scripts/run_rq1.py", "scripts/run_rq2.py",
    "vlmhall/__init__.py", "vlmhall/attention.py", "vlmhall/data/__init__.py", "vlmhall/data/pope.py",
    "vlmhall/models.py",
])


@pytest.fixture()
def rq4_tree(rq2_tree: Path) -> Path:
    """`rq2_tree` plus the decoding code and the rq4repro run script (pope_full_9000 is in `tree` already)."""
    for rel in ("vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py", "vlmhall/decoding/pai.py"):
        write(rq2_tree, rel, f"# {rel}\n")
    write(rq2_tree, "kaggle/run_llava_rq4repro.sh", b"#!/usr/bin/env bash\r\nset -e\r\necho rq4\r\n")  # CRLF
    return rq2_tree


EXPECTED_RQ4 = sorted([
    "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq4repro.sh",
    "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json",
    "scripts/make_kaggle_bundle.py", "scripts/run_pope.py", "scripts/run_rq1.py", "scripts/run_rq2.py",
    "vlmhall/__init__.py", "vlmhall/attention.py", "vlmhall/data/__init__.py", "vlmhall/data/pope.py",
    "vlmhall/decoding/__init__.py", "vlmhall/decoding/pai.py", "vlmhall/decoding/vcd.py", "vlmhall/models.py",
])


@pytest.fixture()
def bench_tree(rq4_tree: Path) -> Path:
    """`rq4_tree` plus the bench code, the six benchmark manifests and the bench run script."""
    for rel in ("vlmhall/bench.py", "vlmhall/bench_metrics.py", "vlmhall/data/mme.py", "vlmhall/data/hallusionbench.py",
                "vlmhall/data/amber.py", "vlmhall/data/coco.py", "vlmhall/data/vqav2.py", "scripts/run_bench.py"):
        write(rq4_tree, rel, f"# {rel}\n")
    for name in BENCH_NAMES:
        write(rq4_tree, f"manifests/{name}.csv", f"benchmark,split,question_id\r\n{name},s,1\r\n")
        write(rq4_tree, f"manifests/{name}.meta.json", "{}\n")
    write(rq4_tree, "kaggle/run_llava_bench.sh", b"#!/usr/bin/env bash\r\nset -e\r\necho bench\r\n")  # CRLF
    return rq4_tree


EXPECTED_BENCH = sorted([
    "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_bench.sh",
    *[f"manifests/{n}{ext}" for n in BENCH_NAMES for ext in (".csv", ".meta.json")],
    "scripts/make_kaggle_bundle.py", "scripts/run_bench.py", "scripts/run_pope.py", "scripts/run_rq1.py",
    "scripts/run_rq2.py", "vlmhall/__init__.py", "vlmhall/attention.py", "vlmhall/bench.py", "vlmhall/bench_metrics.py",
    "vlmhall/data/__init__.py", "vlmhall/data/amber.py", "vlmhall/data/coco.py", "vlmhall/data/hallusionbench.py",
    "vlmhall/data/mme.py", "vlmhall/data/pope.py", "vlmhall/data/vqav2.py", "vlmhall/decoding/__init__.py",
    "vlmhall/decoding/pai.py", "vlmhall/decoding/vcd.py", "vlmhall/models.py",
])


# --------------------------------------------------------------------------- builder logic

def test_is_bundled(mk: ModuleType) -> None:
    for ok in ("vlmhall/models.py", "vlmhall/data/pope.py", "scripts/run_rq1.py", "kaggle/run_llava_rq1.sh",
               "manifests/pope_full_9000.meta.json"):
        assert mk.is_bundled(ok), ok
    for bad in ("vlmhall/__pycache__/models.cpython-312.pyc", "scripts/notes.txt", "tests/test_x.py",
                "manifests/api_500.csv", "results/qwen/rq1/rows.csv", "kaggle/scratch.ipynb", "vlmhall/../x.py",
                "models.py", "vlmhall/__pycache__/x.py"):
        assert not mk.is_bundled(bad), bad


def test_select_files_keeps_only_the_listed_files(mk: ModuleType, tree: Path) -> None:
    entries = mk.select_files(tree)
    assert [e.arcname for e in entries] == EXPECTED
    assert all(e.path == tree / e.arcname for e in entries)


@pytest.mark.parametrize("missing", ["kaggle/run_llava_rq1.sh", "manifests/pope_full_9000.meta.json",
                                     "scripts/run_rq1.py", "vlmhall/models.py"])
def test_select_files_requires_every_listed_file(mk: ModuleType, tree: Path, missing: str) -> None:
    (tree / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        mk.select_files(tree)


def test_write_bundle_is_deterministic_lf_for_shell_and_byte_exact_otherwise(mk: ModuleType, tree: Path,
                                                                           tmp_path: Path) -> None:
    entries = mk.select_files(tree)
    a, b = tmp_path / "a" / "bundle.zip", tmp_path / "b" / "bundle.zip"
    recs = mk.write_bundle(entries, a, "comment")
    mk.write_bundle(entries, b, "comment")
    assert a.read_bytes() == b.read_bytes()  # same sources -> same zip
    assert not a.with_name("bundle.zip.tmp").exists()
    with zipfile.ZipFile(a) as z:
        assert z.namelist() == EXPECTED and z.comment == b"comment"
        assert z.read("kaggle/run_llava_rq1.sh") == b"#!/usr/bin/env bash\nset -e\necho hi\n"
        csv = "manifests/pope_analysis_1500.csv"
        assert z.read(csv) == (tree / csv).read_bytes()  # manifests keep their bytes (and sha256)
        infos = {i.filename: i for i in z.infolist()}
        assert infos["kaggle/run_llava_rq1.sh"].external_attr >> 16 == 0o755
        assert infos["vlmhall/models.py"].external_attr >> 16 == 0o644
        assert {i.date_time for i in infos.values()} == {(1980, 1, 1, 0, 0, 0)}
    assert [r["arcname"] for r in recs] == EXPECTED
    assert next(r for r in recs if r["arcname"] == "kaggle/run_llava_rq1.sh")["bytes"] == 35
    info = mk.check_bundle(a, 50e6, EXPECTED)
    assert info["n_files"] == len(EXPECTED) and info["zip_bytes"] == a.stat().st_size


def test_to_lf() -> None:
    mk = load_script(BUILDER, "make_kaggle_bundle_lf")
    try:
        assert mk.to_lf(b"a\r\nb\rc\nd") == b"a\nb\nc\nd"
        assert mk.to_lf(b"no newline") == b"no newline"
    finally:
        sys.modules.pop("make_kaggle_bundle_lf", None)


@pytest.mark.parametrize("job", ["rq1", "rq2", "rq4repro", "bench"])
def test_crlf_checkout_of_the_real_run_script_zips_as_lf(mk: ModuleType, bench_tree: Path, tmp_path: Path,
                                                         job: str) -> None:
    """core.autocrlf=true can check run_llava_<job>.sh out with CRLF; the zip must still hold the LF script."""
    rel = f"kaggle/run_llava_{job}.sh"
    lf = (PROJECT_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    assert b"\r" not in lf
    write(bench_tree, rel, lf.replace(b"\n", b"\r\n"))  # a CRLF working copy
    assert b"\r\n" in (bench_tree / rel).read_bytes()
    out = tmp_path / "dist" / f"kaggle_llava_{job}.zip"
    assert mk.main(["--job", job, "--out", str(out)], root=bench_tree) == 0
    with zipfile.ZipFile(out) as z:
        stored = z.read(rel)
    assert stored == lf and b"\r" not in stored
    meta = json.loads(out.with_name(f"kaggle_llava_{job}.meta.json").read_text(encoding="utf-8"))
    rec = next(r for r in meta["files"] if r["arcname"] == rel)
    assert rec["bytes"] == len(lf)  # the meta describes the stored (LF) bytes


def test_check_bundle_rejects_a_shell_script_with_cr(mk: ModuleType, tmp_path: Path) -> None:
    bad = tmp_path / "cr.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("kaggle/run_llava_rq1.sh", b"#!/usr/bin/env bash\r\necho hi\r\n")
        z.writestr("vlmhall/models.py", b"x = 1\r\n")  # CRLF in Python files is fine
    with pytest.raises(ValueError, match="CR characters"):
        mk.check_bundle(bad, 50e6)


def test_gitattributes_keeps_shell_scripts_lf() -> None:
    rules = [ln.split() for ln in (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    assert ["*.sh", "text", "eol=lf"] in rules


def test_write_bundle_refuses_paths_outside_the_list(mk: ModuleType, tree: Path, tmp_path: Path) -> None:
    bad = [mk.Entry("tests/test_x.py", tree / "tests" / "test_x.py")]
    with pytest.raises(ValueError, match="not a bundle path"):
        mk.write_bundle(bad, tmp_path / "bad.zip")


def test_check_bundle_flags_stray_files_size_and_selection(mk: ModuleType, tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "ok.zip"
    mk.write_bundle(mk.select_files(tree), out)
    with pytest.raises(ValueError, match="limit"):
        mk.check_bundle(out, max_bytes=100)
    with pytest.raises(ValueError, match="missing"):
        mk.check_bundle(out, 50e6, [*EXPECTED, "vlmhall/extra.py"])
    stray = tmp_path / "stray.zip"
    with zipfile.ZipFile(stray, "w") as z:
        z.writestr("vlmhall/models.py", "x")
        z.writestr("results/qwen/rq1/rows.csv", "x")
    with pytest.raises(ValueError, match="outside the bundle list"):
        mk.check_bundle(stray, 50e6)


def test_main_writes_zip_meta_and_log(mk: ModuleType, tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "dist" / "kaggle_llava_rq1.zip"
    assert mk.main(["--out", str(out)], root=tree) == 0
    meta = json.loads(out.with_name("kaggle_llava_rq1.meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is True and meta["n_files"] == len(EXPECTED) == len(meta["files"])
    assert meta["zip_bytes"] == out.stat().st_size and meta["zip_mb"] < 50
    assert meta["zip_sha256"] == mk.sha256_path(out)
    assert meta["files_by_dir"] == {"kaggle": 3, "manifests": 4, "scripts": 3, "vlmhall": 4}
    assert meta["manifest"]["name"] == "pope_analysis_1500" and meta["command"].startswith("scripts/make_kaggle")
    assert out.with_suffix(".log").exists()
    # --limit: an incomplete bundle, flagged
    part = tmp_path / "part" / "b.zip"
    assert mk.main(["--out", str(part), "--limit", "2"], root=tree) == 0
    assert json.loads(part.with_name("b.meta.json").read_text(encoding="utf-8"))["complete"] is False
    with zipfile.ZipFile(part) as z:
        assert z.namelist() == EXPECTED[:2]
    # errors: a missing file, a size limit, a non-zip --out
    assert mk.main(["--out", str(tmp_path / "tiny.zip"), "--max-mb", "0.0001"], root=tree) == 1
    assert mk.main(["--out", str(tmp_path / "bundle.tar")], root=tree) == 1
    (tree / "kaggle" / "README.md").unlink()
    assert mk.main(["--out", str(tmp_path / "missing.zip")], root=tree) == 1
    for bad in (["--limit", "0"], ["--max-mb", "0"]):
        with pytest.raises(SystemExit):
            mk.parse_args(bad)


# --------------------------------------------------------------------------- jobs: rq1 unchanged, rq2

def test_jobs_rq1_is_the_original_bundle_and_rq2_runs_pope_rq2_300(mk: ModuleType) -> None:
    assert set(mk.JOBS) == {"rq1", "rq2", "rq4repro", "bench", "phase4"} and mk.DEFAULT_JOB == "rq1"
    rq1, rq2 = mk.JOBS["rq1"], mk.JOBS["rq2"]
    assert (rq1.default_out, rq1.manifest_files, rq1.kaggle_files, rq1.required_code, rq1.not_frozen_hint) == (
        "dist/kaggle_llava_rq1.zip", mk.MANIFEST_FILES, mk.KAGGLE_FILES, mk.REQUIRED_CODE, None)
    assert mk.MANIFEST_FILES == ("manifests/pope_analysis_1500.csv", "manifests/pope_analysis_1500.meta.json",
                                 "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json")
    assert rq2.manifest_names == (M.RQ2_NAME,) and rq2.run_manifest == "manifests/pope_rq2_300.csv"
    assert rq2.manifest_files == ("manifests/pope_rq2_300.csv", "manifests/pope_rq2_300.meta.json")
    assert rq2.kaggle_files == ("kaggle/README.md", "kaggle/run_llava_rq2.sh", "kaggle/requirements-kaggle.txt")
    assert {"scripts/run_rq2.py", "vlmhall/attention.py", "scripts/run_pope.py"} <= set(rq2.required_code)
    assert rq2.default_out == "dist/kaggle_llava_rq2.zip" and rq2.not_frozen_hint
    assert mk.parse_args([]).job == "rq1" and mk.parse_args([]).out == "dist/kaggle_llava_rq1.zip"
    assert mk.parse_args(["--job", "rq2"]).out == "dist/kaggle_llava_rq2.zip"
    assert mk.parse_args(["--job", "rq2", "--out", "checks/x.zip"]).out == "checks/x.zip"
    with pytest.raises(SystemExit):
        mk.parse_args(["--job", "rq3"])


def test_job_rq4repro_runs_pope_full_9000_with_the_decoding_code(mk: ModuleType) -> None:
    job = mk.JOBS["rq4repro"]
    assert job.manifest_names == (M.FULL_NAME,) and job.run_manifest == "manifests/pope_full_9000.csv"
    assert job.manifest_files == ("manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json")
    assert job.kaggle_files == ("kaggle/README.md", "kaggle/run_llava_rq4repro.sh", "kaggle/requirements-kaggle.txt")
    assert {"scripts/run_pope.py", "vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py", "vlmhall/decoding/pai.py",
            "vlmhall/attention.py", "vlmhall/models.py"} <= set(job.required_code)
    assert job.default_out == "dist/kaggle_llava_rq4repro.zip" and job.not_frozen_hint is None  # frozen since P0
    assert mk.parse_args(["--job", "rq4repro"]).out == "dist/kaggle_llava_rq4repro.zip"
    for ok in ("manifests/pope_full_9000.csv", "kaggle/run_llava_rq4repro.sh", "vlmhall/decoding/pai.py"):
        assert mk.is_bundled(ok, job), ok
    for bad in ("manifests/pope_analysis_1500.csv", "manifests/pope_rq2_300.csv", "kaggle/run_llava_rq1.sh",
                "kaggle/run_llava_rq2.sh", "results/llava/rq4/vcd/rows.csv", "tests/test_decoding.py"):
        assert not mk.is_bundled(bad, job), bad
    for other in ("rq1", "rq2"):  # the other bundles stay as they were
        assert not mk.is_bundled("kaggle/run_llava_rq4repro.sh", mk.JOBS[other])


def test_is_bundled_per_job(mk: ModuleType) -> None:
    rq1, rq2 = mk.JOBS["rq1"], mk.JOBS["rq2"]
    for ok in ("manifests/pope_rq2_300.csv", "manifests/pope_rq2_300.meta.json", "kaggle/run_llava_rq2.sh",
               "kaggle/README.md", "scripts/run_rq2.py", "vlmhall/attention.py"):
        assert mk.is_bundled(ok, rq2), ok
    for bad in ("manifests/pope_analysis_1500.csv", "manifests/pope_full_9000.meta.json", "kaggle/run_llava_rq1.sh",
                "results/llava/rq1/rows.csv", "tests/test_x.py"):
        assert not mk.is_bundled(bad, rq2), bad
    for bad in ("manifests/pope_rq2_300.csv", "kaggle/run_llava_rq2.sh"):
        assert not mk.is_bundled(bad, rq1) and not mk.is_bundled(bad), bad  # rq1 (the default) is unchanged


def test_select_files_rq2_keeps_only_its_files(mk: ModuleType, rq2_tree: Path) -> None:
    entries = mk.select_files(rq2_tree, mk.JOBS["rq2"])
    assert [e.arcname for e in entries] == EXPECTED_RQ2
    assert all(e.path == rq2_tree / e.arcname for e in entries)
    # the same tree still gives exactly the rq1 bundle for rq1 (the RQ2 code is .py under scripts/ and vlmhall/)
    rq1_names = [e.arcname for e in mk.select_files(rq2_tree)]
    assert rq1_names == sorted([*EXPECTED, "scripts/run_rq2.py", "vlmhall/attention.py"])


@pytest.mark.parametrize("missing", ["kaggle/run_llava_rq2.sh", "manifests/pope_rq2_300.meta.json",
                                     "scripts/run_rq2.py", "vlmhall/attention.py"])
def test_select_files_rq2_requires_every_listed_file(mk: ModuleType, rq2_tree: Path, missing: str) -> None:
    (rq2_tree / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)) as exc:
        mk.select_files(rq2_tree, mk.JOBS["rq2"])
    assert not isinstance(exc.value, mk.ManifestNotFrozen)


def test_rq2_refuses_to_build_until_pope_rq2_300_is_frozen(mk: ModuleType, rq2_tree: Path, tmp_path: Path,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    (rq2_tree / "manifests" / "pope_rq2_300.csv").unlink()
    with pytest.raises(mk.ManifestNotFrozen, match=r"manifests/pope_rq2_300\.csv not found.*not frozen yet"):
        mk.select_files(rq2_tree, mk.JOBS["rq2"])
    mk.check_frozen(rq2_tree, mk.JOBS["rq1"])  # rq1 has no frozen-manifest gate
    out_dir = tmp_path / "checks" / "rq2_bundle"
    capsys.readouterr()
    assert mk.main(["--job", "rq2", "--out", str(out_dir / "kaggle_llava_rq2.zip")], root=rq2_tree) == 1
    err = capsys.readouterr().err
    assert "refusing to build the rq2 bundle" in err and "pope_rq2_300" in err and "P2-3b" in err
    assert not out_dir.exists()  # nothing written: no zip, meta or log
    # the rq1 bundle of the same tree does not need pope_rq2_300
    assert mk.main(["--out", str(tmp_path / "rq1" / "kaggle_llava_rq1.zip")], root=rq2_tree) == 0


def test_main_rq2_writes_the_rq2_bundle(mk: ModuleType, rq2_tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "dist" / "kaggle_llava_rq2.zip"
    assert mk.main(["--job", "rq2", "--out", str(out)], root=rq2_tree) == 0
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == EXPECTED_RQ2
        assert z.read("kaggle/run_llava_rq2.sh") == b"#!/usr/bin/env bash\nset -e\necho rq2\n"
        assert z.read("manifests/pope_rq2_300.csv") == RQ2_CSV  # byte exact (the manifest sha256 holds)
        assert {i.filename: i.external_attr >> 16 for i in z.infolist()}["kaggle/run_llava_rq2.sh"] == 0o755
    meta = json.loads(out.with_name("kaggle_llava_rq2.meta.json").read_text(encoding="utf-8"))
    assert meta["job"] == "rq2" and meta["complete"] is True and meta["n_files"] == len(EXPECTED_RQ2)
    assert meta["files_by_dir"] == {"kaggle": 3, "manifests": 2, "scripts": 4, "vlmhall": 5}
    assert meta["manifest"]["name"] == "pope_rq2_300" and meta["zip_sha256"] == mk.sha256_path(out)
    mk.check_bundle(out, 50e6, EXPECTED_RQ2, mk.JOBS["rq2"])
    with pytest.raises(ValueError, match="outside the bundle list"):  # an rq2 zip is not an rq1 bundle
        mk.check_bundle(out, 50e6)
    # deterministic: a second build of the same sources is byte identical
    again = tmp_path / "again" / "kaggle_llava_rq2.zip"
    assert mk.main(["--job", "rq2", "--out", str(again)], root=rq2_tree) == 0
    assert again.read_bytes() == out.read_bytes()


def test_out_named_like_the_other_jobs_bundle_is_refused(mk: ModuleType, rq2_tree: Path, tmp_path: Path) -> None:
    rq1_zip = tmp_path / "dist" / "kaggle_llava_rq1.zip"
    assert mk.main(["--job", "rq2", "--out", str(rq1_zip)], root=rq2_tree) == 1
    assert not rq1_zip.parent.exists()
    assert mk.main(["--out", str(tmp_path / "d2" / "kaggle_llava_rq2.zip")], root=rq2_tree) == 1
    assert mk.foreign_bundle_name(Path("x/KAGGLE_LLAVA_RQ1.zip"), mk.JOBS["rq2"]) == "rq1"
    assert mk.foreign_bundle_name(Path("x/kaggle_llava_rq2.zip"), mk.JOBS["rq2"]) is None


def test_select_files_rq4repro_keeps_only_its_files(mk: ModuleType, rq4_tree: Path) -> None:
    entries = mk.select_files(rq4_tree, mk.JOBS["rq4repro"])
    assert [e.arcname for e in entries] == EXPECTED_RQ4
    assert all(e.path == rq4_tree / e.arcname for e in entries)


@pytest.mark.parametrize("missing", ["kaggle/run_llava_rq4repro.sh", "manifests/pope_full_9000.csv",
                                     "manifests/pope_full_9000.meta.json", "vlmhall/decoding/vcd.py",
                                     "vlmhall/decoding/pai.py", "vlmhall/decoding/__init__.py"])
def test_select_files_rq4repro_requires_every_listed_file(mk: ModuleType, rq4_tree: Path, missing: str) -> None:
    (rq4_tree / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        mk.select_files(rq4_tree, mk.JOBS["rq4repro"])


def test_main_rq4repro_writes_the_rq4repro_bundle(mk: ModuleType, rq4_tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "dist" / "kaggle_llava_rq4repro.zip"
    assert mk.main(["--job", "rq4repro", "--out", str(out)], root=rq4_tree) == 0
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == EXPECTED_RQ4
        assert z.read("kaggle/run_llava_rq4repro.sh") == b"#!/usr/bin/env bash\nset -e\necho rq4\n"
        csv = "manifests/pope_full_9000.csv"
        assert z.read(csv) == (rq4_tree / csv).read_bytes()  # byte exact (the manifest sha256 holds)
        assert {i.filename: i.external_attr >> 16 for i in z.infolist()}["kaggle/run_llava_rq4repro.sh"] == 0o755
    meta = json.loads(out.with_name("kaggle_llava_rq4repro.meta.json").read_text(encoding="utf-8"))
    assert meta["job"] == "rq4repro" and meta["complete"] is True and meta["n_files"] == len(EXPECTED_RQ4)
    assert meta["files_by_dir"] == {"kaggle": 3, "manifests": 2, "scripts": 4, "vlmhall": 8}
    assert meta["manifest"]["name"] == "pope_full_9000" and meta["zip_sha256"] == mk.sha256_path(out)
    mk.check_bundle(out, 50e6, EXPECTED_RQ4, mk.JOBS["rq4repro"])
    with pytest.raises(ValueError, match="outside the bundle list"):  # an rq4repro zip is not an rq1 bundle
        mk.check_bundle(out, 50e6)
    again = tmp_path / "again" / "kaggle_llava_rq4repro.zip"
    assert mk.main(["--job", "rq4repro", "--out", str(again)], root=rq4_tree) == 0
    assert again.read_bytes() == out.read_bytes()  # deterministic
    # an --out named like another job's bundle is refused, and nothing is written
    for other in ("kaggle_llava_rq1.zip", "kaggle_llava_rq2.zip"):
        assert mk.main(["--job", "rq4repro", "--out", str(tmp_path / "d3" / other)], root=rq4_tree) == 1
    assert not (tmp_path / "d3").exists()
    assert mk.main(["--job", "rq2", "--out", str(tmp_path / "d4" / "kaggle_llava_rq4repro.zip")], root=rq4_tree) == 1


# --------------------------------------------------------------------------- the real bundle

def test_real_bundle_has_only_the_listed_files_and_is_small(mk: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "kaggle_llava_rq1.zip"
    entries = mk.select_files(PROJECT_ROOT)
    mk.write_bundle(entries, out)
    info = mk.check_bundle(out, 50e6, [e.arcname for e in entries])
    assert info["zip_bytes"] < 50e6
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert not [n for n in names if b"\r\n" in z.read(n) and n.endswith(".sh")]
    fixed = {n for n in names if not n.endswith(".py")}
    assert fixed == {"kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq1.sh",
                     "manifests/pope_analysis_1500.csv", "manifests/pope_analysis_1500.meta.json",
                     "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json"}
    tops = {n.split("/", 1)[0] for n in names}
    assert tops == {"vlmhall", "scripts", "manifests", "kaggle"}
    for need in ("vlmhall/models.py", "vlmhall/data/pope.py", "vlmhall/conditions.py", "scripts/run_pope.py",
                 "scripts/run_rq1.py"):
        assert need in names, need
    assert not [n for n in names if "__pycache__" in n or n.startswith(("tests/", "results/", "checks/"))]


def test_real_rq2_bundle_with_a_fixture_manifest(mk: ModuleType, tmp_path: Path) -> None:
    """The project's code and kaggle/ files (copied, read only) plus a fixture pope_rq2_300: whether or not the real
    manifest is frozen yet, the rq2 bundle holds exactly these files, the LF run script and the manifest's bytes."""
    root = tmp_path / "proj"
    for d in ("vlmhall", "scripts"):
        for p in (PROJECT_ROOT / d).rglob("*.py"):
            if "__pycache__" not in p.parts:
                dst = root / p.relative_to(PROJECT_ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
    for rel in mk.JOBS["rq2"].kaggle_files:
        write(root, rel, (PROJECT_ROOT / rel).read_bytes())
    write(root, "manifests/pope_rq2_300.csv", RQ2_CSV)
    write(root, "manifests/pope_rq2_300.meta.json", "{}\n")
    out = tmp_path / "checks" / "kaggle_llava_rq2.zip"
    assert mk.main(["--job", "rq2", "--out", str(out)], root=root) == 0
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        stored_sh = z.read("kaggle/run_llava_rq2.sh")
        stored_csv = z.read("manifests/pope_rq2_300.csv")
    assert {n for n in names if not n.endswith(".py")} == {
        "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq2.sh",
        "manifests/pope_rq2_300.csv", "manifests/pope_rq2_300.meta.json"}
    assert {n.split("/", 1)[0] for n in names} == {"vlmhall", "scripts", "manifests", "kaggle"}
    for need in ("vlmhall/attention.py", "vlmhall/models.py", "vlmhall/conditions.py", "vlmhall/data/pope.py",
                 "scripts/run_pope.py", "scripts/run_rq2.py"):
        assert need in names, need
    assert stored_sh == RUN_SH_RQ2.read_bytes().replace(b"\r\n", b"\n") and b"\r" not in stored_sh
    assert stored_csv == RQ2_CSV and out.stat().st_size < 50e6


def test_real_rq4repro_bundle_has_only_its_files_and_is_small(mk: ModuleType, tmp_path: Path) -> None:
    job = mk.JOBS["rq4repro"]
    out = tmp_path / "kaggle_llava_rq4repro.zip"
    entries = mk.select_files(PROJECT_ROOT, job)
    mk.write_bundle(entries, out, job=job)
    info = mk.check_bundle(out, 50e6, [e.arcname for e in entries], job)
    assert info["zip_bytes"] < 50e6
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        stored_sh = z.read("kaggle/run_llava_rq4repro.sh")
        stored_csv = z.read("manifests/pope_full_9000.csv")
    assert {n for n in names if not n.endswith(".py")} == {
        "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq4repro.sh",
        "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json"}
    assert {n.split("/", 1)[0] for n in names} == {"vlmhall", "scripts", "manifests", "kaggle"}
    for need in ("vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py", "vlmhall/decoding/pai.py",
                 "vlmhall/attention.py", "vlmhall/models.py", "vlmhall/conditions.py", "vlmhall/data/pope.py",
                 "scripts/run_pope.py"):
        assert need in names, need
    assert stored_sh == RUN_SH_RQ4.read_bytes().replace(b"\r\n", b"\n") and b"\r" not in stored_sh
    assert stored_csv == M.manifest_path(M.FULL_NAME).read_bytes()  # byte exact: the meta's sha256 holds
    assert not [n for n in names if "__pycache__" in n or n.startswith(("tests/", "results/", "checks/"))]


# --------------------------------------------------------------------------- kaggle/ files

def test_requirements_pin_exactly_the_harness_libraries() -> None:
    lines = [ln.strip() for ln in REQS.read_text(encoding="utf-8").splitlines()]
    reqs = [ln for ln in lines if ln and not ln.startswith("#")]
    assert dict(r.split("==") for r in reqs) == PINS
    assert not [r for r in reqs if re.match(r"(torch|torchvision|numpy|pandas|pillow)\b", r, re.IGNORECASE)]
    root_reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for name, version in PINS.items():  # same versions as the laptop's .venv
        assert f"{name}=={version}" in root_reqs, name


def run_command(script: Path = RUN_SH, experiment: str = "rq1", full_out: str = FULL_OUT) -> list[str]:
    """The run command of a kaggle/run_llava_<experiment>.sh, with the full run's $OUT and the default
    $MIN_FREE_GB."""
    raw = script.read_bytes()
    assert b"\r" not in raw  # LF only in the working copy too (.gitattributes *.sh eol=lf)
    text = raw.decode("utf-8")
    assert f'OUT="$WORK/results/llava/{experiment}/rows.csv"' in text and 'WORK="${WORK:-/kaggle/working}"' in text
    assert 'MIN_FREE_GB="${MIN_FREE_GB:-9}"' in text
    run = re.search(r"^RUN=\((.*)\)$", text, re.MULTILINE)
    extra = re.search(r"^RUN\+=\((.*)\)$", text, re.MULTILINE)
    assert run and extra
    cmd = shlex.split(run.group(1).replace('"$OUT"', full_out)) + shlex.split(
        extra.group(1).replace('"$MIN_FREE_GB"', "9"))
    return cmd


def test_run_script_runs_the_rq1_command_with_device_map_auto() -> None:
    cmd = run_command()
    assert cmd[:2] == ["python", "scripts/run_rq1.py"]
    assert " ".join(cmd[2:]) == ("--model llava --manifest pope_analysis_1500 --device cuda --device-map auto "
                                 f"--out {FULL_OUT} --min-free-gb 9")
    text = RUN_SH.read_text(encoding="utf-8")
    for needle in ("pip install -q -r kaggle/requirements-kaggle.txt", "timeout --signal=INT", "results.zip",
                   "get_arch_list", "/kaggle/input", "RESUME_FROM"):
        assert needle in text.replace("{name}.zip", "results.zip"), needle
    banned = re.compile(r"bitsandbytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq", re.IGNORECASE)
    assert not banned.search(text)


def test_run_command_parses_with_the_bundled_cli() -> None:
    rq1 = load_script(PROJECT_ROOT / "scripts" / "run_rq1.py", "run_rq1_bundle_check")
    try:
        rp = rq1.run_pope
        args = rp.parse_args(run_command()[2:], default_conditions=rq1.RQ1_CONDITIONS)
    finally:
        sys.modules.pop("run_rq1_bundle_check", None)
    assert (args.model, args.manifest, args.device, args.device_map) == ("llava", "pope_analysis_1500", "cuda", "auto")
    assert (args.conditions, args.out, args.min_free_gb, args.limit) == ("rq1", FULL_OUT, 9.0, None)
    if sys.platform != "win32":  # /kaggle/... is only absolute on POSIX (Kaggle is Linux)
        assert rp.output_paths(args.out, "llava", "rq1").rows.as_posix() == FULL_OUT


def rq2_command() -> list[str]:
    return run_command(RUN_SH_RQ2, "rq2", FULL_OUT_RQ2)


def heredocs(text: str) -> list[str]:
    """The bodies of the <<'EOF' heredocs of a bash script, in order."""
    return re.findall(r"<<'EOF'[^\n]*\n(.*?)\nEOF\n", text, re.DOTALL)


def test_rq2_run_script_runs_the_rq2_command_in_fp16_with_device_map_auto() -> None:
    cmd = rq2_command()
    assert cmd[:2] == ["python", "scripts/run_rq2.py"]
    assert " ".join(cmd[2:]) == ("--model llava --manifest pope_rq2_300 --device cuda --device-map auto "
                                 f"--dtype float16 --out {FULL_OUT_RQ2} --min-free-gb 9")
    text = RUN_SH_RQ2.read_text(encoding="utf-8")
    for needle in ("pip install -q -r kaggle/requirements-kaggle.txt", "timeout --signal=INT", "results.zip",
                   "get_arch_list", "/kaggle/input", "RESUME_FROM", "'*results/llava/rq2/rows.csv'",
                   '"$RESUME_FROM/results/llava/rq2"', 'OUT="$WORK/$RESULTS_NAME/llava/rq2_limit${LIMIT}/rows.csv"',
                   "vlmhall_kaggle_rq2", '"$CODE/kaggle/run_llava_rq2.sh"', "manifests/pope_rq2_300.csv",
                   'MAX_HOURS="${MAX_HOURS:-11}"'):
        assert needle in text.replace("{name}.zip", "results.zip"), needle
    assert "run_rq1.py" not in text and "rq1/rows.csv" not in text
    banned = re.compile(r"bitsandbytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq", re.IGNORECASE)
    assert not banned.search(text)
    assert not re.search(r"bfloat16|\bbf16\b", " ".join(cmd))  # RQ2 never bf16 (CONTEXT.md)


def test_rq2_run_script_mirrors_the_rq1_environment_check_and_zip_step() -> None:
    rq1, rq2 = heredocs(RUN_SH.read_text(encoding="utf-8")), heredocs(RUN_SH_RQ2.read_text(encoding="utf-8"))
    assert len(rq1) == len(rq2) == 2
    assert rq2[0] == rq1[0].replace("run_rq1.py", "run_rq2.py")  # same pins printout, sm_75 / fp16 / VRAM checks
    assert rq2[1].split("meta = out.with_name")[0] == rq1[1].split("meta = out.with_name")[0]  # same results.zip


def test_rq2_run_command_parses_with_the_bundled_cli() -> None:
    rq2 = load_script(PROJECT_ROOT / "scripts" / "run_rq2.py", "run_rq2_bundle_check")
    try:
        args = rq2.parse_args(rq2_command()[2:])
        assert rq2.rq2_dtype(args.dtype, "cuda") == "float16"
        rp = rq2.rp
    finally:
        sys.modules.pop("run_rq2_bundle_check", None)
    assert (args.model, args.manifest, args.device, args.device_map) == ("llava", "pope_rq2_300", "cuda", "auto")
    assert (args.dtype, args.out, args.min_free_gb, args.limit) == ("float16", FULL_OUT_RQ2, 9.0, None)
    assert args.manifest == M.RQ2_NAME
    if sys.platform != "win32":  # /kaggle/... is only absolute on POSIX (Kaggle is Linux)
        assert rp.output_paths(args.out, "llava", "rq2").rows.as_posix() == FULL_OUT_RQ2


# --------------------------------------------------------------------------- run_llava_rq4repro.sh

def rq4_script() -> str:
    raw = RUN_SH_RQ4.read_bytes()
    assert b"\r" not in raw  # LF only in the working copy too (.gitattributes *.sh eol=lf)
    return raw.decode("utf-8")


def rq4_method_flags(text: str) -> dict[str, list[str]]:
    """METHOD entry -> run_pope.py's method flags, from the script's method_args case."""
    return {m: shlex.split(flags) for m, flags in re.findall(r"^\s+(\w+)\) MARGS=\((.*)\);;$", text, re.MULTILINE)}


def rq4_full_out(method: str) -> str:
    return f"/kaggle/working/results/llava/rq4/{method}/rows.csv"


def rq4_command(method: str) -> list[str]:
    """The run command of METHOD entry `method` for the full run (default $MIN_FREE_GB, no LIMIT)."""
    text = rq4_script()
    run = re.search(r"^  RUN=\((.*)\)$", text, re.MULTILINE)
    extra = re.search(r"^  RUN\+=\(--min-free-gb (.*)\)$", text, re.MULTILINE)
    assert run and extra and extra.group(1) == '"$MIN_FREE_GB"'
    head, tail = run.group(1).split('"${MARGS[@]}"')
    return [*shlex.split(head), *rq4_method_flags(text)[method],
            *shlex.split(tail.replace('"$OUT"', rq4_full_out(method))), "--min-free-gb", "9"]


def test_rq4_run_script_methods_and_output_folders() -> None:
    text = rq4_script()
    assert tuple(rq4_method_flags(text)) == RQ4_METHODS
    assert rq4_method_flags(text) == {"vcd": ["--method", "vcd"],
                                      "pai": ["--method", "pai", "--pai-first-token", "official"],
                                      "pai_always": ["--method", "pai", "--pai-first-token", "always"]}
    for needle in ('echo "$WORK/results/llava/rq4/$1/rows.csv"',  # one folder per METHOD entry
                   'echo "$WORK/$RESULTS_NAME/llava/rq4_limit${LIMIT}/$1/rows.csv"',  # LIMIT check runs apart
                   "RESULTS_NAME=results_check", '"*results/llava/rq4/$m/rows.csv"',
                   '"$RESUME_FROM/results/llava/rq4/$m" "$RESUME_FROM/$m"', 'MAX_HOURS="${MAX_HOURS:-11}"',
                   'MIN_FREE_GB="${MIN_FREE_GB:-9}"', 'WORK="${WORK:-/kaggle/working}"', "vlmhall_kaggle_rq4repro",
                   '"$CODE/kaggle/run_llava_rq4repro.sh"', "manifests/pope_full_9000.csv",
                   "pip install -q -r kaggle/requirements-kaggle.txt", "timeout --signal=INT", "get_arch_list",
                   "/kaggle/input", "{name}.zip", 'RUN+=(--limit "$LIMIT")', "vcd|pai|pai_always"):
        assert needle in text, needle
    assert "run_rq1.py" not in text and "run_rq2.py" not in text
    banned = re.compile(r"bitsandbytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq", re.IGNORECASE)
    assert not banned.search(text)


@pytest.mark.parametrize("method", RQ4_METHODS)
def test_rq4_run_commands_parse_with_the_bundled_cli_in_fp16(method: str) -> None:
    rp = load_script(PROJECT_ROOT / "scripts" / "run_pope.py", "run_pope_rq4_bundle_check")
    try:
        cmd = rq4_command(method)
        assert cmd[:2] == ["python", "scripts/run_pope.py"]
        args = rp.parse_args(cmd[2:])
        settings = rp.method_settings(args.method, rp.method_params(args), args.seed)
        published = rp.method_settings(args.method, (rp.vcd if args.method == "vcd" else rp.pai).POPE, args.seed)
    finally:
        sys.modules.pop("run_pope_rq4_bundle_check", None)
    assert (args.model, args.manifest, args.device, args.device_map) == ("llava", M.FULL_NAME, "cuda", "auto")
    assert (args.dtype, args.out, args.min_free_gb, args.limit) == ("float16", rq4_full_out(method), 9.0, None)
    assert args.method == ("vcd" if method == "vcd" else "pai") and args.seed == 0
    assert not re.search(r"bfloat16|\bbf16\b", " ".join(cmd))  # PAI modifies attention: never bf16 (CONTEXT.md)
    if method == "pai_always":  # the ablation differs from the published PAI settings in first_token only
        assert args.pai_first_token == "always"
        assert {k: v for k, v in settings.items() if v != published[k]} == {"first_token": "always"}
    else:  # vcd and pai: the published POPE settings (vlmhall/decoding, external/README.md)
        assert settings == published
        assert method == "vcd" or args.pai_first_token == "official"
    if sys.platform != "win32":  # /kaggle/... is only absolute on POSIX (Kaggle is Linux)
        assert rp.output_paths(args.out, "llava", "rq4").rows.as_posix() == rq4_full_out(method)


def test_rq4_run_script_mirrors_the_rq1_environment_check_and_zip_step() -> None:
    rq1, rq4 = heredocs(RUN_SH.read_text(encoding="utf-8")), heredocs(rq4_script())
    assert len(rq1) == len(rq4) == 2
    assert rq4[0] == rq1[0].replace("run_rq1.py", "run_pope.py")  # same pins printout, sm_75 / fp16 / VRAM checks

    def zip_block(body: str) -> str:
        return body[body.index("archive = work"):body.index('print(f"== wrote')]

    assert zip_block(rq4[1]) == zip_block(rq1[1])  # the same results.zip
    assert "for out in outs:" in rq4[1] and "method_settings" in rq4[1]  # one summary line per method


# --------------------------------------------------------------------------- bench (P3-3)

def test_job_bench_runs_the_six_benchmarks_and_leaves_the_other_jobs_alone(mk: ModuleType) -> None:
    from vlmhall import bench as B

    job = mk.JOBS["bench"]
    assert job.manifest_names == BENCH_NAMES == tuple(B.BENCHMARKS)
    assert job.run_manifest == "manifests/mme_perception.csv" and job.not_frozen_hint is None  # frozen by P3-1
    assert job.kaggle_files == ("kaggle/README.md", "kaggle/run_llava_bench.sh", "kaggle/requirements-kaggle.txt")
    assert {"scripts/run_bench.py", "scripts/run_pope.py", "vlmhall/bench.py", "vlmhall/bench_metrics.py",
            "vlmhall/data/amber.py", "vlmhall/data/coco.py", "vlmhall/data/vqav2.py", "vlmhall/data/mme.py",
            "vlmhall/data/hallusionbench.py", "vlmhall/decoding/pai.py", "vlmhall/models.py"} <= set(job.required_code)
    assert job.default_out == "dist/kaggle_llava_bench.zip"
    assert mk.parse_args(["--job", "bench"]).out == "dist/kaggle_llava_bench.zip"
    for ok in ("manifests/amber_disc.csv", "manifests/vqav2_1000.meta.json", "kaggle/run_llava_bench.sh"):
        assert mk.is_bundled(ok, job), ok
    for bad in ("manifests/pope_full_9000.csv", "manifests/pope_analysis_1500.csv", "kaggle/run_llava_rq4repro.sh",
                "results/llava/bench/chair_500/rows.csv", "tests/test_run_bench.py", "external/chair_synonyms.txt"):
        assert not mk.is_bundled(bad, job), bad
    # the other jobs keep their definitions; no bench manifest or script gets into their bundles
    assert mk.JOBS["rq1"] is mk.RQ1_JOB and mk.JOBS["rq2"] is mk.RQ2_JOB and mk.JOBS["rq4repro"] is mk.RQ4REPRO_JOB
    for other in ("rq1", "rq2", "rq4repro"):
        for bad in ("kaggle/run_llava_bench.sh", "manifests/chair_500.csv", "manifests/amber_disc.meta.json"):
            assert not mk.is_bundled(bad, mk.JOBS[other]), (other, bad)


def test_select_files_bench_keeps_only_its_files(mk: ModuleType, bench_tree: Path) -> None:
    entries = mk.select_files(bench_tree, mk.JOBS["bench"])
    assert [e.arcname for e in entries] == EXPECTED_BENCH
    # the same tree still gives the rq4repro bundle its own fixed files only
    fixed = {e.arcname for e in mk.select_files(bench_tree, mk.JOBS["rq4repro"]) if not e.arcname.endswith(".py")}
    assert fixed == {"kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_rq4repro.sh",
                     "manifests/pope_full_9000.csv", "manifests/pope_full_9000.meta.json"}


@pytest.mark.parametrize("missing", ["kaggle/run_llava_bench.sh", "manifests/amber_gen.csv",
                                     "manifests/vqav2_1000.meta.json", "scripts/run_bench.py", "vlmhall/bench.py",
                                     "vlmhall/data/coco.py"])
def test_select_files_bench_requires_every_listed_file(mk: ModuleType, bench_tree: Path, missing: str) -> None:
    (bench_tree / missing).unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        mk.select_files(bench_tree, mk.JOBS["bench"])


def test_main_bench_writes_the_bench_bundle(mk: ModuleType, bench_tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "dist" / "kaggle_llava_bench.zip"
    assert mk.main(["--job", "bench", "--out", str(out)], root=bench_tree) == 0
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == EXPECTED_BENCH
        assert z.read("kaggle/run_llava_bench.sh") == b"#!/usr/bin/env bash\nset -e\necho bench\n"
        assert z.read("manifests/chair_500.csv") == (bench_tree / "manifests" / "chair_500.csv").read_bytes()
    meta = json.loads(out.with_name("kaggle_llava_bench.meta.json").read_text(encoding="utf-8"))
    assert meta["job"] == "bench" and meta["complete"] is True and meta["n_files"] == len(EXPECTED_BENCH)
    assert meta["manifest"]["name"] == "mme_perception" and meta["zip_sha256"] == mk.sha256_path(out)
    assert {r["arcname"] for r in meta["files"]} >= {f"manifests/{n}.csv" for n in BENCH_NAMES}  # every sha256
    again = tmp_path / "again" / "kaggle_llava_bench.zip"
    assert mk.main(["--job", "bench", "--out", str(again)], root=bench_tree) == 0
    assert again.read_bytes() == out.read_bytes()  # deterministic
    for other in ("kaggle_llava_rq1.zip", "kaggle_llava_rq4repro.zip"):
        assert mk.main(["--job", "bench", "--out", str(tmp_path / "d5" / other)], root=bench_tree) == 1
    assert mk.main(["--job", "rq4repro", "--out", str(tmp_path / "d6" / "kaggle_llava_bench.zip")],
                   root=bench_tree) == 1


def test_real_bench_bundle_has_only_its_files_and_is_small(mk: ModuleType, tmp_path: Path) -> None:
    job = mk.JOBS["bench"]
    out = tmp_path / "kaggle_llava_bench.zip"
    entries = mk.select_files(PROJECT_ROOT, job)
    mk.write_bundle(entries, out, job=job)
    info = mk.check_bundle(out, 50e6, [e.arcname for e in entries], job)
    assert info["zip_bytes"] < 50e6
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        stored_sh = z.read("kaggle/run_llava_bench.sh")
        stored = {n: z.read(f"manifests/{n}.csv") for n in BENCH_NAMES}
    assert {n for n in names if not n.endswith(".py")} == {
        "kaggle/README.md", "kaggle/requirements-kaggle.txt", "kaggle/run_llava_bench.sh",
        *[f"manifests/{n}{ext}" for n in BENCH_NAMES for ext in (".csv", ".meta.json")]}
    assert stored_sh == RUN_SH_BENCH.read_bytes().replace(b"\r\n", b"\n") and b"\r" not in stored_sh
    assert all(stored[n] == M.manifest_path(n).read_bytes() for n in BENCH_NAMES)  # byte exact
    assert not [n for n in names if "__pycache__" in n or n.startswith(("tests/", "results/", "checks/"))]


def bench_script() -> str:
    raw = RUN_SH_BENCH.read_bytes()
    assert b"\r" not in raw  # LF only in the working copy too (.gitattributes *.sh eol=lf)
    return raw.decode("utf-8")


def bench_command(benchmark: str, amber_dir: str = "/kaggle/input/amber/image") -> list[str]:
    """The run command of BENCHMARK entry `benchmark` for the full run (default $MIN_FREE_GB, no LIMIT)."""
    text = bench_script()
    run = re.search(r"^  RUN=\((.*)\)$", text, re.MULTILINE)
    extra = re.search(r"^  RUN\+=\(--min-free-gb (.*)\)$", text, re.MULTILINE)
    assert run and extra and extra.group(1) == '"$MIN_FREE_GB"'
    full = run.group(1).replace('"$b"', benchmark).replace('"$OUT_ROOT"', "/kaggle/working/results/llava/bench")
    cmd = [*shlex.split(full), "--min-free-gb", "9"]
    if benchmark.startswith("amber_"):
        assert 'case "$b" in amber_*) RUN+=(--amber-images "$AMBER_DIR");; esac' in text
        cmd += ["--amber-images", amber_dir]
    return cmd


def test_bench_run_script_benchmarks_and_folders() -> None:
    text = bench_script()
    assert "ALL_BENCHMARKS=(" + " ".join(BENCH_NAMES) + ")" in text
    for needle in ('OUT_ROOT="$WORK/results/llava/bench"', 'OUT_ROOT="$WORK/$RESULTS_NAME/llava/bench_limit${LIMIT}"',
                   "RESULTS_NAME=results_check", '"*results/llava/bench/$b/rows.csv"',
                   '"$RESUME_FROM/results/llava/bench/$b" "$RESUME_FROM/$b"', 'MAX_HOURS="${MAX_HOURS:-11}"',
                   'MIN_FREE_GB="${MIN_FREE_GB:-9}"', 'WORK="${WORK:-/kaggle/working}"', "vlmhall_kaggle_bench",
                   '"$CODE/kaggle/run_llava_bench.sh"', "VLMHALL_DATA_CACHE", "AMBER_1.jpg",
                   "pip install -q -r kaggle/requirements-kaggle.txt", "timeout --signal=INT", "get_arch_list",
                   "/kaggle/input", "{name}.zip", 'RUN+=(--limit "$LIMIT")', "--no-score"):
        assert needle in text, needle
    assert "run_rq1.py" not in text and "run_pope.py" not in text
    banned = re.compile(r"bitsandbytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq", re.IGNORECASE)
    assert not banned.search(text)


@pytest.mark.parametrize("benchmark", BENCH_NAMES)
def test_bench_run_commands_parse_with_the_bundled_cli_in_fp16(benchmark: str) -> None:
    rb = load_script(PROJECT_ROOT / "scripts" / "run_bench.py", "run_bench_bundle_check")
    try:
        cmd = bench_command(benchmark)
        assert cmd[:2] == ["python", "scripts/run_bench.py"]
        args = rb.parse_args(cmd[2:])
        if sys.platform != "win32":  # /kaggle/... is only absolute on POSIX (Kaggle is Linux)
            rows = rb.bench_paths(rb.bench_root(args.out, "llava"), benchmark, "greedy").rows
            assert rows.as_posix() == f"/kaggle/working/results/llava/bench/{benchmark}/rows.csv"
    finally:
        sys.modules.pop("run_bench_bundle_check", None)
    assert (args.model, args.benchmark, args.device, args.device_map) == ("llava", benchmark, "cuda", "auto")
    assert (args.dtype, args.method, args.min_free_gb, args.limit) == ("float16", "greedy", 9.0, None)
    assert args.no_score is True and args.score_only is False
    assert args.amber_images == ("/kaggle/input/amber/image" if benchmark.startswith("amber_") else None)
    assert not re.search(r"bfloat16|\bbf16\b", " ".join(cmd))


def test_bench_run_script_mirrors_the_rq1_environment_check_and_zip_step() -> None:
    rq1, bench = heredocs(RUN_SH.read_text(encoding="utf-8")), heredocs(bench_script())
    assert len(rq1) == len(bench) == 2
    assert bench[0] == rq1[0].replace("run_rq1.py", "run_bench.py")  # same pins printout, sm_75 / fp16 / VRAM checks

    def zip_block(body: str) -> str:
        return body[body.index("archive = work"):body.index('print(f"== wrote')]

    assert zip_block(bench[1]) == zip_block(rq1[1])  # the same results.zip
    assert "for out in outs:" in bench[1] and "latency" in bench[1]  # one summary line per benchmark
