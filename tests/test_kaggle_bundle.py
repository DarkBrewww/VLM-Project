"""scripts/make_kaggle_bundle.py and the kaggle/ files: file selection, a deterministic zip with only the listed
files, LF shell scripts, the size limit, the pins, and that the run command parses with the bundled CLI.

Synthetic trees in tmp_path for the builder logic; the real project tree (read only, built into tmp_path) for the
contents check. No download, no network, no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDER = PROJECT_ROOT / "scripts" / "make_kaggle_bundle.py"
RUN_SH = PROJECT_ROOT / "kaggle" / "run_llava_rq1.sh"
REQS = PROJECT_ROOT / "kaggle" / "requirements-kaggle.txt"
PINS = {"transformers": "5.17.0", "accelerate": "1.15.0", "datasets": "5.0.1", "huggingface-hub": "1.33.0",
        "hf-xet": "1.6.0", "tokenizers": "0.23.2", "safetensors": "0.8.0"}
FULL_OUT = "/kaggle/working/results/llava/rq1/rows.csv"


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


def test_crlf_checkout_of_the_real_run_script_zips_as_lf(mk: ModuleType, tree: Path, tmp_path: Path) -> None:
    """core.autocrlf=true can check run_llava_rq1.sh out with CRLF; the zip must still hold the LF script."""
    lf = RUN_SH.read_bytes().replace(b"\r\n", b"\n")
    assert b"\r" not in lf
    write(tree, "kaggle/run_llava_rq1.sh", lf.replace(b"\n", b"\r\n"))  # a CRLF working copy
    assert b"\r\n" in (tree / "kaggle" / "run_llava_rq1.sh").read_bytes()
    out = tmp_path / "dist" / "kaggle_llava_rq1.zip"
    assert mk.main(["--out", str(out)], root=tree) == 0
    with zipfile.ZipFile(out) as z:
        stored = z.read("kaggle/run_llava_rq1.sh")
    assert stored == lf and b"\r" not in stored
    meta = json.loads(out.with_name("kaggle_llava_rq1.meta.json").read_text(encoding="utf-8"))
    rec = next(r for r in meta["files"] if r["arcname"] == "kaggle/run_llava_rq1.sh")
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


# --------------------------------------------------------------------------- kaggle/ files

def test_requirements_pin_exactly_the_harness_libraries() -> None:
    lines = [ln.strip() for ln in REQS.read_text(encoding="utf-8").splitlines()]
    reqs = [ln for ln in lines if ln and not ln.startswith("#")]
    assert dict(r.split("==") for r in reqs) == PINS
    assert not [r for r in reqs if re.match(r"(torch|torchvision|numpy|pandas|pillow)\b", r, re.IGNORECASE)]
    root_reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for name, version in PINS.items():  # same versions as the laptop's .venv
        assert f"{name}=={version}" in root_reqs, name


def run_command() -> list[str]:
    """The run_rq1.py command of run_llava_rq1.sh, with the full run's $OUT and the default $MIN_FREE_GB."""
    text = RUN_SH.read_text(encoding="utf-8")
    assert "\r\n" not in text
    assert 'OUT="$WORK/results/llava/rq1/rows.csv"' in text and 'WORK="${WORK:-/kaggle/working}"' in text
    assert 'MIN_FREE_GB="${MIN_FREE_GB:-9}"' in text
    run = re.search(r"^RUN=\((.*)\)$", text, re.MULTILINE)
    extra = re.search(r"^RUN\+=\((.*)\)$", text, re.MULTILINE)
    assert run and extra
    cmd = shlex.split(run.group(1).replace('"$OUT"', FULL_OUT)) + shlex.split(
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
