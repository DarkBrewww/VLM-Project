"""Project layout and tooling configuration (docs/pipeline/CONTEXT.md Layout)."""

import tomllib
from pathlib import Path

import pytest

import vlmhall
import vlmhall.data

LAYOUT_DIRS = [
    "vlmhall",
    "vlmhall/data",
    "scripts",
    "tests",
    "tests/fixtures",
    "manifests",
    "results",
    "figures",
    "reports",
]
# Git-ignored scratch folders: absent on a fresh clone (scripts create them on demand with mkdir(parents=True)).
SCRATCH_DIRS = ["checks"]


def _gitignore_patterns(project_root: Path) -> set[str]:
    lines = (project_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")}


def test_vlmhall_imports_from_project_root(project_root: Path) -> None:
    assert Path(vlmhall.__file__).resolve().parent == project_root / "vlmhall"
    assert Path(vlmhall.data.__file__).resolve().parent == project_root / "vlmhall" / "data"


@pytest.mark.parametrize("rel", LAYOUT_DIRS)
def test_layout_dir_exists(project_root: Path, rel: str) -> None:
    assert (project_root / rel).is_dir(), f"missing layout directory: {rel}"


@pytest.mark.parametrize("rel", SCRATCH_DIRS)
def test_scratch_dir_is_git_ignored(project_root: Path, rel: str) -> None:
    assert f"/{rel}/" in _gitignore_patterns(project_root), f"{rel}/ must stay git-ignored"
    path = project_root / rel
    if not path.exists():
        pytest.skip(f"{rel}/ is git-ignored scratch and absent (fresh clone)")
    assert path.is_dir(), f"{rel} exists but is not a directory"


def test_tools_skip_smoke_test_and_reference(project_root: Path) -> None:
    cfg = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    ruff_excluded = set(cfg["tool"]["ruff"]["extend-exclude"])
    assert {"smoke_test", "reference", ".venv"} <= ruff_excluded
    pytest_cfg = cfg["tool"]["pytest"]["ini_options"]
    assert pytest_cfg["testpaths"] == ["tests"]
    assert {"smoke_test", "reference"} <= set(pytest_cfg["norecursedirs"])


@pytest.mark.gpu
def test_cuda_torch_available() -> None:
    import torch

    assert torch.version.cuda is not None, f"CPU-only torch build: {torch.__version__}"
    assert torch.cuda.is_available()
