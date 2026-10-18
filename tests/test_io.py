"""vlmhall.io: resume-safe CSV writer, results reader, run metadata, hashing, logging (SPEC H4)."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import torch

from vlmhall import io as vio

COLUMNS = ["benchmark", "split", "question_id", "condition", "p_yes", "pred_answer", "greedy_text"]


def make_row(qid: int | str, split: str = "adversarial", condition: str = "original", p_yes: float = 0.75,
             greedy_text: str = "") -> dict:
    return {"benchmark": "pope", "split": split, "question_id": qid, "condition": condition, "p_yes": p_yes,
            "pred_answer": "yes" if p_yes > 0.5 else "no", "greedy_text": greedy_text}


def p_yes_finite(row: dict[str, str]) -> bool:
    return math.isfinite(float(row["p_yes"]))


def write_rows(path: Path, rows: list[dict]) -> None:
    with vio.ResumableCSV(path, COLUMNS) as w:
        for r in rows:
            assert w.write(r)


def data_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()[1:]


# --------------------------------------------------------------------------- (1) torn rows

@pytest.mark.parametrize("torn", [
    "pope,random,9,orig",  # cut mid-row: missing fields
    "pope,random,9,original,0.12",  # cut mid-row: missing fields
    "pope,random,9,original,0.12,no,",  # every field present but no final newline: still torn
    'pope,random,9,original,0.12,no,"two\n',  # cut inside a quoted multi-line field, after its newline
    'pope,random,9,original,0.12,no,"two\nli',  # cut inside a quoted multi-line field, after more text
])
def test_torn_last_row_is_dropped_and_file_stays_parseable(tmp_path: Path, torn: str) -> None:
    path = tmp_path / "rows.csv"
    write_rows(path, [make_row(1), make_row(2), make_row(3, greedy_text="'Yes'\nmore")])
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(torn)

    with vio.ResumableCSV(path, COLUMNS) as w:
        assert w.n_dropped == 1
        assert len(w.done_keys) == 3
        assert ("pope", "random", "9", "original") not in w.done_keys
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and not (tmp_path / "rows.csv.tmp").exists()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(df.columns) == COLUMNS
    assert df["question_id"].tolist() == ["1", "2", "3"]
    assert df["greedy_text"].iloc[2] == "'Yes'\nmore"

    with vio.ResumableCSV(path, COLUMNS) as w:  # the torn row can be rescored and appended cleanly
        assert w.n_dropped == 0
        assert w.write(make_row(9, split="random", p_yes=0.1))
    assert len(vio.read_results(path, COLUMNS)) == 4


def test_incomplete_and_rejected_rows_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    write_rows(path, [make_row(1), make_row(2, p_yes=float("nan")), make_row(3)])
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write("pope,adversarial,4\n")  # a short row that does end in a newline
        f.write("pope,adversarial,5,original,0.5,no,,extra\n")  # too many fields
    with vio.ResumableCSV(path, COLUMNS, row_ok=p_yes_finite) as w:
        assert w.n_dropped == 3  # nan p_yes, short row, long row
        assert {k[2] for k in w.done_keys} == {"1", "3"}
    assert len(data_lines(path)) == 2


def test_torn_header_only_file_is_reset(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("benchmark,spl", encoding="utf-8")
    with vio.ResumableCSV(path, COLUMNS) as w:
        assert w.done_keys == set()
    assert path.read_text(encoding="utf-8") == ",".join(COLUMNS) + "\n"


def test_header_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="move it aside"):
        vio.ResumableCSV(path, COLUMNS)
    assert path.read_text(encoding="utf-8") == "a,b\n1,2\n"  # untouched


# --------------------------------------------------------------------------- (2) resume + skip

def test_resume_returns_done_keys_and_skips_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "rows.csv"
    with vio.ResumableCSV(path, COLUMNS) as w:
        assert w.done_keys == set()
        assert w.write(make_row(7))
        assert w.write(make_row(7, condition="no_image", p_yes=0.2))
        assert not w.write(make_row(7, p_yes=0.1))  # same key in the same session
    with vio.ResumableCSV(path, COLUMNS) as w:
        assert w.done_keys == {("pope", "adversarial", "7", "original"), ("pope", "adversarial", "7", "no_image")}
        assert w.is_done(make_row(7)) and w.is_done(make_row("7"))
        assert not w.write(make_row(7, p_yes=0.1))  # same key after resume: skipped
        n = w.write_rows([make_row(8), make_row(8), make_row(7, condition="no_image")])
        assert n == 1  # duplicate in the batch and the done key are skipped
    df = vio.read_results(path, COLUMNS, numeric=["p_yes"])
    assert len(df) == 3 and len(data_lines(path)) == 3
    assert df.loc[(df["question_id"] == "7") & (df["condition"] == "original"), "p_yes"].item() == 0.75


def test_write_validates_rows(tmp_path: Path) -> None:
    with vio.ResumableCSV(tmp_path / "rows.csv", COLUMNS) as w:
        bad = make_row(1)
        del bad["greedy_text"]
        with pytest.raises(ValueError, match="missing"):
            w.write(bad)
        with pytest.raises(ValueError, match="extra"):
            w.write({**make_row(1), "oops": 1})
        with pytest.raises(ValueError, match="key column"):
            w.write(make_row(""))
    with pytest.raises(ValueError, match="key column"):
        vio.ResumableCSV(tmp_path / "other.csv", ["benchmark", "split"])


# --------------------------------------------------------------------------- (3) key includes split

def test_same_question_id_in_two_splits_is_two_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    assert vio.KEY_COLS == ("benchmark", "split", "question_id", "condition")
    with vio.ResumableCSV(path, COLUMNS) as w:
        assert w.write(make_row(1, split="adversarial"))
        assert w.write(make_row(1, split="popular"))
        assert w.write(make_row(1, split="random"))
    with vio.ResumableCSV(path, COLUMNS) as w:
        assert len(w.done_keys) == 3
    df = vio.read_results(path, COLUMNS)
    assert sorted(df["split"]) == ["adversarial", "popular", "random"]
    assert set(df["question_id"]) == {"1"}


# --------------------------------------------------------------------------- read_results

def test_read_results_dedupes_and_skips_torn_rows_without_editing(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows([make_row(1, p_yes=0.2), make_row(2), make_row(1, p_yes=0.9)])
        f.write("pope,adversarial,3,orig")
    before = path.read_bytes()
    df = vio.read_results(path, COLUMNS, numeric=["p_yes"])
    assert path.read_bytes() == before
    assert df["question_id"].tolist() == ["2", "1"]
    assert df["p_yes"].tolist() == [0.75, 0.9]  # duplicate key keeps the last row
    assert vio.read_results(tmp_path / "missing.csv", COLUMNS).columns.tolist() == COLUMNS


# --------------------------------------------------------------------------- (4) meta.json

def test_write_meta_records_env_command_manifest_and_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # no GPU in tests
    monkeypatch.setattr(vio, "PROJECT_ROOT", tmp_path)  # not a git repo
    manifest = tmp_path / "manifests" / "pope_tune_500.csv"
    manifest.parent.mkdir()
    manifest.write_bytes(b"benchmark,split,question_id\npope,random,1\n")
    meta_path = tmp_path / "results" / "rows.meta.json"
    argv = ["scripts/run_pope.py", "--limit", "5", "--out", "results/_dev/my rows.csv"]

    written = vio.write_meta(meta_path, {"seed": 0, "dtype": torch.float16, "out": Path("results/_dev")},
                             manifest=manifest, device="cpu", argv=argv, started_at="2026-10-17T00:00:00+00:00")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and meta["dtype"] == "torch.float16" and meta["out"] == "results/_dev"
    assert meta["env"]["torch"] == torch.__version__ and meta["env"]["gpu_name"] is None
    assert {"python", "platform", "cuda", "transformers"} <= set(meta["env"])
    assert meta["command"] == "scripts/run_pope.py --limit 5 --out 'results/_dev/my rows.csv'"
    assert meta["argv"] == argv
    assert meta["manifest"]["name"] == "pope_tune_500"
    assert meta["manifest"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert "git_commit" in meta and meta["git_commit"] is None
    assert "git_dirty" in meta and meta["git_dirty"] is None
    assert "git_dirty_paths" in meta and meta["git_dirty_paths"] is None
    assert meta["started_at_utc"] == "2026-10-17T00:00:00+00:00"
    assert meta["written_at_utc"].endswith("+00:00")
    assert written["manifest"] == meta["manifest"]
    assert not meta_path.with_name("rows.meta.json.tmp").exists()

    with pytest.raises(ValueError, match="env"):
        vio.write_meta(meta_path, {"env": {}}, argv=argv)


def test_git_commit_is_none_outside_a_repo(tmp_path: Path) -> None:
    assert vio.git_commit(tmp_path) is None
    assert vio.git_dirty(tmp_path) == (None, None)
    assert vio.git_state(tmp_path) == {"git_commit": None, "git_dirty": None, "git_dirty_paths": None}
    assert tuple(vio.git_state(tmp_path)) == vio.GIT_FIELDS
    assert set(vio.GIT_FIELDS) <= set(vio.META_RESERVED)


def test_write_meta_git_snapshot_is_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(vio, "PROJECT_ROOT", tmp_path)  # not a git repo: capturing now would give None
    meta_path = tmp_path / "rows.meta.json"
    snap = {"git_dirty_paths": 3, "git_commit": "a" * 40, "git_dirty": True}  # key order does not matter
    out = vio.write_meta(meta_path, {"x": 1}, device="cpu", argv=["s.py"], git=snap)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["git_commit"], meta["git_dirty"], meta["git_dirty_paths"]) == ("a" * 40, True, 3)
    assert [k for k in meta if k in vio.GIT_FIELDS] == list(vio.GIT_FIELDS)  # same place and order as before
    assert out["git_commit"] == "a" * 40 and meta["x"] == 1
    for bad in ({"git_commit": "a" * 40}, {**snap, "extra": 1}, ["git_commit", "git_dirty", "git_dirty_paths"]):
        with pytest.raises(ValueError, match="git_state"):
            vio.write_meta(meta_path, {}, device="cpu", argv=["s.py"], git=bad)  # type: ignore[arg-type]
    assert json.loads(meta_path.read_text(encoding="utf-8"))["git_commit"] == "a" * 40  # not overwritten
    with pytest.raises(ValueError, match="git_commit"):  # META_RESERVED: meta cannot set git fields itself
        vio.write_meta(meta_path, {"git_commit": "b" * 40}, device="cpu", argv=["s.py"], git=snap)


def test_count_dirty_paths_parses_porcelain_z() -> None:
    assert vio.count_dirty_paths("") == 0
    out = "\0".join([
        " M vlmhall/io.py",  # unstaged edit: counted
        "M  scripts/run_pope.py",  # staged edit: counted
        " D tests/old.py",  # deleted tracked file: counted
        " M results/qwen/pope/rows.csv",  # run output: ignored
        "A  docs/pipeline/logs/R9.log",  # run log: ignored
        "R  vlmhall/new name.py", "vlmhall/old.py",  # rename (new, old): counted once
        "R  results/b.csv", "results/a.csv",  # rename inside results/: ignored
        "R  vlmhall/moved.py", "results/moved.py",  # rename out of results/: counted
        "?? notes.txt",  # untracked: ignored
        "!! .venv/",  # ignored file: ignored
    ]) + "\0"
    assert vio.count_dirty_paths(out) == 5
    assert vio.count_dirty_paths(out, ignored_prefixes=()) == 8
    assert vio.count_dirty_paths(" M docs/pipeline_notes.md\0") == 1  # prefix match is on the directory


def _git(repo: Path, *args: str) -> str:
    # Identity and signing set per command, so the user's git config is neither needed nor changed.
    cmd = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
           "-c", "init.defaultBranch=main", "-c", "core.autocrlf=false", *args]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True, timeout=60).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_write_meta_records_commit_and_dirty_state_in_a_git_repo(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    repo = tmp_path / "proj"
    for rel in ("vlmhall/mod.py", "vlmhall/other.py", "results/qwen/rows.csv", "docs/pipeline/RUNS.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"{rel}\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(vio, "PROJECT_ROOT", repo)
    meta_path = tmp_path / "out" / "rows.meta.json"  # outside the repo
    argv = ["scripts/x.py"]

    def meta_now() -> dict:
        vio.write_meta(meta_path, {}, device="cpu", argv=argv)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    meta = meta_now()
    assert re.fullmatch(r"[0-9a-f]{40}", meta["git_commit"]) and meta["git_commit"] == head
    assert meta["git_dirty"] is False and meta["git_dirty_paths"] == 0

    # Run outputs, run logs and untracked files do not make the code dirty.
    (repo / "results/qwen/rows.csv").write_text("changed\n", encoding="utf-8")
    (repo / "docs/pipeline/RUNS.md").write_text("changed\n", encoding="utf-8")
    (repo / "scratch.py").write_text("x = 1\n", encoding="utf-8")
    meta = meta_now()
    assert meta["git_dirty"] is False and meta["git_dirty_paths"] == 0

    # Edited or deleted tracked code does.
    (repo / "vlmhall/mod.py").write_text("changed\n", encoding="utf-8")
    (repo / "vlmhall/other.py").unlink()
    meta = meta_now()
    assert meta["git_dirty"] is True and meta["git_dirty_paths"] == 2
    assert meta["git_commit"] == head
    assert vio.git_dirty(repo) == (True, 2)

    # A subdirectory of a repo is not a repo root: every git field is None.
    monkeypatch.setattr(vio, "PROJECT_ROOT", repo / "vlmhall")
    meta = meta_now()
    assert meta["git_commit"] is None and meta["git_dirty"] is None and meta["git_dirty_paths"] is None


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_write_meta_records_the_git_state_at_run_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit (and an uncommitted edit) between the start of a run and its meta write is not recorded (H4)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    repo = tmp_path / "proj"
    code = repo / "vlmhall" / "mod.py"
    code.parent.mkdir(parents=True)
    code.write_text("v = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    start_head = _git(repo, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(vio, "PROJECT_ROOT", repo)

    at_start = vio.git_state()  # what a script takes when it starts
    assert at_start == {"git_commit": start_head, "git_dirty": False, "git_dirty_paths": 0}
    assert vio.git_state(repo) == at_start

    # While the run is going: a new commit, then an uncommitted edit of tracked code.
    code.write_text("v = 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "during the run")
    new_head = _git(repo, "rev-parse", "HEAD").strip()
    code.write_text("v = 3\n", encoding="utf-8")
    assert new_head != start_head

    meta_path = tmp_path / "out" / "rows.meta.json"
    vio.write_meta(meta_path, {}, device="cpu", argv=["scripts/x.py"], git=at_start)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["git_commit"], meta["git_dirty"], meta["git_dirty_paths"]) == (start_head, False, 0)

    # Without a snapshot the state is taken at write time (the old behaviour): the newer commit, dirty.
    vio.write_meta(meta_path, {}, device="cpu", argv=["scripts/x.py"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["git_commit"], meta["git_dirty"], meta["git_dirty_paths"]) == (new_head, True, 1)


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    p = tmp_path / "blob.bin"
    data = bytes(range(256)) * 5000
    p.write_bytes(data)
    assert vio.sha256_file(p, chunk_size=4096) == hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- logging

def test_setup_logging_writes_package_logs_to_file(tmp_path: Path) -> None:
    logger = logging.getLogger("vlmhall")
    saved = (list(logger.handlers), logger.level, logger.propagate)
    log_path = tmp_path / "logs" / "rows.log"
    try:
        out = vio.setup_logging(log_path)
        assert out is logger
        logging.getLogger("vlmhall.device").warning("slow forward %.1f s", 6.5)
        vio.setup_logging(log_path)  # calling twice must not duplicate handlers
        assert len(logger.handlers) == 2
        for h in logger.handlers:
            h.flush()
        text = log_path.read_text(encoding="utf-8")
        assert "WARNING vlmhall.device: slow forward 6.5 s" in text
        assert text.count("slow forward") == 1
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        for h in saved[0]:
            logger.addHandler(h)
        logger.setLevel(saved[1])
        logger.propagate = saved[2]
