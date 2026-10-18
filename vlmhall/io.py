"""Resume-safe CSV writer, results reader, run metadata, file hashing and logging setup.

Ported from smoke_test/smoke_test.py (_row_complete, prepare_results_file, read_results,
setup_logging). SPEC H4: append with flush + fsync per write, drop torn rows on open, skip done
keys; rows are keyed by (benchmark, split, question_id, condition), since POPE question IDs repeat
across splits (SPEC §0 harness rules). Every run writes a *.meta.json with the environment, the
command, the manifest hash, the git commit and the dirty state of tracked code (all git fields are
None when the project is not a git repo). Scripts take that git state with git_state() when they
start and pass it to write_meta(git=...), so a commit made while a long run is going does not end up
in its meta.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.device import env_info

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEY_COLS: tuple[str, ...] = ("benchmark", "split", "question_id", "condition")
META_RESERVED = ("env", "command", "argv", "python_executable", "manifest", "git_commit", "git_dirty",
                 "git_dirty_paths", "started_at_utc", "written_at_utc")
GIT_FIELDS: tuple[str, ...] = ("git_commit", "git_dirty", "git_dirty_paths")  # the keys of git_state()
# Paths a run itself writes (results, run logs, run queue); changes there do not make the code dirty.
GIT_DIRTY_IGNORED_PREFIXES: tuple[str, ...] = ("results/", "docs/pipeline/")
_GIT_TIMEOUT_S = 30

RowCheck = Callable[[dict[str, str]], bool]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_IMPORTED_AT_UTC = utc_now()  # fallback start time for write_meta: roughly when the script started


# --------------------------------------------------------------------------- reading rows

def _fsync_file(f: Any) -> None:
    f.flush()
    os.fsync(f.fileno())


def _row_complete(row: dict[str | None, Any], columns: Sequence[str], key_cols: Sequence[str],
                  row_ok: RowCheck | None) -> bool:
    if None in row or any(row.get(c) is None for c in columns):  # extra fields / missing fields
        return False
    if any(row[c] == "" for c in key_cols):
        return False
    if row_ok is None:
        return True
    try:
        return bool(row_ok(row))  # type: ignore[arg-type]
    except (ValueError, TypeError, KeyError):
        return False


def _parse(path: Path, columns: Sequence[str] | None, key_cols: Sequence[str],
           row_ok: RowCheck | None) -> tuple[list[str] | None, list[dict[str, str]], int, bool]:
    """Read `path` -> (header, complete rows, n dropped rows, file needs rewriting).

    Every write ends in "\\n", so bytes after the last newline are a torn row (or a torn header).
    A strict csv reader also catches a row torn inside a quoted multi-line field.
    """
    data = path.read_bytes()
    cut = data.rfind(b"\n")
    if cut < 0:  # not even a complete header line
        return None, [], 0, bool(data)
    tail, data = data[cut + 1:], data[:cut + 1]
    dropped = 1 if tail else 0
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    header = list(reader.fieldnames or [])
    if columns is not None and header != list(columns):
        raise ValueError(f"{path} has columns {header}, not the expected {list(columns)}; move it aside first")
    kc = [c for c in key_cols if c in header]
    rows: list[dict[str, str]] = []
    last_was_error = False
    while True:
        try:
            r = next(reader)
        except StopIteration:
            break
        except csv.Error:  # malformed record; the reader resumes at the next line
            dropped += 1
            last_was_error = True
            continue
        last_was_error = False
        if _row_complete(r, header, kc, row_ok):
            rows.append(r)
        else:
            dropped += 1
    if tail and last_was_error:
        dropped -= 1  # an unterminated quoted field at EOF and the tail are the same torn row
    return header, rows, dropped, dropped > 0


# --------------------------------------------------------------------------- writer

class ResumableCSV:
    """Append-only CSV keyed by `key_cols`; safe to resume after a crash.

    On open, rows cut off by a crash (no final newline, missing or extra fields, empty key, or
    rejected by `row_ok`, e.g. a non-finite p_yes) are dropped and the file is rewritten via a
    temporary file + fsync + os.replace. `done_keys` holds the keys already in the file; `write`
    skips rows whose key is done, and flushes + fsyncs once per call.
    """

    def __init__(self, path: str | Path, columns: Sequence[str], key_cols: Sequence[str] = KEY_COLS,
                 row_ok: RowCheck | None = None) -> None:
        self.path = Path(path)
        self.columns = list(columns)
        self.key_cols = tuple(key_cols)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate column names in {self.columns}")
        missing = [c for c in self.key_cols if c not in self.columns]
        if missing:
            raise ValueError(f"key column(s) {missing} are not in columns {self.columns}")
        self.row_ok = row_ok
        self.n_dropped = 0
        self.done_keys: set[tuple[str, ...]] = set()
        self._f: Any = None
        self._writer: csv.DictWriter | None = None
        self._prepare()

    def _prepare(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        rewrite = True
        if self.path.exists() and self.path.stat().st_size > 0:
            header, rows, self.n_dropped, rewrite = _parse(self.path, None, self.key_cols, self.row_ok)
            if header is not None and header != self.columns:
                raise ValueError(f"{self.path} has columns {header}, not the {self.columns} this run writes; "
                                 "move it aside first")
        if rewrite:
            tmp = self.path.with_name(self.path.name + ".tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
                _fsync_file(f)
            os.replace(tmp, self.path)
            if self.n_dropped:
                log.warning("dropped %d incomplete row(s) from %s", self.n_dropped, self.path)
        self.done_keys = {self._key(r) for r in rows}
        log.info("resuming: %d rows already in %s", len(rows), self.path)

    def _key(self, row: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(str(row[c]) for c in self.key_cols)

    def key_of(self, row: Mapping[str, Any]) -> tuple[str, ...]:
        """The row's key as strings, the form in which it is read back from the file."""
        missing = [c for c in self.key_cols if row.get(c) is None or str(row[c]) == ""]
        if missing:
            raise ValueError(f"row has no value for key column(s) {missing}")
        return self._key(row)

    def is_done(self, row: Mapping[str, Any]) -> bool:
        return self.key_of(row) in self.done_keys

    def write(self, row: Mapping[str, Any]) -> bool:
        """Append one row; return False (and write nothing) if its key is already done."""
        return self.write_rows([row]) == 1

    def write_rows(self, rows: Iterable[Mapping[str, Any]]) -> int:
        """Append rows whose keys are not done, with one flush + fsync; return how many were written.

        Writing a question's conditions in one call keeps them together, as in smoke_test.py.
        """
        todo: list[Mapping[str, Any]] = []
        new_keys: set[tuple[str, ...]] = set()
        for row in rows:
            missing = [c for c in self.columns if c not in row]
            extra = [c for c in row if c not in self.columns]
            if missing or extra:
                raise ValueError(f"row does not match the columns: missing {missing}, extra {extra}")
            key = self.key_of(row)
            if key in self.done_keys or key in new_keys:
                log.debug("skipping done key %s", key)
                continue
            new_keys.add(key)
            todo.append(row)
        if not todo:
            return 0
        if self._f is None:
            self._f = self.path.open("a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._f, fieldnames=self.columns, lineterminator="\n")
        assert self._writer is not None
        self._writer.writerows(todo)
        _fsync_file(self._f)
        self.done_keys |= new_keys
        return len(todo)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f, self._writer = None, None

    def __enter__(self) -> ResumableCSV:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()


def read_results(path: str | Path, columns: Sequence[str] | None = None, numeric: Iterable[str] = (),
                 key_cols: Sequence[str] | None = KEY_COLS, row_ok: RowCheck | None = None) -> pd.DataFrame:
    """Load a results CSV as strings, skipping torn/incomplete rows (the file is not modified).

    `numeric` columns are converted with pd.to_numeric. If all `key_cols` are present, duplicate keys
    keep the last row. A missing file gives an empty DataFrame with `columns`.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(columns or []))
    kc = tuple(key_cols or ())
    header, rows, dropped, _ = _parse(path, columns, kc, row_ok)
    if dropped:
        log.warning("read_results: skipped %d incomplete row(s) in %s", dropped, path)
    df = pd.DataFrame(rows, columns=header or list(columns or []))
    for c in numeric:
        df[c] = pd.to_numeric(df[c])
    if kc and all(c in df.columns for c in kc):
        df = df.drop_duplicates(subset=list(kc), keep="last").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- metadata

def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def _git(root: Path, *args: str) -> str:
    """stdout of a read-only git command run in `root`; raises OSError/SubprocessError on failure.

    --no-optional-locks keeps `git status` from refreshing (writing) the index during a run.
    """
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=root, capture_output=True,
                          text=True, encoding="utf-8", timeout=_GIT_TIMEOUT_S, check=True).stdout


def _is_repo_root(root: Path) -> bool:
    """True if `root` is the top level of a git work tree (not just somewhere inside one)."""
    try:
        top = _git(root, "rev-parse", "--show-toplevel").strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(top) and Path(top).resolve() == root.resolve()


def git_commit(root: str | Path | None = None) -> str | None:
    """HEAD commit of the git repo whose top level is `root` (default: the project root), else None."""
    root = Path(root) if root is not None else PROJECT_ROOT
    if not _is_repo_root(root):
        return None
    try:
        return _git(root, "rev-parse", "HEAD").strip() or None
    except (OSError, subprocess.SubprocessError):
        return None  # e.g. a repo with no commits yet


def count_dirty_paths(porcelain_z: str, ignored_prefixes: Sequence[str] = GIT_DIRTY_IGNORED_PREFIXES) -> int:
    """Number of changed tracked files in `git status --porcelain -z` output, skipping ignored prefixes.

    Entries are "XY path\\0"; renames and copies add the source path as one more "\\0"-ended field
    ("XY new\\0old\\0"), and count once if either path is outside `ignored_prefixes`. Untracked ("??")
    and ignored ("!!") entries are not tracked files and are skipped.
    """
    fields = porcelain_z.split("\0")
    n = 0
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if not entry:
            continue
        status, path = entry[:2], entry[3:]
        paths = [path]
        if "R" in status or "C" in status:
            if i < len(fields):
                paths.append(fields[i])
            i += 1
        if status in ("??", "!!"):
            continue
        if any(not p.startswith(tuple(ignored_prefixes)) for p in paths):
            n += 1
    return n


def git_dirty(root: str | Path | None = None) -> tuple[bool | None, int | None]:
    """(dirty, n_dirty_paths) for tracked files outside results/ and docs/pipeline/ vs HEAD.

    Counts staged and unstaged changes to tracked files (`git status --porcelain -z -uno`); run
    outputs under GIT_DIRTY_IGNORED_PREFIXES are not counted. (None, None) when `root` (default: the
    project root) is not the top level of a git repo, or git fails.
    """
    root = Path(root) if root is not None else PROJECT_ROOT
    if not _is_repo_root(root):
        return None, None
    try:
        out = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None, None
    n = count_dirty_paths(out)
    return n > 0, n


def git_state(root: str | Path | None = None) -> dict[str, Any]:
    """Snapshot of the code's git state: {"git_commit", "git_dirty", "git_dirty_paths"}.

    git_commit is HEAD (see git_commit); git_dirty and git_dirty_paths count changed tracked files
    outside results/ and docs/pipeline/ (see git_dirty). All None when `root` (default: the project
    root) is not the top level of a git repo. Take it when a run starts and pass it to
    write_meta(git=...): the meta then records the code that ran, not HEAD at the time of writing.
    """
    root = Path(root) if root is not None else PROJECT_ROOT
    commit = git_commit(root)
    dirty, n_dirty = git_dirty(root)
    return {"git_commit": commit, "git_dirty": dirty, "git_dirty_paths": n_dirty}


def _checked_git_state(git: Mapping[str, Any]) -> dict[str, Any]:
    """A git_state() snapshot passed to write_meta, as a dict in GIT_FIELDS order; ValueError if malformed."""
    if not isinstance(git, Mapping) or set(git) != set(GIT_FIELDS):
        got = sorted(git) if isinstance(git, Mapping) else type(git).__name__
        raise ValueError(f"git must be a git_state() snapshot with keys {list(GIT_FIELDS)}, got {got}")
    return {k: git[k] for k in GIT_FIELDS}


def _jsonable(x: Any) -> Any:
    if isinstance(x, Path):
        return x.as_posix()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, set | frozenset):
        return sorted(x, key=str)
    return str(x)  # e.g. torch.dtype, torch.device


def write_meta(path: str | Path, meta: Mapping[str, Any], *, manifest: str | Path | None = None,
               device: str | None = None, env: Mapping[str, Any] | None = None,
               argv: Sequence[str] | None = None, started_at: str | None = None,
               git: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write `meta` plus env, command line, manifest name + sha256, git state and UTC timestamps.

    Git state: git_commit (HEAD), git_dirty and git_dirty_paths (see git_state); all None when the
    project is not a git repo. `git` is a git_state() snapshot taken when the run started; without
    it the state is taken now, when the meta is written. The file is written atomically (temporary
    file + fsync + os.replace). Returns the written dict.
    `env` defaults to vlmhall.device.env_info(device); pass one captured at the start of the run to
    record the free VRAM before the model was loaded.
    """
    clash = [k for k in META_RESERVED if k in meta]
    if clash:
        raise ValueError(f"write_meta sets {clash} itself; rename these keys")
    git_fields = _checked_git_state(git) if git is not None else None
    argv = list(sys.argv if argv is None else argv)
    out: dict[str, Any] = dict(meta)
    out["env"] = dict(env) if env is not None else env_info(device)
    out["command"] = shlex.join(argv)
    out["argv"] = argv
    out["python_executable"] = sys.executable
    if manifest is not None:
        mpath = Path(manifest)
        out["manifest"] = {"name": mpath.stem, "path": mpath.as_posix(), "sha256": sha256_file(mpath)}
    else:
        out["manifest"] = None
    out.update(git_fields if git_fields is not None else git_state())
    out["started_at_utc"] = started_at or _IMPORTED_AT_UTC
    out["written_at_utc"] = utc_now()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, default=_jsonable)
        f.write("\n")
        _fsync_file(f)
    os.replace(tmp, path)
    return out


# --------------------------------------------------------------------------- logging

def setup_logging(log_path: str | Path, level: int = logging.INFO, name: str = "vlmhall") -> logging.Logger:
    """Send `name` (default: the vlmhall package logger) to stdout and to `log_path` (appended)."""
    if hasattr(sys.stdout, "reconfigure"):  # non-UTF-8 consoles (e.g. Windows) choke on some BPE tokens
        sys.stdout.reconfigure(errors="backslashreplace")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger
