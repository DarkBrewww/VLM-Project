"""Build dist/kaggle_llava_rq1.zip: the self-contained bundle for the llava RQ1 run on Kaggle (R7, kaggle/README.md).

Contents (paths relative to the zip root, nothing else):
- vlmhall/**/*.py and scripts/**/*.py (no __pycache__, no other files)
- manifests/pope_analysis_1500.csv + .meta.json, manifests/pope_full_9000.csv + .meta.json (the random_image pool)
- kaggle/README.md, kaggle/run_llava_rq1.sh, kaggle/requirements-kaggle.txt

Files are stored byte for byte (the manifests keep their sha256), except that *.sh files are always stored with LF
line endings (CRLF and lone CR -> LF), whatever the working copy has (git's core.autocrlf may check them out as
CRLF, and a CRLF bash script fails on Linux); check_bundle rejects a .sh entry that still contains a CR. The
archive is deterministic: sorted entries, fixed timestamps and modes, so the same sources give the same zip sha256.
The zip comment records the source git commit. The build fails if a required file is missing or the zip is not
smaller than --max-mb (default 50 MB).

Outputs: the zip (--out, default dist/kaggle_llava_rq1.zip), <stem>.meta.json next to it (command, environment,
git state, every file's size and sha256, the zip's sha256 and size) and <stem>.log.
--limit K packs only the first K files (sorted order): an incomplete bundle for checks, flagged in the meta.

    .venv/Scripts/python scripts/make_kaggle_bundle.py
    .venv/Scripts/python scripts/make_kaggle_bundle.py --out checks/kaggle_bundle/kaggle_llava_rq1.zip
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shlex
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vlmhall.io import git_commit, git_dirty, setup_logging, utc_now, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.make_kaggle_bundle")

SCRIPT = "scripts/make_kaggle_bundle.py"
DEFAULT_OUT = "dist/kaggle_llava_rq1.zip"
MAX_MB = 50.0  # bundle size limit (10^6 bytes)
CODE_DIRS: tuple[str, ...] = ("vlmhall", "scripts")  # every *.py below these, caches excluded
MANIFEST_NAMES: tuple[str, ...] = ("pope_analysis_1500", "pope_full_9000")  # run manifest + random_image pool
MANIFEST_FILES: tuple[str, ...] = tuple(f"manifests/{n}{ext}" for n in MANIFEST_NAMES for ext in (".csv", ".meta.json"))
KAGGLE_FILES: tuple[str, ...] = ("kaggle/README.md", "kaggle/run_llava_rq1.sh", "kaggle/requirements-kaggle.txt")
REQUIRED_CODE: tuple[str, ...] = ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/data/pope.py",
                                  "scripts/run_pope.py", "scripts/run_rq1.py")
LF_SUFFIXES: tuple[str, ...] = (".sh",)
ZIP_DATE = (1980, 1, 1, 0, 0, 0)  # earliest zip timestamp: no build time in the archive
EXEC_SUFFIXES: tuple[str, ...] = (".sh",)


@dataclass(frozen=True)
class Entry:
    arcname: str  # posix path inside the zip
    path: Path  # source file


# --------------------------------------------------------------------------- pure helpers

def is_bundled(arcname: str) -> bool:
    """True for the paths the bundle may contain (the fixed files, or a .py file under a code dir, no caches)."""
    if arcname in MANIFEST_FILES or arcname in KAGGLE_FILES:
        return True
    parts = arcname.split("/")
    return (len(parts) >= 2 and parts[0] in CODE_DIRS and arcname.endswith(".py") and "__pycache__" not in parts
            and all(p and p not in (".", "..") for p in parts))


def select_files(root: Path) -> list[Entry]:
    """The bundle's files under `root`, sorted by arcname; FileNotFoundError lists every missing required one."""
    root = Path(root)
    entries: dict[str, Path] = {}
    for d in CODE_DIRS:
        base = root / d
        if base.is_dir():
            for p in base.rglob("*.py"):
                if p.is_file():
                    entries[p.relative_to(root).as_posix()] = p
    for rel in (*MANIFEST_FILES, *KAGGLE_FILES):
        if (root / rel).is_file():
            entries[rel] = root / rel
    missing = [rel for rel in (*REQUIRED_CODE, *MANIFEST_FILES, *KAGGLE_FILES) if rel not in entries]
    if missing:
        raise FileNotFoundError(f"missing bundle file(s) under {root.as_posix()}: {missing}")
    kept = {a: p for a, p in entries.items() if is_bundled(a)}
    return [Entry(a, kept[a]) for a in sorted(kept)]


def file_bytes(entry: Entry) -> bytes:
    """The bytes stored for an entry: the file as is; shell scripts with LF line endings (CRLF / CR -> LF)."""
    data = entry.path.read_bytes()
    if entry.arcname.endswith(LF_SUFFIXES):
        data = to_lf(data)
    return data


def to_lf(data: bytes) -> bytes:
    """CRLF and lone CR line endings -> LF."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def write_bundle(entries: Sequence[Entry], out: Path, comment: str = "") -> list[dict[str, Any]]:
    """Write a deterministic zip of `entries` to `out` (via a temporary file); the per-file records."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    records = []
    with zipfile.ZipFile(tmp, "w") as z:
        for e in entries:
            if not is_bundled(e.arcname):
                raise ValueError(f"{e.arcname} is not a bundle path")
            data = file_bytes(e)
            info = zipfile.ZipInfo(e.arcname, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # unix, so the mode bits below are honoured by unzip
            info.external_attr = (0o755 if e.arcname.endswith(EXEC_SUFFIXES) else 0o644) << 16
            z.writestr(info, data, compresslevel=9)
            records.append({"arcname": e.arcname, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        z.comment = comment.encode("utf-8")
    tmp.replace(out)
    return records


def check_bundle(zip_path: Path, max_bytes: float, expected: Sequence[str] | None = None) -> dict[str, Any]:
    """Re-open the zip: only bundle paths (exactly `expected` if given), a clean CRC check, LF-only shell scripts,
    and the size limit."""
    zip_path = Path(zip_path)
    size = zip_path.stat().st_size
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad_crc = z.testzip()
        with_cr = [n for n in names if n.endswith(LF_SUFFIXES) and b"\r" in z.read(n)]
    problems = []
    if with_cr:
        problems.append(f"shell scripts with CR characters (must be LF only): {with_cr}")
    if bad_crc is not None:
        problems.append(f"bad CRC in {bad_crc}")
    stray = [n for n in names if not is_bundled(n)]
    if stray:
        problems.append(f"files outside the bundle list: {stray}")
    if len(set(names)) != len(names):
        problems.append("duplicate entries")
    if expected is not None and sorted(names) != sorted(expected):
        problems.append(f"entries differ from the selection: missing {sorted(set(expected) - set(names))}, "
                        f"extra {sorted(set(names) - set(expected))}")
    if size >= max_bytes:
        problems.append(f"{size} bytes, not below the {max_bytes:.0f}-byte limit")
    if problems:
        raise ValueError(f"{zip_path.as_posix()}: " + "; ".join(problems))
    return {"n_files": len(names), "zip_bytes": size}


def sha256_path(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="make_kaggle_bundle.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=DEFAULT_OUT, help=f"zip path (default {DEFAULT_OUT}; relative to the project root)")
    p.add_argument("--limit", type=int, default=None, help="only the first K files (an incomplete bundle, for checks)")
    p.add_argument("--max-mb", type=float, default=MAX_MB,
                   help=f"fail unless the zip is below this many MB (default {MAX_MB:g})")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.max_mb <= 0:
        p.error(f"--max-mb must be > 0, got {args.max_mb}")
    return args


def main(argv: Sequence[str] | None = None, root: Path = PROJECT_ROOT) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    started = utc_now()
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    if out.suffix.lower() != ".zip":
        print(f"ERROR: --out must be a .zip path, got {args.out}", file=sys.stderr)
        return 1
    meta_path = out.with_name(f"{out.stem}.meta.json")
    logger = setup_logging(out.with_suffix(".log"))
    try:
        log.info("command: %s", shlex.join(cmd))
        try:
            entries = select_files(root)
        except FileNotFoundError as e:
            log.error("%s", e)
            return 1
        complete = args.limit is None or args.limit >= len(entries)
        if not complete:
            log.warning("--limit %d: packing %d of %d files; this bundle is INCOMPLETE (checks only)", args.limit,
                        args.limit, len(entries))
            entries = entries[: args.limit]
        commit, (dirty, _) = git_commit(root), git_dirty(root)
        comment = f"{SCRIPT}; git_commit={commit}; git_dirty={dirty}"
        records = write_bundle(entries, out, comment)
        max_bytes = args.max_mb * 1e6
        try:
            checked = check_bundle(out, max_bytes, [e.arcname for e in entries])
        except ValueError as e:
            log.error("%s", e)
            return 1
        zip_sha = sha256_path(out)
        by_top: dict[str, int] = {}
        for r in records:
            top = r["arcname"].split("/", 1)[0]
            by_top[top] = by_top.get(top, 0) + 1
        meta = {"script": SCRIPT, "out": out.as_posix(), "complete": complete, "limit": args.limit,
                "n_files": checked["n_files"], "files_by_dir": by_top, "zip_bytes": checked["zip_bytes"],
                "zip_mb": checked["zip_bytes"] / 1e6, "max_mb": args.max_mb, "zip_sha256": zip_sha,
                "zip_comment": comment, "lf_normalized_suffixes": list(LF_SUFFIXES), "files": records}
        write_meta(meta_path, meta, manifest=root / MANIFEST_FILES[0], argv=cmd, started_at=started)
        for r in records:
            log.info("  %-48s %10d B  %s", r["arcname"], r["bytes"], r["sha256"][:12])
        log.info("wrote %s: %d files (%s), %.3f MB (limit %g MB), sha256 %s", out.as_posix(), checked["n_files"],
                 by_top, checked["zip_bytes"] / 1e6, args.max_mb, zip_sha)
        log.info("meta written to %s", meta_path.as_posix())
        return 0
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
