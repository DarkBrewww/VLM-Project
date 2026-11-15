"""Build a self-contained Kaggle bundle for a llava run (kaggle/README.md): --job rq1 (default) for RQ1 (R7),
--job rq2 for RQ2 (R10), --job rq4repro for the VCD / PAI POPE reproduction (R15, R16), --job bench for the
benchmark baselines (P3-3: scripts/run_bench.py on the six benchmark manifests), --job phase4 for the Phase 4 llava
runs (R20, P4-3: kaggle/run_llava_phase4.sh with JOB=greedy9000 | bench_vcd | bench_pai | features).

Contents (paths relative to the zip root, nothing else):
- every job: vlmhall/**/*.py and scripts/**/*.py (no __pycache__, no other files), kaggle/README.md and
  kaggle/requirements-kaggle.txt
- rq1 (dist/kaggle_llava_rq1.zip): manifests/pope_analysis_1500.csv + .meta.json, manifests/pope_full_9000.csv +
  .meta.json (the random_image pool) and kaggle/run_llava_rq1.sh
- rq2 (dist/kaggle_llava_rq2.zip): manifests/pope_rq2_300.csv + .meta.json and kaggle/run_llava_rq2.sh. run_rq2.py
  shows only the RQ1 original condition, so no random_image pool and no other manifest. The build refuses to start
  (exit 1, nothing written) until pope_rq2_300 is frozen (P2-3b writes manifests/pope_rq2_300.csv).
- rq4repro (dist/kaggle_llava_rq4repro.zip): manifests/pope_full_9000.csv + .meta.json (the run manifest; the
  methods score condition original only, so no other manifest) and kaggle/run_llava_rq4repro.sh, which runs
  scripts/run_pope.py --method vcd | pai (vlmhall/decoding/) on it.
- bench (dist/kaggle_llava_bench.zip): the six benchmark manifests (mme_perception, hallusionbench, amber_disc,
  amber_gen, chair_500, vqav2_1000) + .meta.json, and kaggle/run_llava_bench.sh, which runs scripts/run_bench.py
  once per benchmark (rows only; scored on the laptop after the import). The images are not bundled: MME and
  HallusionBench come from the pinned HF parquet files, COCO by URL, AMBER from a Kaggle dataset the user attaches.
- phase4 (dist/kaggle_llava_phase4.zip): manifests/pope_full_9000 (JOB=greedy9000: scripts/run_pope.py --method
  greedy), pope_analysis_1500 and the six benchmark manifests (JOB=bench_vcd / bench_pai: scripts/run_bench.py
  --method vcd | pai with the P4-1 KV-cached decoding; JOB=features: scripts/run_rq3_features.py, P4-2, on
  pope_analysis_1500 and amber_disc), each with its .meta.json, and kaggle/run_llava_phase4.sh. The other jobs'
  bundles are unchanged.

Files are stored byte for byte (the manifests keep their sha256), except that *.sh files are always stored with LF
line endings (CRLF and lone CR -> LF), whatever the working copy has (git's core.autocrlf may check them out as
CRLF, and a CRLF bash script fails on Linux); check_bundle rejects a .sh entry that still contains a CR. The
archive is deterministic: sorted entries, fixed timestamps and modes, so the same sources give the same zip sha256.
The zip comment records the source git commit. The build fails if a required file is missing or the zip is not
smaller than --max-mb (default 50 MB).

Outputs: the zip (--out, default the job's dist/kaggle_llava_<job>.zip), <stem>.meta.json next to it (job,
command, environment, git state, every file's size and sha256, the zip's sha256 and size) and <stem>.log. An --out
named like another job's bundle (e.g. --job rq2 --out .../kaggle_llava_rq1.zip) is refused.
--limit K packs only the first K files (sorted order): an incomplete bundle for checks, flagged in the meta.

    .venv/Scripts/python scripts/make_kaggle_bundle.py
    .venv/Scripts/python scripts/make_kaggle_bundle.py --out checks/kaggle_bundle/kaggle_llava_rq1.zip
    .venv/Scripts/python scripts/make_kaggle_bundle.py --job rq2
    .venv/Scripts/python scripts/make_kaggle_bundle.py --job rq4repro
    .venv/Scripts/python scripts/make_kaggle_bundle.py --job bench
    .venv/Scripts/python scripts/make_kaggle_bundle.py --job phase4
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
LF_SUFFIXES: tuple[str, ...] = (".sh",)
ZIP_DATE = (1980, 1, 1, 0, 0, 0)  # earliest zip timestamp: no build time in the archive
EXEC_SUFFIXES: tuple[str, ...] = (".sh",)


def manifest_files(names: Sequence[str]) -> tuple[str, ...]:
    """manifests/<name>.csv and manifests/<name>.meta.json for every name, in order."""
    return tuple(f"manifests/{n}{ext}" for n in names for ext in (".csv", ".meta.json"))


@dataclass(frozen=True)
class Job:
    """What one Kaggle job's bundle holds besides vlmhall/ and scripts/."""
    name: str
    default_out: str
    manifest_names: tuple[str, ...]  # the run manifest first: its name and sha256 go into the meta
    kaggle_files: tuple[str, ...]
    required_code: tuple[str, ...]
    not_frozen_hint: str | None = None  # set: refuse to build while the run manifest's CSV is missing

    @property
    def manifest_files(self) -> tuple[str, ...]:
        return manifest_files(self.manifest_names)

    @property
    def run_manifest(self) -> str:
        return f"manifests/{self.manifest_names[0]}.csv"


# rq1 (R7): unchanged from the first bundle (the module-level names below are the rq1 job's).
MANIFEST_NAMES: tuple[str, ...] = ("pope_analysis_1500", "pope_full_9000")  # run manifest + random_image pool
MANIFEST_FILES: tuple[str, ...] = manifest_files(MANIFEST_NAMES)
KAGGLE_FILES: tuple[str, ...] = ("kaggle/README.md", "kaggle/run_llava_rq1.sh", "kaggle/requirements-kaggle.txt")
REQUIRED_CODE: tuple[str, ...] = ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/data/pope.py",
                                  "scripts/run_pope.py", "scripts/run_rq1.py")
RQ2_MANIFEST = "pope_rq2_300"  # = vlmhall.manifests.RQ2_NAME (frozen by P2-3b)
RQ1_JOB = Job("rq1", DEFAULT_OUT, MANIFEST_NAMES, KAGGLE_FILES, REQUIRED_CODE)
RQ2_JOB = Job(
    "rq2", "dist/kaggle_llava_rq2.zip", (RQ2_MANIFEST,),
    ("kaggle/README.md", "kaggle/run_llava_rq2.sh", "kaggle/requirements-kaggle.txt"),
    ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/data/pope.py", "vlmhall/attention.py",
     "scripts/run_pope.py", "scripts/run_rq2.py"),
    not_frozen_hint=(f"{RQ2_MANIFEST} is not frozen yet: P2-3b builds it with scripts/build_rq2_manifest.py once "
                     "the RQ1 rows of every model are complete (R4, R6, R7); build the rq2 bundle after that"),
)
# rq4repro (R15, R16): llava POPE with VCD and PAI on pope_full_9000 (= vlmhall.manifests.FULL_NAME, frozen).
RQ4REPRO_MANIFEST = "pope_full_9000"
RQ4REPRO_JOB = Job(
    "rq4repro", "dist/kaggle_llava_rq4repro.zip", (RQ4REPRO_MANIFEST,),
    ("kaggle/README.md", "kaggle/run_llava_rq4repro.sh", "kaggle/requirements-kaggle.txt"),
    ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/data/pope.py", "vlmhall/attention.py",
     "vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py", "vlmhall/decoding/pai.py", "scripts/run_pope.py"),
)
# bench (P3-3): llava on the six benchmark manifests (frozen by P3-1) with scripts/run_bench.py; the rq1, rq2 and
# rq4repro jobs above are unchanged.
BENCH_MANIFESTS: tuple[str, ...] = ("mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500",
                                    "vqav2_1000")  # = vlmhall.bench.BENCHMARKS, in its order
BENCH_JOB = Job(
    "bench", "dist/kaggle_llava_bench.zip", BENCH_MANIFESTS,
    ("kaggle/README.md", "kaggle/run_llava_bench.sh", "kaggle/requirements-kaggle.txt"),
    ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/bench.py", "vlmhall/bench_metrics.py",
     "vlmhall/data/__init__.py", "vlmhall/data/mme.py", "vlmhall/data/hallusionbench.py", "vlmhall/data/amber.py",
     "vlmhall/data/coco.py", "vlmhall/data/vqav2.py", "vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py",
     "vlmhall/decoding/pai.py", "vlmhall/attention.py", "scripts/run_bench.py", "scripts/run_pope.py"),
)
# phase4 (R20, P4-3): one bundle for the four Phase 4 llava jobs of kaggle/run_llava_phase4.sh (JOB=...):
# greedy9000 (pope_full_9000, the run manifest), bench_vcd / bench_pai (the six benchmark manifests) and features
# (pope_analysis_1500 and amber_disc). P4-1's KV-cached VCD / PAI decoding and P4-2's one-pass feature runner are
# required files.
PHASE4_MANIFESTS: tuple[str, ...] = ("pope_full_9000", "pope_analysis_1500", *BENCH_MANIFESTS)
PHASE4_CODE_P41: tuple[str, ...] = ("vlmhall/decoding/__init__.py", "vlmhall/decoding/vcd.py",
                                    "vlmhall/decoding/pai.py", "vlmhall/bench.py", "scripts/run_bench.py")
PHASE4_CODE_P42: tuple[str, ...] = ("vlmhall/rq3_features.py", "scripts/run_rq3_features.py")
PHASE4_JOB = Job(
    "phase4", "dist/kaggle_llava_phase4.zip", PHASE4_MANIFESTS,
    ("kaggle/README.md", "kaggle/run_llava_phase4.sh", "kaggle/requirements-kaggle.txt"),
    ("vlmhall/__init__.py", "vlmhall/models.py", "vlmhall/attention.py", "vlmhall/bench_metrics.py",
     "vlmhall/data/__init__.py", "vlmhall/data/pope.py", "vlmhall/data/mme.py", "vlmhall/data/hallusionbench.py",
     "vlmhall/data/amber.py", "vlmhall/data/coco.py", "vlmhall/data/vqav2.py", *PHASE4_CODE_P41, *PHASE4_CODE_P42,
     "scripts/run_pope.py"),
)
JOBS: dict[str, Job] = {j.name: j for j in (RQ1_JOB, RQ2_JOB, RQ4REPRO_JOB, BENCH_JOB, PHASE4_JOB)}
DEFAULT_JOB = RQ1_JOB.name


class ManifestNotFrozen(FileNotFoundError):
    """The job's run manifest does not exist yet: the bundle must not be built."""


@dataclass(frozen=True)
class Entry:
    arcname: str  # posix path inside the zip
    path: Path  # source file


# --------------------------------------------------------------------------- pure helpers

def is_bundled(arcname: str, job: Job = RQ1_JOB) -> bool:
    """True for the paths `job`'s bundle may contain (its fixed files, or a .py file under a code dir, no caches)."""
    if arcname in job.manifest_files or arcname in job.kaggle_files:
        return True
    parts = arcname.split("/")
    return (len(parts) >= 2 and parts[0] in CODE_DIRS and arcname.endswith(".py") and "__pycache__" not in parts
            and all(p and p not in (".", "..") for p in parts))


def check_frozen(root: Path, job: Job = RQ1_JOB) -> None:
    """ManifestNotFrozen (a FileNotFoundError) with a clear message if `job` needs a frozen run manifest that is
    not under `root` yet."""
    if job.not_frozen_hint is not None and not (Path(root) / job.run_manifest).is_file():
        raise ManifestNotFrozen(f"refusing to build the {job.name} bundle: {job.run_manifest} not found under "
                                f"{Path(root).as_posix()} ({job.not_frozen_hint})")


def select_files(root: Path, job: Job = RQ1_JOB) -> list[Entry]:
    """`job`'s bundle files under `root`, sorted by arcname. ManifestNotFrozen if its run manifest must be frozen
    first; FileNotFoundError lists every missing required file."""
    root = Path(root)
    check_frozen(root, job)
    entries: dict[str, Path] = {}
    for d in CODE_DIRS:
        base = root / d
        if base.is_dir():
            for p in base.rglob("*.py"):
                if p.is_file():
                    entries[p.relative_to(root).as_posix()] = p
    for rel in (*job.manifest_files, *job.kaggle_files):
        if (root / rel).is_file():
            entries[rel] = root / rel
    missing = [rel for rel in (*job.required_code, *job.manifest_files, *job.kaggle_files) if rel not in entries]
    if missing:
        raise FileNotFoundError(f"missing bundle file(s) under {root.as_posix()}: {missing}")
    kept = {a: p for a, p in entries.items() if is_bundled(a, job)}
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


def write_bundle(entries: Sequence[Entry], out: Path, comment: str = "", job: Job = RQ1_JOB) -> list[dict[str, Any]]:
    """Write a deterministic zip of `entries` to `out` (via a temporary file); the per-file records."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    records = []
    with zipfile.ZipFile(tmp, "w") as z:
        for e in entries:
            if not is_bundled(e.arcname, job):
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


def check_bundle(zip_path: Path, max_bytes: float, expected: Sequence[str] | None = None,
                 job: Job = RQ1_JOB) -> dict[str, Any]:
    """Re-open the zip: only `job`'s bundle paths (exactly `expected` if given), a clean CRC check, LF-only shell
    scripts, and the size limit."""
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
    stray = [n for n in names if not is_bundled(n, job)]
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


def foreign_bundle_name(out: Path, job: Job) -> str | None:
    """The other job whose default bundle file name `out` has (writing there would replace that bundle), else None."""
    for other in JOBS.values():
        if other.name != job.name and Path(out).name.lower() == Path(other.default_out).name.lower():
            return other.name
    return None


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="make_kaggle_bundle.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--job", default=DEFAULT_JOB, choices=list(JOBS),
                   help=f"which run the bundle is for (default {DEFAULT_JOB}): "
                        + "; ".join(f"{j.name} -> {j.default_out}" for j in JOBS.values()))
    p.add_argument("--out", default=None,
                   help="zip path (default the job's: " + ", ".join(j.default_out for j in JOBS.values())
                        + "; relative to the project root)")
    p.add_argument("--limit", type=int, default=None, help="only the first K files (an incomplete bundle, for checks)")
    p.add_argument("--max-mb", type=float, default=MAX_MB,
                   help=f"fail unless the zip is below this many MB (default {MAX_MB:g})")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.max_mb <= 0:
        p.error(f"--max-mb must be > 0, got {args.max_mb}")
    if args.out is None:
        args.out = JOBS[args.job].default_out
    return args


def main(argv: Sequence[str] | None = None, root: Path = PROJECT_ROOT) -> int:
    args = parse_args(argv)
    job = JOBS[args.job]
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    started = utc_now()
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    if out.suffix.lower() != ".zip":
        print(f"ERROR: --out must be a .zip path, got {args.out}", file=sys.stderr)
        return 1
    other = foreign_bundle_name(out, job)
    if other is not None:
        print(f"ERROR: --out {args.out} is named like the {other} bundle; a --job {job.name} bundle must not "
              f"replace it (use e.g. {Path(job.default_out).name})", file=sys.stderr)
        return 1
    try:
        check_frozen(root, job)  # before any output exists
    except ManifestNotFrozen as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    meta_path = out.with_name(f"{out.stem}.meta.json")
    logger = setup_logging(out.with_suffix(".log"))
    try:
        log.info("command: %s", shlex.join(cmd))
        log.info("job %s: manifests %s, kaggle files %s", job.name, list(job.manifest_names), list(job.kaggle_files))
        try:
            entries = select_files(root, job)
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
        records = write_bundle(entries, out, comment, job)
        max_bytes = args.max_mb * 1e6
        try:
            checked = check_bundle(out, max_bytes, [e.arcname for e in entries], job)
        except ValueError as e:
            log.error("%s", e)
            return 1
        zip_sha = sha256_path(out)
        by_top: dict[str, int] = {}
        for r in records:
            top = r["arcname"].split("/", 1)[0]
            by_top[top] = by_top.get(top, 0) + 1
        meta = {"script": SCRIPT, "job": job.name, "out": out.as_posix(), "complete": complete, "limit": args.limit,
                "n_files": checked["n_files"], "files_by_dir": by_top, "zip_bytes": checked["zip_bytes"],
                "zip_mb": checked["zip_bytes"] / 1e6, "max_mb": args.max_mb, "zip_sha256": zip_sha,
                "zip_comment": comment, "lf_normalized_suffixes": list(LF_SUFFIXES), "files": records}
        write_meta(meta_path, meta, manifest=root / job.manifest_files[0], argv=cmd, started_at=started)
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
