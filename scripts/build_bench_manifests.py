"""Build the benchmark manifests (SPEC H2, H3): mme_perception, hallusionbench, amber_disc, amber_gen, chair_500
and vqav2_1000, each as <name>.csv + <name>.meta.json in --out.

Sources are pinned (HF revisions, a git commit, sha256 of every downloaded file; external/benchmarks.md) and
cached: HF parquet files in the HF hub cache, everything else in the data cache (--cache, else
$VLMHALL_DATA_CACHE, else checks/data_cache). Building the manifests downloads the source tables only (about
1.3 GB: MME 864 MB, COCO annotations 253 MB, HallusionBench 147 MB, VQAv2 14 MB, AMBER 4 MB); --prefetch also
downloads every COCO image the manifests need and reports the AMBER images, which need a manual download.

Refuses to overwrite an existing manifest whose sha256 differs (exit 1, prints both hashes; nothing is written);
an identical manifest is left untouched. Dry runs (--limit K: the first K rows of each split of every manifest)
must not write to manifests/.

    .venv/Scripts/python scripts/build_bench_manifests.py --out manifests               # freeze
    .venv/Scripts/python scripts/build_bench_manifests.py --prefetch --out manifests    # R11: + every image
    .venv/Scripts/python scripts/build_bench_manifests.py --limit 20 --out checks/bench_manifests

Exit codes: 0 ok; 1 refused to overwrite, or an image download failed; 2 bad arguments; 3 --prefetch finished but
AMBER images are missing (manual download).
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall.data import (  # noqa: E402
    SEED,
    amber,
    coco,
    data_cache_dir,
    hallusionbench,
    limit_per_split,
    manifest_counts,
    mme,
    read_json,
    vqav2,
)
from vlmhall.io import git_state, setup_logging, sha256_file, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.build_bench_manifests")

NAMES: tuple[str, ...] = (mme.NAME, hallusionbench.NAME, amber.DISC_NAME, amber.GEN_NAME, coco.NAME, vqav2.NAME)
LOG_NAME = "build_bench_manifests.log"
EXIT_AMBER_IMAGES_MISSING = 3


@dataclass
class Built:
    """One manifest ready to write: rows, columns and the meta fields specific to it."""

    name: str
    df: pd.DataFrame
    columns: tuple[str, ...]
    meta: dict[str, Any] = field(default_factory=dict)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(M.MANIFEST_DIR.relative_to(PROJECT_ROOT).as_posix()),
                   help="output directory (default manifests/; dry runs must use another one, e.g. checks/)")
    p.add_argument("--limit", type=int, default=None, help="dry run: keep the first K rows of each split")
    p.add_argument("--only", nargs="+", choices=NAMES, default=None, help="build only these manifests")
    p.add_argument("--seed", type=int, default=SEED, help="seed of the sampled manifests (chair_500, vqav2_1000)")
    p.add_argument("--cache", default=None, help="data cache directory (default $VLMHALL_DATA_CACHE, else "
                                                 "checks/data_cache)")
    p.add_argument("--pope-manifest", default=coco.POPE_MANIFEST,
                   help="POPE manifest whose images chair_500 and vqav2_1000 exclude")
    p.add_argument("--prefetch", action="store_true",
                   help="also download every COCO image the manifests need and check the AMBER images")
    p.add_argument("--workers", type=int, default=8, help="parallel image downloads for --prefetch")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- builders

def _pope_exclusion(args: argparse.Namespace) -> tuple[set[int], dict[str, Any]]:
    path = M.manifest_path(args.pope_manifest)
    ids = coco.pope_coco_ids(path)
    shown = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    return ids, {"pope_manifest": shown.as_posix(), "pope_manifest_sha256": sha256_file(path),
                 "n_pope_images": len(ids)}


def build_mme(args: argparse.Namespace, ctx: dict[str, Any]) -> list[Built]:
    ds = mme.load_split()
    df = mme.build_manifest(mme.source_table(ds))
    return [Built(mme.NAME, df, mme.COLUMNS, {"benchmark": mme.BENCHMARK, "seed": None, "rule": mme.RULE,
                                             "source": mme.source_info(ds),
                                             "subtasks": list(mme.PERCEPTION_SUBTASKS),
                                             "excluded_subtasks": list(mme.COGNITION_SUBTASKS)})]


def build_hallusionbench(args: argparse.Namespace, ctx: dict[str, Any]) -> list[Built]:
    splits = hallusionbench.load_splits()
    tables = {s: hallusionbench.source_table(ds, s) for s, ds in splits.items()}
    df = hallusionbench.build_manifest(tables)
    return [Built(hallusionbench.NAME, df, hallusionbench.COLUMNS,
                  {"benchmark": hallusionbench.BENCHMARK, "seed": None, "rule": hallusionbench.RULE,
                   "source": hallusionbench.source_info(splits)})]


def build_amber(args: argparse.Namespace, ctx: dict[str, Any]) -> list[Built]:
    src = amber.read_sources(amber.fetch_sources(args.cache))
    common = {"benchmark": amber.BENCHMARK, "seed": None, "source": amber.source_info()}
    out = []
    if amber.DISC_NAME in ctx["names"]:
        out.append(Built(amber.DISC_NAME, amber.build_disc(src["annotations"], src["dimensions"]), amber.COLUMNS,
                         {**common, "rule": amber.DISC_RULE, "count_columns": ["amber_type"]}))
    if amber.GEN_NAME in ctx["names"]:
        out.append(Built(amber.GEN_NAME, amber.build_gen(src["annotations"], src["generative"]), amber.COLUMNS,
                         {**common, "rule": amber.GEN_RULE}))
    return out


def build_chair(args: argparse.Namespace, ctx: dict[str, Any]) -> list[Built]:
    zip_path = coco.fetch_annotations(args.cache)
    images = coco.val2014_images(read_json(zip_path, coco.CAPTIONS_MEMBER))
    pope_ids, exclusion = ctx["pope"]
    df = coco.build_chair(images, pope_ids, n=coco.N, seed=args.seed)
    exclusion = {**exclusion, "n_val2014_images": len(images),
                 "n_pool": int((~images["coco_id"].isin(pope_ids)).sum()),
                 "n_overlap_with_pope": int(df["coco_id"].astype(int).isin(pope_ids).sum())}
    source = {"kind": "url", "files": [{"url": coco.ANNOTATIONS_URL, "sha256": coco.ANNOTATIONS_SHA256,
                                        "member": coco.CAPTIONS_MEMBER}],
              "images": coco.IMAGE_URL, "n_source_rows": len(images)}
    return [Built(coco.NAME, df, coco.COLUMNS, {"benchmark": coco.BENCHMARK, "seed": args.seed, "rule": coco.RULE,
                                               "source": source, "exclusion": exclusion,
                                               "prompt_source": "PAI chair_eval.py line 94, github.com/LALBJ/PAI "
                                                                "commit 9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58"})]


def build_vqav2(args: argparse.Namespace, ctx: dict[str, Any]) -> list[Built]:
    paths = vqav2.fetch_sources(args.cache)
    src = vqav2.source_table(read_json(paths["questions"], vqav2.QUESTIONS_MEMBER),
                             read_json(paths["annotations"], vqav2.ANNOTATIONS_MEMBER))
    pope_ids, exclusion = ctx["pope"]
    df = vqav2.build_vqav2(src, pope_ids, n=vqav2.N, seed=args.seed)
    pool = vqav2.pool(src, pope_ids)
    exclusion = {**exclusion, "n_source_questions": len(src), "n_pool": len(pool),
                 "pool_by_answer_type": {str(k): int(v) for k, v in pool["answer_type"].value_counts().sort_index()
                                         .items()},
                 "n_overlap_with_pope": int(df["coco_id"].astype(int).isin(pope_ids).sum())}
    return [Built(vqav2.NAME, df, vqav2.COLUMNS,
                  {"benchmark": vqav2.BENCHMARK, "seed": args.seed, "rule": vqav2.RULE,
                   "source": {**vqav2.source_info(len(src)), "images": coco.IMAGE_URL},
                   "quotas": vqav2.pool_quotas(src, pope_ids, vqav2.N), "exclusion": exclusion,
                   "count_columns": ["answer_type"]})]


BUILDERS: tuple[tuple[tuple[str, ...], Callable[[argparse.Namespace, dict[str, Any]], list[Built]]], ...] = (
    ((mme.NAME,), build_mme),
    ((hallusionbench.NAME,), build_hallusionbench),
    ((amber.DISC_NAME, amber.GEN_NAME), build_amber),
    ((coco.NAME,), build_chair),
    ((vqav2.NAME,), build_vqav2),
)


# --------------------------------------------------------------------------- writing

def finalize(b: Built, limit: int | None) -> tuple[Built, bytes, str]:
    """Apply --limit, compute counts, the CSV bytes and their sha256."""
    df = limit_per_split(b.df, limit) if limit is not None else b.df
    count_columns = b.meta.pop("count_columns", [])
    meta = {**b.meta, "n": len(df), "counts": manifest_counts(df, count_columns)}
    data = M.manifest_csv_bytes(df, b.columns)
    return Built(b.name, df, b.columns, meta), data, M.sha256_bytes(data)


def write_all(items: Sequence[tuple[Built, bytes, str]], out: Path, cmd: list[str], git: dict[str, Any],
              common: dict[str, Any]) -> int:
    """Write every manifest (CSV if new, meta if new or missing); refuse all if any existing CSV differs."""
    statuses = {b.name: M.overwrite_status(out / f"{b.name}.csv", data) for b, data, _ in items}
    conflicts = {n: st for n, st in statuses.items() if st[0] == "differs"}
    for n, (_, old, new) in conflicts.items():
        print(f"REFUSING to overwrite {(out / f'{n}.csv').as_posix()}: existing sha256 {old} != new sha256 {new}")
    if conflicts:
        print("nothing written; move the old manifests aside if the change is intended")
        return 1
    for b, data, sha in items:
        csv_path = out / f"{b.name}.csv"
        meta_path = M.meta_path_for(csv_path)
        status = statuses[b.name][0]
        if status == "new":
            M.write_bytes_atomic(csv_path, data)
        if status == "new" or not meta_path.exists():
            meta = {"name": b.name, **b.meta, "sha256": sha, "columns": list(b.columns), **common}
            write_meta(meta_path, meta, manifest=csv_path, device="cpu", argv=cmd, git=git)
        rows_by_split = {s: v["n"] for s, v in b.meta["counts"]["by_split"].items()}
        print(f"{b.name}: {len(b.df)} rows {rows_by_split}, sha256 {sha} "
              f"({'written' if status == 'new' else 'unchanged'})")
    return 0


def prefetch(items: Sequence[tuple[Built, bytes, str]], args: argparse.Namespace) -> int:
    """Download the COCO images of chair_500 / vqav2_1000 and check the AMBER images; returns an exit code."""
    code = 0
    coco_files = sorted({f for b, _, _ in items if b.name in (coco.NAME, vqav2.NAME) for f in b.df["file_name"]})
    if coco_files:
        res = coco.prefetch_images(coco_files, args.cache, workers=args.workers)
        print(f"COCO val2014 images: {res}")
        if res["n_failed"]:
            code = 1
    for b, _, _ in items:
        if b.name in (amber.DISC_NAME, amber.GEN_NAME):
            st = amber.image_status(b.df, cache=args.cache)
            print(f"{b.name} images: {st['n_present']} of {st['n_images']} in {st['image_dir']}")
            if st["n_missing"]:
                print(f"MANUAL DOWNLOAD NEEDED: {st['n_missing']} AMBER images are missing (e.g. "
                      f"{st['missing_examples'][:2]}); download {amber.IMAGES_URL} and extract it so that "
                      f"{st['image_dir']}/AMBER_1.jpg exists")
                code = code or EXIT_AMBER_IMAGES_MISSING
    return code


def run(args: argparse.Namespace, cmd: list[str], out: Path, dry: bool) -> int:
    git = git_state()  # at start, before any manifest is written
    log.info("command: %s", shlex.join(cmd))
    names = tuple(args.only) if args.only else NAMES
    log.info("manifests: %s; limit %s; seed %d; data cache %s", list(names), args.limit, args.seed,
             data_cache_dir(args.cache).as_posix())
    ctx: dict[str, Any] = {"names": names}
    if coco.NAME in names or vqav2.NAME in names:
        ctx["pope"] = _pope_exclusion(args)
    built: list[Built] = []
    for owned, builder in BUILDERS:
        if any(n in names for n in owned):
            log.info("building %s", [n for n in owned if n in names])
            built.extend(builder(args, ctx))
    items = [finalize(b, args.limit) for b in built]
    common = {"builder": "scripts/build_bench_manifests.py", "limit_per_split": args.limit, "dry_run": dry}
    code = write_all(items, out, cmd, git, common)
    if code:
        return code
    if args.prefetch:
        return prefetch(items, args)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else ["scripts/build_bench_manifests.py", *argv]
    if args.limit is not None and args.limit < 1:
        print(f"ERROR: --limit must be >= 1, got {args.limit}")
        return 2
    dry = args.limit is not None
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    if dry and out.resolve() == M.MANIFEST_DIR.resolve():
        print(f"ERROR: dry runs (--limit) must not write to {M.MANIFEST_DIR.as_posix()}; pass --out checks/<dir>")
        return 2
    logger = setup_logging(out / LOG_NAME)
    try:
        return run(args, cmd, out, dry)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
