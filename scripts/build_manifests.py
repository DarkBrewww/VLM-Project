"""Build the POPE manifests (SPEC H3, H3a): pope_full_9000, pope_analysis_1500, pope_tune_500, api_500 and
the image-ID train/test partition pope_h3a_partition, each as <name>.csv + <name>.meta.json in --out.

Refuses to overwrite an existing manifest whose sha256 differs (exit 1, prints both hashes; nothing is
written). An identical manifest is left untouched. A full HF build also checks that api_500 is the
smoke-test sample (smoke_test/results/smoke_qwen25vl3b.csv, same rows in the same order) and exits 1
if not. pope_rq2_300 is not built here (it needs model FPs; vlmhall.manifests.build_rq2_manifest).

Dry runs (--limit K: the first K rows of each split; or --source fixture) must not write to manifests/;
their default sizes scale with the rows per split unless --n-analysis / --n-tune / --n-full are given.

    .venv/Scripts/python scripts/build_manifests.py                      # freeze into manifests/ (T4b)
    .venv/Scripts/python scripts/build_manifests.py --limit 60 --out checks/manifests_dry
    .venv/Scripts/python scripts/build_manifests.py --source fixture --out checks/manifests_fixture
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vlmhall import manifests as M  # noqa: E402
from vlmhall.data import pope  # noqa: E402
from vlmhall.io import git_state, setup_logging, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.build_manifests")

SMOKE_CSV = PROJECT_ROOT / "smoke_test" / "results" / "smoke_qwen25vl3b.csv"
FIXTURE_ID = "tests.fixtures.fake_pope"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", choices=["hf", "fixture"], default="hf",
                   help="hf: lmms-lab/POPE test split (HF cache); fixture: the in-memory test fixture")
    p.add_argument("--dataset", default=pope.DATASET_ID, help="HF dataset id (--source hf)")
    p.add_argument("--out", default=str(M.MANIFEST_DIR.relative_to(PROJECT_ROOT).as_posix()),
                   help="output directory (default manifests/; dry runs must use another one, e.g. checks/)")
    p.add_argument("--limit", type=int, default=None, help="dry run: use only the first K rows of each split")
    p.add_argument("--seed", type=int, default=M.SEED)
    p.add_argument("--n-full", type=int, default=None, help=f"expected full row count (default {M.FULL_N}; "
                                                              "unchecked in dry runs)")
    p.add_argument("--n-analysis", type=int, default=None, help=f"analysis rows, all splits (default {M.ANALYSIS_N})")
    p.add_argument("--n-tune", type=int, default=None, help=f"tune rows (default {M.TUNE_N})")
    p.add_argument("--smoke-csv", default=str(SMOKE_CSV.relative_to(PROJECT_ROOT).as_posix()),
                   help="smoke-test results whose sample api_500 must equal (full HF builds only)")
    return p.parse_args(argv)


def resolve_sizes(args: argparse.Namespace, dry: bool, rows_per_split: int) -> tuple[int | None, int, int]:
    """(n_full, n_analysis, n_tune): production defaults, or in dry runs defaults scaled to the rows per split."""
    if dry:
        n_full = args.n_full
        n_analysis = 3 * min(M.ANALYSIS_N // 3, rows_per_split // 3)
        n_tune = min(M.TUNE_N, 3 * (rows_per_split // 6))
    else:
        n_full = M.FULL_N if args.n_full is None else args.n_full
        n_analysis, n_tune = M.ANALYSIS_N, M.TUNE_N
    if args.n_analysis is not None:
        n_analysis = args.n_analysis
    if args.n_tune is not None:
        n_tune = args.n_tune
    return n_full, n_analysis, n_tune


def load_source(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    if args.source == "fixture":
        from tests.fixtures.fake_pope import make_fake_pope

        ds = make_fake_pope()
        info = {"kind": "fixture", "dataset_id": FIXTURE_ID, "hf_split": None, "revision": None}
    else:
        ds = pope.load_pope_split(args.dataset, pope.DATASET_SPLIT)
        info = {"kind": "hf", "dataset_id": args.dataset, "hf_split": pope.DATASET_SPLIT,
                "revision": pope.dataset_revision(ds, args.dataset)}
    info.update({"n_rows": len(ds), "columns": list(ds.column_names),
                 "fingerprint": getattr(ds, "_fingerprint", None)})
    return ds, info


def run(args: argparse.Namespace, cmd: list[str], out: Path, dry: bool) -> int:
    git = git_state()  # at start, before any manifest is written
    log.info("command: %s", shlex.join(cmd))
    ds, source = load_source(args)
    log.info("source: %s", source)
    src = M.source_table(ds)
    if args.limit is not None:
        src = M.limit_per_split(src, args.limit)
    rows_per_split = min(int((src["split"] == s).sum()) for s in M.POPE_SPLITS)
    n_full, n_analysis, n_tune = resolve_sizes(args, dry, rows_per_split)
    n_api = n_analysis // len(M.POPE_SPLITS)
    log.info("sizes: full=%s analysis=%d tune=%d api=%d (seed %d, limit %s)", n_full, n_analysis, n_tune, n_api,
             args.seed, args.limit)

    full = M.build_full(src, n=n_full)
    analysis = M.build_analysis(src, n=n_analysis, seed=args.seed)
    tune = M.build_tune(full, analysis, n=n_tune, seed=args.seed)
    api = M.build_api(analysis, n=n_api)
    partition = M.build_h3a_partition(full, seed=args.seed)

    smoke_check = None
    if not dry:
        smoke_csv = Path(args.smoke_csv)
        if not smoke_csv.is_absolute():
            smoke_csv = PROJECT_ROOT / smoke_csv
        if smoke_csv.exists():
            smoke_check = M.compare_with_smoke(api, smoke_csv)
            print(f"{M.API_NAME} vs smoke sample: {smoke_check}")
            if not smoke_check["same_order"]:
                print(f"ERROR: {M.API_NAME} is not the smoke-test sample in {smoke_csv}; nothing written")
                return 1
        else:
            log.warning("smoke CSV %s not found; api_500 not checked against the smoke sample", smoke_csv)

    csv_bytes = {name: M.manifest_csv_bytes(df, cols) for name, df, cols in [
        (M.FULL_NAME, full, M.MANIFEST_COLUMNS), (M.ANALYSIS_NAME, analysis, M.MANIFEST_COLUMNS),
        (M.TUNE_NAME, tune, M.MANIFEST_COLUMNS), (M.API_NAME, api, M.MANIFEST_COLUMNS),
        (M.PARTITION_NAME, partition, M.PARTITION_COLUMNS)]}
    sha = {name: M.sha256_bytes(b) for name, b in csv_bytes.items()}
    analysis_keys = set(analysis["item_key"])
    tune_overlap = int(tune["item_key"].isin(analysis_keys).sum())
    rq4_exclusion = M.rq4_exclusion_counts(full, tune)
    common = {"benchmark": M.BENCHMARK, "builder": "scripts/build_manifests.py", "source": source,
              "limit_per_split": args.limit}
    metas: dict[str, dict[str, Any]] = {
        M.FULL_NAME: {"seed": None, "n": n_full, "counts": M.manifest_counts(full)},
        M.ANALYSIS_NAME: {"seed": args.seed, "n": n_analysis, "counts": M.manifest_counts(analysis),
                          "smoke_check": smoke_check},
        M.TUNE_NAME: {"seed": args.seed, "n": n_tune, "counts": M.manifest_counts(tune),
                      "quotas": M.tune_quotas(n_tune), "n_rows_sharing_item_key_with_analysis": tune_overlap,
                      "rq4_exclusion": rq4_exclusion,
                      "derived_from": {M.FULL_NAME: sha[M.FULL_NAME], M.ANALYSIS_NAME: sha[M.ANALYSIS_NAME]}},
        M.API_NAME: {"seed": args.seed, "n": n_api, "counts": M.manifest_counts(api), "smoke_check": smoke_check,
                     "derived_from": {M.ANALYSIS_NAME: sha[M.ANALYSIS_NAME]}},
        M.PARTITION_NAME: {"seed": args.seed, "n": None, "counts": M.partition_counts(partition),
                           "derived_from": {M.FULL_NAME: sha[M.FULL_NAME]}},
    }

    statuses = {name: M.overwrite_status(out / f"{name}.csv", b) for name, b in csv_bytes.items()}
    conflicts = {name: st for name, st in statuses.items() if st[0] == "differs"}
    for name, (_, old, new) in conflicts.items():
        print(f"REFUSING to overwrite {(out / f'{name}.csv').as_posix()}: existing sha256 {old} != new sha256 {new}")
    if conflicts:
        print("nothing written; move the old manifests aside if the change is intended")
        return 1

    for name, b in csv_bytes.items():
        csv_path, meta_path = out / f"{name}.csv", M.meta_path_for(out / f"{name}.csv")
        status = statuses[name][0]
        if status == "new":
            M.write_bytes_atomic(csv_path, b)
        if status == "new" or not meta_path.exists():
            cols = M.PARTITION_COLUMNS if name == M.PARTITION_NAME else M.MANIFEST_COLUMNS
            meta = {"name": name, **metas[name], "rule": M.RULES[name], "sha256": sha[name], "columns": list(cols),
                    **common}
            write_meta(meta_path, meta, manifest=csv_path, device="cpu", argv=cmd, git=git)
        n_rows = len(partition) if name == M.PARTITION_NAME else metas[name]["counts"]["n_rows"]
        print(f"{name}: {n_rows} rows, sha256 {sha[name]} ({'written' if status == 'new' else 'unchanged'})")

    counts = metas[M.ANALYSIS_NAME]["counts"]
    print(f"{M.ANALYSIS_NAME}: {counts['n_yes']} yes rows, {counts['n_item_keys_yes']} distinct item_keys among them")
    print(f"{M.TUNE_NAME}: {tune_overlap} rows share an item_key with {M.ANALYSIS_NAME}")
    print(f"{M.TUNE_NAME}: RQ4 final score excludes {rq4_exclusion['n_excluded_full_rows']} {M.FULL_NAME} rows "
          f"(item_key in {M.TUNE_NAME}; {rq4_exclusion['n_tune_item_keys']} item_keys), "
          f"{rq4_exclusion['n_remaining_full_rows']} remain; by split {rq4_exclusion['excluded_by_split']}")
    print(f"{M.PARTITION_NAME}: {metas[M.PARTITION_NAME]['counts']}")
    print(f"source revision: {source['revision']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else ["scripts/build_manifests.py", *argv]
    dry = args.limit is not None or args.source == "fixture"
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    if dry and out.resolve() == M.MANIFEST_DIR.resolve():
        print(f"ERROR: dry runs (--limit / --source fixture) must not write to {M.MANIFEST_DIR.as_posix()}; "
              "pass --out checks/<dir>")
        return 2
    logger = setup_logging(out / "build_manifests.log")
    try:
        return run(args, cmd, out, dry)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
