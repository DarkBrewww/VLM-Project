"""Build pope_rq2_300 (SPEC R2.4, H3, I3; user decision 2026-10-18): one RQ2 manifest shared by qwen, internvl
and llava, from their RQ1 rows (results/<model>/rq1/rows.csv, read only) restricted to pope_analysis_1500 and
the original condition. The union of the models' FPs (at most 100, kept by greedy water-filling over models if
there are more) plus a TP/TN fill to 300 of questions correct for every model, seed 0;
vlmhall.manifests.RULES["pope_rq2_300"] has the exact rule. Writes <out>/pope_rq2_300.csv + .meta.json
(rule, seed, per-model FP counts included / available, sha256 of each model's rows.csv).

Refuses (exit 1, nothing written) if any model's rows lack a valid original-condition row for a
pope_analysis_1500 key, and names the models. --allow-missing-models builds from the rows that exist (models
without rows are left out; the candidates are the keys every remaining model covers). That, and --limit K
(the first K manifest rows per split), are dry runs: they must write under checks/. --n / --max-fp other than
300 / 100 are for dry runs only. An existing pope_rq2_300.csv with a different sha256 is never overwritten
(exit 1); an identical one is left untouched.

    .venv/Scripts/python scripts/build_rq2_manifest.py                  # -> manifests/ (the P2-3b freeze)
    .venv/Scripts/python scripts/build_rq2_manifest.py --allow-missing-models --n 150 --out checks/rq2_manifest_dry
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

import pandas as pd  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.build_rq2_manifest")

CHECKS_DIR = PROJECT_ROOT / "checks"
EXPERIMENT = "rq1"
ROWS_FILE = "rows.csv"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results-root", default="results", help="holds <model>/rq1/rows.csv (read only)")
    p.add_argument("--models", nargs="+", default=list(M.RQ2_MODELS), help="models, in tie-break order")
    p.add_argument("--manifest", default=M.ANALYSIS_NAME, help="source manifest name or CSV path")
    p.add_argument("--out", default=M.MANIFEST_DIR.relative_to(PROJECT_ROOT).as_posix(),
                   help="output directory (default manifests/; dry runs must write under checks/)")
    p.add_argument("--seed", type=int, default=M.SEED)
    p.add_argument("--n", type=int, default=M.RQ2_N, help=f"rows (default {M.RQ2_N}; other values: dry runs only)")
    p.add_argument("--max-fp", type=int, default=M.RQ2_MAX_FP,
                   help=f"FP union cap (default {M.RQ2_MAX_FP}; other values: dry runs only)")
    p.add_argument("--limit", type=int, default=None, help="dry run: only the first K manifest rows of each split")
    p.add_argument("--allow-missing-models", action="store_true",
                   help="dry run: build from the models whose rows exist (output must go under checks/)")
    return p.parse_args(argv)


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def rows_path(results_root: Path, model: str) -> Path:
    return results_root / model / EXPERIMENT / ROWS_FILE


def limit_manifest(man: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first k rows of each split, in manifest order."""
    if k < 1:
        raise ValueError(f"limit must be >= 1, got {k}")
    return man.groupby("split", sort=False).head(k).reset_index(drop=True)


def usage_error(args: argparse.Namespace, out: Path, dry: bool) -> str | None:
    if dry and not out.resolve().is_relative_to(CHECKS_DIR.resolve()):
        return (f"dry runs (--allow-missing-models / --limit) must write under {_rel(CHECKS_DIR)}/, not "
                f"{_rel(out)}; pass --out checks/<dir>")
    if not dry and (args.n, args.max_fp) != (M.RQ2_N, M.RQ2_MAX_FP):
        return (f"--n {args.n} / --max-fp {args.max_fp} differ from {M.RQ2_NAME}'s {M.RQ2_N} / {M.RQ2_MAX_FP}; "
                "use them only in dry runs (--allow-missing-models or --limit, under checks/)")
    if not dry and M.manifest_path(args.manifest).stem != M.ANALYSIS_NAME:
        return f"{M.RQ2_NAME} is built from {M.ANALYSIS_NAME}, not {args.manifest} (other sources: dry runs only)"
    return None


def load_inputs(results_root: Path, models: Sequence[str]) -> tuple[dict[str, pd.DataFrame | None], dict[str, Any]]:
    rows: dict[str, pd.DataFrame | None] = {}
    inputs: dict[str, Any] = {}
    for m in models:
        path = rows_path(results_root, m)
        if path.exists():
            rows[m] = read_results(path)
            inputs[m] = {"path": _rel(path), "exists": True, "sha256": sha256_file(path), "n_rows": len(rows[m])}
        else:
            rows[m] = None
            inputs[m] = {"path": _rel(path), "exists": False, "sha256": None, "n_rows": 0}
        log.info("%s: %s", m, inputs[m])
    return rows, inputs


def run(args: argparse.Namespace, cmd: list[str], out: Path, dry: bool) -> int:
    git = git_state()  # at start, before anything is written
    log.info("command: %s", shlex.join(cmd))
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.is_absolute():
        manifest_file = _abs(manifest_file)
    manifest = M.load_manifest(manifest_file)
    source_sha = sha256_file(manifest_file)
    if args.limit is not None:
        manifest = limit_manifest(manifest, args.limit)
    log.info("source manifest %s: %d rows (limit %s), sha256 %s", _rel(manifest_file), len(manifest), args.limit,
             source_sha)
    model_rows, inputs = load_inputs(_abs(args.results_root), args.models)

    try:
        rq2, info = M.build_rq2_manifest(model_rows, manifest, n=args.n, max_fp=args.max_fp, seed=args.seed,
                                         models=args.models, allow_missing_models=args.allow_missing_models)
    except M.MissingModelsError as e:
        for m in e.models:
            if not inputs[m]["exists"]:
                print(f"ERROR: {m}: no rows file {inputs[m]['path']}")
        print(f"ERROR: {e}")
        print("nothing written; pass --allow-missing-models with --out checks/<dir> for a dry run")
        return 1
    except ValueError as e:
        print(f"ERROR: {e}; nothing written")
        return 1

    for m in args.models:
        cov = info["coverage"][m]
        if cov["status"] != "complete":
            print(f"WARNING (dry run): {M.coverage_message(m, cov)}")
    columns = M.rq2_columns(args.models)
    data = M.manifest_csv_bytes(rq2, columns)
    csv_path = out / f"{M.RQ2_NAME}.csv"
    meta_path = M.meta_path_for(csv_path)
    status, old_sha, sha = M.overwrite_status(csv_path, data)
    if status == "differs":
        print(f"REFUSING to overwrite {_rel(csv_path)}: existing sha256 {old_sha} != new sha256 {sha}")
        print("nothing written; move the old manifest aside if the change is intended")
        return 1
    if status == "new":
        M.write_bytes_atomic(csv_path, data)
    if status == "new" or not meta_path.exists():
        meta = {"name": M.RQ2_NAME, "benchmark": M.BENCHMARK, "builder": "scripts/build_rq2_manifest.py",
                "rule": M.RULES[M.RQ2_NAME], "seed": args.seed, "n": args.n, "max_fp": args.max_fp,
                "dry_run": dry, "limit_per_split": args.limit, "sha256": sha, "columns": list(columns),
                "counts": M.manifest_counts(rq2), "inputs": inputs,
                "derived_from": {manifest_file.stem: source_sha}, **info}
        write_meta(meta_path, meta, manifest=csv_path, device="cpu", argv=cmd, git=git)

    print(f"models used: {info['models_used']} (missing: {info['models_missing']}, partial: "
          f"{info['models_partial']}); {info['n_candidates']} candidate questions")
    print(f"FP union: {info['n_fp_union']} questions, {info['n_fp_included']} included "
          f"(cap {args.max_fp}, truncated {info['fp_truncated']}); by multiplicity {info['fp_multiplicity']}")
    for m, c in info["fp_per_model"].items():
        print(f"  {m}: {c['included']} of {c['available']} FPs included")
    print(f"fill: {info['n_fill']} rows, quotas {info['fill_quotas']}, available {info['fill_available']}")
    print(f"{M.RQ2_NAME}: {info['n_rows']} rows, {info['n_item_keys']} distinct item_keys "
          f"({info['n_item_keys_fp']} FP, {info['n_item_keys_fill']} fill), sha256 {sha} "
          f"({'written' if status == 'new' else 'unchanged'}) -> {_rel(csv_path)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else ["scripts/build_rq2_manifest.py", *argv]
    dry = args.allow_missing_models or args.limit is not None
    out = _abs(args.out)
    err = usage_error(args, out, dry)
    if err:
        print(f"ERROR: {err}")
        return 2
    logger = setup_logging(out / "build_rq2_manifest.log")
    try:
        return run(args, cmd, out, dry)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
