"""R1.5 resolution check (SPEC S4): qwen at native resolution vs the 448 letterbox canvas on the same questions.

For every (split, question_id) of the --native rows (condition --condition, default original), the --canvas row of
the same key is required (else exit 1, naming the missing keys). Reports recall (yes questions) and accuracy at
native vs canvas, the difference native - canvas with a paired bootstrap 95% CI (whole item_key clusters, since yes
questions can repeat across splits), McNemar on the yes questions (p_exact; b = correct only on the canvas,
c = correct only at native resolution), n, and NaN rows (excluded from both sides, listed).

Output: --out (a .json path, or a directory that gets resolution.json; default next to --native), written with
the command, environment and both inputs' sha256; plus a .log next to it.

    .venv/Scripts/python scripts/analyze_resolution.py --native results/qwen/rq1_native300/rows.csv \\
        --canvas results/qwen/rq1/rows.csv --out results/qwen/rq1_native300/resolution.json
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

from vlmhall import rq1  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.stats import MIN_N_BOOT, N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.analyze_resolution")

SCRIPT = "scripts/analyze_resolution.py"
OUT_NAME = "resolution.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--native", required=True, help="rows.csv of the native-resolution run")
    p.add_argument("--canvas", required=True, help="rows.csv of the letterbox-canvas run (same model)")
    p.add_argument("--out", default=None, help=f"output .json path or directory (default: --native dir/{OUT_NAME})")
    p.add_argument("--condition", default=rq1.ORIGINAL, help="condition compared in both files")
    p.add_argument("--limit", type=int, default=None, help="only the first K native keys (file order)")
    p.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples (>= 1000, SPEC H7)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.n_boot < MIN_N_BOOT:
        p.error(f"--n-boot must be >= {MIN_N_BOOT} (SPEC H7), got {args.n_boot}")
    return args


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def output_path(out: str | Path | None, native: Path) -> Path:
    if out is None:
        return native.parent / OUT_NAME
    p = _resolve(out)
    return p if p.suffix.lower() == ".json" else p / OUT_NAME


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()  # at start, not when the summary is written
    native_path, canvas_path = _resolve(args.native), _resolve(args.canvas)
    out_path = output_path(args.out, native_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_path.with_suffix(".log"))
    try:
        log.info("command: %s", shlex.join(cmd))
        for p in (native_path, canvas_path):
            if not p.exists():
                log.error("rows file %s not found", _display(p))
                return 1
        native, canvas = read_results(native_path), read_results(canvas_path)
        log.info("read %d native rows (%s) and %d canvas rows (%s)", len(native), _display(native_path),
                 len(canvas), _display(canvas_path))
        try:
            res = rq1.resolution_comparison(native, canvas, condition=args.condition, n_boot=args.n_boot,
                                            seed=args.seed, limit=args.limit)
        except (rq1.MissingDataError, ValueError) as e:
            log.error("%s", e)
            return 1
        if res["nan_rows"]["n_keys_excluded"]:
            log.warning("%d key(s) excluded for NaN rows: native %s canvas %s", res["nan_rows"]["n_keys_excluded"],
                        res["nan_rows"]["native"], res["nan_rows"]["canvas"])
        summary: dict[str, Any] = {
            "script": SCRIPT,
            "inputs": {"native": {"rows": _display(native_path), "sha256": sha256_file(native_path),
                                  "n_rows_read": int(len(native))},
                       "canvas": {"rows": _display(canvas_path), "sha256": sha256_file(canvas_path),
                                  "n_rows_read": int(len(canvas))}},
            "limit": args.limit,
            "device": "cpu (analysis only; no model loaded)",
            "dtype": None,
            "definitions": {"diff": "native - canvas", "recall": "fraction of yes questions answered yes",
                            "ci": "95% paired percentile bootstrap over item_key clusters"},
            **res,
        }
        write_meta(out_path, rq1.json_clean(summary), device="cpu", env=env_info("cpu"), argv=cmd, started_at=started,
                   git=git)
        rec, acc, mc = res["recall"], res["accuracy"], res["mcnemar_yes"]
        log.info("n=%d (yes %d): recall native %.4f canvas %.4f diff %.4f CI %s; accuracy diff %.4f CI %s; "
                 "McNemar yes b=%d c=%d p_exact=%.4g", res["n"], res["n_yes"], rec["native"], rec["canvas"],
                 rec["diff_native_minus_canvas"], rec["ci95"], acc["diff_native_minus_canvas"], acc["ci95"],
                 mc["b"], mc["c"], mc["p_exact"])
        log.info("wrote %s", _display(out_path))
        return 0
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
