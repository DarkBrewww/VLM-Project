"""Regression and speed check of a qwen run against the smoke test (docs/PLAN.md Phase 0 acceptance).

Takes the first --limit questions of the reference (smoke CSV order; a question = (split, question_id)),
maps the smoke condition `with_image` to `original` (SPEC R1.1), and joins the run rows on
(split, question_id, condition). Per condition and overall it writes n_pairs, the max and mean
|p_yes(run) - p_yes(reference)|, answer agreement and a pass flag. From the run's meta.json (next to
--run, e.g. rows.csv -> rows.meta.json) it copies the GPU name, VRAM and mean s per image and text
forward, and sets the H10 flag: mean image forward <= --max-s.

Pass = every expected pair is present with a finite p_yes, every |diff| <= --tol, every pred_answer
agrees, and H10 passes. Exit 0 on pass, 1 on any failure (also on unreadable inputs). The output JSON
(--out, default regression.json next to --run) also holds the command, the input sha256s and the
environment of the machine that ran this check (`env`; the run's own GPU is under `run_meta`).

    .venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20/rows.csv --limit 20 \\
        --out results/qwen/regression20/regression.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall.conditions import ALIASES  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, write_meta  # noqa: E402
from vlmhall.manifests import BENCHMARK  # noqa: E402

log = logging.getLogger("vlmhall.check_regression")

REFERENCE_CSV = PROJECT_ROOT / "smoke_test" / "results" / "smoke_qwen25vl3b.csv"
DEFAULT_LIMIT = 20
DEFAULT_TOL = 1e-3  # SPEC §0 regression reference
DEFAULT_MAX_S = 0.5  # SPEC H10
QUESTION_COLS = ("split", "question_id")
JOIN_COLS = (*QUESTION_COLS, "condition")
VALUE_COLS = ("p_yes", "pred_answer")

# Where each reported field lives in the run's meta.json, as a key path: the single place to align with
# scripts/run_pope.py. There, `gpu` is the environment at the start of the run, and `s_per_forward` holds
# the mean runtime_s (TimingGate-measured forward seconds) of the selection's rows in rows.csv, so it is
# also filled after a resume that scored no new rows.
META_FIELDS: dict[str, tuple[str, ...]] = {
    "gpu_name": ("gpu", "name"),
    "vram_total_gib": ("gpu", "vram_total_gib"),
    "vram_free_gib": ("gpu", "vram_free_gib_start"),
    "device": ("device",),
    "image_forward_mean_s": ("s_per_forward", "image"),
    "text_forward_mean_s": ("s_per_forward", "text"),
}


# --------------------------------------------------------------------------- pure logic

def canonical_condition(name: str) -> str:
    """Smoke-test condition names -> SPEC R1.1 names (with_image -> original); others unchanged."""
    name = str(name).strip()
    return ALIASES.get(name, name)


def meta_path_for(run_csv: Path) -> Path:
    """rows.csv -> rows.meta.json in the same directory."""
    return run_csv.with_name(f"{run_csv.stem}.meta.json")


def _require(df: pd.DataFrame, cols: Sequence[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what} has no column(s) {missing}; columns are {list(df.columns)}")


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in QUESTION_COLS:
        out[c] = out[c].astype(str).str.strip()
    out["condition"] = out["condition"].map(canonical_condition)
    out["pred_answer"] = out["pred_answer"].astype(str).str.strip().str.lower()
    return out


def first_questions(reference: pd.DataFrame, limit: int) -> tuple[pd.DataFrame, int]:
    """Rows of the first `limit` questions in reference order -> (rows, n questions available in total)."""
    _require(reference, (*JOIN_COLS, *VALUE_COLS), "reference")
    ref = _normalize(reference)
    questions = ref[list(QUESTION_COLS)].drop_duplicates()  # first appearance = smoke CSV order
    keep = pd.MultiIndex.from_frame(questions.head(limit))
    rows = ref[pd.MultiIndex.from_frame(ref[list(QUESTION_COLS)]).isin(keep)].copy()
    dupes = rows.duplicated(subset=list(JOIN_COLS))
    if dupes.any():
        raise ValueError(f"reference has duplicate {JOIN_COLS} keys: "
                         f"{rows.loc[dupes, list(JOIN_COLS)].to_dict('records')[:5]}")
    rows["p_yes"] = pd.to_numeric(rows["p_yes"])
    return rows.reset_index(drop=True), len(questions)


def prepare_run(run: pd.DataFrame, benchmark: str | None = BENCHMARK) -> pd.DataFrame:
    """Canonical conditions, rows of `benchmark` only (if the run has that column), unique join keys."""
    _require(run, (*JOIN_COLS, *VALUE_COLS), "run")
    out = _normalize(run)
    if benchmark is not None and "benchmark" in out.columns:
        out = out[out["benchmark"].astype(str).str.strip() == benchmark]
    dupes = out.duplicated(subset=list(JOIN_COLS))
    if dupes.any():
        raise ValueError(f"run has duplicate {JOIN_COLS} keys: "
                         f"{out.loc[dupes, list(JOIN_COLS)].to_dict('records')[:5]}")
    out = out.copy()
    out["p_yes"] = pd.to_numeric(out["p_yes"], errors="coerce")  # unparsable -> NaN -> counted as non-finite
    return out.reset_index(drop=True)


def _num(x: Any) -> float | None:
    """A finite float, or None (JSON has no NaN)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _stats(m: pd.DataFrame, tol: float) -> dict[str, Any]:
    present = m["_merge"].eq("both")
    finite = present & np.isfinite(m["p_yes_run"].to_numpy(dtype=float))
    diff = m.loc[finite, "abs_diff"]
    agree = present & m["pred_answer_ref"].eq(m["pred_answer_run"])
    n_expected, n_pairs = len(m), int(present.sum())
    n_nonfinite, n_agree = n_pairs - int(finite.sum()), int(agree.sum())
    max_diff = float(diff.max()) if len(diff) else None
    n_within = int((diff <= tol).sum())
    ok = (n_pairs == n_expected and n_pairs > 0 and n_nonfinite == 0 and n_within == n_pairs
          and n_agree == n_pairs)
    return {"n_expected": n_expected, "n_pairs": n_pairs, "n_missing": n_expected - n_pairs,
            "n_nonfinite_p_yes": n_nonfinite, "max_abs_p_yes_diff": max_diff,
            "mean_abs_p_yes_diff": float(diff.mean()) if len(diff) else None,
            "n_within_tol": n_within, "n_answer_agree": n_agree,
            "answer_agreement": n_agree / n_pairs if n_pairs else None, "pass": bool(ok)}


def compare(ref_rows: pd.DataFrame, run_rows: pd.DataFrame, tol: float) -> dict[str, Any]:
    """Join reference and run rows on JOIN_COLS (left = reference) and summarise the p_yes / answer match."""
    left = ref_rows[[*JOIN_COLS, *VALUE_COLS]]
    right = run_rows[[*JOIN_COLS, *VALUE_COLS]]
    m = left.merge(right, on=list(JOIN_COLS), how="left", suffixes=("_ref", "_run"), indicator=True, sort=False)
    m["abs_diff"] = (m["p_yes_run"] - m["p_yes_ref"]).abs()
    conditions = {str(c): _stats(g, tol) for c, g in m.groupby("condition", sort=False)}
    overall = _stats(m, tol)

    missing = m.loc[m["_merge"].ne("both"), list(JOIN_COLS)].to_dict("records")
    failing: list[dict[str, Any]] = []
    for r in m[m["_merge"].eq("both")].itertuples(index=False):
        reasons = []
        if not math.isfinite(float(r.p_yes_run)):
            reasons.append("non-finite p_yes")
        elif float(r.abs_diff) > tol:
            reasons.append("p_yes diff > tol")
        if r.pred_answer_ref != r.pred_answer_run:
            reasons.append("answer mismatch")
        if reasons:
            failing.append({"split": r.split, "question_id": r.question_id, "condition": r.condition,
                            "p_yes_reference": _num(r.p_yes_ref), "p_yes_run": _num(r.p_yes_run),
                            "abs_diff": _num(r.abs_diff), "pred_answer_reference": r.pred_answer_ref,
                            "pred_answer_run": r.pred_answer_run, "reasons": reasons})
    return {"overall": overall, "conditions": conditions, "missing_pairs": missing, "failing_pairs": failing}


def read_meta_fields(meta: Mapping[str, Any], fields: Mapping[str, Sequence[str]] = META_FIELDS
                     ) -> tuple[dict[str, Any], list[str]]:
    """Look up each field's key path in `meta` -> (values, dotted paths that are absent). A present null stays None."""
    values: dict[str, Any] = {}
    missing: list[str] = []
    for name, path in fields.items():
        node: Any = meta
        for key in path:
            if not isinstance(node, Mapping) or key not in node:
                missing.append(".".join(path))
                node = None
                break
            node = node[key]
        values[name] = node
    return values, missing


def h10_pass(image_forward_mean_s: Any, max_s: float) -> bool:
    """SPEC H10: the mean image forward is a finite number of seconds <= max_s."""
    try:
        s = float(image_forward_mean_s)
    except (TypeError, ValueError):
        return False
    return math.isfinite(s) and s <= max_s


def evaluate(ref_rows: pd.DataFrame, n_ref_questions: int, run_rows: pd.DataFrame | None,
             meta: Mapping[str, Any] | None, *, limit: int, tol: float, max_s: float,
             errors: Sequence[str] = ()) -> dict[str, Any]:
    """The regression.json body (without the write_meta fields); `pass` is False on any failure."""
    failures = list(errors)
    n_questions = int(ref_rows[list(QUESTION_COLS)].drop_duplicates().shape[0])
    if n_questions < limit:
        failures.append(f"reference has {n_ref_questions} question(s), fewer than --limit {limit}")

    cmp = compare(ref_rows, run_rows, tol) if run_rows is not None else None
    if cmp is not None:
        o = cmp["overall"]
        if o["n_missing"]:
            failures.append(f"{o['n_missing']} of {o['n_expected']} reference pair(s) missing from the run")
        if o["n_nonfinite_p_yes"]:
            failures.append(f"{o['n_nonfinite_p_yes']} pair(s) with non-finite p_yes in the run")
        n_over = o["n_pairs"] - o["n_nonfinite_p_yes"] - o["n_within_tol"]
        if n_over:
            failures.append(f"{n_over} pair(s) with |p_yes diff| > {tol}")
        if o["n_answer_agree"] != o["n_pairs"]:
            failures.append(f"answers agree on {o['n_answer_agree']} of {o['n_pairs']} pair(s)")
        if o["n_pairs"] == 0:
            failures.append("no pairs to compare")

    if meta is not None:
        run_meta, missing_keys = read_meta_fields(meta)
        if missing_keys:
            failures.append(f"run meta.json lacks key(s) {missing_keys} (align META_FIELDS with scripts/run_pope.py)")
    else:
        run_meta, missing_keys = dict.fromkeys(META_FIELDS), list(".".join(p) for p in META_FIELDS.values())
    h10 = h10_pass(run_meta["image_forward_mean_s"], max_s)
    if not h10:
        failures.append(f"H10: mean image forward {run_meta['image_forward_mean_s']} s is not <= {max_s} s")

    o = cmp["overall"] if cmp is not None else None
    has_pairs = o is not None and o["n_pairs"] > 0
    checks = {
        "pairs_complete": has_pairs and o["n_missing"] == 0,
        "p_yes_finite": has_pairs and o["n_nonfinite_p_yes"] == 0,
        "p_yes_within_tol": has_pairs and o["n_within_tol"] == o["n_pairs"],
        "answers_agree": has_pairs and o["n_answer_agree"] == o["n_pairs"],
        "regression_pass": o is not None and bool(o["pass"]),
        "h10_pass": h10,
        "meta_complete": not missing_keys,
        "reference_has_limit_questions": n_questions >= limit,
    }
    return {
        "check": "qwen regression vs smoke test + H10 speed (docs/PLAN.md Phase 0 acceptance)",
        "pass": not failures and all(checks.values()),
        "failures": failures,
        "checks": checks,
        "params": {"limit": limit, "tol": tol, "max_s": max_s, "join_on": list(JOIN_COLS),
                   "condition_aliases": dict(ALIASES), "benchmark": BENCHMARK, "meta_fields": {
                       k: ".".join(v) for k, v in META_FIELDS.items()}},
        "n_reference_questions": n_questions,
        "n_pairs": cmp["overall"]["n_pairs"] if cmp else 0,
        "overall": cmp["overall"] if cmp else None,
        "conditions": cmp["conditions"] if cmp else {},
        "missing_pairs": cmp["missing_pairs"] if cmp else [],
        "failing_pairs": cmp["failing_pairs"] if cmp else [],
        "run_meta": {**run_meta, "missing_keys": missing_keys},
        "h10": {"image_forward_mean_s": run_meta["image_forward_mean_s"], "max_s": max_s, "pass": h10},
    }


# --------------------------------------------------------------------------- CLI

def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _file_info(path: Path) -> dict[str, Any]:
    return {"path": _display(path), "sha256": sha256_file(path) if path.is_file() else None}


def _positive_int(s: str) -> int:
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {v}")
    return v


def _nonneg_float(s: str) -> float:
    v = float(s)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {s}")
    return v


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="run rows.csv (written by scripts/run_pope.py)")
    p.add_argument("--reference", default=_display(REFERENCE_CSV), help="smoke-test results CSV")
    p.add_argument("--limit", type=_positive_int, default=DEFAULT_LIMIT,
                   help="compare the first N reference questions (smoke CSV order)")
    p.add_argument("--tol", type=_nonneg_float, default=DEFAULT_TOL, help="max allowed |p_yes diff|")
    p.add_argument("--max-s", type=_nonneg_float, default=DEFAULT_MAX_S, help="H10: max mean s per image forward")
    p.add_argument("--out", default=None, help="output JSON (default: regression.json next to --run)")
    return p.parse_args(argv)


def run_check(run_path: Path, ref_path: Path, meta_path: Path, limit: int, tol: float,
              max_s: float) -> dict[str, Any]:
    ref_rows, n_ref_questions = first_questions(read_results(ref_path, key_cols=JOIN_COLS), limit)
    errors: list[str] = []
    run_rows = meta = None
    if run_path.is_file():
        try:
            run_rows = prepare_run(read_results(run_path))
        except ValueError as e:
            errors.append(f"run rows unusable: {e}")
    else:
        errors.append(f"run file not found: {_display(run_path)}")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            errors.append(f"run meta.json unreadable: {e}")
    else:
        errors.append(f"run meta.json not found: {_display(meta_path)}")
    report = evaluate(ref_rows, n_ref_questions, run_rows, meta, limit=limit, tol=tol, max_s=max_s, errors=errors)
    report["n_run_rows"] = None if run_rows is None else len(run_rows)  # after the benchmark filter
    report["inputs"] = {"run": _file_info(run_path), "reference": _file_info(ref_path),
                        "run_meta": _file_info(meta_path)}
    return report


def _print_summary(report: dict[str, Any], out: Path) -> None:
    print(f"regression vs smoke: {'PASS' if report['pass'] else 'FAIL'} -> {_display(out)}")
    for name, s in report["conditions"].items():
        print(f"  {name}: n_pairs={s['n_pairs']}/{s['n_expected']}, max|diff|={s['max_abs_p_yes_diff']!r}, "
              f"mean|diff|={s['mean_abs_p_yes_diff']!r}, answers agree {s['n_answer_agree']}/{s['n_pairs']}, "
              f"pass={s['pass']}")
    rm = report["run_meta"]
    print(f"  run GPU={rm['gpu_name']!r}, VRAM total={rm['vram_total_gib']!r} GiB, free={rm['vram_free_gib']!r} GiB; "
          f"mean s/forward image={rm['image_forward_mean_s']!r}, text={rm['text_forward_mean_s']!r}; "
          f"H10 (<= {report['h10']['max_s']} s) pass={report['h10']['pass']}")
    for f in report["failures"]:
        print(f"  FAILURE: {f}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    git = git_state()  # at start, not when the report is written
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else ["scripts/check_regression.py", *argv]
    run_path, ref_path = _resolve(args.run), _resolve(args.reference)
    out = _resolve(args.out) if args.out else run_path.parent / "regression.json"
    logger = setup_logging(out.with_suffix(".log"))
    try:
        log.info("command: %s", shlex.join(cmd))
        if not ref_path.is_file():
            print(f"ERROR: reference CSV not found: {_display(ref_path)}")
            return 1
        try:
            report = run_check(run_path, ref_path, meta_path_for(run_path), args.limit, args.tol, args.max_s)
        except ValueError as e:  # unusable reference CSV
            print(f"ERROR: {e}")
            return 1
        write_meta(out, report, device="cpu", argv=cmd, git=git)
        _print_summary(report, out)
        log.info("pass=%s; wrote %s", report["pass"], _display(out))
        return 0 if report["pass"] else 1
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
