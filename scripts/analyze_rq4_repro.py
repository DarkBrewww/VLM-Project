"""RQ4 reproduction check: VCD / PAI on POPE alone, vs greedy, vs the matched rebalancing control and vs published.

CPU only; reads rows, loads no model. SPEC R4.1, R4.2 (reproduction), R4.3 (rebalancing control matched to each
method's yes ratio), R4.7 (scope input), H9, I1-I5; PLAN Phase 3 acceptance ("VCD and PAI POPE numbers on llava sit
next to the published ones").

Inputs (read only):
- --greedy-rows: the model's greedy POPE rows (e.g. results/<m>/rq1/rows.csv), condition --greedy-condition
  (default original): pred_answer and the yes / no logits (the R4.3 control shifts their gap).
- --greedy-manifest: the frozen manifest the greedy rows were run on (e.g. pope_analysis_1500, 500 per split). Default:
  the manifest named in the greedy rows' .meta.json, found next to --manifest or in manifests/ with the sha256 the meta
  records; else --manifest.
- --method <name>=<rows.csv>[:<condition>] (repeatable; condition defaults to <name>): scripts/run_pope.py --method
  rows, e.g. vcd=<dir>/rows.csv, vcd_sample=<dir>/rows.csv, pai=<dir>/rows.csv, pai_always=<other dir>/rows.csv:pai.
- --manifest: the frozen POPE manifest (its first --limit questions with --limit: the selection). Rows are joined on
  (split, question_id); their gt_answer (and question, if present) must equal the manifest's.
- --published (default external/published_vcd_pai.csv): `found` rows of --model. A row's role comes from its
  location's `row "<label>"` (VCD paper: VCD = method, Regular = baseline; PAI paper: PAI = method, Vanilla / Greedy
  = baseline), its method family from the arXiv id in its url.
A missing or unusable input is flagged (status missing / error, with the reason), never fatal.

Own status of an input, per scope: complete = its rows cover every question of its universe in the scope, partial =
some, missing = none. Universe: a method's = the selection; greedy's = the selection's questions in the greedy
manifest (its frozen subset).

Scopes: random, popular, adversarial (questions resampled iid), pooled (all questions; whole item_keys resampled,
POPE's yes questions are shared across splits) and mean_of_splits (the mean of the 3 per-split values; joint item_key
cluster bootstrap, as vlmhall.rq1.mean_of_splits_ci; needs all 3 splits). Metrics: accuracy, precision, recall, F1,
yes ratio (vlmhall.stats.pope_metrics; fractions in the csv). 95% percentile CIs, --n-boot replicates, seed --seed.

Sections of rq4_repro.csv (column `section`):
- alone: greedy and each method on all of its own rows in the selection, with bootstrap CIs; status = own status.
- paired: each method and greedy on the questions both cover (n_paired; basis "paired on n=<k>", plus "(greedy subset
  <manifest>)" when the greedy rows are a frozen subset of the selection), method minus greedy with a 95% paired
  bootstrap CI (vlmhall.rebalance.paired_metric_diffs; McNemar per split / pooled), and the R4.3 control: the greedy
  yes-no gap shifted by one constant so the yes ratio matches the method's on those questions in that scope
  (scripts/rebalance_control.py rebalance_rows, its --match-rows logic), method minus control with a paired CI
  (splits and pooled). status: partial (provisional) only when the method's or greedy's own rows are incomplete in
  the scope, not because a complete greedy subset is smaller than the manifest. published_reason says what
  published values exist.
- published: one row per published `found` value of the method's family. Verdicts at --tol points (exact decimal
  arithmetic on the printed value and our fraction x 100), on the matching split (published "average" -> our
  mean_of_splits):
  absolute: |method alone - published| <= tol (abs_n = the method's rows; provisional only when they are incomplete);
  gain: |(method - greedy, paired) - (published - the paper's own baseline in the same table block)| <= tol (gain_n =
  the paired questions; gain_status as the paired section).
  "n/a" when our scope is missing or the paper prints no baseline.
rq4_repro.md: the same tables (display rounded to 2 decimals, points) and the R4.7 scope input: per method,
pass / fail under each criterion on accuracy and F1 (R4.1's metrics) over every matching split and source. The
criterion is not chosen here; the user picks it at the scope check.

Outputs in --out (default results/<model>/rq4): rq4_repro.csv, rq4_repro.md, rq4_repro.meta.json (command,
environment, git, manifest and input sha256), analyze_rq4_repro.log. Exit code 0 also with missing inputs; 1 on bad
arguments.

    .venv/Scripts/python scripts/analyze_rq4_repro.py --model llava --greedy-rows results/llava/rq1/rows.csv \\
        --method vcd=results/llava/rq4/vcd/rows.csv --method vcd_sample=results/llava/rq4/vcd/rows.csv \\
        --method pai=results/llava/rq4/pai/rows.csv --method pai_always=results/llava/rq4/pai_always/rows.csv:pai \\
        --manifest manifests/pope_full_9000.csv --out results/llava/rq4
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rebalance_control as rc  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall import rq1, stats  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.rebalance import paired_metric_diffs  # noqa: E402
from vlmhall.scoring import logit_gap  # noqa: E402

log = logging.getLogger("vlmhall.analyze_rq4_repro")

SCRIPT = "scripts/analyze_rq4_repro.py"
STEM = "rq4_repro"
GREEDY = "greedy"
KEY = ["split", "question_id"]
SPLITS: tuple[str, ...] = ("random", "popular", "adversarial")  # the papers' order
POOLED, MEAN = rq1.POOLED, rq1.MEAN_OF_SPLITS
SCOPES: tuple[str, ...] = (*SPLITS, POOLED, MEAN)
METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "yes_ratio")
VERDICT_METRICS: tuple[str, ...] = ("accuracy", "f1")  # R4.1: "published POPE accuracy/F1"
COMPLETE, PARTIAL, MISSING, ERROR = "complete", "partial", "missing", "error"
PASS, FAIL, NA = "pass", "fail", "n/a"
ALONE, PAIRED, PUBLISHED = "alone", "paired", "published"
DEFAULT_PUBLISHED = PROJECT_ROOT / "external" / "published_vcd_pai.csv"

# published rows: method family by arXiv id; role by the location's row label
PAPER_FAMILY: dict[str, str] = {"2311.16922": "vcd", "2407.21771": "pai"}
ROW_ROLES: dict[str, dict[str, str]] = {"vcd": {"VCD": "method", "Regular": "baseline"},
                                        "pai": {"PAI": "method", "Vanilla": "baseline", "Greedy": "baseline"}}
METHOD_FAMILY: dict[str, str] = {"vcd": "vcd", "vcd_sample": "vcd", "pai": "pai", "pai_always": "pai"}
PUBLISHED_SCOPE: dict[str, str] = {**{s: s for s in SPLITS}, "average": MEAN}

COLUMNS: tuple[str, ...] = (
    "section", "model", "method", "condition", "rows_path", "scope", "metric", "status", "basis", "n_manifest",
    "n_rows", "n_paired", "value", "ci_lo", "ci_hi", "n_boot_undefined", "greedy", "diff", "diff_ci_lo", "diff_ci_hi",
    "resampling", "mcnemar_b", "mcnemar_c", "mcnemar_p", "control_target_yes_ratio", "control_achieved_yes_ratio",
    "control_delta", "control_value", "minus_control", "minus_control_ci_lo", "minus_control_ci_hi",
    "minus_control_mcnemar_p", "published_reason", "published_source", "published_url", "published_value",
    "published_baseline_value", "published_gain", "ours_pts", "abs_n", "abs_status", "abs_gap_pts",
    "verdict_absolute", "ours_paired_pts", "ours_greedy_pts", "ours_gain_pts", "gain_n", "gain_status", "gain_basis",
    "gain_gap_pts", "verdict_gain", "tol_pts", "n_boot", "seed", "limit", "note",
)


# --------------------------------------------------------------------------- inputs

@dataclass(frozen=True)
class MethodSpec:
    name: str
    path: Path
    condition: str


def display(path: Path) -> str:
    """A path relative to the project root when it is inside it, else as given (posix)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def parse_method(spec: str) -> MethodSpec:
    """<name>=<rows.csv>[:<condition>] (condition defaults to name; a drive letter "C:/..." is part of the path)."""
    name, sep, rest = spec.partition("=")
    name = name.strip()
    if not sep or not rest.strip() or not re.fullmatch(r"[A-Za-z0-9_]+", name) or name == GREEDY:
        raise ValueError(f"--method wants <name>=<rows.csv>[:<condition>] with a name other than greedy, got {spec!r}")
    path, colon, cond = rest.strip().rpartition(":")
    if colon and re.fullmatch(r"[A-Za-z0-9_.-]+", cond) and not re.fullmatch(r"[A-Za-z]?", path):
        return MethodSpec(name, Path(path), cond)
    return MethodSpec(name, Path(rest.strip()), name)


@dataclass
class Input:
    """One rows file x condition, joined to the selection: rows has split, question_id, item_key, gt, pred (bools),
    gap. universe: per-split question counts its own status is judged against; basis names that set."""

    name: str
    path: Path
    condition: str
    status: str = "ok"  # ok | missing | error
    note: str = ""
    n_condition: int = 0  # rows of the condition in the file
    n_outside: int = 0  # of them, not in the selection
    rows: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=[*KEY, "item_key", "gt", "pred", "gap"]))
    sha256: str | None = None
    universe: dict[str, int] = field(default_factory=dict)
    basis: str = ""


def load_input(name: str, path: Path, condition: str, manifest: pd.DataFrame, *, need_gap: bool) -> Input:
    """The condition's rows on the manifest keys (manifest order). Problems set status missing / error and a note."""
    inp = Input(name, Path(path), condition)
    if not inp.path.is_file():
        inp.status, inp.note = MISSING, f"{inp.path.as_posix()} not found"
        return inp
    inp.sha256 = sha256_file(inp.path)
    need = [*KEY, "condition", "gt_answer", "pred_answer", *(("yes_logit", "no_logit") if need_gap else ())]
    try:
        df = pd.read_csv(inp.path, usecols=lambda c: c in {*need, "question"}, dtype=str, keep_default_na=False,
                         low_memory=False)
    except (ValueError, OSError, pd.errors.ParserError) as e:
        inp.status, inp.note = ERROR, f"unreadable: {e}"
        return inp
    lacking = [c for c in need if c not in df.columns]
    if lacking:
        inp.status, inp.note = ERROR, f"columns {lacking} missing"
        return inp
    others = sorted(set(df["condition"]) - {condition})
    df = df[df["condition"] == condition]
    inp.n_condition = len(df)
    if df.empty:
        inp.status, inp.note = MISSING, f"no rows of condition {condition!r}" + (
            f"; the file holds condition(s) {', '.join(others)}" if others else "")
        return inp
    if df.duplicated(KEY).any():
        inp.status, inp.note = ERROR, f"{int(df.duplicated(KEY).sum())} duplicate (split, question_id) rows"
        return inp
    cols = [*KEY, "item_key", "answer", *(["question"] if "question" in manifest.columns else [])]
    d = manifest[cols].rename(columns={"question": "m_question"}).merge(df, on=KEY, how="inner")
    inp.n_outside = len(df) - len(d)
    bad_gt = d["gt_answer"].map(M.normalize_answer) != d["answer"].map(M.normalize_answer)
    if bad_gt.any():
        inp.status, inp.note = ERROR, f"gt_answer differs from the manifest answer on {int(bad_gt.sum())} rows"
        return inp
    if "question" in d.columns and "m_question" in d.columns:
        bad_q = d["question"].astype(str).str.strip() != d["m_question"].astype(str).str.strip()
        if bad_q.any():
            inp.status, inp.note = ERROR, f"question differs from the manifest on {int(bad_q.sum())} rows"
            return inp
    pred = d["pred_answer"].map(M.normalize_answer)
    if not pred.isin(("yes", "no")).all():
        inp.status, inp.note = ERROR, f"{int((~pred.isin(('yes', 'no'))).sum())} pred_answer values are not yes/no"
        return inp
    out = pd.DataFrame({"split": d["split"], "question_id": d["question_id"], "item_key": d["item_key"],
                        "gt": d["answer"].map(M.normalize_answer).to_numpy() == "yes",
                        "pred": pred.to_numpy() == "yes"})
    if need_gap:
        gap = logit_gap(pd.to_numeric(d["yes_logit"], errors="coerce"), pd.to_numeric(d["no_logit"], errors="coerce"))
        if not np.isfinite(gap).all():
            inp.status, inp.note = ERROR, f"{int((~np.isfinite(gap)).sum())} rows without a finite yes-no logit gap"
            return inp
        if not (out["pred"].to_numpy() == (gap > 0)).all():
            inp.status, inp.note = ERROR, "pred_answer disagrees with yes_logit > no_logit"
            return inp
        out["gap"] = gap
    else:
        out["gap"] = np.nan
    inp.rows = out.reset_index(drop=True)
    if inp.n_outside:
        inp.note = f"{inp.n_outside} row(s) outside the manifest selection ignored"
    return inp


def greedy_reference(rows_path: Path, override: Path | None, manifest_path: Path) -> tuple[Path, str]:
    """(the frozen manifest the greedy rows cover, how it was found): --greedy-manifest, else the manifest named in
    the rows' .meta.json (next to --manifest or in manifests/, sha256 checked), else --manifest."""
    if override is not None:
        return Path(override), "--greedy-manifest"
    meta_path = M.meta_path_for(rows_path)
    if not meta_path.is_file():
        return Path(manifest_path), "--manifest (no greedy rows meta)"
    try:
        info = json.loads(meta_path.read_text(encoding="utf-8")).get("manifest") or {}
    except (OSError, ValueError, AttributeError):
        info = {}
    name, sha = info.get("name"), info.get("sha256")
    if not name:
        return Path(manifest_path), f"--manifest ({display(meta_path)} names no manifest)"
    for cand in (Path(manifest_path).parent / f"{name}.csv", M.MANIFEST_DIR / f"{name}.csv"):
        if cand.is_file() and (sha is None or sha256_file(cand) == sha):
            return cand, f"{display(meta_path)} (manifest {name}" + (", sha256 checked)" if sha else ")")
    return Path(manifest_path), f"--manifest ({display(meta_path)} names {name}, not found with its sha256)"


def count_by_split(df: pd.DataFrame) -> dict[str, int]:
    return {s: int((df["split"] == s).sum()) for s in SPLITS}


def _keys(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[KEY].astype(str))


def set_universe(inp: Input, selection: pd.DataFrame, reference: pd.DataFrame | None, basis: str) -> None:
    """The questions the input's own status is judged against: the selection, or its questions in `reference`."""
    uni = selection if reference is None else selection[_keys(selection).isin(_keys(reference))]
    inp.universe, inp.basis = count_by_split(uni), basis
    if reference is not None and not inp.rows.empty:
        outside = ~_keys(inp.rows).isin(_keys(uni))
        if outside.any():
            inp.note = "; ".join(x for x in (inp.note, f"{int(outside.sum())} row(s) outside {basis}") if x)


def own_counts(inp: Input) -> dict[str, int]:
    return count_by_split(inp.rows) if inp.status == "ok" else {s: 0 for s in SPLITS}


def paired_frame(manifest: pd.DataFrame, greedy: Input, method: Input) -> pd.DataFrame:
    """Questions with a greedy and a method row, manifest order: split, item_key, gt, pred (greedy), gap, pred_m."""
    g = greedy.rows if greedy.status == "ok" else greedy.rows.iloc[0:0]
    m = method.rows if method.status == "ok" else method.rows.iloc[0:0]
    d = manifest[[*KEY, "item_key"]].merge(g[[*KEY, "gt", "pred", "gap"]], on=KEY, how="inner")
    d = d.merge(m[[*KEY, "gt", "pred"]].rename(columns={"gt": "gt_m", "pred": "pred_m"}), on=KEY, how="inner")
    if not (d["gt"] == d["gt_m"]).all():
        raise ValueError("gt differs between the greedy and method rows")
    return d.drop(columns="gt_m").reset_index(drop=True)


# --------------------------------------------------------------------------- statistics

def in_scope(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    return df[df["split"] == scope] if scope in SPLITS else df


def _n(counts: Mapping[str, int], scope: str) -> int:
    return counts.get(scope, 0) if scope in SPLITS else sum(counts.get(s, 0) for s in SPLITS)


def scope_status(n_have: Mapping[str, int], n_want: Mapping[str, int], scope: str) -> str:
    """complete / partial / missing of a scope from per-split counts (mean_of_splits needs every split)."""
    if scope == MEAN:
        states = [scope_status(n_have, n_want, s) for s in SPLITS]
        return MISSING if MISSING in states else PARTIAL if PARTIAL in states else COMPLETE
    got, want = _n(n_have, scope), _n(n_want, scope)
    return MISSING if got == 0 else COMPLETE if got >= want else PARTIAL


def own_status(inp: Input, scope: str) -> str:
    return ERROR if inp.status == ERROR else scope_status(own_counts(inp), inp.universe, scope)


def paired_status(greedy: Input, method: Input, n_paired: Mapping[str, int], scope: str) -> str:
    """missing without paired questions; partial when greedy's or the method's own rows are incomplete in the scope
    (a complete frozen greedy subset smaller than the manifest is not partial); else complete."""
    if ERROR in (greedy.status, method.status):
        return ERROR
    if scope_status(n_paired, n_paired, scope) == MISSING:
        return MISSING
    own = (own_status(greedy, scope), own_status(method, scope))
    return COMPLETE if own == (COMPLETE, COMPLETE) else PARTIAL


def metric_values(df: pd.DataFrame, scope: str, pred: str = "pred") -> dict[str, float]:
    """POPE metrics of one prediction column in a scope (mean_of_splits: the mean of the 3 per-split values)."""
    if scope == MEAN:
        per = [stats.pope_metrics(d["gt"].to_numpy(), d[pred].to_numpy()) for d in (in_scope(df, s) for s in SPLITS)]
        return {k: math.fsum(p[k] for p in per) / len(SPLITS) for k in METRICS}
    d = in_scope(df, scope)
    m = stats.pope_metrics(d["gt"].to_numpy(), d[pred].to_numpy())
    return {k: m[k] for k in METRICS}


def _multiplicity(draws: np.ndarray, k: int) -> np.ndarray:
    """(n_boot, k) times each unit is drawn in each replicate."""
    n_boot = draws.shape[0]
    return np.bincount((draws + (np.arange(n_boot) * k)[:, None]).ravel(), minlength=n_boot * k).reshape(n_boot, k)


def _replicate_metrics(rows: np.ndarray, y: np.ndarray, p: np.ndarray, codes: np.ndarray, k: int,
                       mult: np.ndarray) -> dict[str, np.ndarray]:
    """Per-replicate metrics of the `rows` mask: each row counted as often as its unit was drawn."""
    cells = [rows & y & p, rows & ~y & p, rows & y & ~p, rows & ~y & ~p]  # tp, fp, fn, tn
    counts = [mult @ np.bincount(codes[c], minlength=k) for c in cells]
    m = rq1.metrics_from_counts(*counts)
    n = counts[0] + counts[1] + counts[2] + counts[3]
    with np.errstate(divide="ignore", invalid="ignore"):
        m["yes_ratio"] = np.where(n > 0, (counts[0] + counts[1]) / np.where(n > 0, n, 1), np.nan)
    return m


def _ci(col: np.ndarray, n_boot: int) -> tuple[float, float, int]:
    fin = col[np.isfinite(col)]
    lo, hi = np.percentile(fin, stats.CI_PERCENTILES) if len(fin) else (math.nan, math.nan)
    return float(lo), float(hi), int(n_boot - len(fin))


def metric_cis(df: pd.DataFrame, scope: str, pred: str = "pred", n_boot: int = stats.N_BOOT, seed: int = 0,
               allow_small: bool = False) -> dict[str, Any]:
    """95% bootstrap CI of each metric of one prediction column in a scope. Splits: questions iid (the draws of
    stats.bootstrap_ci); pooled: whole item_keys; mean_of_splits: joint item_key clusters, per-split metrics
    averaged (rq1.mean_of_splits_ci). {metric: (ci_lo, ci_hi, n_boot_undefined)} plus "resampling"."""
    n_boot = stats._check_n_boot(n_boot, allow_small)
    seed = stats._check_seed(seed)
    sub = in_scope(df, scope)
    sub = sub[sub["split"].isin(SPLITS)]
    resampling = rq1.IID if scope in SPLITS else rq1.CLUSTER if scope == POOLED else rq1.CLUSTER_JOINT
    if sub.empty:
        return {"resampling": resampling, **{m: (math.nan, math.nan, n_boot) for m in METRICS}}
    y, p = sub["gt"].to_numpy(dtype=bool), sub[pred].to_numpy(dtype=bool)
    sp = sub["split"].to_numpy(dtype=str)
    if scope in SPLITS:
        k = len(sub)
        codes, draws = np.arange(k), stats._draws(k, n_boot, seed, None)
    else:
        gidx = stats._group_index(sub["item_key"].to_numpy(dtype=str), len(sub))
        codes, k = gidx[0], len(gidx[1])
        draws = stats._draws(len(sub), n_boot, seed, gidx)
    mult = _multiplicity(draws, k)
    if scope == MEAN:
        reps = {m: np.zeros(n_boot) for m in METRICS}
        for s in SPLITS:
            r = _replicate_metrics(sp == s, y, p, codes, k, mult)
            for m in METRICS:
                reps[m] += r[m] / len(SPLITS)
    else:
        reps = _replicate_metrics(np.ones(len(sub), dtype=bool), y, p, codes, k, mult)
    return {"resampling": resampling, **{m: _ci(reps[m], n_boot) for m in METRICS}}


def paired_mean_of_splits_diffs(split: Any, gt: Any, a: Any, b: Any, groups: Any, n_boot: int = stats.N_BOOT,
                                seed: int = 0, allow_small: bool = False) -> dict[str, Any]:
    """Mean over SPLITS of a's metric minus the mean of b's (same questions), with a joint item_key cluster bootstrap
    CI (rq1.mean_of_splits_ci's resampling: each replicate draws item_keys with replacement, every drawn key brings
    its rows in every split, the same draw for a and b). Keys as rebalance.paired_metric_diffs: <metric>_diff,
    _diff_ci_lo, _diff_ci_hi; replicates with an undefined value are left out (<metric>_n_boot_undefined)."""
    n_boot = stats._check_n_boot(n_boot, allow_small)
    seed = stats._check_seed(seed)
    sp = stats._as_1d(split, "split").astype(str)
    y, pa, pb = stats._as_binary(gt, "gt"), stats._as_binary(a, "a"), stats._as_binary(b, "b")
    g = stats._as_1d(groups, "groups").astype(str)
    if not len(y) == len(pa) == len(pb) == len(g) == len(sp):
        raise ValueError("split, gt, a, b and groups need the same length")
    gidx = stats._group_index(g, len(g))
    codes, k = gidx[0], len(gidx[1])
    mult = _multiplicity(stats._draws(len(g), n_boot, seed, gidx), k)
    reps = {side: {m: np.zeros(n_boot) for m in METRICS} for side in ("a", "b")}
    points = {side: {m: 0.0 for m in METRICS} for side in ("a", "b")}
    for s in SPLITS:
        in_s = sp == s
        for side, p in (("a", pa), ("b", pb)):
            m = _replicate_metrics(in_s, y, p, codes, k, mult)
            point = stats.pope_metrics(y[in_s], p[in_s])
            for metric in METRICS:
                reps[side][metric] += m[metric]
                points[side][metric] += point[metric]
    out: dict[str, Any] = {"n": int(len(y)), "n_item_keys": k, "n_boot": n_boot, "seed": seed,
                           "resampling": rq1.CLUSTER_JOINT}
    for metric in METRICS:
        out[f"{metric}_diff"] = (points["a"][metric] - points["b"][metric]) / len(SPLITS)
        lo, hi, und = _ci((reps["a"][metric] - reps["b"][metric]) / len(SPLITS), n_boot)
        out[f"{metric}_diff_ci_lo"], out[f"{metric}_diff_ci_hi"], out[f"{metric}_n_boot_undefined"] = lo, hi, und
    return out


def scope_diffs(d: pd.DataFrame, scope: str, n_boot: int, seed: int, allow_small: bool) -> dict[str, Any]:
    """Method minus greedy on the scope's paired questions (paired bootstrap CIs)."""
    if scope == MEAN:
        return paired_mean_of_splits_diffs(d["split"], d["gt"], d["pred_m"], d["pred"], d["item_key"], n_boot=n_boot,
                                           seed=seed, allow_small=allow_small)
    sub = in_scope(d, scope)
    groups = sub["item_key"].to_numpy(dtype=str) if scope == POOLED else None
    out = paired_metric_diffs(sub["gt"].to_numpy(), sub["pred_m"].to_numpy(), sub["pred"].to_numpy(), n_boot=n_boot,
                              seed=seed, groups=groups, allow_small=allow_small)
    out["resampling"] = rq1.CLUSTER if scope == POOLED else rq1.IID
    return out


def matched_controls(d: pd.DataFrame, name: str, n_boot: int, seed: int, allow_small: bool
                     ) -> dict[str, dict[str, Any]]:
    """{scope: rebalance_control record} for the splits present and pooled: the greedy gap shifted to the method's
    yes ratio in that scope, method minus control with paired CIs (rebalance_control --match-rows)."""
    if d.empty:
        return {}
    base = d[["split", "item_key", "gap", "gt", "pred"]]
    method = pd.DataFrame({"pred": d["pred_m"].to_numpy()}, index=d.index)
    recs = rc.rebalance_rows(base, [], method, name, n_boot, seed, allow_small=allow_small)
    return {str(r["scope"]): r for r in recs}


# --------------------------------------------------------------------------- published values

@dataclass(frozen=True)
class Published:
    family: str  # vcd | pai
    role: str  # method | baseline
    label: str  # the location's row label
    split: str
    metric: str
    printed: str  # the value as printed (percent)
    location: str
    block: str  # location without the row label and printed cell: method and baseline of one table cell group
    url: str

    @property
    def value(self) -> Decimal:
        return Decimal(self.printed)

    @property
    def table(self) -> str:
        return self.location.split(" (", 1)[0]


def read_published(path: Path, model: str) -> tuple[list[Published], dict[str, Any]]:
    """`found` rows of `model` with a recognised paper and row label; info counts what was read and skipped."""
    info: dict[str, Any] = {"path": display(path), "status": "ok", "n_rows": 0, "n_model_found": 0,
                            "n_unrecognised": 0, "models": []}
    if not path.is_file():
        info["status"] = MISSING
        return [], info
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    info["sha256"] = sha256_file(path)
    info["n_rows"] = len(df)
    info["models"] = sorted(set(df["model"]))
    found = df[(df["model"] == model) & (df["status"] == "found")]
    info["n_model_found"] = len(found)
    out = []
    for r in found.itertuples(index=False):
        paper = re.search(r"(\d{4}\.\d{4,5})", r.url)
        label = re.search(r'row "([^"]+)"', r.location)
        family = PAPER_FAMILY.get(paper.group(1)) if paper else None
        role = ROW_ROLES.get(family or "", {}).get(label.group(1)) if label else None
        if family is None or role is None or r.split not in PUBLISHED_SCOPE or r.metric not in METRICS:
            info["n_unrecognised"] += 1
            log.warning("published row not recognised (paper, row label, split or metric): %s", r.location)
            continue
        block = re.sub(r';\s*cell printed "[^"]*"', "", r.location.replace(label.group(0) + ", ", ""))
        out.append(Published(family, role, label.group(1), r.split, r.metric, r.value, r.location, block, r.url))
    return out, info


def method_family(name: str) -> str | None:
    return METHOD_FAMILY.get(name) or (name.split("_")[0] if name.split("_")[0] in ROW_ROLES else None)


def to_points(x: Any) -> Decimal | None:
    """Our fraction x 100 as an exact decimal of its shortest repr (None when missing / NaN)."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else Decimal(repr(f)).scaleb(2)


def dstr(d: Decimal | None) -> str:
    """A decimal in plain notation, exactly ("" for None)."""
    return "" if d is None else format(d, "f")


def verdict(gap: Decimal | None, tol: Decimal) -> str:
    return NA if gap is None else PASS if abs(gap) <= tol else FAIL


def compare_published(method: str, published: Sequence[Published], alone: Mapping[tuple[str, str], Mapping[str, Any]],
                      paired: Mapping[tuple[str, str], Mapping[str, Any]], tol: Decimal) -> list[dict[str, Any]]:
    """One comparison per published method value of the method's family. alone[(scope, metric)]: the method-alone
    row (value, n_rows, status); paired[(scope, metric)]: the paired row (value, greedy, n_paired, status, basis)."""
    family = method_family(method)
    recs = []
    for p in (q for q in published if q.family == family and q.role == "method"):
        scope = PUBLISHED_SCOPE[p.split]
        a, pr = alone.get((scope, p.metric), {}), paired.get((scope, p.metric), {})
        base = next((q for q in published if q.family == family and q.role == "baseline" and q.split == p.split
                     and q.metric == p.metric and q.block == p.block and q.url == p.url), None)
        mine = to_points(a.get("value"))
        mine_p, mine_g = to_points(pr.get("value")), to_points(pr.get("greedy"))
        abs_gap = None if mine is None else mine - p.value
        pub_gain = None if base is None else p.value - base.value
        our_gain = None if mine_p is None or mine_g is None else mine_p - mine_g
        gain_gap = None if pub_gain is None or our_gain is None else our_gain - pub_gain
        abs_status, gain_status = a.get("status", MISSING), pr.get("status", MISSING)
        notes = []
        if abs_status == PARTIAL:
            notes.append("absolute provisional: the method's own rows are incomplete")
        if gain_status == PARTIAL:
            notes.append("gain provisional: the method's or greedy's own rows are incomplete")
        if base is None:
            notes.append("the paper prints no baseline in this table block")
        recs.append({"section": PUBLISHED, "method": method, "scope": scope, "metric": p.metric,
                     "published_source": p.location, "published_url": p.url, "published_value": p.printed,
                     "published_baseline_value": "" if base is None else base.printed,
                     "published_gain": dstr(pub_gain), "ours_pts": dstr(mine), "abs_n": a.get("n_rows", 0),
                     "abs_status": abs_status, "abs_gap_pts": dstr(abs_gap), "verdict_absolute": verdict(abs_gap, tol),
                     "ours_paired_pts": dstr(mine_p), "ours_greedy_pts": dstr(mine_g), "ours_gain_pts": dstr(our_gain),
                     "gain_n": pr.get("n_paired", 0), "gain_status": gain_status, "gain_basis": pr.get("basis", ""),
                     "gain_gap_pts": dstr(gain_gap), "verdict_gain": verdict(gain_gap, tol), "tol_pts": dstr(tol),
                     "note": "; ".join(notes)})
    return recs


def scope_summary(methods: Sequence[str], comparisons: Sequence[Mapping[str, Any]], model: str
                  ) -> list[dict[str, Any]]:
    """Per method and criterion (absolute, gain): pass / fail / incomplete / no published values, over the accuracy
    and F1 comparisons (every matching split and source); provisional when a compared input is not complete
    (absolute: the method's own rows; gain: the method's or greedy's own rows)."""
    out = []
    for m in methods:
        comps = [c for c in comparisons if c["method"] == m and c["metric"] in VERDICT_METRICS]
        for criterion, key, status, n_key in (("absolute", "verdict_absolute", "abs_status", "abs_n"),
                                               ("gain", "verdict_gain", "gain_status", "gain_n")):
            v = [c[key] for c in comps]
            n_pass, n_fail, n_na = v.count(PASS), v.count(FAIL), v.count(NA)
            if not comps:
                result = f"no published values for {model}" if method_family(m) else "no published method family"
            else:
                result = FAIL if n_fail else "incomplete" if n_na else PASS
            failing = [f"{c['scope']} {c['metric']} ({c['published_source'].split(' (', 1)[0]})"
                       for c in comps if c[key] == FAIL]
            basis = sorted({f"{c['scope']}: n={c[n_key]}" + (f", {c['gain_basis']}" if criterion == "gain" and
                                                              c["gain_basis"] else "") for c in comps})
            out.append({"method": m, "criterion": criterion, "result": result, "n_compared": len(comps),
                        "n_pass": n_pass, "n_fail": n_fail, "n_na": n_na,
                        "provisional": any(c[status] != COMPLETE for c in comps), "failing": failing,
                        "basis": basis})
    return out


# --------------------------------------------------------------------------- table rows

def alone_rows(inp: Input, spec_path: Path, n_boot: int, seed: int, allow_small: bool) -> list[dict[str, Any]]:
    """The input on all of its own rows, per scope and metric, with bootstrap CIs; status = its own status."""
    recs = []
    for scope in SCOPES:
        status = own_status(inp, scope)
        common = {"section": ALONE, "method": inp.name, "condition": inp.condition, "rows_path": spec_path.as_posix(),
                  "scope": scope, "status": status, "basis": inp.basis, "n_manifest": _n(inp.universe, scope),
                  "n_rows": _n(own_counts(inp), scope), "n_boot": n_boot, "seed": seed, "note": inp.note}
        if status in (MISSING, ERROR):
            recs += [{**common, "metric": k} for k in METRICS]
            continue
        vals = metric_values(inp.rows, scope)
        cis = metric_cis(inp.rows, scope, n_boot=n_boot, seed=seed, allow_small=allow_small)
        for k in METRICS:
            lo, hi, und = cis[k]
            recs.append({**common, "metric": k, "value": vals[k], "ci_lo": lo, "ci_hi": hi, "n_boot_undefined": und,
                         "resampling": cis["resampling"]})
    return recs


def paired_basis(n_paired: int, greedy_subset: str | None) -> str:
    return f"paired on n={n_paired}" + (f" (greedy subset {greedy_subset})" if greedy_subset else "")


def paired_rows(spec: MethodSpec, method: Input, greedy: Input, manifest: pd.DataFrame, greedy_subset: str | None,
                n_boot: int, seed: int, allow_small: bool) -> list[dict[str, Any]]:
    """The paired rows of one method: per scope and metric, greedy and method on the questions both cover, the paired
    diff and the matched control."""
    note = "; ".join(x for x in (method.note, "" if greedy.status == "ok" else f"greedy input: {greedy.status}")
                     if x)
    d = paired_frame(manifest, greedy, method)
    n_paired = count_by_split(d)
    controls = matched_controls(d, spec.name, n_boot, seed, allow_small)
    recs = []
    for scope in SCOPES:
        status = paired_status(greedy, method, n_paired, scope)
        common = {"section": PAIRED, "method": spec.name, "condition": spec.condition,
                  "rows_path": spec.path.as_posix(), "scope": scope, "status": status,
                  "basis": paired_basis(_n(n_paired, scope), greedy_subset),
                  "n_manifest": _n(method.universe, scope), "n_rows": _n(own_counts(method), scope),
                  "n_paired": _n(n_paired, scope), "n_boot": n_boot, "seed": seed, "note": note}
        if status in (MISSING, ERROR):
            recs += [{**common, "metric": k} for k in METRICS]
            continue
        sub = d if scope == MEAN else in_scope(d, scope)
        g, m = metric_values(sub, scope, "pred"), metric_values(sub, scope, "pred_m")
        diffs = scope_diffs(d, scope, n_boot, seed, allow_small)
        ctrl = controls.get(scope)
        for k in METRICS:
            rec = {**common, "metric": k, "greedy": g[k], "value": m[k], "diff": diffs[f"{k}_diff"],
                   "diff_ci_lo": diffs[f"{k}_diff_ci_lo"], "diff_ci_hi": diffs[f"{k}_diff_ci_hi"],
                   "resampling": diffs["resampling"], "mcnemar_b": diffs.get("mcnemar_b", ""),
                   "mcnemar_c": diffs.get("mcnemar_c", ""), "mcnemar_p": diffs.get("mcnemar_p", "")}
            if ctrl is not None:
                rec.update({"control_target_yes_ratio": ctrl["target_yes_ratio"],
                            "control_achieved_yes_ratio": ctrl["achieved_yes_ratio"], "control_delta": ctrl["delta"],
                            "control_value": ctrl[f"rb_{k}"], "minus_control": ctrl[f"method_minus_rb_{k}"],
                            "minus_control_ci_lo": ctrl[f"method_minus_rb_{k}_ci_lo"],
                            "minus_control_ci_hi": ctrl[f"method_minus_rb_{k}_ci_hi"],
                            "minus_control_mcnemar_p": ctrl["method_minus_rb_mcnemar_p"]})
            elif scope == MEAN:
                rec["note"] = "; ".join(x for x in (note, "R4.3 control is per split and pooled") if x)
            recs.append(rec)
    return recs


def published_reason(method: str, scope: str, metric: str, published: Sequence[Published], model: str,
                     info: Mapping[str, Any]) -> str:
    if info.get("status") == MISSING:
        return f"{info.get('path')} not found"
    family = method_family(method)
    if family is None:
        return f"no published method family for {method!r}"
    if not published:
        return (f"no published values for {model} in {info.get('path')} (it has {', '.join(info.get('models', []))} "
                "rows only)")
    hits = [p for p in published if p.family == family and p.role == "method" and PUBLISHED_SCOPE[p.split] == scope
            and p.metric == metric]
    if not hits:
        return f"no published {family} value for {scope} {metric}"
    return f"{len(hits)} published value(s): " + "; ".join(p.table for p in hits) + " (section published)"


# --------------------------------------------------------------------------- markdown

def _pts(x: Any, signed: bool = False) -> str:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(f):
        return "nan"
    return f"{100 * f:+.2f}" if signed else f"{100 * f:.2f}"


def _dec(x: Any, signed: bool = False) -> str:
    if x in ("", None):
        return "-"
    f = float(x)
    return f"{f:+.2f}" if signed else f"{f:.2f}"


def _blank(x: Any) -> bool:
    return x is None or (isinstance(x, str) and x == "")


def _minus_control(r: Any) -> str:
    return (f"{_pts(r['minus_control'], True)} [{_pts(r['minus_control_ci_lo'], True)}, "
            f"{_pts(r['minus_control_ci_hi'], True)}]")


def markdown(model: str, table: pd.DataFrame, inputs: Sequence[Input], summary: Sequence[Mapping[str, Any]],
             meta: Mapping[str, Any]) -> str:
    subset = meta.get("greedy_subset")
    L = [f"# RQ4 reproduction check: {model} (POPE)", "",
         f"Generated by `{SCRIPT}` at {meta['generated_utc']} on `{meta['manifest_name']}` "
         f"(limit {meta['limit']}). Values in percentage points, display rounded to 2 decimals (`{STEM}.csv` has the "
         f"unrounded fractions). 95% bootstrap CIs, {meta['n_boot']} replicates, seed {meta['seed']}; splits iid, "
         "pooled by item_key clusters, mean_of_splits by joint item_key clusters.", "", "## Inputs", "",
         f"Greedy manifest: `{meta['greedy_manifest']['path']}` ({meta['greedy_manifest']['found_by']}).", "",
         "| input | condition | rows file | rows of the condition | in the selection | own status judged on | status "
         "| note |", "|---|---|---|---|---|---|---|---|"]
    for i in inputs:
        L.append(f"| {i.name} | {i.condition} | `{i.path.as_posix()}` | {i.n_condition} | {len(i.rows)} | {i.basis} | "
                 f"{i.status} | {i.note} |")
    alone = table[table["section"] == ALONE]
    L += ["", "## Each input alone", "",
          "Every row of the input in the selection (greedy: its questions in the greedy manifest). Cell: value [95% "
          "CI]. status: the input's own rows against that set. The absolute published comparison uses these values.",
          ""]
    for name in dict.fromkeys(alone["method"]):
        rows = alone[alone["method"] == name]
        L += [f"### {name} alone", "", "| scope | status | n | " + " | ".join(METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
        for scope in SCOPES:
            r = rows[rows["scope"] == scope].set_index("metric")
            if r.empty:
                continue
            cells = ["-" if _blank(r.loc[k, "value"]) else
                     f"{_pts(r.loc[k, 'value'])} [{_pts(r.loc[k, 'ci_lo'])}, {_pts(r.loc[k, 'ci_hi'])}]"
                     for k in METRICS]
            r0 = r.iloc[0]
            L.append(f"| {scope} | {r0['status']} | {r0['n_rows']}/{r0['n_manifest']} | " + " | ".join(cells) + " |")
        L.append("")
    paired = table[table["section"] == PAIRED]
    L += ["## Each method vs greedy on the questions both cover", "",
          "The paired tables, the gain criterion and the R4.3 control use only the questions that have both a greedy "
          "and a method row. " + (f"The greedy rows are the frozen subset `{subset}`, so these comparisons are "
                                  f"labelled \"paired on n=<k> (greedy subset {subset})\"; they " if subset else
                                  "They ") +
          "are provisional (status partial) only when the method's or greedy's own rows are incomplete, not because "
          "the paired set is smaller than the manifest. Cell: greedy -> method (method minus greedy [95% paired CI]).",
          ""]
    for name in dict.fromkeys(paired["method"]):
        rows = paired[paired["method"] == name]
        L += [f"### {name}", "", "| scope | status | basis | " + " | ".join(METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
        for scope in SCOPES:
            r = rows[rows["scope"] == scope].set_index("metric")
            if r.empty:
                continue
            r0 = r.iloc[0]
            cells = [("-" if _blank(r.loc[k, "value"]) else
                      f"{_pts(r.loc[k, 'greedy'])} -> {_pts(r.loc[k, 'value'])} ({_pts(r.loc[k, 'diff'], True)} "
                      f"[{_pts(r.loc[k, 'diff_ci_lo'], True)}, {_pts(r.loc[k, 'diff_ci_hi'], True)}])")
                     for k in METRICS]
            L.append(f"| {scope} | {r0['status']} | {r0['basis']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Matched rebalancing control (R4.3)", "",
          "The greedy yes-no logit gap shifted by one constant (no image information) so its yes ratio matches the "
          "method's on the paired questions of that scope. method - control with a 95% paired CI; McNemar p on "
          "correctness.", "",
          "| method | scope | basis | target yes ratio | achieved | control acc | control F1 | method - control acc | "
          "method - control F1 | McNemar p |", "|---|---|---|---|---|---|---|---|---|---|"]
    ctl = paired[paired["control_value"].astype(str) != ""]
    for (name, scope), r in ctl.groupby(["method", "scope"], sort=False):
        acc, f1 = r.set_index("metric").loc["accuracy"], r.set_index("metric").loc["f1"]
        L.append(f"| {name} | {scope} | {acc['basis']} | {_pts(acc['control_target_yes_ratio'])} | "
                 f"{_pts(acc['control_achieved_yes_ratio'])} | {_pts(acc['control_value'])} | "
                 f"{_pts(f1['control_value'])} | {_minus_control(acc)} | {_minus_control(f1)} | "
                 f"{float(acc['minus_control_mcnemar_p']):.3g} |")
    if ctl.empty:
        L.append("| (none: no method has paired rows) | | | | | | | | | |")
    pub = table[table["section"] == PUBLISHED]
    L += ["", f"## Published comparison (tolerance {meta['tol']} points)", ""]
    if pub.empty:
        reasons = sorted(set(paired["published_reason"].astype(str)) - {""})
        L.append("No published values to compare: " + ("; ".join(reasons) if reasons else "no method given") + ".")
    else:
        L += ["absolute: the method alone, on all of its rows (n = its rows in the scope; provisional only when they "
              "are incomplete) vs the published value. gain: (method - greedy) on the paired questions (n = paired "
              "questions) vs (published - the paper's own baseline in the same table block). The VCD paper's baseline "
              "is sampled decoding (Regular), PAI's is greedy; ours is greedy (logit argmax).", "",
              "| method | scope | metric | source | published | ours alone (n, status) | gap | absolute | published "
              "gain | our gain (paired n, status) | gap | gain |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in pub.itertuples(index=False):
            L.append(f"| {r.method} | {r.scope} | {r.metric} | {str(r.published_source).split(' (', 1)[0]} | "
                     f"{r.published_value} | {_dec(r.ours_pts)} ({r.abs_n}, {r.abs_status}) | "
                     f"{_dec(r.abs_gap_pts, True)} | **{r.verdict_absolute}** | {_dec(r.published_gain, True)} | "
                     f"{_dec(r.ours_gain_pts, True)} ({r.gain_n}, {r.gain_status}) | {_dec(r.gain_gap_pts, True)} | "
                     f"**{r.verdict_gain}** |")
        if subset:
            L += ["", f"Our gains are paired on the greedy subset `{subset}` (the only questions with greedy rows)."]
    L += ["", "## Scope summary (R4.7 input)", "",
          f"Per method, whether it reproduces under each criterion at {meta['tol']} points, over the accuracy and F1 "
          "comparisons (R4.1) on every matching split and source. The criterion is not chosen here: the user picks it "
          "at the scope check. provisional = a compared input's own rows are incomplete (absolute: the method's; "
          "gain: the method's or greedy's).", "",
          "| method | criterion | result | within tolerance | provisional | basis | failing |",
          "|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {s['method']} | {s['criterion']} | **{s['result']}** | {s['n_pass']}/{s['n_compared']} | "
                 f"{'yes' if s['provisional'] else 'no'} | {'; '.join(s['basis']) or '-'} | "
                 f"{', '.join(s['failing']) or '-'} |")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="model name for the labels and the published rows (e.g. llava)")
    p.add_argument("--greedy-rows", required=True, type=Path, help="greedy POPE rows, e.g. results/<m>/rq1/rows.csv")
    p.add_argument("--greedy-condition", default="original")
    p.add_argument("--greedy-manifest", type=Path, default=None,
                   help="frozen manifest the greedy rows cover (default: the one named in their .meta.json)")
    p.add_argument("--method", dest="methods", action="append", default=[], metavar="NAME=ROWS[:CONDITION]")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED)
    p.add_argument("--tol", type=float, default=1.0, help="verdict tolerance in percentage points")
    p.add_argument("--out", type=Path, help="output directory (default results/<model>/rq4)")
    p.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest questions (manifest order)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.n_boot < stats.MIN_N_BOOT and a.limit is None:
        p.error(f"--n-boot below {stats.MIN_N_BOOT} needs --limit (SPEC H7)")
    if not a.tol >= 0:
        p.error("--tol must be >= 0")
    try:
        a.specs = [parse_method(s) for s in a.methods]
    except ValueError as e:
        p.error(str(e))
    names = [s.name for s in a.specs]
    if len(set(names)) != len(names):
        p.error(f"duplicate --method names in {names}")
    return a


def main(argv: Sequence[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parse_args(argv)
    out_dir = a.out or PROJECT_ROOT / "results" / a.model / "rq4"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "analyze_rq4_repro.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))
    full = M.load_manifest(a.manifest)
    selection = (full.head(a.limit) if a.limit is not None else full).reset_index(drop=True)
    sel_name = a.manifest.stem + (f" (first {a.limit})" if a.limit is not None else "")
    allow_small = a.limit is not None
    tol = Decimal(repr(float(a.tol)))

    greedy = load_input(GREEDY, a.greedy_rows, a.greedy_condition, selection, need_gap=True)
    ref_path, found_by = greedy_reference(a.greedy_rows, a.greedy_manifest, a.manifest)
    same = ref_path.resolve() == a.manifest.resolve()
    reference = None if same else M.load_manifest(ref_path)
    if reference is not None:
        stray = int((~_keys(reference).isin(_keys(full))).sum())
        if stray:
            greedy.note = "; ".join(x for x in (greedy.note, f"{stray} question(s) of {ref_path.stem} are not in "
                                                f"{a.manifest.stem}") if x)
    set_universe(greedy, selection, reference, sel_name if same else f"{ref_path.stem} (greedy subset)")
    greedy_subset = None
    if reference is not None and _n(greedy.universe, POOLED) < len(selection):
        greedy_subset = ref_path.stem
    methods = [load_input(s.name, s.path, s.condition, selection, need_gap=False) for s in a.specs]
    for m in methods:
        set_universe(m, selection, None, sel_name)
    for i in (greedy, *methods):
        log.info("%s: %s condition %s: %d rows of the condition, %d in the selection, status %s, own status on %s %s",
                 i.name, i.path.as_posix(), i.condition, i.n_condition, len(i.rows), i.status, i.basis, i.note)
    log.info("greedy manifest: %s (%s)", display(ref_path), found_by)
    published, pub_info = read_published(a.published, a.model)
    log.info("published: %d found row(s) for %s in %s", len(published), a.model, display(a.published))

    recs = alone_rows(greedy, a.greedy_rows, a.n_boot, a.seed, allow_small)
    pairs: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for spec, inp in zip(a.specs, methods, strict=True):
        alone = alone_rows(inp, spec.path, a.n_boot, a.seed, allow_small)
        paired = paired_rows(spec, inp, greedy, selection, greedy_subset, a.n_boot, a.seed, allow_small)
        for r in paired:
            r["published_reason"] = published_reason(spec.name, r["scope"], r["metric"], published, a.model, pub_info)
        recs += alone
        pairs += paired
        comps = compare_published(spec.name, published, {(r["scope"], r["metric"]): r for r in alone},
                                  {(r["scope"], r["metric"]): r for r in paired}, tol)
        for c in comps:
            c.update(condition=spec.condition, rows_path=spec.path.as_posix())
        comparisons += comps
        for r in (*alone, *paired):
            if r["metric"] in VERDICT_METRICS and r.get("value", "") != "":
                log.info("%s %-6s %-14s %-8s %-8s %s: %.4f", spec.name, r["section"], r["scope"], r["metric"],
                         r["status"], r["basis"], r["value"])
    summary = scope_summary([s.name for s in a.specs], comparisons, a.model)
    for s in summary:
        log.info("scope input: %s %s -> %s (%d/%d within %s pts%s)", s["method"], s["criterion"], s["result"],
                 s["n_pass"], s["n_compared"], tol, ", provisional" if s["provisional"] else "")
    table = pd.DataFrame([{**{c: "" for c in COLUMNS}, "model": a.model, "limit": a.limit, "n_boot": a.n_boot,
                           "seed": a.seed, **r} for r in (*recs, *pairs, *comparisons)], columns=list(COLUMNS))
    csv_path, md_path = out_dir / f"{STEM}.csv", out_dir / f"{STEM}.md"
    table.to_csv(csv_path, index=False, lineterminator="\n")
    inputs = {i.name: {"path": i.path.as_posix(), "condition": i.condition, "status": i.status, "note": i.note,
                       "sha256": i.sha256, "n_condition": i.n_condition, "n_in_selection": len(i.rows),
                       "own_status_basis": i.basis, "universe": i.universe} for i in (greedy, *methods)}
    meta = {"script": SCRIPT, "generated_utc": utc_now(), "model": a.model, "manifest_name": a.manifest.stem,
            "limit": a.limit, "n_selection": count_by_split(selection), "inputs": inputs,
            "greedy_manifest": {"path": display(ref_path), "found_by": found_by,
                                "sha256": sha256_file(ref_path) if ref_path.is_file() else None},
            "greedy_subset": greedy_subset, "published": pub_info, "tol": float(a.tol), "n_boot": a.n_boot,
            "seed": a.seed, "scopes": list(SCOPES), "metrics": list(METRICS),
            "verdict_metrics": list(VERDICT_METRICS), "scope_summary": summary,
            "outputs": {"table": csv_path.as_posix(), "markdown": md_path.as_posix()}}
    md_path.write_text(markdown(a.model, table, [greedy, *methods], summary, meta), encoding="utf-8", newline="\n")
    write_meta(out_dir / f"{STEM}.meta.json", meta, manifest=a.manifest, device="cpu", env=env_info("cpu"),
               argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("wrote %s (%d rows), %s and the .meta.json", csv_path.as_posix(), len(table), md_path.as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
