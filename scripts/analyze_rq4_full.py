"""R4.5 / R4.6 full evaluation: greedy, VCD, PAI and the matched rebalancing control, plus the H9 recheck.

CPU only; reads rows, loads no model. SPEC R4.3 (rebalancing control), R4.5 (full evaluation), R4.6 (paired tests,
regression check), H7, H9, I4, I5; docs/pipeline/TASKS.md P4-4 and its "Document notes" (layer-PAI was dropped under
R4.7; rebalancing is defined on yes/no benchmarks only; the MME regression bound is read as <= 20 points).

Inputs (read only), for each --model <m> under --results (default results/):
- POPE greedy: <m>/rq1/rows.csv (qwen, internvl) or <m>/rq4/greedy/rows.csv (llava, run R20), condition original.
- POPE methods: <m>/rq4/<method>/rows.csv, condition <method> (vcd = the VCD scores' yes/no logits at the first answer
  position; the file's vcd_sample rows are not used; pai likewise).
- Benchmarks: <m>/bench/<benchmark>/rows.csv (greedy) and <m>/bench/<benchmark>_<method>/rows.csv (run_bench), for
  mme_perception, hallusionbench, amber_disc, amber_gen, chair_500 and vqav2_1000.
- --manifest-dir (default manifests/): pope_full_9000, pope_tune_500 and the six benchmark manifests.
- H9: --published (external/published_pope.csv) and --readme (external/README.md, hashed).
Every expected input is listed with its status (complete / partial / missing / error and the reason), never dropped
(I5). Each rows file's machine is the GPU name of every run in its .meta.json.

POPE questions (I4, SPEC R4.5): pope_full_9000 minus pope_tune_500 by (split, question_id) = 8,500 questions
(2,833 / 2,833 / 2,834); with --limit, its first K in manifest order. Scopes: each split (questions resampled iid) and
pooled (whole item_keys resampled: POPE's yes questions are shared across splits). Metrics: accuracy, F1, yes ratio
(vlmhall.stats.pope_metrics; analyze_rq4_repro's loaders, metrics and bootstraps).
Benchmarks: analyze_bench's headline metrics, per-unit counts and resampling units (MME: images within subtasks;
HallusionBench: question sets; the rest: items), one scope "all".

Methods: greedy, vcd, pai, and rebalance_<method> = the R4.3 control matched to that method: greedy's yes-no logit gap
shifted by one constant (vlmhall.rebalance.shift_for_ratio; per POPE scope, one per benchmark) so its yes ratio equals
the method's on the same items. Defined on yes/no benchmarks only (POPE, MME, HallusionBench, AMBER discriminative);
written as status n/a on amber_gen, chair_500 and vqav2_1000.

Sections of rq4_full.csv (column `section`; fractions unrounded, MME in points):
- value: each method on its own rows (rebalance_<m>: on the items greedy and <m> share), 95% bootstrap CI.
- vs_greedy: method minus greedy on the items both have (n and basis on every row), 95% paired bootstrap CI (the same
  resamples for both); McNemar on correctness on yes/no items (b = right only under the method, c = only under greedy).
- vs_rebalance: method minus its matched control on the same items, paired CI and McNemar; n/a on generative ones.
- regression (R4.6): vcd, pai and the controls vs greedy on MME perception_total (|delta| <= 20 points) and VQAv2
  accuracy (|delta| <= 1 point); the raw deltas are written, the flag is on the point estimate.
- latency (R4.5): mean runtime_s per item of the method minus greedy's on the same items (paired bootstrap CI), only
  when both rows files ran on the same GPU type; otherwise n/a with both machines named. The controls add no forward.
Status: complete = both inputs cover their whole selection; partial = some; missing = none (or no shared items);
error = unusable (the note says why); n/a = not defined.

Outputs: --out (default results/rq4_full): rq4_full.csv, rq4_full.md (display rounded), rq4_full.meta.json (command,
environment, git, inputs and manifests with sha256), analyze_rq4_full.log. H9 recheck in --h9-out (default
results/baselines_phase4, or <out>/baselines_phase4 when --out is not the default): pope_vs_published.{csv,md,meta.json}
from scripts/baseline_table.py (baseline_from_rows, build_rows, write_outputs) on each model's greedy POPE rows and the
manifest named in their .meta.json (qwen pope_full_9000; llava its new pope_full_9000 rows). results/baselines/ is not
touched. Exit code 0 also with missing inputs; 1 on bad arguments.

    .venv/Scripts/python scripts/analyze_rq4_full.py --model qwen --model llava
"""

from __future__ import annotations

import argparse
import json
import logging
import math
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

import analyze_bench as ab  # noqa: E402
import analyze_rq4_repro as rq  # noqa: E402
import baseline_table as bt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall import bench as B  # noqa: E402
from vlmhall import bench_metrics as BM  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall import stats  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.rebalance import predict_shifted, shift_for_ratio  # noqa: E402
from vlmhall.scoring import logit_gap  # noqa: E402

log = logging.getLogger("vlmhall.analyze_rq4_full")

SCRIPT = "scripts/analyze_rq4_full.py"
STEM = "rq4_full"
DEFAULT_OUT = PROJECT_ROOT / "results" / "rq4_full"
DEFAULT_H9_OUT = PROJECT_ROOT / "results" / "baselines_phase4"
GREEDY = "greedy"
METHODS: tuple[str, ...] = ("vcd", "pai")
GREEDY_CONDITION = "original"
GREEDY_POPE_ROWS: dict[str, str] = {"qwen": "rq1/rows.csv", "internvl": "rq1/rows.csv", "llava": "rq4/greedy/rows.csv"}
FULL_NAME, TUNE_NAME = M.FULL_NAME, M.TUNE_NAME
KEY = ["split", "question_id"]
POPE = "pope"
POPE_SCOPES: tuple[str, ...] = (*rq.SPLITS, rq.POOLED)
POPE_METRICS: tuple[str, ...] = ("accuracy", "f1", "yes_ratio")
ALL = "all"
BENCHMARKS: tuple[str, ...] = tuple(ab.HEADLINE)
YESNO_BENCHMARKS: tuple[str, ...] = tuple(n for n in BENCHMARKS if B.BENCHMARKS[n].kind == B.YESNO)
CACHED_UNITS: tuple[str, ...] = ("amber_gen", "chair_500")  # per-item units from the NLP scorer: computed once
COMPLETE, PARTIAL, MISSING, ERROR, NA = "complete", "partial", "missing", "error", "n/a"
VALUE, VS_GREEDY, VS_REBALANCE, REGRESSION, LATENCY = "value", "vs_greedy", "vs_rebalance", "regression", "latency"
SECTIONS: tuple[str, ...] = (VALUE, VS_GREEDY, VS_REBALANCE, REGRESSION, LATENCY)
FRACTION, POINTS, SECONDS = "fraction", "points", "seconds"
# R4.6: (metric, bound in the metric's own scale, bound as written); TASKS P4-4 "Document notes" for MME
REGRESSION_BOUNDS: dict[str, tuple[str, Decimal, str]] = {
    "mme_perception": ("perception_total", Decimal(20), "|delta| <= 20 points (1 percentage point of the 2000 max)"),
    "vqav2_1000": ("accuracy", Decimal("0.01"), "|delta| <= 1 accuracy point"),
}
REBALANCE_NA = ("N/A: the R4.3 control shifts a yes/no logit, so it is defined on yes/no benchmarks only (TASKS P4-4 "
                "Document notes); not computed on generative benchmarks")
LATENCY_NOTE = "the control reuses greedy's logits (one constant shift): no extra forward"
EXCLUSION_TEXT = (f"{FULL_NAME} minus {TUNE_NAME} by (split, question_id) (SPEC R4.5: the 8,500 non-tuning "
                  "questions)")

COLUMNS: tuple[str, ...] = (
    "section", "model", "benchmark", "scope", "method", "compared_to", "metric", "scale", "status", "basis",
    "n_manifest", "n_rows", "n", "n_units", "value", "ci_lo", "ci_hi", "n_boot_undefined", "resampling",
    "reference_value", "diff", "diff_ci_lo", "diff_ci_hi", "diff_n_boot_undefined", "mcnemar_b", "mcnemar_c",
    "mcnemar_p", "control_target_yes_ratio", "control_achieved_yes_ratio", "control_delta", "threshold",
    "regression_flag", "machine", "reference_machine", "rows_path", "reference_rows_path", "note", "n_boot", "seed",
    "limit",
)


def rebalance_name(method: str) -> str:
    return f"rebalance_{method}"


def display(path: Path) -> str:
    return rq.display(path)


def joined(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


@dataclass(frozen=True)
class Settings:
    n_boot: int
    seed: int
    allow_small: bool
    limit: int | None


# --------------------------------------------------------------------------- inputs

def pope_selection(full: pd.DataFrame, tune: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """The R4.5 POPE questions: `full` minus the (split, question_id) keys of `tune`, manifest order; the first
    `limit` of them with a limit."""
    keep = ~pd.MultiIndex.from_frame(full[KEY].astype(str)).isin(pd.MultiIndex.from_frame(tune[KEY].astype(str)))
    sel = full[keep]
    return (sel.head(limit) if limit is not None else sel).reset_index(drop=True)


def machine_of(rows_path: Path) -> str | None:
    """The GPU name(s) of every run that wrote the rows (their .meta.json runs; else env / gpu); None if unknown."""
    meta_path = M.meta_path_for(rows_path)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    names = {str(r["gpu_name"]) for r in meta.get("runs") or [] if isinstance(r, dict) and r.get("gpu_name")}
    if not names:
        for v in ((meta.get("env") or {}).get("gpu_name"), (meta.get("gpu") or {}).get("name")):
            if v:
                names.add(str(v))
        if not names and str(meta.get("device", "")) == "cpu":
            names.add("cpu")
    return "; ".join(sorted(names)) or None


def same_machine(a: str | None, b: str | None) -> tuple[bool, str]:
    """(comparable, reason): both rows files ran on one and the same GPU type."""
    if a is None or b is None:
        return False, f"machine unknown (greedy {a or 'unknown'}, method {b or 'unknown'})"
    if ";" in a or ";" in b:
        return False, f"rows written on several machines (greedy {a}; method {b})"
    if a != b:
        return False, f"different machines: greedy on {a}, method on {b}"
    return True, f"same machine type: {a}"


def read_runtime(path: Path, condition: str | None) -> pd.DataFrame | None:
    """(split, question_id, runtime_s) of the condition's rows; None when the file or column is missing."""
    if not Path(path).is_file():
        return None
    try:
        df = pd.read_csv(path, usecols=lambda c: c in {*KEY, "condition", "runtime_s"}, dtype=str,
                         keep_default_na=False, low_memory=False)
    except (ValueError, OSError, pd.errors.ParserError):
        return None
    if "runtime_s" not in df.columns:
        return None
    if condition is not None and "condition" in df.columns:
        df = df[df["condition"] == condition]
    df = df.drop_duplicates(KEY, keep="last")
    return pd.DataFrame({"split": df["split"], "question_id": df["question_id"],
                         "runtime_s": pd.to_numeric(df["runtime_s"], errors="coerce")}).reset_index(drop=True)


@dataclass
class BenchSide:
    """One model x benchmark x method rows file on the benchmark's selection. frame: B.scoring_frame of the rows in
    manifest order, plus runtime_s and (yes/no) the yes-no logit gap."""

    model: str
    benchmark: str
    method: str
    path: Path
    n_manifest: int
    status: str = MISSING
    note: str = ""
    n_rows: int = 0
    frame: pd.DataFrame | None = None
    sha256: str | None = None
    machine: str | None = None
    model_id: str = ""
    units_cache: tuple[ab.Units, pd.DataFrame] | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.status in (COMPLETE, PARTIAL) and self.frame is not None


def bench_rows_path(results_root: Path, model: str, name: str, method: str) -> Path:
    return results_root / model / "bench" / B.output_dir_name(name, method) / "rows.csv"


def load_bench_side(results_root: Path, model: str, name: str, method: str, selected: pd.DataFrame) -> BenchSide:
    """The method's rows of one benchmark on the selection; problems set status and note, never raise."""
    path = bench_rows_path(results_root, model, name, method)
    side = BenchSide(model, name, method, path, len(selected))
    if not path.is_file():
        side.note = f"{display(path)} not found"
        return side
    side.sha256, side.machine = sha256_file(path), machine_of(path)
    try:
        df = read_results(path, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok)
    except (ValueError, OSError) as e:
        side.status, side.note = ERROR, f"unreadable rows: {e}"
        return side
    mine = df[df["method"] == method] if not df.empty else df
    used = B.rows_for_selection(mine, selected, method)
    notes = []
    if len(mine) > len(used):
        notes.append(f"{len(mine) - len(used)} {method} row(s) outside the manifest selection ignored")
    if len(df) > len(mine):
        notes.append(f"{len(df) - len(mine)} row(s) of other methods ignored")
    ids = sorted(set(used["model"])) if not used.empty else []
    side.model_id, side.n_rows, side.status = ";".join(ids), len(used), ab.status_of(len(used), len(selected))
    if side.status == PARTIAL:
        notes.append(f"{len(used)} of {len(selected)} manifest items have rows")
    side.note = joined(*notes)
    if len(ids) > 1:
        side.status, side.note = ERROR, joined(side.note, f"rows of several models: {ids}")
        return side
    if used.empty:
        return side
    try:
        frame = B.scoring_frame(used, selected)
    except ValueError as e:
        side.status, side.note = ERROR, joined(side.note, str(e))
        return side
    frame["runtime_s"] = pd.to_numeric(used["runtime_s"], errors="coerce").to_numpy()
    if B.BENCHMARKS[name].kind == B.YESNO:
        frame["gap"] = logit_gap(pd.to_numeric(used["yes_logit"], errors="coerce"),
                                 pd.to_numeric(used["no_logit"], errors="coerce"))
    order = selected[KEY].astype(str).reset_index(drop=True).reset_index().rename(columns={"index": "_pos"})
    frame = frame.merge(order, on=KEY, how="left").sort_values("_pos", kind="stable").drop(columns="_pos")
    side.frame = frame.reset_index(drop=True)
    return side


# --------------------------------------------------------------------------- statistics

def paired_unit_diffs(a: ab.Units, b: ab.Units, n_boot: int = stats.N_BOOT, seed: int = 0,
                      allow_small: bool = False) -> dict[str, dict[str, Any]]:
    """a minus b for each headline metric on the same units (same items, same order), with a 95% paired percentile
    bootstrap CI: every replicate draws one set of units (ab.unit_draws, within strata) and applies it to a and b.
    {metric: {value_a, value_b, diff, ci_lo, ci_hi, n_boot_undefined, n_units}}; replicates where either side's
    metric is undefined are left out."""
    n_boot = int(n_boot)
    if n_boot < 1 or (n_boot < stats.MIN_N_BOOT and not allow_small):
        raise ValueError(f"n_boot={n_boot} < {stats.MIN_N_BOOT} (SPEC H7); allowed only with --limit")
    if a.counts.shape != b.counts.shape or list(a.counts.columns) != list(b.counts.columns):
        raise ValueError("paired units differ in shape or columns")
    if (a.strata is None) != (b.strata is None) or (a.strata is not None and not np.array_equal(a.strata, b.strata)):
        raise ValueError("paired units have different strata")
    est_a, est_b = ab.point_estimates(a), ab.point_estimates(b)
    n = len(a.counts)
    if n == 0:
        return {m: {"value_a": math.nan, "value_b": math.nan, "diff": math.nan, "ci_lo": math.nan, "ci_hi": math.nan,
                    "n_boot_undefined": n_boot, "n_units": 0} for m in a.metrics}
    ca, cb = a.counts.to_numpy(dtype=float), b.counts.to_numpy(dtype=float)
    rng = np.random.default_rng(int(seed))
    ra, rb = np.empty((n_boot, ca.shape[1])), np.empty((n_boot, cb.shape[1]))
    for r in range(n_boot):
        idx = ab.unit_draws(n, a.strata, rng)
        ra[r], rb[r] = ca[idx].sum(axis=0), cb[idx].sum(axis=0)
    sums_a = {c: ra[:, j] for j, c in enumerate(a.counts.columns)}
    sums_b = {c: rb[:, j] for j, c in enumerate(b.counts.columns)}
    out: dict[str, dict[str, Any]] = {}
    for name, fn in a.metrics.items():
        d = np.asarray(fn(sums_a), dtype=float) - np.asarray(b.metrics[name](sums_b), dtype=float)
        fin = d[np.isfinite(d)]
        lo, hi = (float(v) for v in np.percentile(fin, stats.CI_PERCENTILES)) if len(fin) else (math.nan, math.nan)
        out[name] = {"value_a": est_a[name], "value_b": est_b[name], "diff": est_a[name] - est_b[name], "ci_lo": lo,
                     "ci_hi": hi, "n_boot_undefined": int(n_boot - len(fin)), "n_units": n}
    return out


def control_predictions(gap: Any, target: float) -> dict[str, Any]:
    """The R4.3 control: greedy's gap + delta, delta chosen so the yes ratio is `target` (vlmhall.rebalance)."""
    sh = shift_for_ratio(gap, float(target))
    return {"pred": predict_shifted(gap, sh["delta"]), "target": float(target), "achieved": sh["achieved"],
            "delta": sh["delta"], "k": sh["k"]}


def yes_ratio(pred: pd.Series) -> float:
    return float((pred.map(M.normalize_answer) == "yes").mean()) if len(pred) else math.nan


def item_correct(name: str, frame: pd.DataFrame) -> np.ndarray:
    """Per-item correctness on a yes/no benchmark, as its scorer counts it (MME: parse_pred_ans)."""
    parse = BM.mme_parse_pred if name == "mme_perception" else BM.yes_no_label
    return (frame["pred"].map(parse) == ab._gold(frame["answer"])).to_numpy(dtype=bool)


def mcnemar_items(name: str, fa: pd.DataFrame, fb: pd.DataFrame) -> dict[str, Any]:
    """McNemar on correctness of a vs b on the same items (b = right only under a, c = right only under b)."""
    if not (fa[KEY].astype(str).to_numpy() == fb[KEY].astype(str).to_numpy()).all():
        raise ValueError("McNemar needs the same items in the same order")
    ca, cb = item_correct(name, fa), item_correct(name, fb)
    mc = stats.mcnemar(int((ca & ~cb).sum()), int((~ca & cb).sum()))
    return {"mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "mcnemar_p": mc["p_exact"]}


def regression_flag(benchmark: str, diff: Any) -> str:
    """pass / fail of R4.6's bound on a raw delta (exact decimal of its shortest repr); n/a when missing."""
    try:
        f = float(diff)
    except (TypeError, ValueError):
        return NA
    if math.isnan(f):
        return NA
    bound = REGRESSION_BOUNDS[benchmark][1]
    return "pass" if abs(Decimal(repr(f))) <= bound else "fail"


# --------------------------------------------------------------------------- records

def record(**kw: Any) -> dict[str, Any]:
    return {**{c: "" for c in COLUMNS}, **kw}


def _pope_basis(scope: str, n: int, sel_name: str) -> str:
    unit = "questions resampled iid" if scope in rq.SPLITS else "item_key clusters resampled"
    return f"n={n} {scope} questions of {sel_name}; {unit}"


def pope_value_records(model: str, inp: rq.Input, sel_name: str, st: Settings) -> list[dict[str, Any]]:
    recs = []
    for scope in POPE_SCOPES:
        status = rq.own_status(inp, scope)
        n_rows, n_man = rq._n(rq.own_counts(inp), scope), rq._n(inp.universe, scope)
        common = {"section": VALUE, "model": model, "benchmark": POPE, "scope": scope, "method": inp.name,
                  "scale": FRACTION, "status": status, "n_manifest": n_man, "n_rows": n_rows, "n": n_rows,
                  "basis": f"own rows: {n_rows} of the {n_man} {scope} questions of {sel_name}",
                  "rows_path": display(inp.path), "note": inp.note}
        if status in (MISSING, ERROR):
            recs += [record(**common, metric=k) for k in POPE_METRICS]
            continue
        vals = rq.metric_values(inp.rows, scope)
        cis = rq.metric_cis(inp.rows, scope, n_boot=st.n_boot, seed=st.seed, allow_small=st.allow_small)
        for k in POPE_METRICS:
            lo, hi, und = cis[k]
            recs.append(record(**common, metric=k, value=vals[k], ci_lo=lo, ci_hi=hi, n_boot_undefined=und,
                               resampling=cis["resampling"]))
    return recs


def _diff_fields(diffs: Mapping[str, Any], k: str) -> dict[str, Any]:
    return {"diff": diffs[f"{k}_diff"], "diff_ci_lo": diffs[f"{k}_diff_ci_lo"], "diff_ci_hi": diffs[f"{k}_diff_ci_hi"],
            "resampling": diffs.get("resampling", ""), "mcnemar_b": diffs.get("mcnemar_b", ""),
            "mcnemar_c": diffs.get("mcnemar_c", ""), "mcnemar_p": diffs.get("mcnemar_p", "")}


def pope_paired_records(model: str, greedy: rq.Input, method: rq.Input, selection: pd.DataFrame, sel_name: str,
                        st: Settings) -> list[dict[str, Any]]:
    """vs greedy, the matched control (value, vs greedy) and method vs control, per scope, on the shared questions."""
    rb = rebalance_name(method.name)
    d = rq.paired_frame(selection, greedy, method)
    n_paired = rq.count_by_split(d)
    reasons = joined("" if greedy.status == "ok" else f"greedy input {greedy.status}: {greedy.note}",
                     "" if method.status == "ok" else f"{method.name} input {method.status}: {method.note}")
    recs = []
    for scope in POPE_SCOPES:
        status = rq.paired_status(greedy, method, n_paired, scope)
        n = rq._n(n_paired, scope)
        sub = rq.in_scope(d, scope)
        paths = {"rows_path": display(method.path), "reference_rows_path": display(greedy.path)}
        base = {"model": model, "benchmark": POPE, "scope": scope, "scale": FRACTION, "status": status, "n": n,
                "n_manifest": rq._n(method.universe, scope), "n_rows": rq._n(rq.own_counts(method), scope)}
        basis = f"paired on {_pope_basis(scope, n, sel_name)}"
        rb_basis = (f"greedy's yes-no logit gap + one constant for the {scope} scope, matched to {method.name}'s yes "
                    f"ratio on the same n={n} questions; {basis}")
        heads = [(VS_GREEDY, method.name, GREEDY, basis, paths),
                 (VALUE, rb, "", rb_basis, {"rows_path": display(greedy.path)}),
                 (VS_GREEDY, rb, GREEDY, rb_basis, {"rows_path": display(greedy.path),
                                                     "reference_rows_path": display(greedy.path)}),
                 (VS_REBALANCE, method.name, rb, rb_basis, paths)]
        if status in (MISSING, ERROR):
            note = joined(reasons, "needs greedy rows (with yes/no logits) and method rows on shared questions")
            for section, name, ref, b, p in heads:
                recs += [record(**base, **p, section=section, method=name, compared_to=ref, metric=k, basis=b,
                                note=note) for k in POPE_METRICS]
            continue
        g, v = rq.metric_values(sub, scope, "pred"), rq.metric_values(sub, scope, "pred_m")
        diffs = rq.scope_diffs(sub, scope, st.n_boot, st.seed, st.allow_small)
        ctrl = control_predictions(sub["gap"].to_numpy(), float(sub["pred_m"].mean()))
        rbf = sub.assign(pred_rb=ctrl["pred"])
        r = rq.metric_values(rbf, scope, "pred_rb")
        rcis = rq.metric_cis(rbf, scope, "pred_rb", n_boot=st.n_boot, seed=st.seed, allow_small=st.allow_small)
        rb_vs_g = rq.scope_diffs(rbf.assign(pred_m=rbf["pred_rb"]), scope, st.n_boot, st.seed, st.allow_small)
        m_vs_rb = rq.scope_diffs(rbf.assign(pred=rbf["pred_rb"]), scope, st.n_boot, st.seed, st.allow_small)
        cfields = {"control_target_yes_ratio": ctrl["target"], "control_achieved_yes_ratio": ctrl["achieved"],
                   "control_delta": ctrl["delta"]}
        note = joined(greedy.note, method.note)
        for k in POPE_METRICS:
            recs.append(record(**base, **paths, section=VS_GREEDY, method=method.name, compared_to=GREEDY, metric=k,
                               basis=basis, value=v[k], reference_value=g[k], **_diff_fields(diffs, k), note=note))
            lo, hi, und = rcis[k]
            recs.append(record(**base, section=VALUE, method=rb, metric=k, basis=rb_basis, value=r[k], ci_lo=lo,
                               ci_hi=hi, n_boot_undefined=und, resampling=rcis["resampling"], **cfields,
                               rows_path=display(greedy.path), note=note))
            recs.append(record(**base, section=VS_GREEDY, method=rb, compared_to=GREEDY, metric=k, basis=rb_basis,
                               value=r[k], reference_value=g[k], **_diff_fields(rb_vs_g, k), **cfields,
                               rows_path=display(greedy.path), reference_rows_path=display(greedy.path), note=note))
            recs.append(record(**base, **paths, section=VS_REBALANCE, method=method.name, compared_to=rb, metric=k,
                               basis=rb_basis, value=v[k], reference_value=r[k], **_diff_fields(m_vs_rb, k),
                               **cfields, note=note))
    return recs


def latency_record(model: str, benchmark: str, scope: str, method: str, g_rt: pd.DataFrame | None,
                   m_rt: pd.DataFrame | None, keys: pd.DataFrame, g_path: Path, m_path: Path,
                   g_machine: str | None, m_machine: str | None, status: str, st: Settings) -> dict[str, Any]:
    """Added seconds per item (method minus greedy) on `keys`, paired bootstrap CI; same machine type only."""
    base = record(section=LATENCY, model=model, benchmark=benchmark, scope=scope, method=method, compared_to=GREEDY,
                  metric="s_per_item", scale=SECONDS, machine=m_machine or "", reference_machine=g_machine or "",
                  rows_path=display(m_path), reference_rows_path=display(g_path), resampling="iid:item")
    if status in (MISSING, ERROR) or keys.empty:
        return {**base, "status": MISSING if status != ERROR else ERROR, "n": 0,
                "note": "no items with both a greedy and a method row"}
    if g_rt is None or m_rt is None:
        return {**base, "status": MISSING, "note": "runtime_s missing from a rows file"}
    d = keys[KEY].astype(str).merge(g_rt, on=KEY, how="inner").merge(m_rt, on=KEY, how="inner",
                                                                       suffixes=("_g", "_m"))
    d = d[np.isfinite(d["runtime_s_g"]) & np.isfinite(d["runtime_s_m"])]
    n = len(d)
    if n == 0:
        return {**base, "status": MISSING, "n": 0, "note": "no finite runtime_s on the shared items"}
    ok, why = same_machine(g_machine, m_machine)
    rec = {**base, "status": status, "n": n, "value": float(d["runtime_s_m"].mean()),
           "reference_value": float(d["runtime_s_g"].mean()),
           "basis": f"mean runtime_s per item on the same n={n} items; {why}"}
    if not ok:
        return {**rec, "status": NA, "note": f"added latency not computed: {why} (same machine only, R4.5)"}
    res = stats.paired_bootstrap_diff(d["runtime_s_m"].to_numpy(), d["runtime_s_g"].to_numpy(), n_boot=st.n_boot,
                                      seed=st.seed, allow_small=st.allow_small)
    return {**rec, "diff": res["diff"], "diff_ci_lo": res["ci95"][0], "diff_ci_hi": res["ci95"][1]}


def pope_records(model: str, results_root: Path, selection: pd.DataFrame, sel_name: str, st: Settings
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(table rows, inputs) of POPE for one model."""
    gpath = results_root / model / GREEDY_POPE_ROWS.get(model, "rq1/rows.csv")
    greedy = rq.load_input(GREEDY, gpath, GREEDY_CONDITION, selection, need_gap=True)
    rq.set_universe(greedy, selection, None, sel_name)
    methods = {}
    for m in METHODS:
        methods[m] = rq.load_input(m, results_root / model / "rq4" / m / "rows.csv", m, selection, need_gap=False)
        rq.set_universe(methods[m], selection, None, sel_name)
    for inp in (greedy, *methods.values()):
        inp.note = inp.note.replace(inp.path.as_posix(), display(inp.path))
    recs = pope_value_records(model, greedy, sel_name, st)
    g_rt, g_machine = read_runtime(gpath, GREEDY_CONDITION), machine_of(gpath)
    for m, inp in methods.items():
        recs += pope_value_records(model, inp, sel_name, st)
        recs += pope_paired_records(model, greedy, inp, selection, sel_name, st)
        d = rq.paired_frame(selection, greedy, inp)
        status = rq.paired_status(greedy, inp, rq.count_by_split(d), rq.POOLED)
        recs.append(latency_record(model, POPE, rq.POOLED, m, g_rt, read_runtime(inp.path, m), d[KEY], gpath,
                                   inp.path, g_machine, machine_of(inp.path), status, st))
        recs.append(record(section=LATENCY, model=model, benchmark=POPE, scope=rq.POOLED, method=rebalance_name(m),
                           compared_to=GREEDY, metric="s_per_item", scale=SECONDS, status=NA, note=LATENCY_NOTE))
    inputs = []
    for inp in (greedy, *methods.values()):
        inputs.append({"model": model, "benchmark": POPE, "method": inp.name, "condition": inp.condition,
                       "path": display(inp.path), "status": inp.status if inp.status != "ok" else
                       rq.own_status(inp, rq.POOLED), "n_rows": len(inp.rows), "n_manifest": len(selection),
                       "n_condition_rows": inp.n_condition, "sha256": inp.sha256, "machine": machine_of(inp.path),
                       "note": inp.note})
    return recs, inputs


def _bench_base(side: BenchSide, name: str, n: int) -> dict[str, Any]:
    return {"model": side.model, "benchmark": name, "scope": ALL, "scale": ab.SCALE[name], "n": n,
            "n_manifest": side.n_manifest, "n_rows": side.n_rows}


def side_units(side: BenchSide, selected: pd.DataFrame, resources: B.ScoringResources
               ) -> tuple[ab.Units, pd.DataFrame]:
    """The side's units on all of its rows (cached), checked against bench_metrics' headline on the same frame."""
    if side.units_cache is None:
        assert side.frame is not None
        units, scored, check = ab.build_units(side.benchmark, side.frame, selected, resources)
        if check is not None:
            est = ab.point_estimates(units)
            if not all(ab.same_value(est[m], check.get(m)) for m in ab.HEADLINE[side.benchmark]):
                raise ValueError(f"per-unit estimate {est} != bench_metrics {check}")
        side.units_cache = (units, scored)
    return side.units_cache


def units_on(side: BenchSide, frame: pd.DataFrame, selected: pd.DataFrame, resources: B.ScoringResources
             ) -> tuple[ab.Units, pd.DataFrame]:
    """Units of `frame` (a subset of the side's frame, or a re-predicted copy of it). Per-item NLP scorers reuse the
    side's cached counts (row i of the counts = item i of the scored frame); the others are rebuilt."""
    name = side.benchmark
    if name in CACHED_UNITS:
        units, scored = side_units(side, selected, resources)
        pos = pd.MultiIndex.from_frame(scored[KEY].astype(str)).get_indexer(
            pd.MultiIndex.from_frame(frame[KEY].astype(str)))
        if (pos < 0).any():
            raise ValueError("items outside the side's scored rows")
        sub = ab.Units(units.counts.iloc[pos].reset_index(drop=True), units.metrics, units.resampling,
                       None if units.strata is None else units.strata[pos])
        return sub, scored.iloc[pos].reset_index(drop=True)
    units, scored, _ = ab.build_units(name, frame, selected, resources)
    return units, scored


def bench_value_records(side: BenchSide, selected: pd.DataFrame, resources: B.ScoringResources, st: Settings
                        ) -> list[dict[str, Any]]:
    name = side.benchmark
    common = {"section": VALUE, "method": side.method, "status": side.status, "rows_path": display(side.path),
              "resampling": ab.RESAMPLING[name], "machine": side.machine or ""}
    if not side.ok:
        return [record(**_bench_base(side, name, 0), **common, metric=m, note=side.note) for m in ab.HEADLINE[name]]
    try:
        units, scored = side_units(side, selected, resources)
    except (BM.NLPUnavailable, ImportError, OSError, ValueError, RuntimeError, KeyError) as e:
        note = joined(side.note, f"not scored ({type(e).__name__}: {e})")
        return [record(**_bench_base(side, name, 0), **{**common, "status": ERROR}, metric=m, note=note)
                for m in ab.HEADLINE[name]]
    res = ab.bootstrap_units(units, n_boot=st.n_boot, seed=st.seed, allow_small=st.allow_small)
    n = len(scored)
    left = f"{side.n_rows - n} row(s) of images with a question missing left out (acc+ is per image)" if (
        n < side.n_rows) else ""
    basis = f"own rows: {n} of {side.n_manifest} items scored; {len(units.counts)} units ({ab.RESAMPLING[name]})"
    return [record(**_bench_base(side, name, n), **common, metric=m, basis=basis, n_units=res[m]["n_units"],
                   value=res[m]["estimate"], ci_lo=res[m]["ci_lo"], ci_hi=res[m]["ci_hi"],
                   n_boot_undefined=res[m]["n_boot_undefined"], note=joined(side.note, left))
            for m in ab.HEADLINE[name]]


def shared_frames(a: BenchSide, b: BenchSide) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two sides' frames on the items both have, in manifest order (a's frame order)."""
    if not (a.ok and b.ok):
        empty = pd.DataFrame(columns=KEY)
        return empty, empty
    assert a.frame is not None and b.frame is not None
    ka = pd.MultiIndex.from_frame(a.frame[KEY].astype(str))
    kb = pd.MultiIndex.from_frame(b.frame[KEY].astype(str))
    fa = a.frame[ka.isin(kb)].reset_index(drop=True)
    pos = kb.get_indexer(pd.MultiIndex.from_frame(fa[KEY].astype(str)))
    return fa, b.frame.iloc[pos].reset_index(drop=True)


def pair_status(a: BenchSide, b: BenchSide, n_shared: int) -> str:
    if ERROR in (a.status, b.status):
        return ERROR
    if n_shared == 0:
        return MISSING
    return COMPLETE if a.status == b.status == COMPLETE else PARTIAL


def _unit_diff_fields(res: Mapping[str, Any], name: str) -> dict[str, Any]:
    return {"value": res["value_a"], "reference_value": res["value_b"], "diff": res["diff"], "diff_ci_lo": res["ci_lo"],
            "diff_ci_hi": res["ci_hi"], "diff_n_boot_undefined": res["n_boot_undefined"], "n_units": res["n_units"],
            "resampling": ab.RESAMPLING[name]}


def bench_paired_records(greedy: BenchSide, side: BenchSide, selected: pd.DataFrame, resources: B.ScoringResources,
                         st: Settings) -> list[dict[str, Any]]:
    """vs greedy, the matched control (yes/no benchmarks; n/a rows on generative ones), method vs control and the
    latency row of one method on one benchmark."""
    name, method, rb = side.benchmark, side.method, rebalance_name(side.method)
    yesno = name in YESNO_BENCHMARKS
    fm, fg = shared_frames(side, greedy)
    status = pair_status(side, greedy, len(fm))
    metrics = ab.HEADLINE[name]
    paths = {"rows_path": display(side.path), "reference_rows_path": display(greedy.path)}
    g_paths = {"rows_path": display(greedy.path), "reference_rows_path": display(greedy.path)}
    base = {**_bench_base(side, name, len(fm)), "status": status}
    basis = f"paired on the same n={len(fm)} items ({ab.RESAMPLING[name]} units resampled, the same draws for both)"
    rb_basis = (f"greedy's yes-no logit gap + one constant, matched to {method}'s yes ratio on the same n={len(fm)} "
                f"items; {basis}")
    reasons = joined("" if greedy.ok else f"greedy input {greedy.status}: {greedy.note}",
                     "" if side.ok else f"{method} input {side.status}: {side.note}")
    recs: list[dict[str, Any]] = []
    if not yesno:
        for section, nm, ref in ((VALUE, rb, ""), (VS_GREEDY, rb, GREEDY), (VS_REBALANCE, method, rb)):
            recs += [record(**{**base, "status": NA}, section=section, method=nm, compared_to=ref, metric=m,
                            note=REBALANCE_NA) for m in metrics]
    heads = [(VS_GREEDY, method, GREEDY, basis, paths)]
    if yesno:
        heads += [(VALUE, rb, "", rb_basis, {"rows_path": display(greedy.path)}),
                  (VS_GREEDY, rb, GREEDY, rb_basis, g_paths), (VS_REBALANCE, method, rb, rb_basis, paths)]

    def fill(note: str, st_: str) -> list[dict[str, Any]]:
        return [record(**{**base, "status": st_}, **p, section=section, method=nm, compared_to=ref, metric=m,
                       basis=b, note=note) for section, nm, ref, b, p in heads for m in metrics]

    latency = [latency_record(side.model, name, ALL, method, None if fg.empty else fg[[*KEY, "runtime_s"]],
                              None if fm.empty else fm[[*KEY, "runtime_s"]], fm if not fm.empty else
                              pd.DataFrame(columns=KEY), greedy.path, side.path, greedy.machine, side.machine,
                              status, st),
               record(section=LATENCY, model=side.model, benchmark=name, scope=ALL, method=rb, compared_to=GREEDY,
                      metric="s_per_item", scale=SECONDS, status=NA, note=LATENCY_NOTE if yesno else REBALANCE_NA)]
    if status in (MISSING, ERROR):
        return [*recs, *fill(joined(reasons, "needs greedy and method rows on shared items"), status), *latency]
    try:
        um, sm = units_on(side, fm, selected, resources)
        ug, sg = units_on(greedy, fg, selected, resources)
        vs_g = paired_unit_diffs(um, ug, st.n_boot, st.seed, st.allow_small)
        mc = mcnemar_items(name, sm, sg) if yesno else {}
        note = joined(greedy.note, side.note, "" if yesno else "McNemar on yes/no items only")
        for m in metrics:
            recs.append(record(**base, **paths, section=VS_GREEDY, method=method, compared_to=GREEDY, metric=m,
                               basis=basis, **_unit_diff_fields(vs_g[m], name), **mc, note=note))
        if yesno:
            recs += bench_control_records(fg, fm, um, sm, ug, sg, base, rb_basis, greedy, side, selected, resources,
                                          st, note)
    except (BM.NLPUnavailable, ImportError, OSError, ValueError, RuntimeError, KeyError) as e:
        keep = [r for r in recs if r["status"] == NA]
        return [*keep, *fill(f"not scored ({type(e).__name__}: {e})", ERROR), *latency]
    return [*recs, *latency]


def bench_control_records(fg: pd.DataFrame, fm: pd.DataFrame, um: ab.Units, sm: pd.DataFrame, ug: ab.Units,
                          sg: pd.DataFrame, base: Mapping[str, Any], rb_basis: str, greedy: BenchSide,
                          side: BenchSide, selected: pd.DataFrame, resources: B.ScoringResources, st: Settings,
                          note: str) -> list[dict[str, Any]]:
    """The matched control on a yes/no benchmark: its values, control minus greedy and method minus control."""
    name, method, rb = side.benchmark, side.method, rebalance_name(side.method)
    metrics = ab.HEADLINE[name]
    gpred = fg["pred"].map(M.normalize_answer).to_numpy() == "yes"
    gap = fg["gap"].to_numpy(dtype=float)
    problem = ""
    if not np.isfinite(gap).all():
        problem = f"{int((~np.isfinite(gap)).sum())} greedy rows without a finite yes-no logit gap"
    elif not (gpred == (gap > 0)).all():
        problem = "greedy pred_answer disagrees with yes_logit > no_logit"
    g_paths = {"rows_path": display(greedy.path), "reference_rows_path": display(greedy.path)}
    paths = {"rows_path": display(side.path), "reference_rows_path": display(greedy.path)}
    heads = ((VALUE, rb, "", {"rows_path": display(greedy.path)}), (VS_GREEDY, rb, GREEDY, g_paths),
             (VS_REBALANCE, method, rb, paths))
    if problem:
        return [record(**{**base, "status": ERROR}, **p, section=s, method=nm, compared_to=ref, metric=m,
                       basis=rb_basis, note=problem) for s, nm, ref, p in heads for m in metrics]
    ctrl = control_predictions(gap, yes_ratio(fm["pred"]))
    frb = fg.assign(pred=np.where(ctrl["pred"], "yes", "no"))
    urb, srb = units_on(greedy, frb, selected, resources)
    alone = ab.bootstrap_units(urb, n_boot=st.n_boot, seed=st.seed, allow_small=st.allow_small)
    rb_vs_g = paired_unit_diffs(urb, ug, st.n_boot, st.seed, st.allow_small)
    m_vs_rb = paired_unit_diffs(um, urb, st.n_boot, st.seed, st.allow_small)
    mc_rb_g, mc_m_rb = mcnemar_items(name, srb, sg), mcnemar_items(name, sm, srb)
    cfields = {"control_target_yes_ratio": ctrl["target"], "control_achieved_yes_ratio": ctrl["achieved"],
               "control_delta": ctrl["delta"]}
    recs = []
    for m in metrics:
        a = alone[m]
        recs.append(record(**base, section=VALUE, method=rb, metric=m, basis=rb_basis, value=a["estimate"],
                           ci_lo=a["ci_lo"], ci_hi=a["ci_hi"], n_boot_undefined=a["n_boot_undefined"],
                           n_units=a["n_units"], resampling=ab.RESAMPLING[name], **cfields,
                           rows_path=display(greedy.path), note=note))
        recs.append(record(**base, **g_paths, section=VS_GREEDY, method=rb, compared_to=GREEDY, metric=m,
                           basis=rb_basis, **_unit_diff_fields(rb_vs_g[m], name), **mc_rb_g, **cfields, note=note))
        recs.append(record(**base, **paths, section=VS_REBALANCE, method=method, compared_to=rb, metric=m,
                           basis=rb_basis, **_unit_diff_fields(m_vs_rb[m], name), **mc_m_rb, **cfields, note=note))
    return recs


def bench_records(model: str, results_root: Path, name: str, selected: pd.DataFrame,
                  resources: B.ScoringResources, st: Settings) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(table rows, inputs) of one benchmark for one model."""
    greedy = load_bench_side(results_root, model, name, GREEDY, selected)
    sides = [load_bench_side(results_root, model, name, m, selected) for m in METHODS]
    recs = bench_value_records(greedy, selected, resources, st)
    for side in sides:
        recs += bench_value_records(side, selected, resources, st)
        recs += bench_paired_records(greedy, side, selected, resources, st)
    inputs = [{"model": model, "benchmark": name, "method": s.method, "condition": "", "path": display(s.path),
               "status": s.status, "n_rows": s.n_rows, "n_manifest": s.n_manifest, "sha256": s.sha256,
               "machine": s.machine, "model_id": s.model_id, "note": s.note} for s in (greedy, *sides)]
    return recs, inputs


def regression_records(recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """R4.6: each vs_greedy delta on MME perception_total and VQAv2 accuracy against its bound."""
    out = []
    for r in recs:
        if r["section"] != VS_GREEDY or r["benchmark"] not in REGRESSION_BOUNDS:
            continue
        metric, bound, text = REGRESSION_BOUNDS[r["benchmark"]]
        if r["metric"] != metric:
            continue
        flag = NA if r["status"] in (MISSING, ERROR, NA) else regression_flag(r["benchmark"], r["diff"])
        out.append({**r, "section": REGRESSION, "threshold": format(bound, "f"), "regression_flag": flag,
                    "note": joined(text, str(r["note"]))})
    return out


# --------------------------------------------------------------------------- markdown

def fmt(x: Any, scale: str, signed: bool = False) -> str:
    """Display only: fractions x 100 with 2 decimals, MME points 1 decimal, seconds 4 decimals."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v):
        return "nan"
    if scale == FRACTION:
        v, spec = 100 * v, ".2f"
    else:
        spec = ".1f" if scale == POINTS else ".4f"
    return format(v, ("+" if signed else "") + spec)


def _p(x: Any) -> str:
    try:
        return f"{float(x):.3g}"
    except (TypeError, ValueError):
        return "-"


def _value_cell(r: Mapping[str, Any]) -> str:
    if r["status"] == NA:
        return "N/A (yes/no only)"
    if r["value"] in ("", None):
        return str(r["status"])
    of = "" if str(r["n"]) == str(r["n_manifest"]) else f" of {r['n_manifest']}"
    tag = f"n={r['n']}{of}" + ("" if r["status"] == COMPLETE else f", {r['status']}")
    return f"{fmt(r['value'], r['scale'])} [{fmt(r['ci_lo'], r['scale'])}, {fmt(r['ci_hi'], r['scale'])}] ({tag})"


def _diff_cell(r: Mapping[str, Any]) -> str:
    if r["diff"] in ("", None):
        return "-"
    return (f"{fmt(r['diff'], r['scale'], True)} [{fmt(r['diff_ci_lo'], r['scale'], True)}, "
            f"{fmt(r['diff_ci_hi'], r['scale'], True)}]")


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def markdown(table: pd.DataFrame, inputs: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> str:
    sel = meta["pope_selection"]
    methods = [GREEDY, *METHODS, *[rebalance_name(m) for m in METHODS]]
    L = [f"# R4.5 / R4.6 full evaluation: {', '.join(meta['models'])}", "",
         f"Generated by `{SCRIPT}` at {meta['generated_utc']} (limit {meta['limit']}). Fractions shown x 100 with 2 "
         "decimals, MME perception in points (max 2000), latency in seconds; display rounded only (`rq4_full.csv` "
         f"has the unrounded values). 95% bootstrap CIs, {meta['n_boot']} replicates, seed {meta['seed']}.", "",
         f"POPE: {EXCLUSION_TEXT}: n={sel['n']} ({', '.join(f'{s} {n}' for s, n in sel['by_split'].items())}). "
         "Splits resample questions iid, pooled resamples item_keys. Benchmarks: analyze_bench's headline metrics "
         "and units.", "",
         "Methods: greedy (logit argmax / greedy generation), vcd and pai (official settings; yes/no items scored "
         "from the method's yes/no logits at the first answer position), rebalance_vcd / rebalance_pai = the R4.3 "
         "control: greedy's yes-no logit gap shifted by one constant so its yes ratio equals that method's on the "
         "same items (no image information). " + REBALANCE_NA + " (chair_500, amber_gen, vqav2_1000).", ""]
    L += ["## Inputs", "", "| model | benchmark | method | rows file | status | rows / manifest | machine | note |",
          "|---|---|---|---|---|---|---|---|"]
    for i in inputs:
        L.append(f"| {i['model']} | {i['benchmark']} | {i['method']} | `{i['path']}` | {i['status']} | "
                 f"{i['n_rows']}/{i['n_manifest']} | {i.get('machine') or '-'} | {_md(i.get('note', ''))} |")
    for model in meta["models"]:
        t = table[table["model"] == model]
        val = t[t["section"] == VALUE]
        L += ["", f"## {model}: values", "",
              "Cell: value [95% CI] (n items, of the manifest selection when fewer; status if not complete).", "",
              "| benchmark | scope | metric | " + " | ".join(methods) + " |", "|---|---|---|" + "---|" * len(methods)]
        for (bench, scope, metric), g in val.groupby(["benchmark", "scope", "metric"], sort=False):
            by = {r["method"]: r for r in g.to_dict("records")}
            cells = [_value_cell(by[m]) if m in by else "-" for m in methods]
            L.append(f"| {bench} | {scope} | {metric} | " + " | ".join(cells) + " |")
        for section, title, ref_label in ((VS_GREEDY, "paired vs greedy (R4.6)", "greedy"),
                                          (VS_REBALANCE, "vs the matched rebalancing control (R4.3, R4.6)",
                                           "control")):
            s = t[t["section"] == section]
            L += ["", f"## {model}: {title}", "",
                  "diff = method - reference on the same items, 95% paired bootstrap CI; McNemar exact p on "
                  "correctness (b = right only under the method, c = right only under the reference; yes/no items "
                  "only).", "",
                  f"| benchmark | scope | metric | method | status | n | method value | {ref_label} | diff [95% CI] | "
                  "McNemar b/c p | basis |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in s.to_dict("records"):
                if r["status"] == NA:
                    L.append(f"| {r['benchmark']} | {r['scope']} | {r['metric']} | {r['method']} | n/a | - | - | - | "
                             f"- | - | {_md(r['note'])} |")
                    continue
                mc = (f"{r['mcnemar_b']}/{r['mcnemar_c']} {_p(r['mcnemar_p'])}" if r["mcnemar_p"] not in ("", None)
                      else "-")
                why = r["note"] if r["status"] in (MISSING, ERROR) and r["note"] else r["basis"]
                L.append(f"| {r['benchmark']} | {r['scope']} | {r['metric']} | {r['method']} | {r['status']} | "
                         f"{r['n']} | {fmt(r['value'], r['scale'])} | {fmt(r['reference_value'], r['scale'])} | "
                         f"{_diff_cell(r)} | {mc} | {_md(why)} |")
    reg = table[table["section"] == REGRESSION]
    L += ["", "## Regression check (R4.6)", "",
          "Raw deltas vs greedy on the same items. Bounds: VQAv2 |delta| <= 1 accuracy point; MME perception "
          "|delta| <= 20 points (TASKS P4-4 reading of '1 point': 1 percentage point of the 2000 max; the user may "
          "choose another). Flag on the point estimate.", "",
          "| model | benchmark | method | status | n | delta [95% CI] | bound | flag |",
          "|---|---|---|---|---|---|---|---|"]
    for r in reg.to_dict("records"):
        L.append(f"| {r['model']} | {r['benchmark']} | {r['method']} | {r['status']} | {r['n'] or '-'} | "
                 f"{_diff_cell(r)} | {_md(REGRESSION_BOUNDS[r['benchmark']][2])} | **{r['regression_flag']}** |")
    lat = table[table["section"] == LATENCY]
    L += ["", "## Added latency per item (R4.5)", "",
          "Mean runtime_s per item on the items both rows files have; added = method - greedy (paired bootstrap CI), "
          "only when both ran on the same GPU type (rows .meta.json runs).", "",
          "| model | benchmark | method | status | n | machine | greedy s/item | method s/item | added [95% CI] "
          "| note |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in lat.to_dict("records"):
        L.append(f"| {r['model']} | {r['benchmark']} | {r['method']} | {r['status']} | {r['n'] or '-'} | "
                 f"{r['machine'] or '-'} | {fmt(r['reference_value'], SECONDS)} | {fmt(r['value'], SECONDS)} | "
                 f"{_diff_cell(r)} | {_md(r['note'])} |")
    ex = meta["pope_selection"]["rq4_exclusion_rule_by_item_key"]
    L += ["", "## Notes", "",
          f"- POPE selection: {EXCLUSION_TEXT}. vlmhall.manifests.RQ4_EXCLUSION_RULE (item_key, stricter: "
          f"{ex['n_remaining_full_rows']} questions remain) is not applied; no Phase 4 setting was tuned on "
          f"{TUNE_NAME} (R4.4 dropped under R4.7).",
          "- Missing and partial inputs stay in every table (I5); a partial comparison uses the items both inputs "
          "have and says so in its n and basis.",
          f"- H9 recheck: `{meta['h9']['outputs']['md']}`.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- H9 recheck

def h9_recheck(models: Sequence[str], results_root: Path, manifest_dir: Path, published_path: Path,
               readme_path: Path, out_dir: Path, st: Settings, cmd: Sequence[str], started: str,
               git: Mapping[str, Any]) -> dict[str, Any]:
    """baseline_table's H9 table on each model's greedy POPE rows (their own manifest), in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: p for k, p in bt.output_paths(out_dir).items() if k != "log"}
    info: dict[str, Any] = {"outputs": {k: display(p) for k, p in paths.items()}, "bases": []}
    if not published_path.is_file():
        log.error("H9: published values %s not found; recheck skipped", display(published_path))
        return {**info, "status": MISSING}
    published = bt.load_published(published_path)
    bases = []
    for m in models:
        rows_path = results_root / m / GREEDY_POPE_ROWS.get(m, "rq1/rows.csv")
        mpath, found_by = rq.greedy_reference(rows_path, None, manifest_dir / f"{FULL_NAME}.csv")
        try:
            base = bt.baseline_from_rows(m, rows_path, mpath, condition=GREEDY_CONDITION, n_boot=st.n_boot,
                                         seed=st.seed, limit=st.limit, manifests_dir=manifest_dir)
        except bt.BaselineInputError as e:
            log.warning("H9 %s: %s", m, e)
            base = bt.OurBaseline(model=m, manifest=mpath.stem, status=bt.PENDING,
                                  checkpoint=bt.OUR_CHECKPOINTS.get(m, ""), files={"rows": display(rows_path)},
                                  notes=[f"not compared: {e}"], source=bt.ROWS_SOURCE)
        base.notes.append(f"manifest {display(mpath)} ({found_by})")
        bases.append(base)
        info["bases"].append({"model": m, "rows": display(rows_path), "manifest": display(mpath), "found_by": found_by,
                              "status": base.status})
    rows = bt.build_rows(published, bases)
    counts = bt.write_outputs(paths, published, bases, rows, published_path=published_path, readme_path=readme_path,
                              cmd=cmd, started=started, git=git, limit=None, models=models, script=SCRIPT,
                              extra_meta={"table_logic": "scripts/baseline_table.py (baseline_from_rows, "
                                                         "build_rows, render_markdown)",
                                          "question_limit": st.limit})
    return {**info, "status": "ok", "counts": counts}


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", dest="models", action="append", required=True, help="model name (repeatable)")
    p.add_argument("--results", type=Path, default=PROJECT_ROOT / "results", help="results root (read only)")
    p.add_argument("--manifest-dir", type=Path, default=M.MANIFEST_DIR)
    p.add_argument("--published", type=Path, default=PROJECT_ROOT / "external" / "published_pope.csv")
    p.add_argument("--readme", type=Path, default=PROJECT_ROOT / "external" / "README.md")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--h9-out", type=Path, default=None,
                   help="H9 recheck folder (default results/baselines_phase4, or <out>/baselines_phase4)")
    p.add_argument("--data-cache", type=Path, default=None, help="scorer data cache (default: vlmhall.data's)")
    p.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K questions of every selection")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.n_boot < stats.MIN_N_BOOT and a.limit is None:
        p.error(f"--n-boot below {stats.MIN_N_BOOT} needs --limit (SPEC H7)")
    if len(set(a.models)) != len(a.models):
        p.error(f"duplicate --model in {a.models}")
    if a.h9_out is None:
        a.h9_out = DEFAULT_H9_OUT if a.out.resolve() == DEFAULT_OUT.resolve() else a.out / "baselines_phase4"
    return a


def main(argv: Sequence[str] | None = None, *, scoring: B.ScoringResources | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    setup_logging(a.out / "analyze_rq4_full.log")
    cmd = [SCRIPT, *argv]
    log.info("command: %s", shlex.join(cmd))
    st = Settings(a.n_boot, a.seed, a.limit is not None, a.limit)
    resources = scoring if scoring is not None else B.ScoringResources(cache=a.data_cache)
    full_path, tune_path = a.manifest_dir / f"{FULL_NAME}.csv", a.manifest_dir / f"{TUNE_NAME}.csv"
    full, tune = M.load_manifest(full_path), M.load_manifest(tune_path)
    selection = pope_selection(full, tune, a.limit)
    sel_name = f"{FULL_NAME} minus {TUNE_NAME}" + (f" (first {a.limit})" if a.limit is not None else "")
    pope_info = {"definition": EXCLUSION_TEXT, "n": len(selection), "by_split": rq.count_by_split(selection),
                 "n_full": len(full), "n_tune": len(tune),
                 "n_tune_in_full": int(len(full) - len(pope_selection(full, tune))),
                 "rq4_exclusion_rule_by_item_key": M.rq4_exclusion_counts(full, tune)}
    log.info("POPE selection: %s: %d questions %s", sel_name, len(selection), pope_info["by_split"])
    manifests = {FULL_NAME: {"path": display(full_path), "sha256": sha256_file(full_path), "n_rows": len(full)},
                 TUNE_NAME: {"path": display(tune_path), "sha256": sha256_file(tune_path), "n_rows": len(tune)}}
    selections = {}
    for name in BENCHMARKS:
        mpath = M.manifest_path(name, a.manifest_dir)
        whole = M.load_manifest(mpath)
        selections[name] = B.select_rows(whole, a.limit)
        manifests[name] = {"path": display(mpath), "sha256": sha256_file(mpath), "n_rows": len(whole),
                           "n_selected": len(selections[name])}
    recs: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for model in a.models:
        r, i = pope_records(model, a.results, selection, sel_name, st)
        recs += r
        inputs += i
        for name in BENCHMARKS:
            r, i = bench_records(model, a.results, name, selections[name], resources, st)
            recs += r
            inputs += i
        for i in (x for x in inputs if x["model"] == model):
            log.info("%-8s %-15s %-6s %-8s %s/%s %s", model, i["benchmark"], i["method"], i["status"], i["n_rows"],
                     i["n_manifest"], i["note"])
    recs += regression_records(recs)
    order = {s: k for k, s in enumerate(SECTIONS)}
    recs = sorted(recs, key=lambda r: order[r["section"]])  # stable: model, benchmark order kept within a section
    table = pd.DataFrame([{**r, "n_boot": a.n_boot, "seed": a.seed, "limit": a.limit} for r in recs],
                         columns=list(COLUMNS))
    for r in table[table["section"].isin([VS_GREEDY, VS_REBALANCE]) & table["metric"].isin(["accuracy", "f1"])
                   & (table["diff"].astype(str) != "")].to_dict("records"):
        log.info("%s %s %s %s %s - %s (%s): %+.4f [%+.4f, %+.4f]", r["model"], r["benchmark"], r["scope"],
                 r["metric"], r["method"], r["compared_to"], r["basis"].split(";")[0], r["diff"], r["diff_ci_lo"],
                 r["diff_ci_hi"])
    h9 = h9_recheck(a.models, a.results, a.manifest_dir, a.published, a.readme, a.h9_out, st, cmd, started, git)
    csv_path, md_path = a.out / f"{STEM}.csv", a.out / f"{STEM}.md"
    table.to_csv(csv_path, index=False, lineterminator="\n")
    meta = {"script": SCRIPT, "generated_utc": utc_now(), "models": list(a.models), "methods": list(METHODS),
            "device": "cpu (analysis only; no model loaded)", "dtype": None, "limit": a.limit, "n_boot": a.n_boot,
            "seed": a.seed, "pope_selection": pope_info, "manifests": manifests, "inputs": inputs,
            "regression_bounds": {b: {"metric": m, "bound": format(v, "f"), "text": t}
                                  for b, (m, v, t) in REGRESSION_BOUNDS.items()},
            "rebalance": REBALANCE_NA, "status_counts": {s: table[table["section"] == s]["status"].value_counts()
                                                         .to_dict() for s in SECTIONS},
            "h9": h9, "outputs": {"table": display(csv_path), "markdown": display(md_path)}}
    md_path.write_text(markdown(table, inputs, meta), encoding="utf-8", newline="\n")
    write_meta(a.out / f"{STEM}.meta.json", meta, manifest=full_path, device="cpu", env=env_info("cpu"), argv=cmd,
               started_at=started, git=git)
    log.info("wrote %s (%d rows), %s, the .meta.json and the H9 recheck in %s", display(csv_path), len(table),
             display(md_path), display(a.h9_out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
