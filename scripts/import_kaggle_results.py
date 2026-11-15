"""Import a Kaggle run's outputs (R7 llava RQ1, R10 llava RQ2, R15 / R16 llava VCD / PAI on POPE, the P3-3 llava
benchmark baselines, the R20 Phase 4 runs) into results/<model>/<experiment>/, validated and with provenance, so
nobody copies run output by hand (SPEC I1, I2, I3, H4, H5; kaggle/README.md sections 4, 5.4, 6.4, 7.4 and 8.4).

Source: --zip <results.zip> (the archive kaggle/run_llava_rq1.sh / run_llava_rq2.sh / run_llava_rq4repro.sh /
run_llava_bench.sh / run_llava_phase4.sh write)
or --dir <unzipped folder>. The run folder is found by its tail <model>/<experiment>/{rows.csv,rows.meta.json,
rows.log} under any leading path (results/, kaggle/working/results/, none); exactly one such folder must hold a
rows.csv, and all three files must be there. --limit K imports a Kaggle check run instead (LIMIT=K): folder
<model>/<experiment>_limitK/ (e.g. results_check/llava/rq1_limit5/), expected rows = the first K manifest
questions, destination <out>/<model>/<experiment>_limitK/.

--experiment rq4 (scripts/run_pope.py --method rows; run_pope keeps one rows file per method and setting) needs
--method vcd | pai | pai_always | greedy: the run folder is <model>/rq4/<method>/ (check runs
<model>/rq4_limitK/<method>/), imported into <out>/<model>/rq4/<method>/. pai_always is run_pope.py --method pai
--pai-first-token always (the R16 ablation), kept apart from the official pai rows. greedy is run_pope.py --method
greedy --conditions original (kaggle/run_llava_phase4.sh JOB=greedy9000): run_pope's plain ROW_COLUMNS, one row per
question in condition original, all logits finite, meta method greedy with conditions [original] and no method
settings.

--experiment bench (scripts/run_bench.py rows; kaggle/run_llava_bench.sh greedy, run_llava_phase4.sh JOB=bench_vcd /
bench_pai) takes --manifest = one of the six benchmark manifests (BENCH_MANIFESTS) and an optional --method greedy
(default) | vcd | pai: the run folder is <model>/bench/<manifest>/ for greedy and <model>/bench/<manifest>_<method>/
for vcd / pai (check runs <model>/bench_limitK/<...>/), imported into the same folder under <out>/<model>/. Its rows
are checked against vlmhall.bench.ROW_COLUMNS and keyed (benchmark, split, question_id, method) over the first
--limit manifest rows; p_yes / yes_logit / no_logit are checked on the yes/no benchmarks (vcd / pai: a -inf logit is
accepted where the method masked every variant, as for rq4), n_new_tokens (an integer >= 1) on the generative ones;
n_visual_tokens is 0 on rows without an image_id (HallusionBench non_image) and 576 otherwise; the meta's benchmark
must be --manifest and its method --method; for vcd / pai its method_settings, decode_cache and generation must be
the published settings with the KV-cached decoding of the Kaggle job (--decode-cache on; vlmhall.bench); the greedy
check is required on the yes/no benchmarks only. Scoring is a separate step (scripts/run_bench.py --score-only),
which writes scores.json next to the import.

--experiment rq3_features (scripts/run_rq3_features.py rows, run_llava_phase4.sh JOB=features) takes --manifest
pope_analysis_1500 or amber_disc (RQ3_MANIFESTS): the run folder is <model>/rq3_features/<manifest>/ (check runs
<model>/rq3_features_limitK/<manifest>/). The rows must have vlmhall.rq3_features.row_columns(n_layers) as header
(n_layers from the meta, a positive integer, also checked on every row), one row per first --limit manifest row in
condition original, finite p_yes / yes_logit / no_logit and finite attn_img_L<l> / lens_gap_L<l> values, 576 visual
tokens, attn_implementation eager and no bfloat16 dtype; the meta's benchmark must be the manifest's benchmark
column (pope / amber) and its greedy check must pass.

Validation (any failure: exit 1, nothing written):
- rows.csv: the runner's exact header (scripts/run_pope.py ROW_COLUMNS for rq1 and rq4 greedy, METHOD_ROW_COLUMNS
  for rq4 vcd / pai, scripts/run_rq2.py for rq2), no torn or malformed record; every (benchmark, split, question_id,
  condition) key of the manifest's questions x the expected conditions present exactly once (rq1: the seven R1.1
  conditions; rq2: rq2_unmasked + knockout_L00 .. knockout_L<n_layers - 1>, n_layers from the meta; rq4: vcd +
  vcd_sample for vcd, pai for pai and pai_always, original for greedy), no extra key, no duplicate key; p_yes,
  yes_logit and no_logit finite numbers on every
  row (rq4: yes_logit / no_logit may be -inf where the method's plausibility set excludes every yes / no variant,
  i.e. where yes_plausible / no_plausible is 0 outside a two-way fallback; that is the method's score, not a NaN);
  n_visual_tokens = 576 (llava) on image rows and 0 on no_image rows; the model column equal to the model id; for
  rq2 the n_layers column equal to the meta's; for rq4 the method column equal to run_pope's --method.
- rows.meta.json: model and model_id match --model; manifest name = --manifest and its sha256 = the local
  manifests/<name>.csv sha256 (I3); limit = --limit; greedy_check.passed is true (H5; required for rq1 and rq4,
  checked when present for rq2, whose runner records none); rq2: n_layers a positive integer; rq4: method = run_pope's
  --method and method_settings = the published POPE settings for --method (RQ4_METHODS; pai_always differs from pai
  in first_token only), with the meta's seed (greedy: no method settings, conditions [original]).

Writing: refuses (exit 1, names the files) when the destination already holds rows.csv, rows.meta.json, rows.log or
import.json; there is no --force (I2: reruns go through the run script). The three files are written byte for byte
(temporary file + fsync, sha256 checked, then renamed and checked again); then import.json: source zip name +
sha256, run folder inside it, per-file sha256 and size, --source-note (Kaggle notebook / version), the validation
summary, the command, git state at start, environment and UTC times. On a failure while writing, the files this run
wrote are removed. --dry-run does every check and writes nothing. Prints a one-line summary (problems on stderr).

Exit codes: 0 imported (or dry run passed); 1 refused (destination exists, source or manifest missing, validation
failed, copy check failed); 2 bad arguments.

    .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out/results.zip --model llava \\
        --experiment rq1 --manifest pope_analysis_1500 --source-note "manushpatel08/notebooka58d48ea84 Version 1"
    .venv/Scripts/python scripts/import_kaggle_results.py --dir checks/kaggle_out --model llava --experiment rq1 \\
        --manifest pope_analysis_1500 --source-note "..." --dry-run
    .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_rq4/results.zip --model llava \\
        --experiment rq4 --method vcd --manifest pope_full_9000 --source-note "..."
    .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_p4/results.zip --model llava \\
        --experiment bench --method pai --manifest chair_500 --source-note "..." --dry-run
    .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_p4/results.zip --model llava \\
        --experiment rq3_features --manifest amber_disc --source-note "..." --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shlex
import sys
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
import run_pope as rp  # noqa: E402
import run_rq2 as r2  # noqa: E402

from vlmhall import attention as att  # noqa: E402
from vlmhall import bench as BENCH  # noqa: E402
from vlmhall import conditions as C  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall import models  # noqa: E402
from vlmhall import rq3_features as F  # noqa: E402
from vlmhall.decoding import pai, vcd  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import KEY_COLS, git_state, sha256_file, utc_now  # noqa: E402

SCRIPT = "scripts/import_kaggle_results.py"
ROWS, META, LOG = "rows.csv", "rows.meta.json", "rows.log"
RUN_FILES: tuple[str, ...] = (ROWS, META, LOG)
IMPORT_NAME = "import.json"
DEST_FILES: tuple[str, ...] = (*RUN_FILES, IMPORT_NAME)
TMP_SUFFIX = ".import_tmp"
LIMIT_SUFFIX = "_limit"  # Kaggle check runs (LIMIT=K) write <model>/<experiment>_limit<K>/
EXPERIMENTS: tuple[str, ...] = ("rq1", "rq2", "rq4", "bench", "rq3_features")
POPE_MANIFESTS: tuple[str, ...] = (M.ANALYSIS_NAME, M.RQ2_NAME, M.FULL_NAME)
BENCH_MANIFESTS: tuple[str, ...] = tuple(BENCH.BENCHMARKS)  # --experiment bench: one benchmark per import
# --experiment rq3_features (R20 JOB=features; scripts/run_rq3_features.py): the manifests the Kaggle job runs
RQ3_MANIFESTS: tuple[str, ...] = (M.ANALYSIS_NAME, "amber_disc")
MANIFESTS: tuple[str, ...] = (*POPE_MANIFESTS, *BENCH_MANIFESTS)
BENCH_METHOD = BENCH.GREEDY  # bench --method default: the greedy baselines (kaggle/run_llava_bench.sh)
# bench --method (R20 JOB=bench_vcd / bench_pai add vcd and pai; folder <manifest>_<method>)
BENCH_METHODS: tuple[str, ...] = (BENCH.GREEDY, "vcd", "pai")
BENCH_DECODE_CACHE = "on"  # run_llava_phase4.sh runs run_bench.py --decode-cache on (P4-1's KV-cached decoding)
# rq4 (R15, R16; kaggle/run_llava_rq4repro.sh): --method -> (run_pope.py --method, the settings its rows must have):
# the published POPE settings (vlmhall/decoding, external/README.md); pai_always is the first-token ablation.
RQ4_METHODS: dict[str, tuple[str, vcd.VCDParams | pai.PAIParams]] = {
    "vcd": ("vcd", vcd.POPE),
    "pai": ("pai", replace(pai.POPE, first_token="official")),
    "pai_always": ("pai", replace(pai.POPE, first_token="always")),
}
# rq4 --method greedy (R20 JOB=greedy9000): run_pope.py --method greedy --conditions original, plain logit rows
RQ4_GREEDY = rp.GREEDY_METHOD
RQ4_GREEDY_CONDITIONS: tuple[str, ...] = tuple(rp.METHOD_IMAGE_CONDITIONS)  # ("original",)
METHOD_CHOICES: tuple[str, ...] = tuple(sorted({*RQ4_METHODS, RQ4_GREEDY, *BENCH_METHODS}))
# Visual tokens of one image row; no_image rows have 0. Only llava runs on Kaggle.
MODEL_VISUAL_TOKENS: dict[str, int] = {"llava": models.llava_visual_tokens()}
ROW_COLUMNS: dict[str, tuple[str, ...]] = {"rq1": rp.ROW_COLUMNS, "rq2": r2.ROW_COLUMNS,
                                         "rq4": rp.METHOD_ROW_COLUMNS, "bench": BENCH.ROW_COLUMNS}
RQ1_CONDITIONS: tuple[str, ...] = C.PRESETS["rq1"]
FINITE_COLUMNS: tuple[str, ...] = ("p_yes", "yes_logit", "no_logit")
# run_rq2.py's meta has none; bench: required on the yes/no benchmarks only (bench_greedy_required)
GREEDY_REQUIRED: dict[str, bool] = {"rq1": True, "rq2": False, "rq4": True, "bench": True, "rq3_features": True}
LAYERED: tuple[str, ...] = ("rq2", "rq3_features")  # experiments whose rows depend on the meta's n_layers
RQ3_ATTN_IMPLEMENTATION = att.R2_ATTN_IMPLEMENTATION  # "eager": the features read attention weights
FORBIDDEN_DTYPES: tuple[str, ...] = tuple(F.FORBIDDEN_DTYPES)  # rq3_features rows never in bfloat16
MAX_EXAMPLES = 5

Key = tuple[str, str, str, str]  # (benchmark, split, question_id, condition) = vlmhall.io.KEY_COLS


class ImportRefused(Exception):
    """The import cannot go ahead; the message says why. Nothing is left written."""


# --------------------------------------------------------------------------- pure helpers

def run_dir_name(experiment: str, limit: int | None, method: str | None = None) -> str:
    """The run folder below <model>/: <experiment>, or <experiment>_limit<K> for a Kaggle LIMIT=K check run; with
    `method` (rq4) one more level, e.g. rq4/vcd or rq4_limit1/pai_always."""
    base = experiment if limit is None else f"{experiment}{LIMIT_SUFFIX}{int(limit)}"
    return base if method is None else f"{base}/{method}"


def sub_dir(experiment: str, method: str | None, manifest: str) -> str | None:
    """The level below <experiment> of the run folder: the method for rq4, <benchmark>[_<method>] for bench (greedy
    when `method` is None), the manifest for rq3_features, else none."""
    if experiment == "rq4":
        return method
    if experiment == "bench":
        return BENCH.output_dir_name(manifest, bench_method(method))
    if experiment == "rq3_features":
        return manifest
    return None


def bench_method(method: str | None) -> str:
    """bench's --method: greedy when not given; ValueError outside BENCH_METHODS."""
    m = BENCH_METHOD if method is None else method
    if m not in BENCH_METHODS:
        raise ValueError(f"bench takes a method from {list(BENCH_METHODS)}, got {method!r}")
    return m


def bench_greedy_required(manifest: str) -> bool:
    """bench: the H5 greedy check exists (and must pass) on the yes/no benchmarks only."""
    return BENCH.BENCHMARKS[manifest].kind == BENCH.YESNO


def expected_bench_keys(manifest: pd.DataFrame, limit: int | None, method: str = BENCH_METHOD) -> list[Key]:
    """Every row key a bench run must have: the first `limit` manifest rows (run_bench's selection) x `method`."""
    sel = BENCH.select_rows(manifest, limit)
    return [(str(b), str(s), str(q), str(method))
            for b, s, q in zip(sel["benchmark"], sel["split"], sel["question_id"], strict=True)]


def expected_bench_meta(manifest: str, method: str, seed: int) -> dict[str, Any]:
    """What run_bench.py records for --benchmark `manifest` --method vcd | pai with the published settings, `seed`
    and --decode-cache on (the phase4 Kaggle job): method_settings, decode_cache and generation."""
    spec = BENCH.BENCHMARKS[manifest]
    cache = BENCH.decode_cache_used(spec, method, BENCH_DECODE_CACHE)
    return {"method_settings": BENCH.method_params_settings(method, RQ4_METHODS[method][1], seed, cache),
            "decode_cache": cache, "generation": BENCH.generation_settings(spec, method, BENCH_DECODE_CACHE)}


def expected_rq3_keys(manifest: pd.DataFrame, limit: int | None) -> list[Key]:
    """Every row key a run_rq3_features.py run must have: the first `limit` manifest rows (manifest order) in
    condition original (its rows' condition column), keyed like the other experiments."""
    sel = manifest if limit is None else manifest.head(int(limit))
    return [(str(b), str(s), str(q), F.CONDITION)
            for b, s, q in zip(sel["benchmark"], sel["split"], sel["question_id"], strict=True)]


def manifest_benchmark(manifest: pd.DataFrame) -> str | None:
    """The manifest's one benchmark value (pope, amber, ...), or None if it has none or several."""
    values = sorted(set(manifest["benchmark"].astype(str))) if "benchmark" in manifest.columns else []
    return values[0] if len(values) == 1 else None


def row_columns(experiment: str, method: str | None = None, n_layers: int | None = None) -> tuple[str, ...]:
    """The runner's rows.csv header: ROW_COLUMNS[experiment]; run_pope's plain ROW_COLUMNS for rq4 greedy;
    vlmhall.rq3_features.row_columns(n_layers) for rq3_features."""
    if experiment == "rq3_features":
        if n_layers is None:
            raise ValueError("rq3_features needs n_layers")
        return F.row_columns(n_layers)
    if experiment == "rq4" and method == RQ4_GREEDY:
        return rp.ROW_COLUMNS
    return ROW_COLUMNS[experiment]


def layer_feature_columns(n_layers: int) -> list[str]:
    """rq3_features: the per-layer columns that must be finite on every row (attn_img_L<l>, lens_gap_L<l>)."""
    return [*F.layer_columns(F.ATTN_PREFIX, n_layers), *F.layer_columns(F.LENS_PREFIX, n_layers)]


def find_run_files(names: Sequence[str], model: str, run_dir: str) -> tuple[str, dict[str, str]]:
    """(run folder, {file name: member name}) of the one folder ending in <model>/<run_dir>/ that holds a rows.csv.

    `names` are the source's file paths (zip member names or paths relative to --dir; "\\" is read as "/"). Any
    leading path is accepted. `run_dir` may have several levels ("rq4/vcd"). ImportRefused if no folder or several
    folders hold a rows.csv, or one of RUN_FILES is missing next to it.
    """
    tail = (model, *run_dir.split("/"))
    folders: dict[str, dict[str, str]] = {}
    for name in names:
        parts = PurePosixPath(str(name).replace("\\", "/")).parts
        if len(parts) > len(tail) and parts[-len(tail) - 1:-1] == tail and parts[-1] in RUN_FILES:
            folders.setdefault("/".join(parts[:-1]), {})[parts[-1]] = str(name)
    with_rows = sorted(f for f, files in folders.items() if ROWS in files)
    if not with_rows:
        raise ImportRefused(f"no {model}/{run_dir}/{ROWS} in the source (any leading path)")
    if len(with_rows) > 1:
        raise ImportRefused(f"several {model}/{run_dir}/{ROWS} in the source: {with_rows}; unzip and pass --dir "
                            "pointing at the one to import")
    folder = with_rows[0]
    missing = [f for f in RUN_FILES if f not in folders[folder]]
    if missing:
        raise ImportRefused(f"{folder}/ has no {', '.join(missing)}; the run's three files are required")
    return folder, {f: folders[folder][f] for f in RUN_FILES}


def expected_conditions(experiment: str, n_layers: int | None = None, method: str | None = None) -> list[str]:
    """rq1: the seven R1.1 conditions; rq2: rq2_unmasked + knockout_L00 .. knockout_L<n_layers - 1>; rq4: the
    method's row conditions in run_pope.py (vcd: vcd, vcd_sample; pai and pai_always: pai; greedy: original)."""
    if experiment == "rq1":
        return list(RQ1_CONDITIONS)
    if experiment == "rq2":
        if n_layers is None:
            raise ValueError("rq2 needs n_layers")
        return r2.rq2_conditions(n_layers)
    if experiment == "rq4":
        if method == RQ4_GREEDY:
            return list(RQ4_GREEDY_CONDITIONS)
        return list(rp.METHOD_CONDITIONS[rq4_run_method(method)])
    raise ValueError(f"unknown experiment {experiment!r}; choose from {list(EXPERIMENTS)}")


def rq4_run_method(method: str | None) -> str:
    """run_pope.py's --method for an rq4 --method (pai_always -> pai); ValueError for anything else."""
    if method not in RQ4_METHODS:
        raise ValueError(f"rq4 needs a method from {sorted(RQ4_METHODS)}, got {method!r}")
    return RQ4_METHODS[method][0]


def expected_method_settings(method: str, seed: int) -> dict[str, Any]:
    """The method_settings run_pope.py records for an rq4 --method run with the published settings and `seed`."""
    run_method, params = RQ4_METHODS[method]
    settings = rp.method_settings(run_method, params, seed)
    assert settings is not None
    return settings


def expected_keys(manifest: pd.DataFrame, conditions: Sequence[str], limit: int | None) -> list[Key]:
    """Every row key the run must have: the runner's question selection (all splits, manifest order, first `limit`)
    x `conditions`."""
    sel = rp.select_rows(manifest, M.POPE_SPLITS, limit)
    return [(str(b), str(s), str(q), c)
            for b, s, q in zip(sel["benchmark"], sel["split"], sel["question_id"], strict=True) for c in conditions]


def expected_visual_tokens(n_image_tokens: int, condition: str) -> int:
    """0 for the text-only conditions (no_image), else the model's image token count."""
    return 0 if condition in C.TEXT_CONDITIONS else int(n_image_tokens)


def _finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def _neg_inf(value: str) -> bool:
    try:
        return float(value) == -math.inf
    except ValueError:
        return False


def _int_or_none(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _fmt_key(key: Sequence[str]) -> str:
    return "/".join(key)


def _examples(items: Sequence[Any]) -> str:
    shown = [_fmt_key(k) if isinstance(k, tuple) else str(k) for k in items[:MAX_EXAMPLES]]
    more = f" (+{len(items) - MAX_EXAMPLES} more)" if len(items) > MAX_EXAMPLES else ""
    return ", ".join(shown) + more


def validate_rows(data: bytes, *, columns: Sequence[str], keys: Sequence[Key], model_id: str,
                  n_image_tokens: int, n_layers: int | None = None, method: str | None = None,
                  bench_kind: str | None = None, feature_columns: Sequence[str] = (),
                  attn_implementation: str | None = None) -> dict[str, Any]:
    """Check a rows.csv (bytes) against the expected keys; returns counts plus "problems" (empty = valid).

    Torn or malformed records (wrong field count) are problems and are not counted as rows. Non-finite means NaN,
    inf, empty or not a number. `n_layers` (rq2, rq3_features) also checks the rows' n_layers column. `method` (rq4:
    run_pope's --method; bench: run_bench's) checks the rows' method column and accepts a yes_logit / no_logit of
    -inf where the row's yes_plausible / no_plausible is 0 and two_way_fallback is not 1 (the method masked every
    variant of that answer; counted in n_masked_neg_inf); p_yes must still be finite.
    `bench_kind` (bench: the benchmark's kind, yesno | generative) keys rows by vlmhall.bench.KEY_COLS (method last),
    checks the finite columns on yes/no benchmarks only and n_new_tokens (an integer >= 1) on generative ones, checks
    the rows' kind column, and expects 0 visual tokens on rows without an image_id (else n_image_tokens).
    `feature_columns` (rq3_features: attn_img_L<l>, lens_gap_L<l>) must be finite on every row (n_nonfinite_features
    counts the rows with any non-finite one); `attn_implementation` (rq3_features: eager) is checked on every row,
    together with a dtype outside FORBIDDEN_DTYPES.
    """
    problems: list[str] = []
    out: dict[str, Any] = {"n_rows": 0, "n_expected_rows": len(keys)}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return {**out, "problems": [f"{ROWS} is not UTF-8 text: {e}"]}
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader, None)
        records = list(reader)
    except csv.Error as e:
        return {**out, "problems": [f"{ROWS} is not a readable CSV: {e}"]}
    if header != list(columns):
        return {**out, "problems": [f"{ROWS} header is not the runner's ROW_COLUMNS: got {header}"]}
    idx = {c: i for i, c in enumerate(header)}
    counts: Counter[Key] = Counter()
    malformed: list[int] = []
    nonfinite: dict[str, list[Key]] = {c: [] for c in FINITE_COLUMNS}
    bad_tokens: list[str] = []
    wrong_model: list[Key] = []
    wrong_layers: list[Key] = []
    wrong_method: list[Key] = []
    wrong_kind: list[Key] = []
    bad_generation: list[Key] = []
    bad_features: list[Key] = []
    wrong_attn: list[Key] = []
    key_cols = BENCH.KEY_COLS if bench_kind is not None else KEY_COLS
    finite_columns = FINITE_COLUMNS if bench_kind in (None, BENCH.YESNO) else ()
    masked = {"yes_logit": 0, "no_logit": 0}
    plausible_col = {"yes_logit": "yes_plausible", "no_logit": "no_plausible"}
    for i, rec in enumerate(records, start=1):
        if len(rec) != len(header):
            malformed.append(i)
            continue
        key: Key = (rec[idx[key_cols[0]]], rec[idx[key_cols[1]]], rec[idx[key_cols[2]]], rec[idx[key_cols[3]]])
        counts[key] += 1
        if bench_kind is not None:
            if rec[idx["kind"]] != bench_kind:
                wrong_kind.append(key)
            n_new = _int_or_none(rec[idx["n_new_tokens"]])
            if bench_kind == BENCH.GENERATIVE and (n_new is None or n_new < 1):
                bad_generation.append(key)
        for c in finite_columns:
            if _finite(rec[idx[c]]):
                continue
            if (method is not None and c in plausible_col and _neg_inf(rec[idx[c]])
                    and rec[idx[plausible_col[c]]] == "0" and rec[idx["two_way_fallback"]] != "1"):
                masked[c] += 1  # the method's score: every variant of this answer is outside the plausibility set
                continue
            nonfinite[c].append(key)
        if method is not None and rec[idx["method"]] != method:
            wrong_method.append(key)
        if bench_kind is not None:
            want = 0 if rec[idx["image_id"]] == "" else int(n_image_tokens)
        else:
            want = expected_visual_tokens(n_image_tokens, key[3])
        got = _int_or_none(rec[idx["n_visual_tokens"]])
        if got != want:
            bad_tokens.append(f"{_fmt_key(key)}={rec[idx['n_visual_tokens']]!r} (expected {want})")
        if rec[idx["model"]] != model_id:
            wrong_model.append(key)
        if n_layers is not None and _int_or_none(rec[idx["n_layers"]]) != n_layers:
            wrong_layers.append(key)
        if feature_columns and not all(_finite(rec[idx[c]]) for c in feature_columns):
            bad_features.append(key)
        if attn_implementation is not None and (rec[idx["attn_implementation"]] != attn_implementation
                                                or rec[idx["dtype"]] in FORBIDDEN_DTYPES):
            wrong_attn.append(key)
    expected = set(keys)
    if len(expected) != len(keys):
        problems.append(f"the expected keys repeat ({len(keys)} keys, {len(expected)} distinct); check the manifest")
    missing = [k for k in keys if k not in counts]
    extra = sorted(k for k in counts if k not in expected)
    dups = sorted(k for k, n in counts.items() if n > 1)
    if malformed:
        problems.append(f"{len(malformed)} torn or malformed record(s) (wrong field count), record no. "
                        f"{_examples(malformed)}")
    if missing:
        problems.append(f"{len(missing)} missing key(s): {_examples(missing)}")
    if extra:
        problems.append(f"{len(extra)} extra key(s) not in the manifest x conditions: {_examples(extra)}")
    if dups:
        problems.append(f"{len(dups)} duplicate key(s): {_examples(dups)}")
    for c, bad in nonfinite.items():
        if bad:
            problems.append(f"{len(bad)} non-finite (NaN, inf, empty or not a number) {c}: {_examples(bad)}")
    if bad_tokens:
        problems.append(f"{len(bad_tokens)} row(s) with wrong n_visual_tokens: {_examples(bad_tokens)}")
    if wrong_model:
        problems.append(f"{len(wrong_model)} row(s) whose model is not {model_id}: {_examples(wrong_model)}")
    if wrong_layers:
        problems.append(f"{len(wrong_layers)} row(s) whose n_layers is not {n_layers}: {_examples(wrong_layers)}")
    if wrong_method:
        problems.append(f"{len(wrong_method)} row(s) whose method is not {method}: {_examples(wrong_method)}")
    if wrong_kind:
        problems.append(f"{len(wrong_kind)} row(s) whose kind is not {bench_kind}: {_examples(wrong_kind)}")
    if bad_generation:
        problems.append(f"{len(bad_generation)} generative row(s) without an n_new_tokens >= 1: "
                        f"{_examples(bad_generation)}")
    if bad_features:
        problems.append(f"{len(bad_features)} row(s) with a non-finite per-layer feature "
                        f"({F.ATTN_PREFIX}<l> / {F.LENS_PREFIX}<l>): {_examples(bad_features)}")
    if wrong_attn:
        problems.append(f"{len(wrong_attn)} row(s) whose attn_implementation is not {attn_implementation} or whose "
                        f"dtype is {' / '.join(FORBIDDEN_DTYPES)}: {_examples(wrong_attn)}")
    n_rows = sum(counts.values())
    out.update({
        "n_rows": n_rows,
        "n_questions": len({k[:3] for k in keys}),
        "n_conditions": len({k[3] for k in keys}),
        "n_malformed_records": len(malformed),
        "n_missing_keys": len(missing),
        "n_extra_keys": len(extra),
        "n_duplicate_keys": len(dups),
        "n_nonfinite": {c: len(v) for c, v in nonfinite.items()},
        "visual_tokens_expected": {"image": int(n_image_tokens), "no_image": 0},
        "n_wrong_visual_tokens": len(bad_tokens),
        "n_wrong_model": len(wrong_model),
        "problems": problems,
    })
    if n_layers is not None:
        out["n_wrong_n_layers"] = len(wrong_layers)
    if method is not None:
        out["n_wrong_method"] = len(wrong_method)
        out["n_masked_neg_inf"] = masked
    if bench_kind is not None:
        out.update({"kind": bench_kind, "n_wrong_kind": len(wrong_kind), "n_bad_generation": len(bad_generation)})
    if feature_columns:
        out.update({"n_feature_columns": len(feature_columns), "n_nonfinite_features": len(bad_features)})
    if attn_implementation is not None:
        out.update({"attn_implementation_expected": attn_implementation, "n_wrong_attn_or_dtype": len(wrong_attn)})
    return out


def validate_meta(meta: Any, *, model: str, model_id: str, experiment: str, manifest_name: str,
                  manifest_sha256: str, limit: int | None, method: str | None = None,
                  greedy_required: bool | None = None, benchmark: str | None = None) -> dict[str, Any]:
    """Check a parsed rows.meta.json; returns what was checked plus "problems" (empty = valid) and, for rq2 and
    rq3_features, "n_layers" (None if unusable). rq4 needs `method` (a key of RQ4_METHODS, or greedy: method greedy,
    conditions [original], no method settings). `greedy_required` overrides GREEDY_REQUIRED[experiment] (bench:
    bench_greedy_required). bench: benchmark = --manifest, method = `method` (default greedy: no method settings;
    vcd / pai: expected_bench_meta with the meta's seed). rq3_features: benchmark = `benchmark` (the manifest's)."""
    if not isinstance(meta, dict):
        return {"problems": [f"{META} is not a JSON object"], "n_layers": None}
    problems: list[str] = []
    if meta.get("model") != model:
        problems.append(f"meta model is {meta.get('model')!r}, not {model!r}")
    if meta.get("model_id") != model_id:
        problems.append(f"meta model_id is {meta.get('model_id')!r}, not {model_id!r}")
    man = meta.get("manifest") if isinstance(meta.get("manifest"), dict) else {}
    if man.get("name") != manifest_name:
        problems.append(f"meta manifest name is {man.get('name')!r}, not {manifest_name!r}")
    if man.get("sha256") != manifest_sha256:
        problems.append(f"meta manifest sha256 {man.get('sha256')!r} differs from the local manifests/"
                        f"{manifest_name}.csv ({manifest_sha256}) (I3)")
    if meta.get("limit") != limit:
        problems.append(f"meta limit is {meta.get('limit')!r}, not {limit!r} (--limit)")
    greedy = meta.get("greedy_check")
    greedy_out: dict[str, Any] | None = None
    if isinstance(greedy, dict):
        greedy_out = {k: greedy.get(k) for k in ("agree", "n", "passed", "rule")}
        if greedy.get("passed") is not True:
            problems.append(f"greedy check failed: {greedy.get('agree')}/{greedy.get('n')} agree, passed="
                            f"{greedy.get('passed')!r} (H5)")
    elif GREEDY_REQUIRED[experiment] if greedy_required is None else greedy_required:
        problems.append(f"meta has no greedy_check (H5; required for {experiment})")
    n_layers: int | None = None
    if experiment in LAYERED:
        nl = meta.get("n_layers")
        if isinstance(nl, int) and not isinstance(nl, bool) and nl >= 1:
            n_layers = nl
        else:
            problems.append(f"meta n_layers is {nl!r}, not a positive integer; {experiment} rows cannot be checked")
    out: dict[str, Any] = {"model": meta.get("model"), "model_id": meta.get("model_id"),
                           "manifest": {"name": man.get("name"), "sha256": man.get("sha256")},
                           "limit": meta.get("limit"), "greedy_check": greedy_out, "n_layers": n_layers}
    if experiment == "rq4" and method == RQ4_GREEDY:
        if meta.get("method") != RQ4_GREEDY or meta.get("method_settings") is not None:
            problems.append(f"meta method is {meta.get('method')!r} with settings {meta.get('method_settings')!r}, "
                            f"not {RQ4_GREEDY!r} without settings (--method {method})")
        if meta.get("conditions") != list(RQ4_GREEDY_CONDITIONS):
            problems.append(f"meta conditions are {meta.get('conditions')!r}, not {list(RQ4_GREEDY_CONDITIONS)} "
                            "(run_pope.py --method greedy --conditions original)")
        out.update({"method": meta.get("method"), "conditions": meta.get("conditions")})
    elif experiment == "rq4":
        run_method = rq4_run_method(method)
        if meta.get("method") != run_method:
            problems.append(f"meta method is {meta.get('method')!r}, not {run_method!r} (--method {method})")
        problems += _settings_problems(meta, method, lambda seed: expected_method_settings(str(method), seed))
        out.update({"method": meta.get("method"), "method_settings": meta.get("method_settings"),
                    "seed": meta.get("seed")})
    if experiment == "bench":
        want_method = bench_method(method)
        if meta.get("benchmark") != manifest_name:
            problems.append(f"meta benchmark is {meta.get('benchmark')!r}, not {manifest_name!r} (--manifest)")
        if want_method == BENCH_METHOD:
            if meta.get("method") != BENCH_METHOD or meta.get("method_settings") is not None:
                problems.append(f"meta method is {meta.get('method')!r} with settings "
                                f"{meta.get('method_settings')!r}, not {BENCH_METHOD!r} without settings "
                                f"(--method {BENCH_METHOD})")
        else:
            if meta.get("method") != want_method:
                problems.append(f"meta method is {meta.get('method')!r}, not {want_method!r} (--method {method})")
            problems += _settings_problems(
                meta, want_method,
                lambda seed: expected_bench_meta(manifest_name, want_method, seed)["method_settings"])
            seed = meta.get("seed")
            if isinstance(seed, int) and not isinstance(seed, bool):
                want = expected_bench_meta(manifest_name, want_method, seed)
                for k in ("decode_cache", "generation"):
                    if meta.get(k) != want[k]:
                        problems.append(f"meta {k} is {meta.get(k)!r}, not {want[k]!r} (run_bench.py --decode-cache "
                                        f"{BENCH_DECODE_CACHE}, the phase4 Kaggle job)")
            out.update({"method_settings": meta.get("method_settings"), "decode_cache": meta.get("decode_cache"),
                        "seed": seed})
        out.update({"benchmark": meta.get("benchmark"), "method": meta.get("method")})
    if experiment == "rq3_features":
        if benchmark is None or meta.get("benchmark") != benchmark:
            problems.append(f"meta benchmark is {meta.get('benchmark')!r}, not the manifest's {benchmark!r}")
        out.update({"benchmark": meta.get("benchmark"), "dtype": meta.get("dtype")})
    out["problems"] = problems
    return out


def _settings_problems(meta: Mapping[str, Any], method: str | None,
                       expected: Callable[[int], Mapping[str, Any]]) -> list[str]:
    """The meta's seed must be an integer and its method_settings equal `expected(seed)` (the published settings)."""
    seed = meta.get("seed")
    got = meta.get("method_settings")
    if not isinstance(seed, int) or isinstance(seed, bool):
        return [f"meta seed is {seed!r}, not an integer; the method settings cannot be checked"]
    if not isinstance(got, dict):
        return [f"meta method_settings is {got!r}, not the {method} settings"]
    want = expected(seed)
    diff = {k: {"meta": got.get(k), "expected": want.get(k)} for k in sorted(set(got) | set(want))
            if got.get(k) != want.get(k)}
    if diff:
        return [f"meta method_settings differ from the published {method} settings: {diff}"]
    return []


def existing_outputs(dest: Path) -> list[Path]:
    """The DEST_FILES already in `dest` (an import never overwrites any of them)."""
    return [dest / f for f in DEST_FILES if (dest / f).exists()]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- source and writing

@dataclass(frozen=True)
class Source:
    """A results.zip (kind "zip") or an unzipped folder (kind "dir")."""
    kind: str
    path: Path

    def names(self) -> list[str]:
        if self.kind == "zip":
            with zipfile.ZipFile(self.path) as z:
                return [i.filename for i in z.infolist() if not i.is_dir()]
        return sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())

    def read(self, name: str) -> bytes:
        if self.kind == "zip":
            with zipfile.ZipFile(self.path) as z:
                return z.read(name)  # checks the member's CRC
        return (self.path / name).read_bytes()


def open_source(zip_path: str | None, dir_path: str | None, root: Path) -> Source:
    raw = zip_path if zip_path is not None else dir_path
    assert raw is not None
    p = Path(raw)
    p = p if p.is_absolute() else root / p
    if zip_path is not None:
        if not p.is_file():
            raise ImportRefused(f"--zip {raw}: no such file")
        if not zipfile.is_zipfile(p):
            raise ImportRefused(f"--zip {raw}: not a zip archive")
        return Source("zip", p)
    if not p.is_dir():
        raise ImportRefused(f"--dir {raw}: no such folder")
    return Source("dir", p)


def _write_synced(path: Path, data: bytes) -> None:
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def copy_verified(files: Mapping[str, bytes], dest: Path) -> dict[str, dict[str, Any]]:
    """Write each file into `dest` byte for byte: temporary file + fsync, sha256 check, rename, sha256 check again.

    Returns {name: {"bytes", "sha256"}}. On any failure the files written here are removed and ImportRefused is
    raised. The caller has checked that none of the names exists in `dest`.
    """
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    info: dict[str, dict[str, Any]] = {}
    try:
        tmps = {}
        for name, data in files.items():
            tmp = dest / f"{name}{TMP_SUFFIX}"
            written.append(tmp)
            _write_synced(tmp, data)
            want = sha256_bytes(data)
            if sha256_file(tmp) != want:
                raise ImportRefused(f"copy check failed for {name}: sha256 of the written file differs")
            tmps[name] = (tmp, want, len(data))
        for name, (tmp, want, size) in tmps.items():
            final = dest / name
            if final.exists():
                raise ImportRefused(f"{final.as_posix()} appeared during the import; not overwriting it")
            os.replace(tmp, final)
            written.append(final)
            if sha256_file(final) != want:
                raise ImportRefused(f"copy check failed for {name}: sha256 after the rename differs")
            info[name] = {"bytes": size, "sha256": want}
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    return info


def write_json_new(path: Path, obj: Mapping[str, Any]) -> None:
    """Write a JSON file that must not exist yet (temporary file + fsync + rename)."""
    if path.exists():
        raise ImportRefused(f"{path.as_posix()} already exists; not overwriting it")
    tmp = path.with_name(path.name + TMP_SUFFIX)
    try:
        _write_synced(tmp, (json.dumps(obj, indent=2, default=str) + "\n").encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _display(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate and import a Kaggle run's rows.csv, rows.meta.json and rows.log "
                                            "into results/<model>/<experiment>/ (never overwrites).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="the results.zip downloaded from the Kaggle notebook")
    src.add_argument("--dir", help="an unzipped results.zip (or a folder holding <model>/<experiment>/)")
    p.add_argument("--model", required=True, choices=sorted(MODEL_VISUAL_TOKENS))
    p.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    p.add_argument("--manifest", required=True, choices=MANIFESTS,
                   help="the run's manifest (manifests/<name>.csv); --experiment bench: one of the benchmark "
                        f"manifests ({', '.join(BENCH_MANIFESTS)}); --experiment rq3_features: "
                        f"{' or '.join(RQ3_MANIFESTS)}")
    p.add_argument("--method", default=None, choices=METHOD_CHOICES,
                   help="rq4 (required there): the method folder <model>/rq4/<method>/ ("
                        f"{', '.join(sorted({*RQ4_METHODS, RQ4_GREEDY}))}; pai_always = run_pope.py --method pai "
                        "--pai-first-token always); bench (optional, default greedy): "
                        f"{', '.join(BENCH_METHODS)}, folder <model>/bench/<manifest>[_<method>]/")
    p.add_argument("--source-note", required=True,
                   help="where the zip came from, e.g. the Kaggle notebook and version (stored in import.json)")
    p.add_argument("--out", default="results", help="results root (default results; relative to the project root); "
                                                    "files go to <out>/<model>/<experiment>/")
    p.add_argument("--limit", type=int, default=None,
                   help="import a Kaggle LIMIT=K check run: folder <experiment>_limitK, first K manifest questions")
    p.add_argument("--dry-run", action="store_true", help="run every check, write nothing")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if not args.source_note.strip():
        p.error("--source-note must not be empty")
    rq4_methods = sorted({*RQ4_METHODS, RQ4_GREEDY})
    if args.experiment == "rq4" and args.method not in rq4_methods:
        p.error(f"--experiment rq4 needs --method ({', '.join(rq4_methods)}), got {args.method}")
    if args.experiment == "bench" and args.method not in (None, *BENCH_METHODS):
        p.error(f"--experiment bench takes --method {' | '.join(BENCH_METHODS)} (default {BENCH_METHOD}), got "
                f"{args.method}")
    if args.experiment not in ("rq4", "bench") and args.method is not None:
        p.error("--method is for --experiment rq4 and bench only")
    allowed = {"bench": BENCH_MANIFESTS, "rq3_features": RQ3_MANIFESTS}.get(args.experiment, POPE_MANIFESTS)
    if args.manifest not in allowed:
        p.error(f"--experiment {args.experiment} takes --manifest {' | '.join(allowed)} (bench: a benchmark manifest, "
                f"rq3_features: {' or '.join(RQ3_MANIFESTS)}, the other experiments a POPE manifest); got "
                f"--manifest {args.manifest}")
    return args


def _summary_line(status: str, args: argparse.Namespace, source: str, rows: Mapping[str, Any],
                  meta: Mapping[str, Any], tail: str) -> str:
    g = meta.get("greedy_check")
    greedy = (f"greedy {g.get('agree')}/{g.get('n')} {'PASS' if g.get('passed') is True else 'FAIL'}"
              if isinstance(g, dict) else "greedy n/a (not in the run's meta)")
    nonfinite = sum(rows.get("n_nonfinite", {}).values())
    sub = sub_dir(args.experiment, args.method, args.manifest)
    return (f"{status} {args.model}/{run_dir_name(args.experiment, args.limit, sub)} <- {source}: "
            f"{rows.get('n_rows')} rows of {rows.get('n_expected_rows')} expected "
            f"({rows.get('n_questions')} questions x {rows.get('n_conditions')} conditions); "
            f"missing {rows.get('n_missing_keys')}, extra {rows.get('n_extra_keys')}, duplicate "
            f"{rows.get('n_duplicate_keys')}, non-finite {nonfinite}, wrong visual tokens "
            f"{rows.get('n_wrong_visual_tokens')}; {greedy}; {tail}")


def main(argv: Sequence[str] | None = None, *, manifest_dir: str | Path = M.MANIFEST_DIR) -> int:
    """CLI entry point; `manifest_dir` is injectable (tests). Relative --zip / --dir / --out are taken from the
    project root."""
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    started = utc_now()
    git = git_state()  # the code's state when the import starts
    root = PROJECT_ROOT
    run_dir = run_dir_name(args.experiment, args.limit, sub_dir(args.experiment, args.method, args.manifest))
    out = Path(args.out)
    dest = (out if out.is_absolute() else root / out) / args.model / run_dir
    label = f"{args.model}/{run_dir}"
    try:
        exists = existing_outputs(dest)
        if exists:
            raise ImportRefused(f"destination already has {', '.join(_display(p, root) for p in exists)}; an import "
                                "never overwrites (I2)")
        manifest_file = M.manifest_path(args.manifest, manifest_dir)
        if not manifest_file.is_file():
            raise ImportRefused(f"manifest {_display(manifest_file, root)} not found")
        source = open_source(args.zip, args.dir, root)
        folder, members = find_run_files(source.names(), args.model, run_dir)
        data = {f: source.read(members[f]) for f in RUN_FILES}
    except (ImportRefused, zipfile.BadZipFile, OSError) as e:
        print(f"REFUSED {label}: {e}; nothing written", file=sys.stderr)
        return 1

    model_id = models.model_id(args.model)
    manifest_sha = sha256_file(manifest_file)
    try:
        meta = json.loads(data[META].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        meta = None
        meta_problem = f"{META} is not valid JSON: {e}"
    else:
        meta_problem = None
    bench = args.experiment == "bench"
    manifest = M.load_manifest(manifest_file)
    meta_check = validate_meta(meta, model=args.model, model_id=model_id, experiment=args.experiment,
                               manifest_name=args.manifest, manifest_sha256=manifest_sha, limit=args.limit,
                               method=args.method,
                               greedy_required=bench_greedy_required(args.manifest) if bench else None,
                               benchmark=manifest_benchmark(manifest))
    if meta_problem is not None:
        meta_check["problems"] = [meta_problem]
    n_layers = meta_check.get("n_layers")
    rows_check: dict[str, Any]
    if args.experiment in LAYERED and n_layers is None:
        rows_check = {"n_rows": None, "n_expected_rows": None,
                      "problems": [f"{ROWS} not checked: the expected {args.experiment} rows need the meta's "
                                   "n_layers"]}
    elif bench:
        method = bench_method(args.method)
        keys = expected_bench_keys(manifest, args.limit, method)
        rows_check = validate_rows(data[ROWS], columns=ROW_COLUMNS["bench"], keys=keys, model_id=model_id,
                                   n_image_tokens=MODEL_VISUAL_TOKENS[args.model], method=method,
                                   bench_kind=BENCH.BENCHMARKS[args.manifest].kind)
    elif args.experiment == "rq3_features":
        assert n_layers is not None
        rows_check = validate_rows(data[ROWS], columns=row_columns("rq3_features", n_layers=n_layers),
                                   keys=expected_rq3_keys(manifest, args.limit), model_id=model_id,
                                   n_image_tokens=MODEL_VISUAL_TOKENS[args.model], n_layers=n_layers,
                                   feature_columns=layer_feature_columns(n_layers),
                                   attn_implementation=RQ3_ATTN_IMPLEMENTATION)
    else:
        conditions = expected_conditions(args.experiment, n_layers, args.method)
        keys = expected_keys(manifest, conditions, args.limit)
        method_rows = args.experiment == "rq4" and args.method != RQ4_GREEDY  # run_pope's method columns
        rows_check = validate_rows(data[ROWS], columns=row_columns(args.experiment, args.method), keys=keys,
                                   model_id=model_id, n_image_tokens=MODEL_VISUAL_TOKENS[args.model],
                                   n_layers=n_layers if args.experiment == "rq2" else None,
                                   method=rq4_run_method(args.method) if method_rows else None)
    problems = [*meta_check.pop("problems"), *rows_check.pop("problems")]
    source_name = source.path.name
    if problems:
        for prob in problems:
            print(f"  problem: {prob}", file=sys.stderr)
        print(_summary_line("REFUSED", args, source_name, rows_check, meta_check,
                            f"{len(problems)} problem(s); nothing written"), file=sys.stderr)
        return 1
    validation = {"passed": True, "rows": rows_check, "meta": meta_check, "experiment": args.experiment,
                  "method": args.method, "run_folder": run_dir, "limit": args.limit}
    if args.dry_run:
        print(_summary_line("DRY RUN OK", args, source_name, rows_check, meta_check,
                            f"nothing written (destination {_display(dest, root)}/)"))
        return 0

    source_info = {"kind": source.kind, "name": source_name,
                   "sha256": sha256_file(source.path) if source.kind == "zip" else None,
                   "bytes": source.path.stat().st_size if source.kind == "zip" else None,
                   "run_folder_in_source": folder, "members": members}
    try:
        files = copy_verified(data, dest)
        record = {
            "script": SCRIPT,
            "command": shlex.join(cmd),
            "argv": cmd,
            "model": args.model,
            "model_id": model_id,
            "experiment": args.experiment,
            "method": args.method,
            "run_folder": run_dir,
            "limit": args.limit,
            "manifest": {"name": args.manifest, "path": _display(manifest_file, root), "sha256": manifest_sha},
            "source": source_info,
            "source_note": args.source_note,
            "files": {name: {"source_member": members[name], **info, "verified": True}
                      for name, info in files.items()},
            "validation": validation,
            "destination": _display(dest, root),
            "env": env_info("cpu"),
            **git,
            "started_at_utc": started,
            "imported_at_utc": utc_now(),
        }
        try:
            write_json_new(dest / IMPORT_NAME, record)
        except BaseException:
            for name in files:
                (dest / name).unlink(missing_ok=True)
            raise
    except (ImportRefused, OSError) as e:
        print(f"REFUSED {label}: {e}; nothing left written", file=sys.stderr)
        return 1
    print(_summary_line("IMPORTED", args, source_name, rows_check, meta_check,
                        f"-> {_display(dest, root)}/ (rows.csv sha256 {files[ROWS]['sha256'][:12]}, {IMPORT_NAME})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
