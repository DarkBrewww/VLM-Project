"""Score POPE questions from a frozen manifest with logit yes/no scoring (SPEC H1, H4, H5, H6; PLAN Phase 0).

For each manifest row (manifest order, filtered to --splits, first --limit rows) and each condition, one
forward pass gives the next-token logits at the first assistant position; yes_logit / no_logit are the
logsumexp over the single-token yes / no variants and p_yes their 2-way softmax (vlmhall.scoring).

Outputs (default results/<model>/<manifest name>/; --out takes a rows.csv path or a directory):
- rows.csv: the smoke-test CSV columns plus benchmark, one row per (benchmark, split, question_id,
  condition), appended with flush + fsync per question; a rerun drops torn rows and skips done keys.
- rows.meta.json: environment, command, manifest sha256, GPU name, VRAM at start, max_memory_allocated at
  end (null if this run loaded no model), model load seconds, dtype, token ids, mean s per image / text
  forward and the greedy agreement (both computed from the rows of this selection in rows.csv, so a resumed
  run reports them too), plus a list of runs (each with its own load times and peak memory).
- rows.log: the run log (appended).

Before scoring: a VRAM guard on CUDA (--min-free-gb, default 9 GiB), and the fp16 finiteness probe on the
first questions to score, falling back to --fallback-dtype on NaN/inf logits (also checked per question).
The first 10 selected questions get a greedy-decoding check (H5) in every condition.

Exit codes: 0 done; 1 error before scoring (too little free VRAM); 2 greedy agreement below 9/10.

    .venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 \\
        --conditions original,no_image --limit 20 --out results/qwen/regression20/rows.csv
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import shlex
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall import models  # noqa: E402
from vlmhall.conditions import TEXT_CONDITIONS, get_condition, letterbox, parse_conditions  # noqa: E402
from vlmhall.data import pope  # noqa: E402
from vlmhall.device import (  # noqa: E402
    DEVICES,
    DTYPES,
    MIN_FREE_VRAM_GB,
    TimingGate,
    all_finite,
    check_free_vram,
    env_info,
    finite_probe,
    resolve_device,
    resolve_dtype,
)
from vlmhall.io import ResumableCSV, read_results, setup_logging, utc_now, write_meta  # noqa: E402
from vlmhall.scoring import (  # noqa: E402
    GREEDY_MIN_AGREE,
    GREEDY_OF,
    N_GREEDY_CHECK,
    first_word,
    greedy_agreement,
    p_yes,
    predict,
    top_token,
    yes_no_logits,
    yes_no_mass,
)

log = logging.getLogger("vlmhall.run_pope")

SCRIPT = "scripts/run_pope.py"
# smoke_test.CSV_COLUMNS, plus benchmark (part of the H4 row key).
SMOKE_COLUMNS: tuple[str, ...] = (
    "question_id", "image_id", "split", "condition", "question", "gt_answer", "pred_answer",
    "yes_logit", "no_logit", "p_yes", "correct", "model", "prompt_template", "dtype", "runtime_s",
    "yes_no_mass", "top_token", "n_visual_tokens", "greedy_text",
)
ROW_COLUMNS: tuple[str, ...] = ("benchmark", *SMOKE_COLUMNS)
NUMERIC_COLUMNS: tuple[str, ...] = ("yes_logit", "no_logit", "p_yes", "correct", "runtime_s", "yes_no_mass",
                                    "n_visual_tokens")
DEFAULT_CONDITIONS = "original,no_image"
ROWS_NAME = "rows.csv"
N_PROBE = 2  # questions used for warm-up and the dtype finiteness probe (smoke test --probe default)
PROGRESS_EVERY = 25
GiB = float(2**30)
ITEM_SEED_RULE = "zlib.crc32(f'{seed}|{split}|{question_id}') (passed to each condition)"

Loader = Callable[[str, str, str], Any]


# --------------------------------------------------------------------------- CLI and pure helpers

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help=f"registry name ({', '.join(models.KNOWN_MODELS)}; "
                                                   "Phase 0 implements qwen)")
    p.add_argument("--manifest", required=True, help="manifest name in manifests/ (e.g. pope_analysis_1500) or a "
                                                      "CSV path")
    p.add_argument("--conditions", default=DEFAULT_CONDITIONS, help="comma-separated SPEC R1.1 condition names")
    p.add_argument("--splits", default=",".join(M.POPE_SPLITS), help="comma-separated POPE splits to keep")
    p.add_argument("--limit", type=int, default=None, help="only the first K selected manifest rows")
    p.add_argument("--out", default=None, help="rows CSV path, or a directory for rows.csv "
                                               "(default results/<model>/<manifest name>/rows.csv)")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on cuda/mps, bfloat16 on cpu")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used if --dtype gives NaN/inf logits")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    p.add_argument("--seed", type=int, default=0, help="seed for stochastic conditions (per-item seeds derive from it)")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    return args


def parse_splits(spec: str | Iterable[str]) -> list[str]:
    """Validate POPE split names (comma-separated or an iterable); keeps the given order."""
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    if not names or any(not s for s in names):
        raise ValueError(f"empty split name in {spec!r}")
    unknown = [s for s in names if s not in M.POPE_SPLITS]
    if unknown:
        raise ValueError(f"unknown split(s) {unknown}; choose from {list(M.POPE_SPLITS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate splits in {spec!r}")
    return names


@dataclass(frozen=True)
class OutputPaths:
    rows: Path
    meta: Path
    log: Path


def output_paths(out: str | Path | None, model: str, manifest_name: str, root: Path = PROJECT_ROOT) -> OutputPaths:
    """rows.csv, rows.meta.json and rows.log locations.

    out None -> root/results/<model>/<manifest_name>/rows.csv; a path ending in .csv is the rows file; any
    other path is a directory that gets rows.csv. Relative paths are taken from the project root.
    """
    if out is None:
        rows = root / "results" / model / manifest_name / ROWS_NAME
    else:
        p = Path(out)
        if not p.is_absolute():
            p = root / p
        rows = p if p.suffix.lower() == ".csv" else p / ROWS_NAME
    return OutputPaths(rows=rows, meta=rows.with_name(f"{rows.stem}.meta.json"), log=rows.with_suffix(".log"))


def select_rows(manifest: pd.DataFrame, splits: Sequence[str], limit: int | None) -> pd.DataFrame:
    """Manifest rows in the given splits, in manifest order, then the first `limit` of them."""
    sel = manifest[manifest["split"].isin(list(splits))]
    if limit is not None:
        sel = sel.head(limit)
    return sel.reset_index(drop=True)


def item_seed(seed: int, split: str, question_id: str) -> int:
    """Per-question seed for stochastic conditions: stable across runs, platforms and resumes."""
    return zlib.crc32(f"{seed}|{split}|{question_id}".encode())


def row_key(benchmark: str, split: str, question_id: str, condition: str) -> tuple[str, str, str, str]:
    return (str(benchmark), str(split), str(question_id), str(condition))


def plan_todo(selected: pd.DataFrame, conditions: Sequence[str],
              done_keys: set[tuple[str, ...]]) -> list[tuple[int, list[str]]]:
    """(position in `selected`, conditions still missing) for each question with at least one missing row."""
    todo = []
    for pos, r in enumerate(selected[["benchmark", "split", "question_id"]].itertuples(index=False)):
        missing = [c for c in conditions if row_key(r.benchmark, r.split, r.question_id, c) not in done_keys]
        if missing:
            todo.append((pos, missing))
    return todo


def finite_p_yes(row: Mapping[str, str]) -> bool:
    return math.isfinite(float(row["p_yes"]))


def rows_for_selection(df: pd.DataFrame, selected: pd.DataFrame, conditions: Sequence[str]) -> pd.DataFrame:
    """Rows of `df` whose (benchmark, split, question_id) is selected and whose condition is in `conditions`."""
    if df.empty:
        return df
    keys = set(zip(selected["benchmark"].astype(str), selected["split"].astype(str),
                   selected["question_id"].astype(str), strict=True))
    mask = [(b, s, q) in keys and c in conditions for b, s, q, c in
            zip(df["benchmark"], df["split"], df["question_id"], df["condition"], strict=True)]
    return df[pd.Series(mask, index=df.index, dtype=bool)].reset_index(drop=True)


def greedy_summary(df: pd.DataFrame) -> dict[str, Any]:
    """H5 greedy check over the rows that carry a greedy_text (the CSV stores repr() of the generation)."""
    g = df[df["greedy_text"].astype(str) != ""] if not df.empty else df
    texts = [ast.literal_eval(t) for t in g["greedy_text"]] if not g.empty else []
    preds = list(g["pred_answer"]) if not g.empty else []
    n_agree, n, passed = greedy_agreement(preds, texts)
    by_condition: dict[str, dict[str, int]] = {}
    disagreements = []
    for i, (pred, text) in enumerate(zip(preds, texts, strict=True)):
        row = g.iloc[i]
        agree = first_word(text) == str(pred).strip().lower()
        c = by_condition.setdefault(str(row["condition"]), {"n": 0, "agree": 0})
        c["n"] += 1
        c["agree"] += int(agree)
        if not agree:
            disagreements.append({"split": row["split"], "question_id": row["question_id"],
                                  "condition": row["condition"], "greedy_text": text, "pred_answer": pred})
    n_items = int(g[["split", "question_id"]].drop_duplicates().shape[0]) if not g.empty else 0
    return {"n": n, "agree": n_agree, "passed": bool(passed), "rule": f">= {GREEDY_MIN_AGREE}/{GREEDY_OF} agree",
            "n_items": n_items, "by_condition": by_condition, "disagreements": disagreements}


def forward_time_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Mean and max runtime_s per forward kind ("image" / "text") over the given rows."""
    out: dict[str, dict[str, Any]] = {}
    for kind in ("image", "text"):
        if df.empty:
            ts = pd.Series(dtype=float)
        else:
            is_text = df["condition"].isin(list(TEXT_CONDITIONS))
            ts = pd.to_numeric(df.loc[is_text if kind == "text" else ~is_text, "runtime_s"])
        out[kind] = {"n": len(ts), "mean_s": float(ts.mean()) if len(ts) else None,
                     "max_s": float(ts.max()) if len(ts) else None}
    return out


def peak_alloc_gib(device: str, model_loaded: bool) -> float | None:
    """torch.cuda.max_memory_allocated() in GiB since the reset before loading; None off CUDA or when this run
    loaded no model (a resume with nothing to score would otherwise write 0.0 over the scoring run's peak)."""
    if device != "cuda" or not model_loaded or not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / GiB


def read_previous_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("could not read the previous meta %s (%s); starting a new run list", path, e)
        return {}
    return data if isinstance(data, dict) else {}


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


# --------------------------------------------------------------------------- scoring

def show_image(bundle: Any, record: Mapping[str, Any], condition: str, seed: int) -> Any:
    """The image the model is shown for `condition` (None for a text-only chat)."""
    canvas = letterbox(record["image"], bundle.image_side, bundle.pad_fill)
    return get_condition(condition)(canvas, record, seed)


def score_item(bundle: Any, record: Mapping[str, Any], conditions: Sequence[str], seed: int, gate: TimingGate,
               greedy: bool) -> tuple[list[dict[str, Any]], bool]:
    """Score one question in each condition -> (rows, all logits finite). Greedy check rows get greedy_text."""
    rows, finite_all = [], True
    gt = str(record["answer"]).strip().lower()
    for cond in conditions:
        shown = show_image(bundle, record, cond, seed)
        inputs = bundle.build_inputs(record["question"], shown)
        kind = "text" if shown is None else "image"
        with gate.measure(kind):
            logits = bundle.next_token_logits(inputs)
        runtime = gate.times[kind][-1]
        finite = all_finite(logits)
        finite_all &= finite
        yes_logit, no_logit = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
        p = p_yes(yes_logit, no_logit)
        pred = predict(p)
        top_id, top_tok = top_token(logits, bundle.tokenizer)
        greedy_text = ""
        if greedy and finite:
            new_ids, text = bundle.greedy_generate(inputs)
            greedy_text = repr(text)
            if first_word(text) != pred:
                log.warning("greedy check DISAGREES %s q%s %s: generated %r, logit answer %s (p_yes=%.3f, "
                            "top token %r)", record["split"], record["question_id"], cond, text, pred, p, top_tok)
            if new_ids and new_ids[0] != top_id:
                log.warning("greedy first token %r != forward-pass argmax %r (%s q%s %s)",
                            bundle.tokenizer.convert_ids_to_tokens(new_ids[0]), top_tok, record["split"],
                            record["question_id"], cond)
        rows.append({
            "benchmark": record["benchmark"], "question_id": record["question_id"], "image_id": record["image_id"],
            "split": record["split"], "condition": cond, "question": record["question"], "gt_answer": gt,
            "pred_answer": pred, "yes_logit": yes_logit, "no_logit": no_logit, "p_yes": p, "correct": int(pred == gt),
            "model": bundle.model_id, "prompt_template": inputs.prompt, "dtype": bundle.dtype,
            "runtime_s": round(runtime, 5), "yes_no_mass": yes_no_mass(logits, bundle.yes_ids, bundle.no_ids),
            "top_token": top_tok, "n_visual_tokens": inputs.n_visual_tokens, "greedy_text": greedy_text,
        })
    return rows, finite_all


def log_first_inputs(bundle: Any, record: Mapping[str, Any], conditions: Sequence[str], seed: int) -> None:
    for cond in conditions:
        inputs = bundle.build_inputs(record["question"], show_image(bundle, record, cond, seed))
        grid = inputs.tensors.get("image_grid_thw") if isinstance(inputs.tensors, Mapping) else None
        extra = f", image_grid_thw {grid[0].tolist()}" if isinstance(grid, torch.Tensor) else ""
        span = (f", image tokens at {inputs.image_token_positions[0]}..{inputs.image_token_positions[-1]}"
                if inputs.image_token_positions else "")
        n_ids = inputs.tensors["input_ids"].shape[1] if "input_ids" in inputs.tensors else None
        log.info("%s: %d visual tokens%s%s, %s input tokens; prompt_template=%r", cond, inputs.n_visual_tokens,
                 span, extra, n_ids, inputs.prompt)


# --------------------------------------------------------------------------- run

def run(args: argparse.Namespace, cmd: list[str], paths: OutputPaths, conditions: list[str], splits: list[str],
        loader: Loader, dataset: Any | None) -> int:
    started = utc_now()
    t_run = time.perf_counter()
    log.info("command: %s", shlex.join(cmd))
    expected_model_id = models.model_id(args.model)
    manifest_file = M.manifest_path(args.manifest)
    selected = select_rows(M.load_manifest(manifest_file), splits, args.limit)
    if selected.empty:
        raise ValueError(f"no rows of {manifest_file.as_posix()} in splits {splits}")
    log.info("manifest %s: %d question(s) selected (splits %s, limit %s), conditions %s", manifest_file.as_posix(),
             len(selected), splits, args.limit, conditions)

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    fallback = resolve_dtype(args.fallback_dtype, device)
    env_start = env_info(device)
    if env_start["gpu_name"] is not None:
        log.info("GPU %s: %.2f GiB free of %.2f GiB at start", env_start["gpu_name"], env_start["vram_free_gib"],
                 env_start["vram_total_gib"])
    log.info("env: %s", env_start)
    previous = read_previous_meta(paths.meta)

    writer = ResumableCSV(paths.rows, ROW_COLUMNS, row_ok=finite_p_yes)
    existing = read_results(paths.rows, ROW_COLUMNS, row_ok=finite_p_yes)
    other_models = sorted(set(existing["model"]) - {expected_model_id}) if not existing.empty else []
    if other_models:
        writer.close()
        raise ValueError(f"{paths.rows} holds rows of model(s) {other_models}, not {expected_model_id}; "
                         "one file per (model, experiment)")
    todo = plan_todo(selected, conditions, writer.done_keys)
    log.info("%d of %d questions need scoring", len(todo), len(selected))

    gate = TimingGate(device)
    bundle: Any = None
    model_info: dict[str, Any] | None = None
    probe_info: dict[str, Any] | None = None
    fallbacks: list[dict[str, Any]] = []
    loads: list[dict[str, Any]] = []  # one entry per model load this run: dtype and wall seconds
    dataset_info: dict[str, Any] | None = None
    min_free = args.min_free_gb if args.min_free_gb is not None else (MIN_FREE_VRAM_GB if device == "cuda" else 0.0)
    n_written = 0

    def load(dt: str) -> Any:
        t0 = time.perf_counter()
        b = loader(args.model, device, dt)
        loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
        log.info("loaded %s in %s in %.1f s", args.model, dt, loads[-1]["load_s"])
        return b

    try:
        if todo:
            if device == "cuda" and min_free > 0:
                try:
                    check_free_vram(min_free)
                except RuntimeError as e:
                    log.error("%s", e)
                    return 1
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if dataset is None:
                ds = pope.load_pope_split()
                dataset_info = {"dataset_id": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT,
                                "revision": pope.dataset_revision(ds)}
            else:
                ds = dataset
                dataset_info = {"dataset_id": "injected", "hf_split": None, "revision": None}
            dataset_info.update({"n_rows": len(ds), "fingerprint": getattr(ds, "_fingerprint", None)})
            todo_df = selected.iloc[[pos for pos, _ in todo]].reset_index(drop=True)

            # Warm-up forwards (all conditions, first N_PROBE questions to score) that double as the
            # fp16 finiteness probe; finite_probe reloads the model in the fallback dtype on NaN/inf.
            probe_records = list(pope.iter_records(todo_df.head(N_PROBE), ds))
            loaded: list[str] = []

            def probe(dt: str) -> list[torch.Tensor]:
                nonlocal bundle
                if bundle is None or bundle.dtype != dt:
                    if bundle is not None:
                        bundle.unload()
                    bundle = load(dt)
                    loaded.append(dt)
                out = []
                for rec in probe_records:
                    seed = item_seed(args.seed, rec["split"], rec["question_id"])
                    for cond in conditions:
                        shown = show_image(bundle, rec, cond, seed)
                        out.append(bundle.next_token_logits(bundle.build_inputs(rec["question"], shown)))
                return out

            dtypes = [dtype] if dtype == fallback else [dtype, fallback]
            chosen = finite_probe(probe, dtypes)
            probe_info = {"dtypes_tried": dtypes[: dtypes.index(chosen) + 1], "chosen": chosen,
                          "n_probe_questions": len(probe_records),
                          "n_probe_forwards_per_dtype": len(probe_records) * len(conditions), "loaded": loaded}
            log.info("token ids: %s; %d LLM layers", bundle.token_report, bundle.n_layers)
            log_first_inputs(bundle, probe_records[0], conditions,
                             item_seed(args.seed, probe_records[0]["split"], probe_records[0]["question_id"]))

            t_start = time.perf_counter()
            records = pope.iter_records(todo_df, ds)
            for k, ((pos, missing), record) in enumerate(zip(todo, records, strict=True), 1):
                want = (str(selected.at[pos, "split"]), str(selected.at[pos, "question_id"]))
                if (record["split"], record["question_id"]) != want:
                    raise RuntimeError(f"record {record['split']} q{record['question_id']} != selected {want}")
                greedy = pos < N_GREEDY_CHECK
                seed = item_seed(args.seed, record["split"], record["question_id"])
                rows, finite = score_item(bundle, record, missing, seed, gate, greedy)
                if not finite:
                    if bundle.dtype == fallback:
                        raise RuntimeError(f"non-finite logits in {bundle.dtype} on {record['split']} "
                                           f"q{record['question_id']}")
                    log.warning("%s gave NaN/inf logits on %s q%s: FALLING BACK TO %s and re-scoring the question",
                                bundle.dtype, record["split"], record["question_id"], fallback)
                    fallbacks.append({"split": record["split"], "question_id": record["question_id"],
                                      "from": bundle.dtype, "to": fallback})
                    bundle.unload()
                    bundle = load(fallback)
                    rows, finite = score_item(bundle, record, missing, seed, gate, greedy)
                    if not finite:
                        raise RuntimeError(f"non-finite logits in {bundle.dtype} on {record['split']} "
                                           f"q{record['question_id']}")
                n_written += writer.write_rows(rows)  # one write + fsync per question
                if k % PROGRESS_EVERY == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_start) / k
                    log.info("[%d/%d] %.2f s per question, ETA %.1f min", k, len(todo), rate,
                             rate * (len(todo) - k) / 60)
            model_info = bundle.info()
    finally:
        writer.close()
        if bundle is not None:
            bundle.unload()
    gate.log_summary()

    max_alloc = peak_alloc_gib(device, bool(loads))
    df = rows_for_selection(read_results(paths.rows, ROW_COLUMNS, row_ok=finite_p_yes), selected, conditions)
    greedy = greedy_summary(df)
    speed = forward_time_summary(df)
    rows_dtypes = sorted(set(df["dtype"])) if not df.empty else []
    run_dtype = None if model_info is None else model_info.get("dtype")  # None: no model loaded this run
    model_source: str | None = "this run"
    if model_info is None:
        model_info = previous.get("model_info") if isinstance(previous.get("model_info"), dict) else None
        model_source = "previous meta" if model_info is not None else None
    timing_run = gate.summary()
    this_run = {"started_at_utc": started, "command": shlex.join(cmd), "device": device, "dtype": run_dtype,
                "gpu_name": env_start["gpu_name"], "n_questions_scored": len(todo), "n_rows_written": n_written,
                "mean_s_image_forward": timing_run.get("image", {}).get("mean_s"),
                "mean_s_text_forward": timing_run.get("text", {}).get("mean_s"), "model_loads": loads,
                "max_memory_allocated_gib": max_alloc, "fallbacks": fallbacks}
    runs = previous.get("runs") if isinstance(previous.get("runs"), list) else []
    n_expected = len(selected) * len(conditions)
    meta = {
        "script": SCRIPT,
        "experiment": paths.rows.parent.name,
        "benchmark": M.BENCHMARK,
        "model": args.model,
        "model_id": expected_model_id,
        "conditions": conditions,
        "splits": splits,
        "limit": args.limit,
        "seed": args.seed,
        "item_seed_rule": ITEM_SEED_RULE,
        "device": device,
        # The dtype that scored this run; on a resume that loaded no model, the rows' dtype if they share one.
        "dtype": run_dtype if run_dtype is not None else (rows_dtypes[0] if len(rows_dtypes) == 1 else None),
        "dtype_this_run": run_dtype,
        "dtype_requested": args.dtype,
        "fallback_dtype": fallback,
        "dtypes_in_rows": rows_dtypes,
        "dtype_probe": probe_info,
        "fallbacks": fallbacks,
        "model_loads_this_run": loads,
        "model_info": model_info,
        "model_info_source": model_source,
        "token_ids": None if model_info is None else model_info.get("token_ids"),
        "gpu": {"name": env_start["gpu_name"], "vram_total_gib": env_start["vram_total_gib"],
                "vram_free_gib_start": env_start["vram_free_gib"], "max_memory_allocated_gib_end": max_alloc,
                "min_free_gb_required": min_free if device == "cuda" else None},
        "s_per_forward": {"image": speed["image"]["mean_s"], "text": speed["text"]["mean_s"],
                          "source": "mean runtime_s of this selection's rows in rows.csv", "detail": speed},
        "timing_this_run": timing_run,
        "greedy_check": greedy,
        "counts": {"n_selected_questions": len(selected), "n_expected_rows": n_expected, "n_rows_done": len(df),
                   "complete": len(df) == n_expected, "n_questions_scored_this_run": len(todo),
                   "n_rows_written_this_run": n_written},
        "dataset": dataset_info,
        "outputs": {"rows": _display(paths.rows), "meta": _display(paths.meta), "log": _display(paths.log)},
        "wall_s_this_run": time.perf_counter() - t_run,
        "runs": [*runs, this_run],
    }
    write_meta(paths.meta, meta, manifest=manifest_file, env=env_start, argv=cmd, started_at=started)
    log.info("rows: %d of %d done (%d written this run) in %s", len(df), n_expected, n_written, _display(paths.rows))
    log.info("s per forward (rows): image %s, text %s", speed["image"]["mean_s"], speed["text"]["mean_s"])
    log.info("greedy check: %d/%d agree (%s)", greedy["agree"], greedy["n"], "PASS" if greedy["passed"] else "FAIL")
    log.info("meta written to %s", _display(paths.meta))
    if not greedy["passed"]:
        log.error("greedy agreement %d/%d is below %d/%d (H5); exit code 2", greedy["agree"], greedy["n"],
                  GREEDY_MIN_AGREE, GREEDY_OF)
        return 2
    return 0


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, dataset: Any | None = None) -> int:
    """CLI entry point. `loader(name, device, dtype)` and `dataset` are injectable (tests use fakes)."""
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    models.model_id(args.model)  # NotImplementedError before any output is created
    try:
        conditions = parse_conditions(args.conditions)
        splits = parse_splits(args.splits)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.exists():
        print(f"ERROR: manifest {manifest_file.as_posix()} not found", file=sys.stderr)
        return 1
    paths = output_paths(args.out, args.model, manifest_file.stem)
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths.log)
    try:
        return run(args, cmd, paths, conditions, splits, loader or models.load_model, dataset)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
