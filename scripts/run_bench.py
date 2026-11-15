"""Run the benchmarks (SPEC H2, H4, H5, H6, R4.5): MME perception, HallusionBench, AMBER (discriminative and
generative), CHAIR-500 and VQAv2-1000 for one model under one decoding method, then score them.

For each --benchmark (manifest name, or all) the first --limit rows of its frozen manifest (manifest order) are
scored with vlmhall.bench (prompts, caps and decoding documented there): yes/no benchmarks from the yes / no logits
at the first assistant position, with the H5 greedy check on the first 10 items of each; generative benchmarks by
greedy decoding (VCD / PAI: their own decoding from the method scores). One model load serves every benchmark.

--method greedy (default) | vcd | pai (vlmhall.decoding; the VCD / PAI flags default to the official POPE settings,
as in scripts/run_pope.py). --decode-cache on (default) | off: generation under vcd / pai keeps a KV cache per
stream (on, as the official codes decode) or re-runs the whole prompt per token (off, the cache-free reference, one
full forward per stream per token; slow on AMBER generative, up to 2,048 tokens). It applies to generative
benchmarks only; yes/no items are scored at the first answer position either way. The setting in use is recorded in
the meta (decode_cache, method_settings, generation), and one rows folder holds one setting.

Outputs, per benchmark, under --out (default results/<model>/bench/): <benchmark>[_<method>]/
- rows.csv: vlmhall.bench.ROW_COLUMNS, keyed by (benchmark, split, question_id, method), one row per item, appended
  with flush + fsync per item; a rerun drops torn rows and skips done keys (resume).
- rows.meta.json: environment, command, the manifest's sha256, git state at start, GPU name and VRAM, dtype and the
  fp16 probe, model info, prompt and decoding settings, method settings, per-sample latency (R4.5) and seconds per
  forward / per new token, the H5 greedy check (yes/no benchmarks), counts, and a list of run segments.
- rows.log: the run log (appended).
- scores.json (unless --no-score): vlmhall.bench_metrics scores of the selection's rows (VQAv2 with the official
  answer processing on every prediction), with the rows' sha256 and the scorer's source.
--score-only scores existing rows without loading a model.

Before scoring: a VRAM guard on CUDA (--min-free-gb, default 9 GiB; with --device-map auto on every visible GPU), the
fp16 finiteness probe on the first items to score (fallback --fallback-dtype), and per-item NaN / inf checks (the item
is re-scored in the fallback dtype, then the primary dtype is reloaded), as in scripts/run_pope.py. A memory guard
stops the run cleanly when free VRAM runs out (rows so far are kept).

Exit codes: 0 done; 1 error before scoring; 2 a yes/no benchmark's greedy agreement is below 9/10 (H5); 3 stopped by
the memory guard; 4 rows done but scoring failed (e.g. the scorer NLP is missing; see the log).

    .venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --limit 5 --out checks/bench_qwen
    .venv/Scripts/python scripts/run_bench.py --model qwen --benchmark mme_perception,amber_disc --method vcd \\
        --limit 10 --out checks/bench_qwen
    .venv/Scripts/python scripts/run_bench.py --model llava --benchmark all --score-only --out results/llava/bench
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
import run_pope as rp  # noqa: E402
import torch  # noqa: E402

from vlmhall import bench as B  # noqa: E402
from vlmhall import decoding, models  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall.bench_metrics import NLPUnavailable  # noqa: E402
from vlmhall.decoding import pai, vcd  # noqa: E402
from vlmhall.device import (  # noqa: E402
    DEVICES,
    DTYPES,
    MIN_FREE_VRAM_GB,
    MemoryGuard,
    TimingGate,
    VRAMExhausted,
    cuda_memory,
    env_info,
    finite_probe,
    resolve_device,
    resolve_dtype,
)
from vlmhall.io import (  # noqa: E402
    ResumableCSV,
    git_state,
    read_results,
    setup_logging,
    sha256_file,
    utc_now,
    write_meta,
)

log = logging.getLogger("vlmhall.run_bench")

SCRIPT = "scripts/run_bench.py"
EXPERIMENT = "bench"
ROWS_NAME = "rows.csv"
SCORES_NAME = "scores.json"
N_PROBE = 2
PROGRESS_EVERY = 25
FALLBACK_SCOPE = "item"
EXIT_GREEDY, EXIT_VRAM_ABORT, EXIT_SCORE_FAILED = 2, 3, 4
GiB = float(2**30)

Loader = Callable[..., Any]


# --------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="run_bench.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help=f"registry name ({', '.join(models.KNOWN_MODELS)})")
    p.add_argument("--benchmark", default=B.ALL,
                   help=f"comma-separated benchmark names ({', '.join(B.BENCHMARKS)}) or all (default)")
    p.add_argument("--method", default=B.GREEDY, choices=list(decoding.METHODS),
                   help="greedy (default) | vcd | pai (vlmhall.decoding; published POPE settings by default)")
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest rows of each benchmark")
    p.add_argument("--out", default=None, help="bench root directory (default results/<model>/bench); each "
                                               "benchmark writes <out>/<benchmark>[_<method>]/rows.csv")
    p.add_argument("--amber-images", default=None,
                   help="folder holding AMBER_<n>.jpg (default <data cache>/amber/image)")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--device-map", default=rp.NO_DEVICE_MAP, choices=[rp.NO_DEVICE_MAP, *models.DEVICE_MAPS],
                   help="none: the whole model on --device (default); auto: spread it over all visible GPUs")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES], help="auto = float16 on cuda/mps")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used if --dtype gives NaN/inf logits")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    p.add_argument("--seed", type=int, default=0, help="VCD noise / sampling seed (per-item seeds derive from it)")
    p.add_argument("--decode-cache", default=B.DECODE_CACHE_DEFAULT, choices=list(decoding.DECODE_CACHE_CHOICES),
                   help="vcd / pai generation on generative benchmarks: on = a KV cache per stream (default), off = "
                        "cache-free (the reference); yes/no scoring is the same either way")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--no-score", action="store_true", help="write rows only (e.g. on Kaggle; score later)")
    g.add_argument("--score-only", action="store_true", help="score existing rows; no model is loaded")
    g = p.add_argument_group("VCD (--method vcd; defaults: the official LLaVA-1.5 POPE script)")
    g.add_argument("--vcd-alpha", type=float, default=vcd.POPE.alpha)
    g.add_argument("--vcd-beta", type=float, default=vcd.POPE.beta)
    g.add_argument("--vcd-noise-step", type=int, default=vcd.POPE.noise_step)
    g.add_argument("--vcd-max-new-tokens", type=int, default=vcd.POPE.max_new_tokens,
                   help="recorded with the settings; generative benchmarks use their own cap")
    g = p.add_argument_group("PAI (--method pai; defaults: the official POPE command)")
    g.add_argument("--pai-alpha", type=float, default=pai.POPE.alpha)
    g.add_argument("--pai-gamma", type=float, default=pai.POPE.gamma)
    g.add_argument("--pai-start-layer", type=int, default=pai.POPE.start_layer)
    g.add_argument("--pai-end-layer", type=int, default=pai.POPE.end_layer)
    g.add_argument("--pai-first-token", default=pai.POPE.first_token, choices=list(pai.FIRST_TOKEN_POLICIES))
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.seed < 0:
        p.error(f"--seed must be >= 0, got {args.seed}")
    try:
        B.parse_benchmarks(args.benchmark)
        rp.method_params(args)
    except ValueError as e:
        p.error(str(e))
    return args


@dataclass(frozen=True)
class BenchPaths:
    rows: Path
    meta: Path
    log: Path
    scores: Path


def bench_root(out: str | Path | None, model: str, root: Path = PROJECT_ROOT) -> Path:
    """--out (relative to the project root), default results/<model>/bench."""
    if out is None:
        return root / "results" / model / EXPERIMENT
    p = Path(out)
    return p if p.is_absolute() else root / p


def bench_paths(root: Path, name: str, method: str) -> BenchPaths:
    d = root / B.output_dir_name(name, method)
    rows = d / ROWS_NAME
    return BenchPaths(rows, rows.with_name(f"{rows.stem}.meta.json"), rows.with_suffix(".log"), d / SCORES_NAME)


def check_previous(previous: Mapping[str, Any], *, name: str, method: str, settings: Any,
                   generation: Any) -> None:
    """ValueError if the rows file of a previous segment holds another benchmark, method or setting."""
    if not previous:
        return
    for key, want in (("benchmark", name), ("method", method)):
        if previous.get(key) not in (None, want):
            raise ValueError(f"the rows folder holds {key} {previous.get(key)!r} rows (its meta), not {want!r}")
    if previous.get("method_settings") != settings:
        raise ValueError(f"the rows folder holds {method} rows with settings {previous.get('method_settings')}, not "
                         f"{settings}; one folder per setting")
    if previous.get("generation") != generation:
        raise ValueError(f"the rows folder holds rows decoded with {previous.get('generation')}, not {generation}")


@dataclass
class Plan:
    """One benchmark of the run: its spec, manifest, selection and what is left to score."""

    spec: B.BenchSpec
    manifest_file: Path
    manifest: pd.DataFrame
    selected: pd.DataFrame
    paths: BenchPaths
    previous: dict[str, Any]
    todo: list[int]
    decode_cache: str | None  # B.decode_cache_used: the flag where it applies, else None
    settings: dict[str, Any] | None  # method_settings of this benchmark's rows (None for greedy)


def _display(p: Path) -> str:
    return rp._display(p)


@contextmanager
def bench_log(path: Path) -> Iterator[None]:
    """Also send the vlmhall log to one benchmark's rows.log (appended) while the block runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    vlog = logging.getLogger("vlmhall")
    vlog.addHandler(handler)
    try:
        yield
    finally:
        vlog.removeHandler(handler)
        handler.close()


# --------------------------------------------------------------------------- run

def make_plans(args: argparse.Namespace, root: Path, manifest_dir: Path, mparams: Any) -> list[Plan]:
    plans = []
    expected_model_id = models.model_id(args.model)
    for name in B.parse_benchmarks(args.benchmark):
        spec = B.BENCHMARKS[name]
        manifest_file = M.manifest_path(name, manifest_dir)
        manifest = M.load_manifest(manifest_file)
        bad = sorted(set(manifest["benchmark"].astype(str)) - {spec.benchmark})
        if bad:
            raise ValueError(f"{manifest_file.as_posix()} has benchmark values {bad}, not {spec.benchmark!r}")
        selected = B.select_rows(manifest, args.limit)
        paths = bench_paths(root, name, args.method)
        previous = rp.read_previous_meta(paths.meta)
        cache_used = B.decode_cache_used(spec, args.method, args.decode_cache)
        settings = B.method_params_settings(args.method, mparams, args.seed, cache_used)
        check_previous(previous, name=name, method=args.method, settings=settings,
                       generation=B.generation_settings(spec, args.method, args.decode_cache))
        todo: list[int] = []
        if not args.score_only:
            writer = ResumableCSV(paths.rows, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok)
            writer.close()
            existing = read_results(paths.rows, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok)
            others = sorted(set(existing["model"]) - {expected_model_id}) if not existing.empty else []
            if others:
                raise ValueError(f"{paths.rows} holds rows of model(s) {others}, not {expected_model_id}")
            todo = B.plan_todo(selected, args.method, writer.done_keys)
        plans.append(Plan(spec, manifest_file, manifest, selected, paths, previous, todo, cache_used, settings))
        log.info("%s: %d of %d selected item(s) to score (limit %s%s) -> %s", name, len(todo), len(selected),
                 args.limit, "" if cache_used is None else f", decode cache {cache_used}", _display(paths.rows))
    return plans


def run(args: argparse.Namespace, cmd: list[str], root: Path, loader: Loader, sources: B.Sources,
        manifest_dir: Path, scoring: B.ScoringResources | None) -> int:
    started = utc_now()
    git = git_state()
    t_run = time.perf_counter()
    log.info("command: %s", shlex.join(cmd))
    log.info("git at start: %s", git)
    method = args.method
    mparams = rp.method_params(args)
    plans = make_plans(args, root, manifest_dir, mparams)
    if args.score_only:
        return score_plans(args, cmd, plans, scoring, started, git)

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    fallback = resolve_dtype(args.fallback_dtype, device)
    device_map = rp.device_map_value(args.device_map)
    try:
        models.hf_device_map(device, device_map)
    except ValueError as e:
        log.error("%s", e)
        return 1
    if method == "pai" and "bfloat16" in (dtype, fallback):
        log.error("--method pai runs eager attention, never in bfloat16 (dtype %s, fallback %s)", dtype, fallback)
        return 1
    env_start = env_info(device)
    gpus_start = rp.gpu_devices() if device == "cuda" else []
    if env_start["gpu_name"] is not None:
        log.info("GPU %s: %.2f GiB free of %.2f GiB at start", env_start["gpu_name"], env_start["vram_free_gib"],
                 env_start["vram_total_gib"])
    log.info("env: %s", env_start)
    min_free = args.min_free_gb if args.min_free_gb is not None else (MIN_FREE_VRAM_GB if device == "cuda" else 0.0)
    loaded = B.Loaded(B.Sources(mme=sources.mme, hallusionbench=sources.hallusionbench, cache=sources.cache,
                                amber_images=args.amber_images if args.amber_images is not None
                                else sources.amber_images, download=sources.download))
    scorer = B.ItemScorer(method, mparams, args.seed, decode_cache=args.decode_cache)
    gate = TimingGate(device)
    guard = MemoryGuard(device, rp.guarded_gpus(device_map) if device == "cuda" else [0], read=cuda_memory)
    bundle: Any = None
    model_info: dict[str, Any] | None = None
    probe_info: dict[str, Any] | None = None
    loads: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    aborted: str | None = None
    per_bench: dict[str, dict[str, Any]] = {}

    def load(dt: str) -> Any:
        t0 = time.perf_counter()
        b = loader(args.model, device, dt, **rp.loader_kwargs("letterbox", device_map))
        loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
        log.info("loaded %s in %s in %.1f s (device_map %s)", args.model, dt, loads[-1]["load_s"], device_map)
        return b

    first = next((pl for pl in plans if pl.todo), None)
    try:
        if first is not None:
            if device == "cuda" and min_free > 0:
                try:
                    rp.vram_guard(min_free, device_map)
                except RuntimeError as e:
                    log.error("%s", e)
                    return 1
            if device == "cuda":
                for i in rp.guarded_gpus(device_map):
                    torch.cuda.reset_peak_memory_stats(i)
            probe_df = first.selected.iloc[first.todo[:N_PROBE]]
            probe_records = list(B.iter_records(first.spec.name, probe_df, loaded))
            loaded_dtypes: list[str] = []

            def probe(dt: str) -> list[torch.Tensor]:
                nonlocal bundle
                if bundle is None or bundle.dtype != dt:
                    if bundle is not None:
                        bundle.unload()
                    bundle = load(dt)
                    loaded_dtypes.append(dt)
                out: list[torch.Tensor] = []
                for rec in probe_records:
                    out.extend(scorer.probe_logits(bundle, first.spec, rec))
                return out

            dtypes = [dtype] if dtype == fallback else [dtype, fallback]
            chosen = finite_probe(probe, dtypes)
            probe_info = {"dtypes_tried": dtypes[: dtypes.index(chosen) + 1], "chosen": chosen,
                          "benchmark": first.spec.name, "n_probe_items": len(probe_records), "loaded": loaded_dtypes}
            log.info("token ids: %s; %d LLM layers", bundle.token_report, bundle.n_layers)
            guard.set_baseline()

        for pl in plans:
            stats = {"n_scored": 0, "n_written": 0, "fallbacks": [], "aborted": None, "dataset": None}
            per_bench[pl.spec.name] = stats
            if not pl.todo or aborted:
                continue
            stats["dataset"] = B.dataset_info(pl.spec.name, loaded)
            writer = ResumableCSV(pl.paths.rows, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok)
            with bench_log(pl.paths.log):
                try:
                    log.info("== %s: %d item(s), method %s%s, prompt %s", pl.spec.name, len(pl.todo), method,
                             "" if pl.decode_cache is None else f" (decode cache {pl.decode_cache})",
                             B.user_text_template(pl.spec))
                    todo_df = pl.selected.iloc[pl.todo].reset_index(drop=True)
                    t_start = time.perf_counter()
                    records = B.iter_records(pl.spec.name, todo_df, loaded)
                    for k, (pos, record) in enumerate(zip(pl.todo, records, strict=True), 1):
                        want = (str(pl.selected.at[pos, "split"]), str(pl.selected.at[pos, "question_id"]))
                        if (record["split"], record["question_id"]) != want:
                            raise RuntimeError(f"record {record['split']} q{record['question_id']} != selected {want}")
                        where = f"{pl.spec.name} {record['split']} q{record['question_id']}"
                        greedy = pl.spec.kind == B.YESNO and pos < B.N_GREEDY_CHECK
                        row = scorer.score(bundle, pl.spec, record, gate, greedy)
                        if row is None:
                            primary = bundle.dtype
                            if primary == fallback:
                                raise RuntimeError(f"non-finite logits in {primary} on {where}")
                            log.warning("%s gave NaN/inf logits on %s: FALLING BACK TO %s for this item only, then "
                                        "reloading %s", primary, where, fallback, primary)
                            fb = {"split": record["split"], "question_id": record["question_id"], "from": primary,
                                  "to": fallback, "scope": FALLBACK_SCOPE}
                            fallbacks.append({"benchmark": pl.spec.name, **fb})
                            stats["fallbacks"].append(fb)
                            bundle.unload()
                            bundle = load(fallback)
                            row = scorer.score(bundle, pl.spec, record, gate, greedy)
                            if row is None:
                                raise RuntimeError(f"non-finite logits in {bundle.dtype} on {where}")
                            bundle.unload()
                            bundle = load(primary)
                        stats["n_written"] += writer.write_rows([row])
                        stats["n_scored"] = k
                        try:
                            guard.check(where)
                        except VRAMExhausted as e:
                            aborted = str(e)
                            stats["aborted"] = aborted
                            log.error("ABORTING the run: %s", e)
                        if aborted or k % PROGRESS_EVERY == 0 or k == len(pl.todo):
                            rate = (time.perf_counter() - t_start) / k
                            log.info("[%s %d/%d] %.2f s per item, ETA %.1f min%s", pl.spec.name, k, len(pl.todo), rate,
                                     rate * (len(pl.todo) - k) / 60, rp.progress_memory(guard.last))
                        if aborted:
                            break
                finally:
                    writer.close()
        if bundle is not None:
            model_info = bundle.info()
    finally:
        if bundle is not None:
            bundle.unload()
    gate.log_summary()

    max_alloc = rp.peak_alloc_gib(device, bool(loads))
    max_alloc_devices = rp.peak_alloc_per_device(device, bool(loads))
    timing = gate.summary()
    memory = guard.summary()
    worst = 0
    for pl in plans:
        stats = per_bench[pl.spec.name]
        df = B.rows_for_selection(read_results(pl.paths.rows, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok),
                                  pl.selected, method)
        greedy = B.greedy_summary(df) if pl.spec.kind == B.YESNO else None
        rows_dtypes = sorted(set(df["dtype"])) if not df.empty else []
        prev = pl.previous
        info = model_info
        info_source: str | None = "this run" if info is not None else None
        if info is None and isinstance(prev.get("model_info"), dict):
            info, info_source = prev["model_info"], "previous meta"
        run_dtype = None if model_info is None else model_info.get("dtype")
        this_run = {"started_at_utc": started, **git, "command": shlex.join(cmd), "device": device,
                    "device_map": device_map, "dtype": run_dtype, "gpu_name": env_start["gpu_name"],
                    "n_items_scored": stats["n_scored"], "n_rows_written": stats["n_written"],
                    "model_loads": loads, "max_memory_allocated_gib": max_alloc, "fallbacks": stats["fallbacks"],
                    "aborted": stats["aborted"], "method_stats": dict(scorer.stats) if mparams is not None else None,
                    "decode_cache_flag": args.decode_cache, "decode_cache": pl.decode_cache}
        runs = prev.get("runs") if isinstance(prev.get("runs"), list) else []
        n_layers = info.get("n_layers") if info else None
        meta = {
            "script": SCRIPT,
            "experiment": EXPERIMENT,
            "benchmark": pl.spec.name,
            "benchmark_spec": pl.spec.describe(),
            "kind": pl.spec.kind,
            "model": args.model,
            "model_id": models.model_id(args.model),
            "method": method,
            "method_settings": pl.settings,
            "method_params": rp.describe_method(method, mparams, int(n_layers) if n_layers is not None else None),
            "method_seed_rule": decoding.METHOD_SEED_RULE if method == "vcd" else None,
            "method_summary": B.method_row_summary(df),
            "decode_cache": pl.decode_cache,
            "decode_cache_flag": args.decode_cache,
            "decode_cache_rule": "vcd / pai on a generative benchmark: on = a KV cache per stream (vlmhall.decoding."
                                 "Stream), off = cache-free; None = does not apply (greedy, or yes/no items scored at "
                                 "the first answer position)",
            "generation": B.generation_settings(pl.spec, method, args.decode_cache),
            "key_columns": list(B.KEY_COLS),
            "limit": args.limit,
            "seed": args.seed,
            "image_mode": "letterbox",
            "device": device,
            "device_map": device_map,
            "dtype": run_dtype if run_dtype is not None else (rows_dtypes[0] if len(rows_dtypes) == 1 else None),
            "dtype_this_run": run_dtype,
            "dtype_requested": args.dtype,
            "fallback_dtype": fallback,
            "dtypes_in_rows": rows_dtypes,
            "dtype_probe": probe_info,
            "fallbacks": stats["fallbacks"],
            "fallback_scope": FALLBACK_SCOPE,
            "model_loads_this_run": loads,
            "model_info": info,
            "model_info_source": info_source,
            "token_ids": None if info is None else info.get("token_ids"),
            "gpu": {"name": env_start["gpu_name"], "vram_total_gib": env_start["vram_total_gib"],
                    "vram_free_gib_start": env_start["vram_free_gib"], "max_memory_allocated_gib_end": max_alloc,
                    "max_memory_allocated_gib_end_per_gpu": max_alloc_devices, "devices_start": gpus_start,
                    "min_free_gb_required": min_free if device == "cuda" else None},
            "latency": {**B.latency_summary(df), "source": "runtime_s / n_forwards / n_new_tokens of this selection's "
                        "rows in rows.csv (per-sample latency, R4.5)"},
            "timing_this_run": timing,
            "memory_guard_this_run": memory,
            "aborted": stats["aborted"],
            "greedy_check": greedy,
            "counts": {"n_selected": len(pl.selected), "n_rows_done": len(df), "complete": len(df) == len(pl.selected),
                       "n_todo_this_run": len(pl.todo), "n_scored_this_run": stats["n_scored"],
                       "n_rows_written_this_run": stats["n_written"]},
            "dataset": stats["dataset"] if stats["dataset"] is not None else prev.get("dataset"),
            "outputs": {"rows": _display(pl.paths.rows), "meta": _display(pl.paths.meta),
                        "log": _display(pl.paths.log)},
            "wall_s_this_run": time.perf_counter() - t_run,
            "runs": [*runs, this_run],
        }
        with bench_log(pl.paths.log):
            write_meta(pl.paths.meta, meta, manifest=pl.manifest_file, env=env_start, argv=cmd, started_at=started,
                       git=git)
            lat = meta["latency"]
            log.info("%s: %d of %d rows done (%d written this run); s per sample %s, s per forward %s%s; meta %s",
                     pl.spec.name, len(df), len(pl.selected), stats["n_written"], lat.get("mean_s_per_sample"),
                     lat.get("s_per_forward"), f"; greedy check {greedy['agree']}/{greedy['n']} "
                     f"({'PASS' if greedy['passed'] else 'FAIL'})" if greedy else "", _display(pl.paths.meta))
            if greedy is not None and not greedy["passed"] and len(df):
                log.error("%s: greedy agreement %d/%d is below %d/%d (H5)", pl.spec.name, greedy["agree"],
                          greedy["n"], B.GREEDY_MIN_AGREE, B.GREEDY_OF)
                worst = max(worst, EXIT_GREEDY)
    if aborted:
        log.error("stopped by the memory guard; exit code %d. Rerun the same command to resume", EXIT_VRAM_ABORT)
        return EXIT_VRAM_ABORT
    if not args.no_score:
        status = score_plans(args, cmd, plans, scoring, started, git)
        if status:
            worst = max(worst, status)
    return worst


def score_plans(args: argparse.Namespace, cmd: list[str], plans: Sequence[Plan], scoring: B.ScoringResources | None,
                started: str, git: Mapping[str, Any]) -> int:
    """Score every plan's rows (this selection, this method) into its scores.json; EXIT_SCORE_FAILED if any failed."""
    res = scoring if scoring is not None else B.ScoringResources()
    status = 0
    for pl in plans:
        df = B.rows_for_selection(read_results(pl.paths.rows, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok),
                                  pl.selected, args.method)
        if df.empty:
            log.warning("%s: no rows to score in %s", pl.spec.name, _display(pl.paths.rows))
            continue
        try:
            scored = B.score_benchmark(pl.spec, df, pl.manifest, res)
        except (NLPUnavailable, OSError, RuntimeError, ValueError, KeyError) as e:
            log.error("%s: scoring failed: %s", pl.spec.name, e)
            status = EXIT_SCORE_FAILED
            continue
        meta_prev = rp.read_previous_meta(pl.paths.meta)
        out = {"script": SCRIPT, "experiment": EXPERIMENT, "benchmark": pl.spec.name, "model": args.model,
               "model_id": models.model_id(args.model), "method": args.method, "method_settings":
               meta_prev.get("method_settings"), "limit": args.limit,
               "rows": {"path": _display(pl.paths.rows), "sha256": sha256_file(pl.paths.rows), "n_rows_scored":
                        len(df), "n_selected": len(pl.selected), "complete": len(df) == len(pl.selected)},
               "latency": B.latency_summary(df), "greedy_check": B.greedy_summary(df) if pl.spec.kind == B.YESNO
               else None, **scored}
        write_meta(pl.paths.scores, out, manifest=pl.manifest_file, argv=cmd, started_at=started, git=dict(git))
        log.info("%s scores (%d rows%s): %s -> %s", pl.spec.name, len(df),
                 "" if len(df) == len(pl.selected) else f" of {len(pl.selected)}", B.headline(pl.spec, scored),
                 _display(pl.paths.scores))
    return status


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, sources: B.Sources | None = None,
         manifest_dir: str | Path = M.MANIFEST_DIR, scoring: B.ScoringResources | None = None,
         root: Path = PROJECT_ROOT) -> int:
    """CLI entry point; `loader`, `sources` (datasets, caches), `manifest_dir` and `scoring` are injectable (tests)."""
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    models.model_id(args.model)
    names = B.parse_benchmarks(args.benchmark)
    missing = [n for n in names if not M.manifest_path(n, manifest_dir).is_file()]
    if missing:
        print(f"ERROR: manifest(s) not found in {Path(manifest_dir).as_posix()}: {missing}", file=sys.stderr)
        return 1
    out_root = bench_root(args.out, args.model, root)
    out_root.mkdir(parents=True, exist_ok=True)
    tag = "score" if args.score_only else args.method
    logger = setup_logging(out_root / f"run_bench_{tag}.log")
    try:
        return run(args, cmd, out_root, loader or models.load_model, sources or B.Sources(), Path(manifest_dir),
                   scoring)
    except ValueError as e:
        log.error("%s", e)
        return 1
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
