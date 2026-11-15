"""RQ3 one-pass feature runner (SPEC R3.1, R2.1; H4, H5, I6): per-layer image-attention mass and the logit lens at the
first answer position, from one eager forward per question (no generation), on a frozen yes/no manifest.

Manifests: POPE (pope_full_9000, pope_analysis_1500, or any POPE manifest; images from lmms-lab/POPE) and AMBER
discriminative (amber_disc; images from --amber-images, default <data cache>/amber/image, via vlmhall.data.amber, the
loader vlmhall.bench uses). The benchmark is read from the manifest's benchmark column. Each question (manifest
order, the first --limit rows) is shown the RQ1 `original` condition (the bundle's letterbox canvas: 448 qwen /
internvl, 336 llava) with the project prompt (bundle.build_inputs, as run_pope / run_bench score these benchmarks) and
gets ONE forward with eager attention in the LLM decoder (the vision tower keeps the loader's sdpa) on unquantized
weights (I6). In that forward (vlmhall.rq3_features):
- attn_img_L<l>: layer l's answer-query attention on the image-token keys, mean over heads (vlmhall.attention.
  capture_attention; each layer is reduced inside its hook, so no attention map is kept);
- lens_gap_L<l>: layer l's output hidden state at the answer position through the model's final norm and lm_head,
  yes / no logit = logsumexp over the single-token variants, gap = yes - no (the logit lens);
- the final yes_logit / no_logit / p_yes / pred_answer from the model's own logits (vlmhall.scoring).
The first N_GREEDY_CHECK (10) selected questions also get the H5 greedy-decoding check (bundle.greedy_generate under
eager attention, after the scored forward); agreement below 9/10 gives exit code 2.

Rows (rows.csv; key (benchmark, split, question_id), condition always "original"; vlmhall.rq3_features.row_columns):
appended with flush + fsync per question; a rerun drops torn or non-finite rows and scores only missing keys. Each
row also records ref_p_yes / ref_abs_diff_p_yes = |p_yes(eager) - p_yes(reference, sdpa)| when the reference rows
(--ref-rows; default results/<model>/rq1/rows.csv, condition original, for POPE and
results/<model>/bench/amber_disc/rows.csv, method greedy, for AMBER) have the key, and attn_mass_sum_err = max over
layers of |image + text mass - 1| (eager sanity check).

Outputs (default results/<model>/rq3_features/<manifest name>/; --out takes a rows.csv path or a directory): rows.csv,
rows.meta.json (environment, command, manifest sha256, git state at run start, GPU name and VRAM, peak memory, model
load seconds, dtype, attention and lens protocol, mean s per forward and per lens from the rows, the greedy check, the
attention range check, the last-layer lens check, the reference comparison, runs[]), rows.log.

Machinery as scripts/run_rq2.py: VRAM guard before loading (--min-free-gb, default 9 GiB on CUDA), the fp16 finiteness
probe on the first questions (the eager feature forward), per-question fallback to --fallback-dtype on NaN/inf (then
the primary dtype is reloaded), the memory guard between questions (exit 3, rows kept), --device-map auto for llava on
Kaggle's T4 x2. Dtypes: never bfloat16; auto = float16 on CUDA, float32 on CPU.

Exit codes: 0 done; 1 error before scoring; 2 greedy agreement below 9/10 (H5); 3 stopped by the memory guard.

    .venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest pope_analysis_1500 --limit 5 \\
        --out checks/p4_2/qwen_pope
    .venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest amber_disc \\
        --out results/qwen/rq3_features/amber_disc
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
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

from vlmhall import attention as att  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall import models  # noqa: E402
from vlmhall import rq3_features as F  # noqa: E402
from vlmhall.data import amber, pope  # noqa: E402
from vlmhall.device import (  # noqa: E402
    DEVICES,
    DTYPES,
    MIN_FREE_VRAM_GB,
    MemoryGuard,
    TimingGate,
    VRAMExhausted,
    all_finite,
    check_free_vram,
    cuda_memory,
    env_info,
    finite_probe,
    resolve_device,
    synchronize,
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
from vlmhall.scoring import (  # noqa: E402
    GREEDY_MIN_AGREE,
    GREEDY_OF,
    N_GREEDY_CHECK,
    first_word,
    p_yes,
    predict,
    top_token,
    yes_no_logits,
    yes_no_mass,
)

log = logging.getLogger("vlmhall.run_rq3_features")

SCRIPT = "scripts/run_rq3_features.py"
EXPERIMENT = "rq3_features"
IMAGE_MODE = "letterbox"
PROGRESS_EVERY = 25
EXIT_VRAM_ABORT = rp.EXIT_VRAM_ABORT
EXIT_GREEDY = 2
POPE, AMBER = M.BENCHMARK, amber.BENCHMARK  # "pope", "amber"
# Reference rows per benchmark: (path under results/<model>/, filter column, filter value).
REFERENCES: dict[str, tuple[str, str, str]] = {
    POPE: ("rq1/rows.csv", "condition", "original"),
    AMBER: ("bench/amber_disc/rows.csv", "method", "greedy"),
}
NO_REFERENCE = "none"
ATTENTION_PROTOCOL: dict[str, str] = {
    "llm_attn_implementation": att.R2_ATTN_IMPLEMENTATION,
    "vision_attn_implementation": "unchanged (the loader's sdpa)",
    "answer_query": "the last prompt position (the first assistant position, where the yes/no logits are read)",
    "capture": "each LLM decoder layer's self_attn softmax weights, answer row, mean over heads in float32, summed "
               "over the image-token key positions (attn_img_L<l>) and over every other key (for attn_mass_sum_err); "
               "reduced inside each layer's hook, no attention map is stored",
    "image_condition": f"{F.CONDITION} (RQ1): the model's letterbox canvas",
    "quantization": "none (SPEC I6)",
}
LENS_PROTOCOL: dict[str, str] = {
    "hidden_state": "each LLM decoder layer's output hidden state at the answer position (forward hook on the layer)",
    "map": "lm_head(final_norm(h)) in the model dtype, one position (as logits_to_keep=1): the model's own map from "
           "its last hidden state to logits, so the last layer repeats the final logits",
    "score": "yes / no logit = logsumexp over the single-token yes / no variants (float32, vlmhall.scoring); "
             "lens_gap_L<l> = yes - no",
    "layers": "0-based LLM decoder layers 0 .. n_layers - 1",
}
ROWS_FORMAT: dict[str, str] = {
    "key": "(benchmark, split, question_id); condition is always 'original'",
    "attn_img_L<l>": "answer-query attention mass on the image-token keys at layer l, mean over heads (eager)",
    "lens_gap_L<l>": "logit-lens yes - no gap of layer l's output hidden state at the answer position",
    "attn_mass_sum_err": "max over layers of |image + text attention mass - 1| (1 = one softmax row)",
    "ref_p_yes": "p_yes of the reference row (sdpa) with the same key when the reference rows have it, "
                 "ref_abs_diff_p_yes = |p_yes - ref_p_yes|; empty otherwise",
    "runtime_s": "seconds of the eager forward (with both captures)", "lens_s": "seconds of the lens heads",
    "greedy_text": f"repr() of the greedy generation on the first {N_GREEDY_CHECK} selected questions (H5); else empty",
}

Loader = Callable[..., Any]
LayerCount = Callable[[str], int]


# --------------------------------------------------------------------------- CLI and pure helpers

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=Path(SCRIPT).name, description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help=f"registry name ({', '.join(models.KNOWN_MODELS)})")
    p.add_argument("--manifest", required=True,
                   help="manifest name in manifests/ (pope_full_9000, pope_analysis_1500, amber_disc) or a CSV path")
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest rows")
    p.add_argument("--out", default=None, help=f"rows CSV path, or a directory for rows.csv (default "
                                               f"results/<model>/{EXPERIMENT}/<manifest name>/rows.csv)")
    p.add_argument("--ref-rows", default=None,
                   help="reference rows.csv whose p_yes (sdpa) the eager p_yes is compared with (default "
                        "results/<model>/rq1/rows.csv for POPE, results/<model>/bench/amber_disc/rows.csv for AMBER; "
                        f"skipped if missing; '{NO_REFERENCE}' disables)")
    p.add_argument("--amber-images", default=None,
                   help="folder holding AMBER_<n>.jpg (default <data cache>/amber/image)")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--device-map", default=rp.NO_DEVICE_MAP, choices=[rp.NO_DEVICE_MAP, *models.DEVICE_MAPS],
                   help="none: the whole model on --device (default); auto: spread it over all visible GPUs "
                        "(CUDA only; llava on Kaggle's T4 x2). --min-free-gb then applies to every GPU")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on cuda/mps, float32 on cpu; never bfloat16 (eager attention)")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used for a question whose --dtype forward gives NaN/inf (never bfloat16)")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    args = p.parse_args(argv)
    for flag, value in (("--dtype", args.dtype), ("--fallback-dtype", args.fallback_dtype)):
        if value in F.FORBIDDEN_DTYPES:
            p.error(f"{flag} {value}: {F.BF16_RULE}")
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    return args


def manifest_benchmark(manifest: pd.DataFrame) -> str:
    """The manifest's one benchmark, POPE or AMBER (discriminative: yes/no answers); ValueError otherwise."""
    for c in ("benchmark", "split", "question_id", "image_id", "question", "answer"):
        if c not in manifest.columns:
            raise ValueError(f"manifest lacks column {c!r}")
    values = sorted(set(manifest["benchmark"].astype(str)))
    if len(values) != 1 or values[0] not in (POPE, AMBER):
        raise ValueError(f"the feature pass runs on one POPE or AMBER manifest, got benchmark(s) {values}")
    bad = sorted(set(manifest["answer"].map(M.normalize_answer)) - {"yes", "no"})
    if bad:
        raise ValueError(f"the feature pass needs yes/no answers; the manifest has {bad[:5]}")
    if values[0] == AMBER:
        unknown = sorted(set(manifest["split"].astype(str)) - set(amber.DIMENSIONS))
        if unknown:
            raise ValueError(f"AMBER discriminative splits are {list(amber.DIMENSIONS)}, got {unknown}")
    return values[0]


def select_rows(manifest: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """The first `limit` manifest rows (all for None), in manifest order."""
    return (manifest if limit is None else manifest.head(int(limit))).reset_index(drop=True)


def plan_todo(selected: pd.DataFrame, done_keys: set[tuple[str, ...]]) -> list[int]:
    """Positions in `selected` whose (benchmark, split, question_id) has no row yet."""
    return [pos for pos, r in enumerate(selected[list(F.KEY_COLS)].astype(str).itertuples(index=False))
            if tuple(r) not in done_keys]


def rows_for_selection(df: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = set(selected[list(F.KEY_COLS)].astype(str).itertuples(index=False, name=None))
    mask = [tuple(k) in keys for k in df[list(F.KEY_COLS)].astype(str).itertuples(index=False, name=None)]
    return df[pd.Series(mask, index=df.index, dtype=bool)].reset_index(drop=True)


def config_n_layers(name: str) -> int:
    """LLM decoder layers of a registry model from its config alone (no weights): the row columns before loading."""
    from transformers import AutoConfig

    return models.n_llm_layers(AutoConfig.from_pretrained(models.model_id(name)))


def reference_spec(arg: str | None, model: str, benchmark: str,
                   root: Path = PROJECT_ROOT) -> tuple[Path | None, str, str]:
    """(reference rows path or None, filter column, filter value) for --ref-rows."""
    rel, column, value = REFERENCES[benchmark]
    if arg == NO_REFERENCE:
        return None, column, value
    if arg is None:
        return root / "results" / model / rel, column, value
    p = Path(arg)
    return (p if p.is_absolute() else root / p), column, value


def load_reference(path: Path | None, column: str, value: str,
                   model_id: str) -> tuple[dict[F.Key, dict[str, Any]], dict[str, Any]]:
    info: dict[str, Any] = {"path": None if path is None else rp._display(path), "filter": {column: value},
                            "exists": bool(path is not None and path.exists()), "sha256": None,
                            "n_reference_rows": 0, "attn_implementation": "sdpa (the loader's)"}
    if path is None or not path.exists():
        log.info("no reference rows (%s): the eager p_yes is not compared", info["path"])
        return {}, info
    info["sha256"] = sha256_file(path)
    ref = F.reference_p_yes(read_results(path, key_cols=None, row_ok=rp.finite_p_yes), model_id, column, value)
    info["n_reference_rows"] = len(ref)
    log.info("reference: %d %s=%s rows of %s in %s", len(ref), column, value, model_id, info["path"])
    return ref, info


# --------------------------------------------------------------------------- scoring

def feature_forward(bundle: Any, inputs: Any, gate: TimingGate) -> tuple[torch.Tensor, Any, Any]:
    """One eager forward with the attention and hidden-state captures -> (final logits, attention, hidden)."""
    positions = list(inputs.image_token_positions)
    with att.capture_attention(bundle, positions) as cap, F.capture_hidden(bundle) as hid:
        with gate.measure("image"):
            logits = bundle.next_token_logits(inputs)
    return logits, cap, hid


def score_question(bundle: Any, record: Mapping[str, Any], src: rp.ImageSource, gate: TimingGate, n_layers: int,
                   greedy: bool, ref: Mapping[F.Key, Mapping[str, Any]]) -> dict[str, Any] | None:
    """The feature row of one question, or None when its logits, attention or lens values had NaN/inf."""
    where = f"{record['split']} q{record['question_id']}"
    inputs = bundle.build_inputs(record["question"], rp.show_image(bundle, record, F.CONDITION, src))
    if not inputs.image_token_positions:
        raise RuntimeError(f"{where}: no image tokens in the input; the feature pass needs the image")
    logits, cap, hid = feature_forward(bundle, inputs, gate)
    if not all_finite(logits):
        return None
    image_mass, text_mass = cap.image_mass, cap.text_mass
    synchronize(bundle.device)
    t0 = time.perf_counter()
    lens = F.lens_gaps(F.lens_yes_no(bundle, hid.states, bundle.yes_ids, bundle.no_ids))
    lens_s = time.perf_counter() - t0
    if not all_finite(image_mass + text_mass + lens):
        return None
    if len(image_mass) != n_layers or len(lens) != n_layers:
        raise RuntimeError(f"{where}: {len(image_mass)} attention / {len(lens)} lens values for {n_layers} layers")
    gt = str(record["answer"]).strip().lower()
    yes_logit, no_logit = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
    p = p_yes(yes_logit, no_logit)
    pred = predict(p)
    top_id, top_tok = top_token(logits, bundle.tokenizer)
    greedy_text = ""
    if greedy:
        with att.eager_attention(bundle):
            new_ids, text = bundle.greedy_generate(inputs)
        greedy_text = repr(text)
        if first_word(text) != pred:
            log.warning("greedy check DISAGREES %s: generated %r, logit answer %s (p_yes=%.3f, top token %r)", where,
                        text, pred, p, top_tok)
        if new_ids and new_ids[0] != top_id:
            log.warning("greedy first token %r != forward-pass argmax %r (%s)",
                        bundle.tokenizer.convert_ids_to_tokens(new_ids[0]), top_tok, where)
    key = (str(record["benchmark"]), str(record["split"]), str(record["question_id"]))
    r = ref.get(key)
    meta = record.get("meta") or {}
    row: dict[str, Any] = {
        "benchmark": record["benchmark"], "split": record["split"], "question_id": record["question_id"],
        "condition": F.CONDITION, "image_id": record["image_id"], "item_key": meta.get("item_key", ""),
        "question": record["question"], "gt_answer": gt, "pred_answer": pred, "yes_logit": yes_logit,
        "no_logit": no_logit, "p_yes": p, "correct": int(pred == gt),
        "yes_no_mass": yes_no_mass(logits, bundle.yes_ids, bundle.no_ids), "top_token": top_tok,
        "greedy_text": greedy_text, "ref_p_yes": "" if r is None else float(r["p_yes"]),
        "ref_abs_diff_p_yes": "" if r is None else abs(p - float(r["p_yes"])),
        "attn_mass_sum_err": max(abs(i + t - 1.0) for i, t in zip(image_mass, text_mass, strict=True)),
        "n_layers": n_layers, "n_visual_tokens": inputs.n_visual_tokens,
        "n_input_tokens": int(inputs.tensors["input_ids"].shape[1]), "attn_implementation": cap.attn_implementation,
        "model": bundle.model_id, "dtype": bundle.dtype, "runtime_s": round(gate.times["image"][-1], 5),
        "lens_s": round(lens_s, 5),
    }
    if r is not None and row["ref_abs_diff_p_yes"] > F.REF_TOLERANCE:
        log.warning("%s: eager p_yes %.6f vs reference sdpa p_yes %.6f (%s): |diff| %.4g > %g", where, p, r["p_yes"],
                    r["dtype"], row["ref_abs_diff_p_yes"], F.REF_TOLERANCE)
    row.update(zip(F.layer_columns(F.ATTN_PREFIX, n_layers), image_mass, strict=True))
    row.update(zip(F.layer_columns(F.LENS_PREFIX, n_layers), lens, strict=True))
    return row


def log_question(row: Mapping[str, Any], n_layers: int) -> None:
    attn = [f"{row[c]:.3g}" for c in F.layer_columns(F.ATTN_PREFIX, n_layers)]
    lens = [f"{row[c]:.3g}" for c in F.layer_columns(F.LENS_PREFIX, n_layers)]
    log.info("%s q%s: p_yes %.6f (reference %s), gt %s, %d visual of %d input tokens; image mass by layer %s; lens gap "
             "by layer %s (final gap %.4f)", row["split"], row["question_id"], row["p_yes"],
             row["ref_p_yes"] if row["ref_p_yes"] != "" else "n/a", row["gt_answer"], row["n_visual_tokens"],
             row["n_input_tokens"], attn, lens, row["yes_logit"] - row["no_logit"])


def iter_records(benchmark: str, df: pd.DataFrame, dataset: Any, amber_images: str | None) -> Iterator[dict[str, Any]]:
    if benchmark == POPE:
        return pope.iter_records(df, dataset)
    return amber.iter_records(df, images=amber_images)


# --------------------------------------------------------------------------- run

def run(args: argparse.Namespace, cmd: list[str], paths: rp.OutputPaths, loader: Loader, dataset: Any | None,
        n_layers_of: LayerCount) -> int:
    started = utc_now()
    git = git_state()  # the code that runs: the meta must not pick up a commit made during the run
    t_run = time.perf_counter()
    log.info("command: %s", shlex.join(cmd))
    log.info("git at start: %s", git)
    expected_model_id = models.model_id(args.model)
    manifest_file = M.manifest_path(args.manifest)
    manifest = M.load_manifest(manifest_file)
    try:
        benchmark = manifest_benchmark(manifest)
    except ValueError as e:
        log.error("%s", e)
        return 1
    selected = select_rows(manifest, args.limit)
    if selected.empty:
        log.error("no rows in %s", manifest_file.as_posix())
        return 1
    n_layers = int(n_layers_of(args.model))
    columns = F.row_columns(n_layers)
    log.info("manifest %s (%s): %d question(s) selected (limit %s); %d LLM layers", manifest_file.as_posix(),
             benchmark, len(selected), args.limit, n_layers)

    device = resolve_device(args.device)
    try:
        dtype = F.features_dtype(args.dtype, device, "--dtype")
        fallback = F.features_dtype(args.fallback_dtype, device, "--fallback-dtype")
    except ValueError as e:
        log.error("%s", e)
        return 1
    device_map = rp.device_map_value(args.device_map)
    try:
        models.hf_device_map(device, device_map)  # --device-map auto needs CUDA
    except ValueError as e:
        log.error("%s", e)
        return 1
    env_start = env_info(device)
    gpus_start = rp.gpu_devices() if device == "cuda" else []
    if env_start["gpu_name"] is not None:
        log.info("GPU %s: %.2f GiB free of %.2f GiB at start", env_start["gpu_name"], env_start["vram_free_gib"],
                 env_start["vram_total_gib"])
    log.info("env: %s", env_start)
    previous = rp.read_previous_meta(paths.meta)
    if previous.get("n_layers") is not None and int(previous["n_layers"]) != n_layers:
        raise ValueError(f"{paths.rows} holds rows for {previous['n_layers']} layers (its meta), not {n_layers}; "
                         "one file per (model, manifest)")
    ref_path, ref_col, ref_val = reference_spec(args.ref_rows, args.model, benchmark)
    ref, ref_info = load_reference(ref_path, ref_col, ref_val, expected_model_id)

    row_ok = F.row_check(n_layers)
    writer = ResumableCSV(paths.rows, columns, key_cols=F.KEY_COLS, row_ok=row_ok)
    existing = read_results(paths.rows, columns, key_cols=F.KEY_COLS, row_ok=row_ok)
    other_models = sorted(set(existing["model"]) - {expected_model_id}) if not existing.empty else []
    if other_models:
        writer.close()
        raise ValueError(f"{paths.rows} holds rows of model(s) {other_models}, not {expected_model_id}; "
                         "one file per (model, manifest)")
    todo = plan_todo(selected, writer.done_keys)
    log.info("%d of %d questions need scoring", len(todo), len(selected))

    gate = TimingGate(device)
    bundle: Any = None
    model_info: dict[str, Any] | None = None
    probe_info: dict[str, Any] | None = None
    attn_record: dict[str, str] | None = None
    fallbacks: list[dict[str, Any]] = []
    loads: list[dict[str, Any]] = []
    dataset_info: dict[str, Any] | None = None
    min_free = args.min_free_gb if args.min_free_gb is not None else (MIN_FREE_VRAM_GB if device == "cuda" else 0.0)
    guarded = rp.guarded_gpus(device_map) if device == "cuda" else [0]
    guard = MemoryGuard(device, guarded, read=cuda_memory)
    n_written = n_scored = 0
    aborted: str | None = None

    def load(dt: str) -> Any:
        t0 = time.perf_counter()
        b = loader(args.model, device, dt, **rp.loader_kwargs(IMAGE_MODE, device_map))
        loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
        log.info("loaded %s in %s in %.1f s (device_map %s)", args.model, dt, loads[-1]["load_s"], device_map)
        if int(b.n_layers) != n_layers:
            raise RuntimeError(f"the loaded {args.model} has {b.n_layers} LLM layers, its config says {n_layers}")
        att.decoder_layers(b)  # the hook points exist and match n_layers
        F.lens_modules(b)  # the final norm and lm_head exist
        return b

    try:
        if todo:
            if device == "cuda" and min_free > 0:
                try:
                    for i in guarded:
                        check_free_vram(min_free, i)
                except RuntimeError as e:
                    log.error("%s", e)
                    return 1
            if device == "cuda":
                for i in guarded:
                    torch.cuda.reset_peak_memory_stats(i)
            ds: Any = None
            if benchmark == POPE:
                if dataset is None:
                    ds = pope.load_pope_split()
                    dataset_info = {"dataset_id": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT,
                                    "revision": pope.dataset_revision(ds)}
                else:
                    ds = dataset
                    dataset_info = {"dataset_id": "injected", "hf_split": None, "revision": None}
                dataset_info.update({"n_rows": len(ds), "fingerprint": getattr(ds, "_fingerprint", None)})
            else:
                images = Path(args.amber_images) if args.amber_images is not None else amber.image_dir()
                dataset_info = {"repo": amber.REPO, "commit": amber.COMMIT, "images": images.as_posix(),
                                "images_url": amber.IMAGES_URL,
                                "image_status": amber.image_status(selected, images)}
            todo_df = selected.iloc[todo].reset_index(drop=True)
            src = rp.ImageSource()  # the original condition draws nothing at random

            # Warm-up forwards (the eager feature forward) that double as the fp16 finiteness probe; finite_probe
            # reloads the model in the fallback dtype on NaN/inf.
            probe_records = list(iter_records(benchmark, todo_df.head(rp.N_PROBE), ds, args.amber_images))
            loaded: list[str] = []

            def probe(dt: str) -> list[Any]:
                nonlocal bundle, attn_record
                if bundle is None or bundle.dtype != dt:
                    if bundle is not None:
                        bundle.unload()
                    bundle = load(dt)
                    loaded.append(dt)
                out: list[Any] = []
                for rec in probe_records:
                    inputs = bundle.build_inputs(rec["question"], rp.show_image(bundle, rec, F.CONDITION, src))
                    logits, cap, hid = feature_forward(bundle, inputs, TimingGate(device))
                    out.append(logits)
                    if all_finite(logits):  # the attention mass and the lens must be finite too
                        out.append(cap.image_mass)
                        out.append(F.lens_gaps(F.lens_yes_no(bundle, hid.states, bundle.yes_ids, bundle.no_ids)))
                    attn_record = {"attn_implementation": cap.attn_implementation,
                                   "previous_attn_implementation": cap.previous_attn_implementation}
                return out

            dtypes = [dtype] if dtype == fallback else [dtype, fallback]
            chosen = finite_probe(probe, dtypes)
            probe_info = {"dtypes_tried": dtypes[: dtypes.index(chosen) + 1], "chosen": chosen,
                          "n_probe_questions": len(probe_records), "probe_forward": "the eager feature forward",
                          "loaded": loaded}
            log.info("token ids: %s; %d LLM layers; attention %s", bundle.token_report, bundle.n_layers, attn_record)
            rp.log_first_inputs(bundle, probe_records[0], [F.CONDITION], src)
            guard.set_baseline()

            t_start = time.perf_counter()
            records = iter_records(benchmark, todo_df, ds, args.amber_images)
            for k, (pos, record) in enumerate(zip(todo, records, strict=True), 1):
                want = tuple(str(selected.at[pos, c]) for c in F.KEY_COLS)
                got = tuple(str(record[c]) for c in F.KEY_COLS)
                if got != want:
                    raise RuntimeError(f"record {got} != selected {want}")
                where = f"{record['split']} q{record['question_id']}"
                greedy = pos < N_GREEDY_CHECK
                row = score_question(bundle, record, src, gate, n_layers, greedy, ref)
                if row is None:
                    # Only this question is re-scored in the fallback dtype; the run then reloads the primary dtype
                    # (P1-9: a whole-run fp32 fallback doubles the weights and spills on a 12 GB GPU).
                    primary = bundle.dtype
                    if primary == fallback:
                        raise RuntimeError(f"non-finite logits, attention or lens in {primary} on {where}")
                    log.warning("%s gave NaN/inf on %s: FALLING BACK TO %s for this question only, then reloading "
                                "%s", primary, where, fallback, primary)
                    fallbacks.append({"split": record["split"], "question_id": record["question_id"], "from": primary,
                                      "to": fallback, "scope": rp.FALLBACK_SCOPE})
                    bundle.unload()
                    bundle = load(fallback)
                    row = score_question(bundle, record, src, gate, n_layers, greedy, ref)
                    if row is None:
                        raise RuntimeError(f"non-finite logits, attention or lens in {bundle.dtype} on {where}")
                    bundle.unload()
                    bundle = load(primary)
                n_written += writer.write_rows([row])  # one write + fsync per question
                n_scored = k
                if k == 1:
                    log_question(row, n_layers)
                try:
                    guard.check(where)  # between questions: an abort leaves only complete rows
                except VRAMExhausted as e:
                    aborted = str(e)
                    log.error("ABORTING the run: %s", e)
                if aborted or k % PROGRESS_EVERY == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_start) / k
                    log.info("[%d/%d] %.3f s per question, ETA %.1f min%s", k, len(todo), rate,
                             rate * (len(todo) - k) / 60, rp.progress_memory(guard.last))
                if aborted:
                    break
            model_info = bundle.info()
    finally:
        writer.close()
        if bundle is not None:
            bundle.unload()
    gate.log_summary()

    max_alloc = rp.peak_alloc_gib(device, bool(loads))
    max_alloc_devices = rp.peak_alloc_per_device(device, bool(loads))
    df = rows_for_selection(read_results(paths.rows, columns, key_cols=F.KEY_COLS, row_ok=row_ok), selected)
    greedy_check = rp.greedy_summary(df)
    timing = F.timing_summary(df)
    attn_range = F.attention_range(df, n_layers)
    lens_check = F.lens_final_check(df, n_layers)
    sum_check = F.attention_sum_check(df)
    comparison = F.reference_comparison(df, ref)
    rows_dtypes = sorted(set(df["dtype"])) if not df.empty else []
    run_dtype = None if model_info is None else model_info.get("dtype")
    model_source: str | None = "this run"
    if model_info is None:
        model_info = previous.get("model_info") if isinstance(previous.get("model_info"), dict) else None
        model_source = "previous meta" if model_info is not None else None
    if attn_record is None and isinstance(previous.get("attention"), dict):
        attn_record = {k: previous["attention"].get(k) for k in ("attn_implementation", "previous_attn_implementation")}
    timing_run = gate.summary()
    memory = guard.summary()
    side = model_info.get("image_side") if model_info else None
    fill = model_info.get("pad_fill") if model_info else None
    params = rp.run_condition_params([F.CONDITION], IMAGE_MODE, side, fill, None)
    if params is None and isinstance(previous.get("condition_params"), dict):
        params = previous["condition_params"]
    this_run = {"started_at_utc": started, **git, "command": shlex.join(cmd), "device": device,
                "device_map": device_map, "dtype": run_dtype, "gpu_name": env_start["gpu_name"],
                "n_gpus_visible": len(gpus_start), "n_questions_scored": n_scored, "n_rows_written": n_written,
                "mean_s_forward": timing_run.get("image", {}).get("mean_s"), "model_loads": loads,
                "max_memory_allocated_gib": max_alloc, "max_memory_allocated_gib_per_gpu": max_alloc_devices,
                "fallbacks": fallbacks, "memory_guard": memory, "aborted": aborted}
    runs = previous.get("runs") if isinstance(previous.get("runs"), list) else []
    meta = {
        "script": SCRIPT,
        "experiment": EXPERIMENT,
        "benchmark": benchmark,
        "model": args.model,
        "model_id": expected_model_id,
        "n_layers": n_layers,
        "condition": F.CONDITION,
        "image_mode": IMAGE_MODE,
        "limit": args.limit,
        "random_choices": "none (the original condition; one deterministic forward per question)",
        "rows_format": ROWS_FORMAT,
        "attention": {**ATTENTION_PROTOCOL, **(attn_record or {})},
        "logit_lens": LENS_PROTOCOL,
        "condition_params": params,
        "device": device,
        "device_map": device_map,
        "dtype": run_dtype if run_dtype is not None else (rows_dtypes[0] if len(rows_dtypes) == 1 else None),
        "dtype_this_run": run_dtype,
        "dtype_requested": args.dtype,
        "fallback_dtype": fallback,
        "dtype_rule": {"allowed": {k: list(v) for k, v in F.ALLOWED_DTYPES.items()}, "auto": F.AUTO_DTYPE,
                       "rule": F.BF16_RULE},
        "dtypes_in_rows": rows_dtypes,
        "dtype_probe": probe_info,
        "fallbacks": fallbacks,
        "fallback_scope": rp.FALLBACK_SCOPE,
        "model_loads_this_run": loads,
        "model_info": model_info,
        "model_info_source": model_source,
        "token_ids": None if model_info is None else model_info.get("token_ids"),
        "gpu": {"name": env_start["gpu_name"], "vram_total_gib": env_start["vram_total_gib"],
                "vram_free_gib_start": env_start["vram_free_gib"], "max_memory_allocated_gib_end": max_alloc,
                "min_free_gb_required": min_free if device == "cuda" else None,
                "min_free_gb_checked_on": guarded if device == "cuda" and min_free > 0 else [],
                "devices_start": gpus_start, "max_memory_allocated_gib_end_per_gpu": max_alloc_devices},
        "s_per_forward": {"forward": timing["runtime_s"]["mean_s"], "lens": timing["lens_s"]["mean_s"],
                          "source": "mean runtime_s / lens_s of this selection's rows in rows.csv", "detail": timing},
        "timing_this_run": timing_run,
        "memory_guard_this_run": memory,
        "aborted": aborted,
        "greedy_check": greedy_check,
        "attention_range_check": attn_range,
        "attention_sum_check": sum_check,
        "lens_final_check": lens_check,
        "reference": ref_info,
        "reference_comparison": comparison,
        "counts": {"n_selected_questions": len(selected), "n_rows_done": len(df), "complete": len(df) == len(selected),
                   "n_questions_scored_this_run": n_scored, "n_questions_todo_this_run": len(todo),
                   "n_rows_written_this_run": n_written},
        "dataset": dataset_info,
        "outputs": {"rows": rp._display(paths.rows), "meta": rp._display(paths.meta), "log": rp._display(paths.log)},
        "wall_s_this_run": time.perf_counter() - t_run,
        "runs": [*runs, this_run],
    }
    write_meta(paths.meta, meta, manifest=manifest_file, env=env_start, argv=cmd, started_at=started, git=git)
    log.info("rows: %d of %d done (%d written this run) in %s", len(df), len(selected), n_written,
             rp._display(paths.rows))
    log.info("s per forward (rows): %s; s per lens %s", timing["runtime_s"]["mean_s"], timing["lens_s"]["mean_s"])
    log.info("attention mass range [%s, %s], %d outside [0, 1]; last-layer lens vs final gap max |diff| %s (%d over "
             "%g); attention sum max err %s", attn_range["min"], attn_range["max"], attn_range["n_outside_0_1"],
             lens_check["max_abs_diff"], lens_check["n_over_tolerance"], F.LENS_TOLERANCE, sum_check["max_abs_err"])
    log.info("eager vs reference sdpa p_yes: %d matched, max |diff| %s, %d over %g", comparison["n_matched"],
             comparison["max_abs_diff"], comparison["n_over_tolerance"], F.REF_TOLERANCE)
    log.info("greedy check: %d/%d agree (%s)", greedy_check["agree"], greedy_check["n"],
             "PASS" if greedy_check["passed"] else "FAIL")
    log.info("meta written to %s", rp._display(paths.meta))
    if aborted:
        log.error("stopped by the memory guard after %d of %d questions; exit code %d. Rerun the same command to "
                  "resume", n_scored, len(todo), EXIT_VRAM_ABORT)
        return EXIT_VRAM_ABORT
    if not greedy_check["passed"]:
        log.error("greedy agreement %d/%d is below %d/%d (H5); exit code %d", greedy_check["agree"], greedy_check["n"],
                  GREEDY_MIN_AGREE, GREEDY_OF, EXIT_GREEDY)
        return EXIT_GREEDY
    return 0


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, dataset: Any | None = None,
         n_layers_of: LayerCount | None = None) -> int:
    """CLI entry point. `loader(name, device, dtype, image_mode=..[, device_map=..])`, the POPE `dataset` and
    `n_layers_of(name)` (the LLM layer count, default from the model config) are injectable (tests use fakes)."""
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    models.model_id(args.model)  # NotImplementedError before any output is created
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.exists():
        print(f"ERROR: manifest {manifest_file.as_posix()} not found", file=sys.stderr)
        return 1
    paths = rp.output_paths(args.out, args.model, f"{EXPERIMENT}/{manifest_file.stem}")
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths.log)
    try:
        return run(args, cmd, paths, loader or models.load_model, dataset, n_layers_of or config_n_layers)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
