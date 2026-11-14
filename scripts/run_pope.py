"""Score POPE questions from a frozen manifest with logit yes/no scoring (SPEC H1, H4, H5, H6, R1.1, R1.5).

For each manifest row (manifest order, filtered to --splits, then the first --limit-per-split rows of each
split, then the first --limit rows) and each condition (SPEC R1.1 names or the `rq1` preset), one forward
pass gives the next-token logits at the first assistant position; yes_logit / no_logit are the logsumexp
over the single-token yes / no variants and p_yes their 2-way softmax (vlmhall.scoring).

Conditions are applied to the bundle's letterbox canvas (side and fill from the bundle) by
vlmhall.conditions; random_image draws from the pope_full_9000 image pool through an image provider
(image_id -> dataset image). --image-mode native (qwen only, condition original only; SPEC R1.5) shows the
image at the processor's own resolution instead of the canvas and records its n_visual_tokens.

Outputs (default results/<model>/<manifest name>/, with a _native suffix in native mode; --out takes a
rows.csv path or a directory):
- rows.csv: the smoke-test CSV columns plus benchmark, one row per (benchmark, split, question_id,
  condition), appended with flush + fsync per question; a rerun drops torn rows and skips done keys.
- rows.meta.json: environment, command, manifest sha256, GPU name, VRAM at start, max_memory_allocated at
  end (null if this run loaded no model), model load seconds, dtype, token ids, mean s per image / text
  forward and the greedy agreement (both computed from the rows of this selection in rows.csv, so a resumed
  run reports them too), the image mode, every condition's fixed parameters (condition_params: blur radii,
  shuffle tile size, gray fill, the random_image pool and exclusion counts) and the visual-token counts per
  condition, plus a list of runs (each with its own load times and peak memory). The git state (commit,
  dirty tracked code) is taken when the run starts: at the top level for this run, and in each runs[] entry
  for that segment, so a resumed run keeps the commit every segment ran.
- rows.log: the run log (appended).

Before scoring: a VRAM guard on CUDA (--min-free-gb, default 9 GiB, on GPU 0; with --device-map auto on every
visible GPU), and the fp16 finiteness probe on the first questions to score, falling back to --fallback-dtype on
NaN/inf logits. Logits are also checked per question: a question with NaN/inf logits is re-scored in
--fallback-dtype and the run then reloads the primary dtype (fallback scope "question"; the meta lists each
fallback with its conditions), so a float32 copy never stays loaded (P1-9: qwen in float32 needs 14 GiB, which
spills on a 12 GB GPU). The first 10 selected questions get a greedy-decoding check (H5) in every condition.

During scoring (CUDA, P1-9): every progress line logs allocated / reserved / peak / free GiB; after every question
a memory guard (vlmhall.device.MemoryGuard, on the guarded GPUs) warns once if reserved memory grows more than
1 GiB above its post-warm-up level, and stops the run cleanly if less than 0.5 GiB of VRAM is free (rows written
so far are kept; rerun to resume). The meta records the guard's readings (memory_guard_this_run).

--device-map auto (CUDA only, needs accelerate) spreads the model over all visible GPUs (llava-1.5-7b on
Kaggle's T4 x2); the default `none` puts the whole model on --device. The meta records the device_map, the
model's placement (modules per GPU), and free VRAM at start and peak allocation at end for every visible GPU.

--method vcd | pai (SPEC R4.1, R4.2; vlmhall.decoding.vcd / .pai, settings from the official repos, cited there and
in external/README.md) scores condition original only (letterbox canvas) with the method instead of the plain
logits. The rows carry METHOD_EXTRA_COLUMNS, and their condition is the method's scoring:
- vcd: yes / no from the VCD scores at the first answer position ((1 + alpha) * l(v) - alpha * l(v'), -inf outside
  the beta plausibility set; v' = the diffusion-noised image); vcd_sample: VCD's published protocol, sampling from
  those scores (per-question seeded generator) up to --vcd-max-new-tokens, answer read with VCD's POPE parser. Both
  rows of a question share the noise and the first-step yes / no logits.
- pai: yes / no from the PAI scores at the first answer position (CFG gamma over the image and text-only forwards,
  image-attention boost alpha in the chosen layers; --pai-first-token official reproduces the official code, which
  does not boost the first answer token when CFG is on). PAI decodes greedily, so no sampled row.
yes_logit / no_logit / p_yes / top_token / yes_no_mass are of the method scores; yes_plausible / no_plausible say
whether any yes / no variant is inside the plausibility set (if neither is, two_way_fallback = 1 and yes / no come from
the unmasked scores). runtime_s / n_forwards cover the row's forwards (vcd_sample: the whole generation). The H5
greedy check decodes greedily under the method. Default output: results/<model>/<manifest name>_<method>/.

Exit codes: 0 done; 1 error before scoring (bad arguments, too little free VRAM); 2 greedy agreement below
9/10; 3 stopped by the memory guard (less than 0.5 GiB VRAM free during scoring; the meta is written).

    .venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 \\
        --conditions original,no_image --limit 20 --out results/qwen/regression20/rows.csv
    .venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original \
        --image-mode native --limit-per-split 100 --out results/qwen/native300/rows.csv
    .venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --method vcd --limit 10 \
        --out checks/vcd_qwen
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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from vlmhall import decoding, models  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall.conditions import (  # noqa: E402
    RANDOM_IMAGE_POOL_MANIFEST,
    SEED_RULE,
    TEXT_CONDITIONS,
    ConditionContext,
    ImageProvider,
    RandomImagePool,
    condition_params,
    get_condition,
    letterbox,
    parse_conditions,
)
from vlmhall.data import pope  # noqa: E402
from vlmhall.decoding import pai, vcd  # noqa: E402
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
    format_memory,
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
IMAGE_MODES = models.IMAGE_MODES  # letterbox (the canvas) | native (the processor's own resolution, R1.5)
NATIVE_CONDITIONS = ("original",)
NATIVE_SUFFIX = "_native"
ROWS_NAME = "rows.csv"
N_PROBE = 2  # questions used for warm-up and the dtype finiteness probe (smoke test --probe default)
PROGRESS_EVERY = 25
GiB = float(2**30)
ITEM_SEED_RULE = SEED_RULE  # per (split, question_id, condition); see vlmhall.conditions.condition_rng
NO_DEVICE_MAP = "none"  # --device-map value for "the whole model on --device" (load_model device_map=None)
# A per-question NaN/inf re-scores only that question in --fallback-dtype; the run then reloads the primary dtype.
FALLBACK_SCOPE = "question"
EXIT_VRAM_ABORT = 3  # the memory guard stopped the run (too little free VRAM); rows so far are kept
GREEDY_METHOD = "greedy"  # --method default: plain logit scoring of --conditions
# --method vcd | pai: extra columns, the row conditions (one per scoring), and the image condition they score.
METHOD_EXTRA_COLUMNS: tuple[str, ...] = ("method", "yes_plausible", "no_plausible", "two_way_fallback",
                                         "generated_text", "n_new_tokens", "n_forwards")
METHOD_ROW_COLUMNS: tuple[str, ...] = (*ROW_COLUMNS, *METHOD_EXTRA_COLUMNS)
METHOD_CONDITIONS: dict[str, tuple[str, ...]] = {"vcd": ("vcd", "vcd_sample"), "pai": ("pai",)}
METHOD_IMAGE_CONDITIONS: tuple[str, ...] = ("original",)

Loader = Callable[..., Any]  # loader(name, device, dtype, image_mode=..[, device_map=..]) -> bundle


# --------------------------------------------------------------------------- CLI and pure helpers

def parse_args(argv: Sequence[str] | None = None, *, default_conditions: str = DEFAULT_CONDITIONS,
               default_out: str = "results/<model>/<manifest name>/rows.csv",
               prog: str | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help=f"registry name ({', '.join(models.KNOWN_MODELS)})")
    p.add_argument("--manifest", required=True, help="manifest name in manifests/ (e.g. pope_analysis_1500) or a "
                                                      "CSV path")
    p.add_argument("--conditions", default=default_conditions,
                   help=f"comma-separated SPEC R1.1 condition names, or the preset rq1 (default {default_conditions})")
    p.add_argument("--splits", default=",".join(M.POPE_SPLITS), help="comma-separated POPE splits to keep")
    p.add_argument("--limit-per-split", type=int, default=None,
                   help="only the first K manifest rows of each selected split (applied before --limit)")
    p.add_argument("--limit", type=int, default=None, help="only the first K selected manifest rows")
    p.add_argument("--image-mode", default="letterbox", choices=list(IMAGE_MODES),
                   help="letterbox: the model's square canvas (default); native: the processor's own resolution, "
                        "no letterbox (qwen only, condition original only; SPEC R1.5)")
    p.add_argument("--out", default=None, help=f"rows CSV path, or a directory for rows.csv (default {default_out}; "
                                               f"{NATIVE_SUFFIX} is appended to the directory in native mode)")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--device-map", default=NO_DEVICE_MAP, choices=[NO_DEVICE_MAP, *models.DEVICE_MAPS],
                   help="none: the whole model on --device (default); auto: spread it over all visible GPUs "
                        "(CUDA only; e.g. llava on Kaggle's T4 x2). --min-free-gb then applies to every GPU")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on cuda/mps, bfloat16 on cpu")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used if --dtype gives NaN/inf logits")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    p.add_argument("--seed", type=int, default=0, help="seed for stochastic conditions (per-item seeds derive from it)")
    p.add_argument("--method", default=GREEDY_METHOD, choices=list(decoding.METHODS),
                   help="greedy: plain logit scoring of --conditions (default); vcd / pai: score condition original "
                        "with VCD / PAI (SPEC R4.1, R4.2; settings below default to the official POPE settings)")
    g = p.add_argument_group("VCD (--method vcd; defaults: the official LLaVA-1.5 POPE script, "
                             "vlmhall/decoding/vcd.py)")
    g.add_argument("--vcd-alpha", type=float, default=vcd.POPE.alpha, help="contrast strength alpha")
    g.add_argument("--vcd-beta", type=float, default=vcd.POPE.beta, help="adaptive plausibility cutoff beta")
    g.add_argument("--vcd-noise-step", type=int, default=vcd.POPE.noise_step,
                   help=f"diffusion noise step of v' (0..{vcd.NUM_DIFFUSION_STEPS - 1})")
    g.add_argument("--vcd-max-new-tokens", type=int, default=vcd.POPE.max_new_tokens,
                   help="cap of the sampled answer (vcd_sample rows)")
    g = p.add_argument_group("PAI (--method pai; defaults: the official POPE command, vlmhall/decoding/pai.py)")
    g.add_argument("--pai-alpha", type=float, default=pai.POPE.alpha, help="image-attention boost alpha")
    g.add_argument("--pai-gamma", type=float, default=pai.POPE.gamma, help="CFG gamma (1 = no CFG)")
    g.add_argument("--pai-start-layer", type=int, default=pai.POPE.start_layer, help="first boosted layer (0-based)")
    g.add_argument("--pai-end-layer", type=int, default=pai.POPE.end_layer,
                   help="boosted layers end here (exclusive); default: the model's layer count (32 for llava, the "
                        "published value)")
    g.add_argument("--pai-first-token", default=pai.POPE.first_token, choices=list(pai.FIRST_TOKEN_POLICIES),
                   help="official: as the official code, no boost at the first answer token when CFG is on; "
                        "always: boost every decoding step")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        p.error(f"--limit-per-split must be >= 1, got {args.limit_per_split}")
    if args.seed < 0:
        p.error(f"--seed must be >= 0, got {args.seed}")
    try:
        method_params(args)
    except ValueError as e:
        p.error(str(e))
    return args


def method_params(args: argparse.Namespace) -> vcd.VCDParams | pai.PAIParams | None:
    """The --method's settings (None for greedy); ValueError for invalid values."""
    method = getattr(args, "method", GREEDY_METHOD)
    if method == "vcd":
        return vcd.VCDParams(alpha=args.vcd_alpha, beta=args.vcd_beta, noise_step=args.vcd_noise_step,
                             max_new_tokens=args.vcd_max_new_tokens)
    if method == "pai":
        return pai.PAIParams(alpha=args.pai_alpha, gamma=args.pai_gamma, start_layer=args.pai_start_layer,
                             end_layer=args.pai_end_layer, first_token=args.pai_first_token)
    if method != GREEDY_METHOD:
        raise ValueError(f"unknown method {method!r}")
    return None


def method_settings(method: str, params: vcd.VCDParams | pai.PAIParams | None, seed: int) -> dict[str, Any] | None:
    """What must not change between segments of one method rows file (checked against the previous meta)."""
    if params is None:
        return None
    out = {"method": method, **params.settings()}
    if method == "vcd":
        out["seed"] = int(seed)  # the noise and the samples derive from it
    return out


def check_method(method: str, conditions: Sequence[str], conditions_arg: str, default_conditions: str,
                 image_mode: str, script: str) -> list[str]:
    """The image conditions a run scores: --conditions for greedy; condition original for vcd / pai (which run from
    scripts/run_pope.py on the letterbox canvas only). ValueError otherwise."""
    if method == GREEDY_METHOD:
        return list(conditions)
    if Path(script).name != Path(SCRIPT).name:
        raise ValueError(f"--method {method} runs from {SCRIPT} only, not {script}")
    if image_mode != "letterbox":
        raise ValueError(f"--method {method} scores the letterbox canvas only, not image mode {image_mode!r}")
    if conditions_arg != default_conditions and list(conditions) != list(METHOD_IMAGE_CONDITIONS):
        raise ValueError(f"--method {method} scores condition(s) {list(METHOD_IMAGE_CONDITIONS)} only, got "
                         f"{list(conditions)}")
    return list(METHOD_IMAGE_CONDITIONS)


def check_image_mode(model: str, image_mode: str, conditions: Sequence[str]) -> None:
    """Native mode is qwen only and condition original only (R1.5); ValueError otherwise."""
    models.check_image_mode(model, image_mode)
    if image_mode == "native" and list(conditions) != list(NATIVE_CONDITIONS):
        raise ValueError(f"--image-mode native runs only the condition(s) {list(NATIVE_CONDITIONS)}, "
                         f"got {list(conditions)}")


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


def output_paths(out: str | Path | None, model: str, experiment: str, root: Path = PROJECT_ROOT) -> OutputPaths:
    """rows.csv, rows.meta.json and rows.log locations.

    out None -> root/results/<model>/<experiment>/rows.csv (experiment: the manifest name, or rq1 for
    run_rq1.py; default_experiment adds the native suffix); a path ending in .csv is the rows file; any
    other path is a directory that gets rows.csv. Relative paths are taken from the project root.
    """
    if out is None:
        rows = root / "results" / model / experiment / ROWS_NAME
    else:
        p = Path(out)
        if not p.is_absolute():
            p = root / p
        rows = p if p.suffix.lower() == ".csv" else p / ROWS_NAME
    return OutputPaths(rows=rows, meta=rows.with_name(f"{rows.stem}.meta.json"), log=rows.with_suffix(".log"))


def default_experiment(base: str, image_mode: str, method: str = GREEDY_METHOD) -> str:
    """Default results/<model>/<experiment>/ name: native-mode rows never share a file with canvas rows, and a
    method's rows never share one with plain logit rows (<base>_<method>)."""
    name = f"{base}{NATIVE_SUFFIX}" if image_mode == "native" else base
    return name if method == GREEDY_METHOD else f"{name}_{method}"


def select_rows(manifest: pd.DataFrame, splits: Sequence[str], limit: int | None,
                limit_per_split: int | None = None) -> pd.DataFrame:
    """Manifest rows in the given splits, in manifest order; then the first `limit_per_split` rows of each
    split (still in manifest order); then the first `limit` of those."""
    sel = manifest[manifest["split"].isin(list(splits))]
    if limit_per_split is not None:
        sel = sel.groupby("split", sort=False, group_keys=False).head(limit_per_split)
    if limit is not None:
        sel = sel.head(limit)
    return sel.reset_index(drop=True)


def image_row_index(pool_manifest: pd.DataFrame) -> dict[str, int]:
    """image_id -> the smallest row_index of a manifest row showing it (where the provider loads it from)."""
    out: dict[str, int] = {}
    for img, idx in zip(pool_manifest["image_id"].astype(str), pool_manifest["row_index"], strict=True):
        idx = int(idx)
        if img not in out or idx < out[img]:
            out[img] = idx
    return out


def make_image_provider(ds: Any, rows: Mapping[str, int]) -> ImageProvider:
    """image_id -> PIL image from the POPE dataset (checks the dataset row shows that image)."""
    n_rows = len(ds)

    def provide(image_id: str) -> Any:
        if image_id not in rows:
            raise KeyError(f"image {image_id!r} is not in the random_image pool")
        idx = rows[image_id]
        if not 0 <= idx < n_rows:
            raise IndexError(f"row_index {idx} of image {image_id} is outside the dataset ({n_rows} rows)")
        src = ds[idx]
        if str(src["image_source"]) != image_id:
            raise ValueError(f"dataset row {idx} shows {src['image_source']}, the pool manifest says {image_id}; "
                             "wrong dataset revision?")
        return src["image"]

    return provide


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
    """Mean and max runtime_s per forward kind ("image" / "text") over the given rows, plus by_condition."""
    out: dict[str, dict[str, Any]] = {}
    for kind in ("image", "text"):
        if df.empty:
            ts = pd.Series(dtype=float)
        else:
            is_text = df["condition"].isin(list(TEXT_CONDITIONS))
            ts = pd.to_numeric(df.loc[is_text if kind == "text" else ~is_text, "runtime_s"])
        out[kind] = {"n": len(ts), "mean_s": float(ts.mean()) if len(ts) else None,
                     "max_s": float(ts.max()) if len(ts) else None}
    by_condition: dict[str, Any] = {}
    if not df.empty:
        for cond, g in df.groupby("condition", sort=False):
            ts = pd.to_numeric(g["runtime_s"])
            by_condition[str(cond)] = {"n": len(ts), "mean_s": float(ts.mean()), "max_s": float(ts.max())}
    out["by_condition"] = by_condition
    return out


def visual_token_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """min / max / mean n_visual_tokens per condition over the given rows."""
    out: dict[str, dict[str, Any]] = {}
    if df.empty:
        return out
    for cond, g in df.groupby("condition", sort=False):
        n = pd.to_numeric(g["n_visual_tokens"])
        out[str(cond)] = {"n_rows": len(n), "min": int(n.min()), "max": int(n.max()), "mean": float(n.mean())}
    return out


def method_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per method condition over the given rows: yes ratio, plausibility and fallback counts, forwards, seconds per
    forward (summed runtime_s / summed n_forwards) and generated tokens (sampled rows)."""
    out: dict[str, dict[str, Any]] = {}
    if df.empty:
        return out
    for cond, g in df.groupby("condition", sort=False):
        n_fwd = pd.to_numeric(g["n_forwards"])
        runtime = pd.to_numeric(g["runtime_s"])
        new = pd.to_numeric(g["n_new_tokens"], errors="coerce").dropna()  # "" (first-token rows) -> NaN
        out[str(cond)] = {
            "n_rows": len(g), "yes_ratio": float((g["pred_answer"] == "yes").mean()),
            "n_yes_implausible": int((g["yes_plausible"].astype(str) == "0").sum()),
            "n_no_implausible": int((g["no_plausible"].astype(str) == "0").sum()),
            "n_two_way_fallback": int((g["two_way_fallback"].astype(str) == "1").sum()),
            "mean_forwards": float(n_fwd.mean()),
            "s_per_forward": float(runtime.sum() / n_fwd.sum()) if n_fwd.sum() > 0 else None,
            "mean_s_per_row": float(runtime.mean()),
            "mean_new_tokens": float(new.mean()) if len(new) else None,
            "max_new_tokens_seen": int(new.max()) if len(new) else None,
        }
    return out


def run_condition_params(conditions: Sequence[str], image_mode: str, side: int | None,
                         fill: Sequence[int] | None, pool_info: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """condition_params for the meta (None if the canvas side / fill are unknown, e.g. no model info)."""
    if image_mode == "native":
        return {"original": {"canvas": "native: no letterbox; the processor's own min_pixels / max_pixels "
                                       "(preprocessor_config), sides rounded to multiples of 28 px"}}
    if side is None or fill is None:
        return None
    params = condition_params(conditions, int(side), [int(v) for v in fill])
    if "random_image" in params and pool_info is not None:
        params["random_image"].update(pool_info)
    return params


def progress_memory(snap: Mapping[int, Mapping[str, float]]) -> str:
    """The memory part of a progress line ("; alloc .. GiB, reserved .. GiB, ..."; per GPU if several; "" if
    there are no CUDA readings)."""
    if not snap:
        return ""
    if len(snap) == 1:
        return f"; {format_memory(next(iter(snap.values())))}"
    return "; " + "; ".join(f"GPU {i}: {format_memory(m)}" for i, m in sorted(snap.items()))


def peak_alloc_gib(device: str, model_loaded: bool) -> float | None:
    """torch.cuda.max_memory_allocated() in GiB since the reset before loading; None off CUDA or when this run
    loaded no model (a resume with nothing to score would otherwise write 0.0 over the scoring run's peak)."""
    if device != "cuda" or not model_loaded or not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / GiB


def device_map_value(arg: str) -> str | None:
    """--device-map value -> load_model's device_map (None for "none")."""
    return None if arg == NO_DEVICE_MAP else models.check_device_map(arg)


def loader_kwargs(image_mode: str, device_map: str | None) -> dict[str, Any]:
    """Keyword arguments for loader(name, device, dtype, **kw); device_map only when one is set."""
    kw: dict[str, Any] = {"image_mode": image_mode}
    if device_map is not None:
        kw["device_map"] = device_map
    return kw


def guarded_gpus(device_map: str | None) -> list[int]:
    """GPU indices the VRAM guard checks: GPU 0, or every visible GPU when the model is spread (device_map)."""
    n = torch.cuda.device_count() if device_map is not None else 1
    return list(range(max(int(n), 1)))


def vram_guard(min_free_gb: float, device_map: str | None) -> list[float]:
    """check_free_vram(min_free_gb) on each guarded GPU (RuntimeError if one has less free); the free GiB each."""
    return [check_free_vram(min_free_gb, i) for i in guarded_gpus(device_map)]


def gpu_devices() -> list[dict[str, Any]]:
    """Name, free and total VRAM (GiB) of every visible GPU ([] without CUDA)."""
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({"index": i, "name": torch.cuda.get_device_name(i), "vram_free_gib": free / GiB,
                    "vram_total_gib": total / GiB})
    return out


def peak_alloc_per_device(device: str, model_loaded: bool) -> list[float] | None:
    """torch.cuda.max_memory_allocated(i) in GiB for every visible GPU; None as for peak_alloc_gib."""
    if device != "cuda" or not model_loaded or not torch.cuda.is_available():
        return None
    return [torch.cuda.max_memory_allocated(i) / GiB for i in range(torch.cuda.device_count())]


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

@dataclass(frozen=True)
class ImageSource:
    """What conditions need besides the bundle: the base seed, the image provider and the random_image pool."""
    seed: int = 0
    image_provider: ImageProvider | None = None
    pool: RandomImagePool | None = None


def condition_context(bundle: Any, src: ImageSource) -> ConditionContext:
    return ConditionContext(side=int(bundle.image_side), fill=tuple(bundle.pad_fill), seed=src.seed,
                            image_provider=src.image_provider, pool=src.pool)


def show_image(bundle: Any, record: Mapping[str, Any], condition: str, src: ImageSource) -> Any:
    """The image the model is shown for `condition` (None for a text-only chat).

    Native mode shows the dataset image itself (the bundle does not letterbox it); otherwise the condition
    gets the bundle's letterbox canvas.
    """
    if getattr(bundle, "image_mode", "letterbox") == "native":
        if condition not in NATIVE_CONDITIONS:
            raise ValueError(f"native image mode supports {list(NATIVE_CONDITIONS)} only, not {condition!r}")
        return record["image"]
    ctx = condition_context(bundle, src)
    canvas = letterbox(record["image"], ctx.side, ctx.fill)
    return get_condition(condition)(canvas, record, ctx)


def score_item(bundle: Any, record: Mapping[str, Any], conditions: Sequence[str], src: ImageSource,
               gate: TimingGate, greedy: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """Score one question in each condition -> (rows, conditions whose logits had NaN/inf; [] if all finite).

    Greedy check rows get greedy_text."""
    rows: list[dict[str, Any]] = []
    nonfinite: list[str] = []
    gt = str(record["answer"]).strip().lower()
    for cond in conditions:
        shown = show_image(bundle, record, cond, src)
        inputs = bundle.build_inputs(record["question"], shown)
        kind = "text" if shown is None else "image"
        with gate.measure(kind):
            logits = bundle.next_token_logits(inputs)
        runtime = gate.times[kind][-1]
        finite = all_finite(logits)
        if not finite:
            nonfinite.append(cond)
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
    return rows, nonfinite


def log_first_inputs(bundle: Any, record: Mapping[str, Any], conditions: Sequence[str], src: ImageSource) -> None:
    for cond in conditions:
        inputs = bundle.build_inputs(record["question"], show_image(bundle, record, cond, src))
        grid = inputs.tensors.get("image_grid_thw") if isinstance(inputs.tensors, Mapping) else None
        extra = f", image_grid_thw {grid[0].tolist()}" if isinstance(grid, torch.Tensor) else ""
        span = (f", image tokens at {inputs.image_token_positions[0]}..{inputs.image_token_positions[-1]}"
                if inputs.image_token_positions else "")
        n_ids = inputs.tensors["input_ids"].shape[1] if "input_ids" in inputs.tensors else None
        log.info("%s: %d visual tokens%s%s, %s input tokens; prompt_template=%r", cond, inputs.n_visual_tokens,
                 span, extra, n_ids, inputs.prompt)


@dataclass
class GreedyScorer:
    """Plain logit scoring of each condition (score_item); the default --method."""

    conditions: list[str]
    src: ImageSource

    @property
    def row_conditions(self) -> list[str]:
        return list(self.conditions)

    def probe_logits(self, bundle: Any, record: Mapping[str, Any]) -> list[torch.Tensor]:
        return [bundle.next_token_logits(bundle.build_inputs(record["question"],
                                                             show_image(bundle, record, cond, self.src)))
                for cond in self.conditions]

    def score(self, bundle: Any, record: Mapping[str, Any], missing: Sequence[str], gate: TimingGate,
              greedy: bool) -> tuple[list[dict[str, Any]], list[str]]:
        return score_item(bundle, record, missing, self.src, gate, greedy)


@dataclass
class MethodScorer:
    """--method vcd | pai on condition original: rows per METHOD_CONDITIONS (see the module docstring)."""

    method: str
    params: Any  # vcd.VCDParams | pai.PAIParams
    src: ImageSource
    stats: dict[str, int] = field(default_factory=lambda: {"first_token_forwards": 0,
                                                           "first_token_boosted_layer_calls": 0})

    @property
    def row_conditions(self) -> list[str]:
        return list(METHOD_CONDITIONS[self.method])

    def _inputs(self, bundle: Any, record: Mapping[str, Any]) -> Any:
        return bundle.build_inputs(record["question"], show_image(bundle, record, METHOD_IMAGE_CONDITIONS[0], self.src))

    def _first(self, bundle: Any, record: Mapping[str, Any], forward: decoding.Forwarder) -> Any:
        inputs = self._inputs(bundle, record)
        if self.method == "vcd":
            noise = decoding.item_generator(self.src.seed, record, "vcd", "noise")
            return vcd.first_token(bundle, inputs, self.params, noise, forward)
        uncond = bundle.build_inputs(record["question"], None) if self.params.use_cfg else None
        return pai.first_token(bundle, inputs, uncond, self.params, forward)

    def probe_logits(self, bundle: Any, record: Mapping[str, Any]) -> list[torch.Tensor]:
        """The raw forwards' logits (the method scores are -inf outside the plausibility set by design)."""
        step = self._first(bundle, record, decoding.Forwarder(bundle))
        if self.method == "vcd":
            return [step.logits, step.logits_cd]
        return [t for t in (step.cond_logits, step.uncond_logits) if t is not None]

    def _generate(self, bundle: Any, step: Any, pick: Callable[[torch.Tensor], int], max_new_tokens: int,
                  forward: decoding.Forwarder) -> decoding.DecodeResult:
        module = vcd if self.method == "vcd" else pai
        return module.generate(bundle, step, self.params, pick, max_new_tokens, forward)

    def score(self, bundle: Any, record: Mapping[str, Any], missing: Sequence[str], gate: TimingGate,
              greedy: bool) -> tuple[list[dict[str, Any]], list[str]]:
        """Rows of the `missing` method conditions of one question -> (rows, conditions with NaN/inf logits; then no
        rows, so the caller re-scores the question in the fallback dtype)."""
        first = decoding.Forwarder(bundle, gate.measure)
        step = self._first(bundle, record, first)
        if first.nonfinite:
            return [], list(missing)
        self.stats["first_token_forwards"] += first.n
        if self.method == "pai":
            self.stats["first_token_boosted_layer_calls"] += step.n_boosted_calls
            inputs, unmasked = step.cond_inputs, step.unmasked
        else:
            inputs, unmasked = step.inputs, step.diffs
        yn = decoding.masked_yes_no(step.scores, unmasked, bundle.yes_ids, bundle.no_ids)
        p = p_yes(yn.yes_logit, yn.no_logit)
        top_id, top_tok = top_token(step.scores, bundle.tokenizer)
        gt = str(record["answer"]).strip().lower()
        where = f"{record['split']} q{record['question_id']}"
        if yn.fallback:
            log.warning("%s %s: no yes / no variant inside the plausibility set (top token %r); yes / no from the "
                        "unmasked scores", self.method, where, top_tok)

        def row(cond: str, pred: str, runtime: float, n_forwards: int, greedy_text: str = "",
                generated_text: str = "", n_new_tokens: int | str = "") -> dict[str, Any]:
            return {
                "benchmark": record["benchmark"], "question_id": record["question_id"],
                "image_id": record["image_id"], "split": record["split"], "condition": cond,
                "question": record["question"], "gt_answer": gt, "pred_answer": pred, "yes_logit": yn.yes_logit,
                "no_logit": yn.no_logit, "p_yes": p, "correct": int(pred == gt), "model": bundle.model_id,
                "prompt_template": inputs.prompt, "dtype": bundle.dtype, "runtime_s": round(runtime, 5),
                "yes_no_mass": yes_no_mass(step.scores, bundle.yes_ids, bundle.no_ids), "top_token": top_tok,
                "n_visual_tokens": inputs.n_visual_tokens, "greedy_text": greedy_text, "method": self.method,
                "yes_plausible": int(yn.yes_plausible), "no_plausible": int(yn.no_plausible),
                "two_way_fallback": int(yn.fallback), "generated_text": generated_text, "n_new_tokens": n_new_tokens,
                "n_forwards": n_forwards,
            }

        rows: list[dict[str, Any]] = []
        logit_cond = self.row_conditions[0]
        if logit_cond in missing:
            pred = predict(p)
            greedy_text = ""
            if greedy:  # H5: greedy decoding under the method vs the logit answer
                fwd = decoding.Forwarder(bundle, gate.measure)
                res = self._generate(bundle, step, decoding.argmax_token, models.GREEDY_MAX_NEW_TOKENS, fwd)
                if fwd.nonfinite:
                    return [], list(missing)
                text = bundle.tokenizer.decode(res.tokens, skip_special_tokens=True)
                greedy_text = repr(text)
                if first_word(text) != pred:
                    log.warning("greedy check DISAGREES %s %s: generated %r, logit answer %s (p_yes=%.3f, top token "
                                "%r)", where, logit_cond, text, pred, p, top_tok)
                if res.tokens and res.tokens[0] != top_id:
                    log.warning("greedy first token %r != the method scores' argmax %r (%s %s)",
                                bundle.tokenizer.convert_ids_to_tokens(res.tokens[0]), top_tok, where, logit_cond)
            rows.append(row(logit_cond, pred, first.seconds, first.n, greedy_text=greedy_text))
        if self.method == "vcd" and "vcd_sample" in missing:
            fwd = decoding.Forwarder(bundle, gate.measure)
            sampler = decoding.item_generator(self.src.seed, record, "vcd", "sample")
            res = self._generate(bundle, step, lambda s: decoding.sample_token(s, sampler),
                                 self.params.max_new_tokens, fwd)
            if fwd.nonfinite:
                return [], list(missing)
            text = decoding.decode_text(bundle, res.tokens)
            if not res.stopped_on_eos:
                log.warning("vcd_sample %s: no eos after %d tokens (cap)", where, res.n_new_tokens)
            rows.append(row("vcd_sample", vcd.pope_answer(text, gt), first.seconds + fwd.seconds, first.n + fwd.n,
                            generated_text=repr(text), n_new_tokens=res.n_new_tokens))
        return rows, []


def describe_method(method: str, params: Any, n_layers: int | None) -> dict[str, Any] | None:
    """method_params for the meta (None for greedy)."""
    if params is None:
        return None
    return vcd.describe(params) if method == "vcd" else pai.describe(params, n_layers)


# --------------------------------------------------------------------------- run

def run(args: argparse.Namespace, cmd: list[str], paths: OutputPaths, conditions: list[str], splits: list[str],
        loader: Loader, dataset: Any | None, pool_manifest: Path | None = None, script: str = SCRIPT) -> int:
    started = utc_now()
    git = git_state()  # the code that runs: the meta must not pick up a commit made during the run
    t_run = time.perf_counter()
    log.info("command: %s", shlex.join(cmd))
    log.info("git at start: %s", git)
    method = getattr(args, "method", GREEDY_METHOD)
    mparams = method_params(args)
    settings = method_settings(method, mparams, args.seed)
    row_conditions = list(conditions) if mparams is None else list(METHOD_CONDITIONS[method])
    columns = ROW_COLUMNS if mparams is None else METHOD_ROW_COLUMNS
    if mparams is not None:
        log.info("method %s: settings %s (published defaults: %s)", method, settings,
                 (vcd.POPE if method == "vcd" else pai.POPE).settings())
    expected_model_id = models.model_id(args.model)
    manifest_file = M.manifest_path(args.manifest)
    selected = select_rows(M.load_manifest(manifest_file), splits, args.limit, args.limit_per_split)
    if selected.empty:
        raise ValueError(f"no rows of {manifest_file.as_posix()} in splits {splits}")
    log.info("manifest %s: %d question(s) selected (splits %s, limit per split %s, limit %s), conditions %s, "
             "image mode %s", manifest_file.as_posix(), len(selected), splits, args.limit_per_split, args.limit,
             conditions, args.image_mode)

    # random_image pool: every image of pope_full_9000, whatever manifest is being run.
    pool: RandomImagePool | None = None
    pool_df: pd.DataFrame | None = None
    pool_info: dict[str, Any] | None = None
    if "random_image" in conditions:
        pool_file = pool_manifest if pool_manifest is not None else M.manifest_path(RANDOM_IMAGE_POOL_MANIFEST)
        pool_df = M.load_manifest(pool_file)
        pool = RandomImagePool.from_manifest(pool_df, source=pool_file.stem)
        sel_records = selected[["split", "question_id", "image_id", "question"]].to_dict("records")
        pool_info = {**pool.describe(), "pool_manifest_sha256": sha256_file(pool_file),
                     "exclusion_over_selection": pool.exclusion_summary(sel_records)}
        log.info("random_image pool: %d images from %s; exclusion over the selection: %s", pool.size,
                 pool_file.as_posix(), pool_info["exclusion_over_selection"])

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    fallback = resolve_dtype(args.fallback_dtype, device)
    device_map = device_map_value(args.device_map)
    try:
        models.hf_device_map(device, device_map)  # --device-map auto needs CUDA
    except ValueError as e:
        log.error("%s", e)
        return 1
    if method == "pai" and "bfloat16" in (dtype, fallback):
        log.error("--method pai modifies attention under eager attention, which this project never runs in bfloat16 "
                  "(dtype %s, fallback %s); pass --dtype float16 or float32 (float32 on CPU)", dtype, fallback)
        return 1
    env_start = env_info(device)
    gpus_start = gpu_devices() if device == "cuda" else []
    if env_start["gpu_name"] is not None:
        log.info("GPU %s: %.2f GiB free of %.2f GiB at start", env_start["gpu_name"], env_start["vram_free_gib"],
                 env_start["vram_total_gib"])
    if len(gpus_start) > 1:
        log.info("visible GPUs: %s", [(g["index"], g["name"], round(g["vram_free_gib"], 2)) for g in gpus_start])
    log.info("env: %s", env_start)
    previous = read_previous_meta(paths.meta)
    previous_mode = previous.get("image_mode", "letterbox") if previous else None
    if previous_mode is not None and previous_mode != args.image_mode:
        raise ValueError(f"{paths.rows} holds image mode {previous_mode!r} rows (its meta), not {args.image_mode!r}; "
                         "one file per (model, experiment, image mode)")
    previous_method = previous.get("method", GREEDY_METHOD) if previous else None
    if previous_method is not None and previous_method != method:
        raise ValueError(f"{paths.rows} holds --method {previous_method!r} rows (its meta), not {method!r}; one file "
                         "per (model, experiment, method)")
    if previous and settings is not None and previous.get("method_settings") != settings:
        raise ValueError(f"{paths.rows} holds {method} rows with settings {previous.get('method_settings')}, not "
                         f"{settings}; one file per method setting")

    writer = ResumableCSV(paths.rows, columns, row_ok=finite_p_yes)
    existing = read_results(paths.rows, columns, row_ok=finite_p_yes)
    other_models = sorted(set(existing["model"]) - {expected_model_id}) if not existing.empty else []
    if other_models:
        writer.close()
        raise ValueError(f"{paths.rows} holds rows of model(s) {other_models}, not {expected_model_id}; "
                         "one file per (model, experiment)")
    todo = plan_todo(selected, row_conditions, writer.done_keys)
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
    n_scored = 0
    # During scoring: warn on reserved-memory growth, stop cleanly when free VRAM runs out (P1-9).
    guard = MemoryGuard(device, guarded_gpus(device_map) if device == "cuda" else [0], read=cuda_memory)
    aborted: str | None = None
    scorer: Any = None  # GreedyScorer | MethodScorer, set once there is something to score

    def load(dt: str) -> Any:
        t0 = time.perf_counter()
        b = loader(args.model, device, dt, **loader_kwargs(args.image_mode, device_map))
        loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
        log.info("loaded %s in %s in %.1f s (device_map %s)", args.model, dt, loads[-1]["load_s"], device_map)
        return b

    try:
        if todo:
            if device == "cuda" and min_free > 0:
                try:
                    vram_guard(min_free, device_map)
                except RuntimeError as e:
                    log.error("%s", e)
                    return 1
            if device == "cuda":
                for i in guarded_gpus(device_map):
                    torch.cuda.reset_peak_memory_stats(i)
            if dataset is None:
                ds = pope.load_pope_split()
                dataset_info = {"dataset_id": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT,
                                "revision": pope.dataset_revision(ds)}
            else:
                ds = dataset
                dataset_info = {"dataset_id": "injected", "hf_split": None, "revision": None}
            dataset_info.update({"n_rows": len(ds), "fingerprint": getattr(ds, "_fingerprint", None)})
            todo_df = selected.iloc[[pos for pos, _ in todo]].reset_index(drop=True)
            provider = make_image_provider(ds, image_row_index(pool_df)) if pool_df is not None else None
            src = ImageSource(seed=args.seed, image_provider=provider, pool=pool)
            scorer = GreedyScorer(list(conditions), src) if mparams is None else MethodScorer(method, mparams, src)

            # Warm-up forwards (all conditions, first N_PROBE questions to score) that double as the
            # fp16 finiteness probe; finite_probe reloads the model in the fallback dtype on NaN/inf.
            probe_records = list(pope.iter_records(todo_df.head(N_PROBE), ds))
            loaded: list[str] = []
            n_probe_forwards: list[int] = []

            def probe(dt: str) -> list[torch.Tensor]:
                nonlocal bundle
                if bundle is None or bundle.dtype != dt:
                    if bundle is not None:
                        bundle.unload()
                    bundle = load(dt)
                    loaded.append(dt)
                out = []
                for rec in probe_records:
                    out.extend(scorer.probe_logits(bundle, rec))
                n_probe_forwards.append(len(out))
                return out

            dtypes = [dtype] if dtype == fallback else [dtype, fallback]
            chosen = finite_probe(probe, dtypes)
            probe_info = {"dtypes_tried": dtypes[: dtypes.index(chosen) + 1], "chosen": chosen,
                          "n_probe_questions": len(probe_records),
                          "n_probe_forwards_per_dtype": n_probe_forwards[-1], "loaded": loaded}
            log.info("token ids: %s; %d LLM layers", bundle.token_report, bundle.n_layers)
            log_first_inputs(bundle, probe_records[0], conditions, src)
            if mparams is not None:
                log.info("method %s on %s: %s", method, args.model,
                         {k: v for k, v in describe_method(method, mparams, bundle.n_layers).items()
                          if k in ("settings", "boosted_layers", "first_boosted_step", "matches_published")})
            guard.set_baseline()

            t_start = time.perf_counter()
            records = pope.iter_records(todo_df, ds)
            for k, ((pos, missing), record) in enumerate(zip(todo, records, strict=True), 1):
                want = (str(selected.at[pos, "split"]), str(selected.at[pos, "question_id"]))
                if (record["split"], record["question_id"]) != want:
                    raise RuntimeError(f"record {record['split']} q{record['question_id']} != selected {want}")
                where = f"{record['split']} q{record['question_id']}"
                greedy = pos < N_GREEDY_CHECK
                rows, nonfinite = scorer.score(bundle, record, missing, gate, greedy)
                if nonfinite:
                    # Only this question is re-scored in the fallback dtype; the run then goes back to the
                    # primary dtype (P1-9: a whole-run fp32 fallback doubles the weights, e.g. qwen 7 -> 14 GiB,
                    # which spills on a 12 GB GPU and makes later rows depend on processing order).
                    primary = bundle.dtype
                    if primary == fallback:
                        raise RuntimeError(f"non-finite logits in {primary} on {where} ({nonfinite})")
                    log.warning("%s gave NaN/inf logits on %s (conditions %s): FALLING BACK TO %s for this question "
                                "only, then reloading %s", primary, where, nonfinite, fallback, primary)
                    fallbacks.append({"split": record["split"], "question_id": record["question_id"],
                                      "from": primary, "to": fallback, "conditions": nonfinite,
                                      "scope": FALLBACK_SCOPE})
                    bundle.unload()
                    bundle = load(fallback)
                    rows, nonfinite = scorer.score(bundle, record, missing, gate, greedy)
                    if nonfinite:
                        raise RuntimeError(f"non-finite logits in {bundle.dtype} on {where} ({nonfinite})")
                    bundle.unload()
                    bundle = load(primary)
                n_written += writer.write_rows(rows)  # one write + fsync per question
                n_scored = k
                try:
                    guard.check(where)  # between questions: an abort leaves only complete questions
                except VRAMExhausted as e:
                    aborted = str(e)
                    log.error("ABORTING the run: %s", e)
                if aborted or k % PROGRESS_EVERY == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_start) / k
                    log.info("[%d/%d] %.2f s per question, ETA %.1f min%s", k, len(todo), rate,
                             rate * (len(todo) - k) / 60, progress_memory(guard.last))
                if aborted:
                    break
            model_info = bundle.info()
    finally:
        writer.close()
        if bundle is not None:
            bundle.unload()
    gate.log_summary()

    max_alloc = peak_alloc_gib(device, bool(loads))
    max_alloc_devices = peak_alloc_per_device(device, bool(loads))
    df = rows_for_selection(read_results(paths.rows, columns, row_ok=finite_p_yes), selected, row_conditions)
    greedy = greedy_summary(df)
    speed = forward_time_summary(df)
    rows_dtypes = sorted(set(df["dtype"])) if not df.empty else []
    run_dtype = None if model_info is None else model_info.get("dtype")  # None: no model loaded this run
    model_source: str | None = "this run"
    if model_info is None:
        model_info = previous.get("model_info") if isinstance(previous.get("model_info"), dict) else None
        model_source = "previous meta" if model_info is not None else None
    timing_run = gate.summary()
    memory = guard.summary()
    side = model_info.get("image_side") if model_info else None
    fill = model_info.get("pad_fill") if model_info else None
    params = run_condition_params(conditions, args.image_mode, side, fill, pool_info)
    if params is None and isinstance(previous.get("condition_params"), dict):
        params = previous["condition_params"]
    this_run = {"started_at_utc": started, **git, "command": shlex.join(cmd), "device": device,
                "device_map": device_map, "dtype": run_dtype, "gpu_name": env_start["gpu_name"],
                "n_gpus_visible": len(gpus_start), "n_questions_scored": n_scored, "n_rows_written": n_written,
                "mean_s_image_forward": timing_run.get("image", {}).get("mean_s"),
                "mean_s_text_forward": timing_run.get("text", {}).get("mean_s"), "model_loads": loads,
                "max_memory_allocated_gib": max_alloc, "max_memory_allocated_gib_per_gpu": max_alloc_devices,
                "fallbacks": fallbacks, "memory_guard": memory, "aborted": aborted}
    method_meta: dict[str, Any] = {"method": method}
    if mparams is not None:
        stats = dict(scorer.stats) if isinstance(scorer, MethodScorer) else None
        this_run["method_stats"] = stats
        n_layers = model_info.get("n_layers") if model_info else None
        summary = method_summary(df)
        method_meta.update({
            "image_conditions": list(conditions),
            "method_settings": settings,
            "method_params": describe_method(method, mparams, int(n_layers) if n_layers is not None else None),
            "method_seed_rule": decoding.METHOD_SEED_RULE if method == "vcd" else None,
            "method_columns": {"extra": list(METHOD_EXTRA_COLUMNS), "scores": "yes_logit, no_logit, p_yes, top_token "
                               "and yes_no_mass are of the method scores at the first answer position"},
            "method_summary": summary,
            "method_stats_this_run": stats,
        })
        log.info("method %s summary: %s; this run: %s", method, summary, stats)
    runs = previous.get("runs") if isinstance(previous.get("runs"), list) else []
    n_expected = len(selected) * len(row_conditions)
    meta = {
        "script": script,
        "experiment": paths.rows.parent.name,
        "benchmark": M.BENCHMARK,
        "model": args.model,
        "model_id": expected_model_id,
        "conditions": row_conditions,
        **method_meta,
        "splits": splits,
        "limit": args.limit,
        "limit_per_split": args.limit_per_split,
        "image_mode": args.image_mode,
        "seed": args.seed,
        "item_seed_rule": ITEM_SEED_RULE,
        "condition_params": params,
        "visual_tokens": visual_token_summary(df),
        "device": device,
        "device_map": device_map,
        # The dtype that scored this run; on a resume that loaded no model, the rows' dtype if they share one.
        "dtype": run_dtype if run_dtype is not None else (rows_dtypes[0] if len(rows_dtypes) == 1 else None),
        "dtype_this_run": run_dtype,
        "dtype_requested": args.dtype,
        "fallback_dtype": fallback,
        "dtypes_in_rows": rows_dtypes,
        "dtype_probe": probe_info,
        "fallbacks": fallbacks,
        "fallback_scope": FALLBACK_SCOPE,
        "model_loads_this_run": loads,
        "model_info": model_info,
        "model_info_source": model_source,
        "token_ids": None if model_info is None else model_info.get("token_ids"),
        "gpu": {"name": env_start["gpu_name"], "vram_total_gib": env_start["vram_total_gib"],
                "vram_free_gib_start": env_start["vram_free_gib"], "max_memory_allocated_gib_end": max_alloc,
                "min_free_gb_required": min_free if device == "cuda" else None,
                "min_free_gb_checked_on": guarded_gpus(device_map) if device == "cuda" and min_free > 0 else [],
                "devices_start": gpus_start, "max_memory_allocated_gib_end_per_gpu": max_alloc_devices},
        "s_per_forward": {"image": speed["image"]["mean_s"], "text": speed["text"]["mean_s"],
                          "source": "mean runtime_s of this selection's rows in rows.csv", "detail": speed},
        "timing_this_run": timing_run,
        "memory_guard_this_run": memory,
        "aborted": aborted,
        "greedy_check": greedy,
        "counts": {"n_selected_questions": len(selected), "n_expected_rows": n_expected, "n_rows_done": len(df),
                   "complete": len(df) == n_expected, "n_questions_scored_this_run": n_scored,
                   "n_questions_todo_this_run": len(todo),
                   "n_rows_written_this_run": n_written},
        "dataset": dataset_info,
        "outputs": {"rows": _display(paths.rows), "meta": _display(paths.meta), "log": _display(paths.log)},
        "wall_s_this_run": time.perf_counter() - t_run,
        "runs": [*runs, this_run],
    }
    write_meta(paths.meta, meta, manifest=manifest_file, env=env_start, argv=cmd, started_at=started, git=git)
    log.info("rows: %d of %d done (%d written this run) in %s", len(df), n_expected, n_written, _display(paths.rows))
    log.info("s per forward (rows): image %s, text %s; by condition %s", speed["image"]["mean_s"],
             speed["text"]["mean_s"], {c: v["mean_s"] for c, v in speed["by_condition"].items()})
    log.info("greedy check: %d/%d agree (%s)", greedy["agree"], greedy["n"], "PASS" if greedy["passed"] else "FAIL")
    log.info("meta written to %s", _display(paths.meta))
    if aborted:
        log.error("stopped by the memory guard after %d of %d questions; exit code %d. Rerun the same command to "
                  "resume", n_scored, len(todo), EXIT_VRAM_ABORT)
        return EXIT_VRAM_ABORT
    if not greedy["passed"]:
        log.error("greedy agreement %d/%d is below %d/%d (H5); exit code 2", greedy["agree"], greedy["n"],
                  GREEDY_MIN_AGREE, GREEDY_OF)
        return 2
    return 0


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, dataset: Any | None = None,
         pool_manifest: str | Path | None = None, script: str = SCRIPT,
         default_conditions: str = DEFAULT_CONDITIONS, experiment: str | None = None) -> int:
    """CLI entry point.

    `loader(name, device, dtype, image_mode=...)`, `dataset` and `pool_manifest` (the random_image pool,
    default pope_full_9000) are injectable (tests use fakes). run_rq1.py sets `script`, `default_conditions`
    and `experiment` (the default results/<model>/<experiment>/ directory; default: the manifest name).
    """
    default_out = f"results/<model>/{experiment or '<manifest name>'}/rows.csv"
    args = parse_args(argv, default_conditions=default_conditions, default_out=default_out,
                      prog=Path(script).name)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [script, *argv]
    models.model_id(args.model)  # NotImplementedError before any output is created
    try:
        conditions = parse_conditions(args.conditions)
        splits = parse_splits(args.splits)
        check_image_mode(args.model, args.image_mode, conditions)
        conditions = check_method(args.method, conditions, args.conditions, default_conditions, args.image_mode,
                                  script)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.exists():
        print(f"ERROR: manifest {manifest_file.as_posix()} not found", file=sys.stderr)
        return 1
    pool_file = None if pool_manifest is None else M.manifest_path(pool_manifest)
    if "random_image" in conditions:
        want = pool_file if pool_file is not None else M.manifest_path(RANDOM_IMAGE_POOL_MANIFEST)
        if not want.exists():
            print(f"ERROR: random_image pool manifest {want.as_posix()} not found", file=sys.stderr)
            return 1
    paths = output_paths(args.out, args.model, default_experiment(experiment or manifest_file.stem, args.image_mode,
                                                                  args.method))
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths.log)
    try:
        return run(args, cmd, paths, conditions, splits, loader or models.load_model, dataset, pool_file, script)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
