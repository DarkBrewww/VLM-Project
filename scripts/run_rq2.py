"""RQ2 runner (SPEC R2.1, R2.2, R2.4; H4, H6, I3, I6): per-layer attention mass to the image tokens and image-key
knockout at every LLM decoder layer, on POPE questions from a frozen manifest (default pope_rq2_300).

Each question (manifest order, filtered to --splits, then the first --limit-per-split rows of each split, then the
first --limit rows) is shown the RQ1 `original` condition (the bundle's letterbox canvas: 448 qwen / internvl, 336
llava) and gets 1 + n_layers forwards. Every forward runs eager attention in the LLM decoder (vlmhall.attention; the
vision tower keeps the loader's sdpa) on unquantized weights (I6), and is scored as in RQ1: next-token logits at the
first assistant position (the last prompt token), yes / no logit = logsumexp over the single-token variants, p_yes
their 2-way softmax.
- rq2_unmasked: one forward with attention capture (R2.1). Per layer, the answer query's attention row, averaged over
  heads, summed over the image-token keys (attn_image_mass) and over every other key (attn_text_mass).
- knockout_L{l:02d}, l = 0 .. n_layers - 1: one forward in which layer l only masks the image-token keys for the
  answer query, all heads (R2.2); delta_logp_gt = its log p_2way(gt) minus the rq2_unmasked row's.

Rows (rows.csv; key (benchmark, split, question_id, condition), H4): 1 + n_layers rows per question, rq2_unmasked
first. The per-layer attention mass is stored as JSON columns on the rq2_unmasked row (attn_image_mass /
attn_text_mass: one float per decoder layer, index = 0-based layer), empty on knockout rows; `layer` is the
knocked-out layer on knockout rows and empty on the rq2_unmasked row; delta_logp_gt is empty on the rq2_unmasked row.
The rq2_unmasked row also records rq1_p_yes and rq1_abs_diff_p_yes = |p_yes(eager) - p_yes(RQ1 sdpa, original)| for
the same key when the RQ1 rows file (--rq1-rows, default results/<model>/rq1/rows.csv) has that row; empty otherwise.
item_key (from the manifest) is kept for cluster bootstraps.

Outputs (default results/<model>/rq2/; --out takes a rows.csv path or a directory): rows.csv (appended with flush +
fsync per question; a rerun drops torn rows and scores only missing keys, against the rq2_unmasked row already in the
file), rows.meta.json (environment, command, manifest sha256, git state at run start, GPU name and VRAM, peak memory,
model load seconds, dtype, attention protocol, mean s per unmasked / knockout forward from the rows, the RQ1 eager vs
sdpa comparison, runs[]), rows.log.

Dtypes: RQ2 never runs in bfloat16 (eager attention); --dtype auto = float16 on CUDA, float32 on CPU, and float16
on CPU is refused too (fp32 stays the per-question fallback on a GPU).

Machinery from scripts/run_pope.py (P1-8, P1-9): VRAM guard before loading (--min-free-gb, default 9 GiB on CUDA;
every visible GPU with --device-map auto), the fp16 finiteness probe on the first questions (eager unmasked forwards),
per-question fallback to --fallback-dtype on NaN/inf (then the primary dtype is reloaded), the memory guard between
questions (exit 3, rows kept), and memory on every progress line. --device-map auto (CUDA only) spreads the model over
all visible GPUs (llava on Kaggle's T4 x2).

Exit codes: 0 done; 1 error before scoring (bad arguments, too little free VRAM); 3 stopped by the memory guard.

    .venv/Scripts/python scripts/run_rq2.py --model qwen --manifest pope_rq2_300
    CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/run_rq2.py --model internvl \\
        --manifest pope_analysis_1500 --limit 1 --device cpu --dtype float32 \\
        --out checks/internvl_rq2_1_fp32b/rows.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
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
from vlmhall.data import pope  # noqa: E402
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
from vlmhall.scoring import p_yes, predict, top_token, yes_no_logits, yes_no_mass  # noqa: E402

log = logging.getLogger("vlmhall.run_rq2")

SCRIPT = "scripts/run_rq2.py"
EXPERIMENT = "rq2"
DEFAULT_MANIFEST = M.RQ2_NAME  # pope_rq2_300 (frozen by P2-3b)
IMAGE_CONDITION = "original"  # RQ2 shows the RQ1 original condition: the letterbox canvas
IMAGE_MODE = "letterbox"
UNMASKED = "rq2_unmasked"
KNOCKOUT_PREFIX = "knockout_L"
RQ1_EXPERIMENT = "rq1"
RQ1_CONDITION = "original"
RQ1_TOLERANCE = 1e-2  # |p_yes(eager) - p_yes(RQ1 sdpa)| expected below this (P2-2 acceptance)
PROGRESS_EVERY = 10
EXIT_VRAM_ABORT = rp.EXIT_VRAM_ABORT
ROW_COLUMNS: tuple[str, ...] = (
    "benchmark", "split", "question_id", "condition", "image_id", "item_key", "layer", "n_layers", "question",
    "gt_answer", "pred_answer", "yes_logit", "no_logit", "p_yes", "correct", "logp_gt", "delta_logp_gt",
    "attn_image_mass", "attn_text_mass", "n_visual_tokens", "n_input_tokens", "attn_implementation", "rq1_p_yes",
    "rq1_abs_diff_p_yes", "model", "dtype", "runtime_s", "yes_no_mass", "top_token",
)
ROWS_FORMAT: dict[str, str] = {
    "rows_per_question": f"1 + n_layers: {UNMASKED}, then {KNOCKOUT_PREFIX}00 .. {KNOCKOUT_PREFIX}<n_layers - 1>",
    "attn_image_mass": f"{UNMASKED} rows only: JSON list, one float per LLM decoder layer (index = 0-based layer): "
                       "the answer query's attention on the image-token keys, mean over heads; empty on knockout rows",
    "attn_text_mass": f"{UNMASKED} rows only: as attn_image_mass, summed over every non-image key (image + text = 1 "
                      "under eager, up to the dtype's rounding); empty on knockout rows",
    "layer": f"the knocked-out layer (0-based) on knockout rows; empty on {UNMASKED} rows",
    "logp_gt": "log of the 2-way softmax over (yes_logit, no_logit) at gt_answer, float64",
    "delta_logp_gt": f"knockout rows: logp_gt - logp_gt of the question's {UNMASKED} row in this file; empty on "
                     f"{UNMASKED} rows",
    "rq1_p_yes": f"{UNMASKED} rows: p_yes of the RQ1 {RQ1_CONDITION}-condition row with the same key (sdpa) when the "
                 "RQ1 rows file has it at scoring time, rq1_abs_diff_p_yes = |p_yes - rq1_p_yes|; empty otherwise",
}
ATTENTION_PROTOCOL: dict[str, str] = {
    "llm_attn_implementation": att.R2_ATTN_IMPLEMENTATION,
    "vision_attn_implementation": "unchanged (the loader's sdpa)",
    "answer_query": "the last prompt position (the first assistant position, where the yes/no logits are read)",
    "capture": "each LLM decoder layer's self_attn softmax weights, answer row, mean over heads in float32, summed "
               "over the image-token key positions (image mass) and over every other key (text mass)",
    "knockout": "at layer l only, all heads: additive -inf on the image-token key columns for the answer query row; "
                "other layers, earlier query rows and all weights unchanged",
    "image_condition": f"{IMAGE_CONDITION} (RQ1): the model's letterbox canvas",
    "quantization": "none (SPEC I6)",
}

# RQ2 dtypes (CONTEXT.md, lead's rule): never bf16. Eager attention in bfloat16 does not reproduce the sdpa p_yes and
# quantizes the knockout deltas (P2-2 CPU checks), so fp16 on CUDA (or MPS) and fp32 on CPU; fp32 is also the
# per-question fallback on a GPU.
RQ2_FORBIDDEN_DTYPES: tuple[str, ...] = ("bfloat16",)
RQ2_DTYPES: dict[str, tuple[str, ...]] = {"cuda": ("float16", "float32"), "mps": ("float16", "float32"),
                                          "cpu": ("float32",)}
RQ2_AUTO_DTYPE: dict[str, str] = {"cuda": "float16", "mps": "float16", "cpu": "float32"}
BF16_RULE = ("RQ2 never runs in bfloat16 (eager attention in bf16 does not reproduce the sdpa p_yes); use float16 "
             "on CUDA or float32 on CPU")

Loader = Callable[..., Any]
LayerCount = Callable[[str], int]
Key = tuple[str, str, str]  # (benchmark, split, question_id)


# --------------------------------------------------------------------------- CLI and pure helpers

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=Path(SCRIPT).name, description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help=f"registry name ({', '.join(models.KNOWN_MODELS)})")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST,
                   help=f"manifest name in manifests/ or a CSV path (default {DEFAULT_MANIFEST})")
    p.add_argument("--splits", default=",".join(M.POPE_SPLITS), help="comma-separated POPE splits to keep")
    p.add_argument("--limit-per-split", type=int, default=None,
                   help="only the first K manifest rows of each selected split (applied before --limit)")
    p.add_argument("--limit", type=int, default=None, help="only the first K selected manifest rows")
    p.add_argument("--out", default=None, help=f"rows CSV path, or a directory for rows.csv (default "
                                               f"results/<model>/{EXPERIMENT}/rows.csv)")
    p.add_argument("--rq1-rows", default=None,
                   help=f"RQ1 rows.csv whose {RQ1_CONDITION}-condition p_yes (sdpa) the unmasked p_yes is compared "
                        f"with (default results/<model>/{RQ1_EXPERIMENT}/rows.csv; skipped if the file is missing)")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--device-map", default=rp.NO_DEVICE_MAP, choices=[rp.NO_DEVICE_MAP, *models.DEVICE_MAPS],
                   help="none: the whole model on --device (default); auto: spread it over all visible GPUs "
                        "(CUDA only; e.g. llava on Kaggle's T4 x2). --min-free-gb then applies to every GPU")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on cuda/mps, float32 on cpu. RQ2 never runs in bfloat16, and on cpu only in "
                        "float32 (eager attention)")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used for a question whose --dtype forwards give NaN/inf (never bfloat16)")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    args = p.parse_args(argv)
    for flag, value in (("--dtype", args.dtype), ("--fallback-dtype", args.fallback_dtype)):
        if value in RQ2_FORBIDDEN_DTYPES:
            p.error(f"{flag} {value}: {BF16_RULE}")
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        p.error(f"--limit-per-split must be >= 1, got {args.limit_per_split}")
    return args


def knockout_condition(layer: int) -> str:
    """Condition name of the knockout at `layer` (0-based): knockout_L00, knockout_L01, ..."""
    if int(layer) != layer or layer < 0:
        raise ValueError(f"layer must be a non-negative integer, got {layer!r}")
    return f"{KNOCKOUT_PREFIX}{int(layer):02d}"


def rq2_conditions(n_layers: int) -> list[str]:
    """The 1 + n_layers conditions of one question, in scoring order: rq2_unmasked, knockout_L00, ..."""
    if int(n_layers) != n_layers or n_layers < 1:
        raise ValueError(f"n_layers must be a positive integer, got {n_layers!r}")
    return [UNMASKED, *(knockout_condition(i) for i in range(int(n_layers)))]


def knockout_layer(condition: str) -> int | None:
    """The knocked-out layer of a knockout_L.. condition, None for rq2_unmasked; ValueError for anything else."""
    if condition == UNMASKED:
        return None
    digits = condition[len(KNOCKOUT_PREFIX):] if condition.startswith(KNOCKOUT_PREFIX) else ""
    if digits.isascii() and digits.isdigit() and knockout_condition(int(digits)) == condition:
        return int(digits)
    raise ValueError(f"not an RQ2 condition: {condition!r} (expected {UNMASKED} or {KNOCKOUT_PREFIX}<layer:02d>)")


def log_p_gt(yes_logit: float, no_logit: float, gt: str) -> float:
    """log p_2way(gt): log of the 2-way softmax over (yes_logit, no_logit) at the gt answer, in float64."""
    answer = str(gt).strip().lower()
    if answer not in ("yes", "no"):
        raise ValueError(f"gt answer must be yes or no, got {gt!r}")
    lp = torch.log_softmax(torch.tensor([yes_logit, no_logit], dtype=torch.float64), 0)
    return lp[0 if answer == "yes" else 1].item()


def json_list(values: Sequence[float]) -> str:
    """A per-layer list as a JSON CSV cell."""
    return json.dumps([float(v) for v in values])


def rq2_dtype(name: str, device: str, flag: str = "--dtype") -> str:
    """The dtype of an RQ2 run on `device`: auto = float16 on cuda / mps, float32 on cpu. ValueError for bfloat16
    anywhere and for any dtype outside RQ2_DTYPES[device] (e.g. float16 on cpu)."""
    kind = str(device).split(":", 1)[0]
    if kind not in RQ2_DTYPES:
        raise ValueError(f"unknown device {device!r} for RQ2; choose one of {list(RQ2_DTYPES)}")
    dt = RQ2_AUTO_DTYPE[kind] if name == "auto" else str(name)
    if dt in RQ2_FORBIDDEN_DTYPES:
        raise ValueError(f"{flag} {dt}: {BF16_RULE}")
    if dt not in RQ2_DTYPES[kind]:
        raise ValueError(f"{flag} {dt} on {kind}: RQ2 runs in {' or '.join(RQ2_DTYPES[kind])} on {kind} "
                         f"({BF16_RULE})")
    return dt


def config_n_layers(name: str) -> int:
    """LLM decoder layers of a registry model from its config alone (no weights): known before a resume plans."""
    from transformers import AutoConfig

    return models.n_llm_layers(AutoConfig.from_pretrained(models.model_id(name)))


def rq1_rows_path(arg: str | None, model: str, root: Path = PROJECT_ROOT) -> Path:
    """--rq1-rows as a path (relative paths from the project root); default results/<model>/rq1/rows.csv."""
    if arg is None:
        return root / "results" / model / RQ1_EXPERIMENT / rp.ROWS_NAME
    p = Path(arg)
    return p if p.is_absolute() else root / p


def rq1_reference(df: pd.DataFrame, model_id: str, condition: str = RQ1_CONDITION) -> dict[Key, dict[str, Any]]:
    """(benchmark, split, question_id) -> {"p_yes", "dtype"} of `model_id`'s `condition` rows in an RQ1 rows table."""
    if df.empty:
        return {}
    need = ["benchmark", "split", "question_id", "condition", "model", "p_yes", "dtype"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"RQ1 rows have no column(s) {missing}")
    sel = df[(df["condition"].astype(str) == condition) & (df["model"].astype(str) == model_id)]
    return {(str(b), str(s), str(q)): {"p_yes": float(p), "dtype": str(d)} for b, s, q, p, d in
            zip(sel["benchmark"], sel["split"], sel["question_id"], sel["p_yes"], sel["dtype"], strict=True)}


def load_rq1_reference(path: Path, model_id: str) -> tuple[dict[Key, dict[str, Any]], dict[str, Any]]:
    """The RQ1 reference of `model_id` from `path` (empty if the file is missing) and its description for the meta."""
    info: dict[str, Any] = {"path": rp._display(path), "exists": path.exists(), "condition": RQ1_CONDITION,
                            "sha256": None, "n_reference_rows": 0, "other_models": [],
                            "attn_implementation": "sdpa (the loader's)"}
    if not path.exists():
        log.info("no RQ1 rows at %s: the unmasked p_yes is not compared with RQ1 sdpa", info["path"])
        return {}, info
    info["sha256"] = sha256_file(path)
    df = read_results(path, row_ok=rp.finite_p_yes)
    ref = rq1_reference(df, model_id)
    info["n_reference_rows"] = len(ref)
    info["other_models"] = sorted(set(df["model"].astype(str)) - {model_id}) if "model" in df.columns else []
    log.info("RQ1 reference: %d %s rows of %s in %s", len(ref), RQ1_CONDITION, model_id, info["path"])
    return ref, info


def rq1_comparison(unmasked: pd.DataFrame, ref: Mapping[Key, Mapping[str, Any]],
                   tolerance: float = RQ1_TOLERANCE) -> dict[str, Any]:
    """|p_yes(eager, rq2_unmasked) - p_yes(RQ1 sdpa, original)| over the unmasked rows that have an RQ1 row."""
    diffs: list[float] = []
    rq1_dtypes: set[str] = set()
    row_dtypes: set[str] = set()
    for b, s, q, p, d in zip(unmasked.get("benchmark", []), unmasked.get("split", []),
                             unmasked.get("question_id", []), unmasked.get("p_yes", []), unmasked.get("dtype", []),
                             strict=True):
        r = ref.get((str(b), str(s), str(q)))
        if r is None:
            continue
        diffs.append(abs(float(p) - float(r["p_yes"])))
        rq1_dtypes.add(str(r["dtype"]))
        row_dtypes.add(str(d))
    n = len(diffs)
    over = sum(d > tolerance for d in diffs)
    return {"n_unmasked_rows": len(unmasked), "n_matched": n, "tolerance": tolerance,
            "max_abs_diff": max(diffs) if n else None, "mean_abs_diff": statistics.fmean(diffs) if n else None,
            "n_over_tolerance": over, "within_tolerance": (over == 0) if n else None,
            "rq2_dtypes": sorted(row_dtypes), "rq1_dtypes": sorted(rq1_dtypes)}


def unmasked_logp(df: pd.DataFrame) -> dict[Key, float]:
    """(benchmark, split, question_id) -> logp_gt of the rq2_unmasked rows of a rows table (the delta reference)."""
    if df.empty:
        return {}
    u = df[df["condition"] == UNMASKED]
    return {(str(b), str(s), str(q)): float(v) for b, s, q, v in
            zip(u["benchmark"], u["split"], u["question_id"], u["logp_gt"], strict=True)}


def forward_time_summary(df: pd.DataFrame) -> dict[str, Any]:
    """n / mean / max runtime_s of the unmasked and the knockout forwards, and mean seconds per question."""
    out: dict[str, Any] = {}
    is_unmasked = df["condition"] == UNMASKED if not df.empty else pd.Series(dtype=bool)
    for kind in ("unmasked", "knockout"):
        ts = (pd.to_numeric(df.loc[is_unmasked if kind == "unmasked" else ~is_unmasked, "runtime_s"])
              if not df.empty else pd.Series(dtype=float))
        out[kind] = {"n": len(ts), "mean_s": float(ts.mean()) if len(ts) else None,
                     "max_s": float(ts.max()) if len(ts) else None}
    per_q = (pd.to_numeric(df["runtime_s"]).groupby([df["benchmark"], df["split"], df["question_id"]]).sum()
             if not df.empty else pd.Series(dtype=float))
    out["per_question"] = {"n": len(per_q), "mean_s": float(per_q.mean()) if len(per_q) else None}
    return out


def question_counts(df: pd.DataFrame, n_conditions: int) -> dict[str, int]:
    """Questions with any row and questions with all 1 + n_layers rows."""
    if df.empty:
        return {"n_questions_with_rows": 0, "n_questions_complete": 0}
    sizes = df.groupby(["benchmark", "split", "question_id"]).size()
    return {"n_questions_with_rows": len(sizes), "n_questions_complete": int((sizes == n_conditions).sum())}


def mass_sum_error(unmasked: pd.DataFrame) -> float | None:
    """max |image + text - 1| over every layer of the unmasked rows (eager sanity check); None without rows."""
    errs = [abs(i + t - 1.0) for a, b in zip(unmasked.get("attn_image_mass", []), unmasked.get("attn_text_mass", []),
                                              strict=True)
            for i, t in zip(json.loads(a), json.loads(b), strict=True)]
    return max(errs) if errs else None


# --------------------------------------------------------------------------- scoring

def score_row(bundle: Any, record: Mapping[str, Any], inputs: Any, condition: str, logits: torch.Tensor,
              runtime_s: float, attn_implementation: str, n_layers: int) -> dict[str, Any]:
    """One row of finite logits (attention, delta and RQ1 columns empty; the caller fills them)."""
    gt = str(record["answer"]).strip().lower()
    yes_logit, no_logit = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
    p = p_yes(yes_logit, no_logit)
    pred = predict(p)
    _, top_tok = top_token(logits, bundle.tokenizer)
    layer = knockout_layer(condition)
    meta = record.get("meta") or {}
    return {
        "benchmark": record["benchmark"], "split": record["split"], "question_id": record["question_id"],
        "condition": condition, "image_id": record["image_id"], "item_key": meta.get("item_key", ""),
        "layer": "" if layer is None else layer, "n_layers": n_layers, "question": record["question"],
        "gt_answer": gt, "pred_answer": pred, "yes_logit": yes_logit, "no_logit": no_logit, "p_yes": p,
        "correct": int(pred == gt), "logp_gt": log_p_gt(yes_logit, no_logit, gt), "delta_logp_gt": "",
        "attn_image_mass": "", "attn_text_mass": "", "n_visual_tokens": inputs.n_visual_tokens,
        "n_input_tokens": int(inputs.tensors["input_ids"].shape[1]), "attn_implementation": attn_implementation,
        "rq1_p_yes": "", "rq1_abs_diff_p_yes": "", "model": bundle.model_id, "dtype": bundle.dtype,
        "runtime_s": round(runtime_s, 5), "yes_no_mass": yes_no_mass(logits, bundle.yes_ids, bundle.no_ids),
        "top_token": top_tok,
    }


def score_question(bundle: Any, record: Mapping[str, Any], missing: Sequence[str], src: rp.ImageSource,
                   gate: TimingGate, n_layers: int, ref_logp: float | None,
                   rq1: Mapping[Key, Mapping[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    """Score one question's `missing` RQ2 conditions (in rq2_conditions order) -> (rows, the first condition whose
    logits or attention mass had NaN/inf, else None; the rows are then incomplete and must not be written).

    ref_logp: logp_gt of the question's rq2_unmasked row already in rows.csv (None when that row is in `missing`,
    which then comes first and becomes the reference of the knockout deltas).
    """
    inputs = bundle.build_inputs(record["question"], rp.show_image(bundle, record, IMAGE_CONDITION, src))
    positions = list(inputs.image_token_positions)
    where = f"{record['split']} q{record['question_id']}"
    if not positions:
        raise RuntimeError(f"{where}: no image tokens in the input; RQ2 needs the image")
    key = (str(record["benchmark"]), str(record["split"]), str(record["question_id"]))
    rows: list[dict[str, Any]] = []
    for cond in missing:
        layer = knockout_layer(cond)
        if layer is None:
            with att.capture_attention(bundle, positions) as cap:
                with gate.measure("image"):
                    logits = bundle.next_token_logits(inputs)
            impl = cap.attn_implementation
        else:
            with att.knockout(bundle, layer, positions) as ko:
                with gate.measure("image"):
                    logits = bundle.next_token_logits(inputs)
            if (ko.n_calls, ko.n_masked) != (1, 1):
                raise RuntimeError(f"{where} {cond}: the knockout hook ran {ko.n_calls} time(s) and masked "
                                   f"{ko.n_masked}; expected one masked forward")
            impl = ko.attn_implementation
        if not all_finite(logits):
            return rows, cond
        row = score_row(bundle, record, inputs, cond, logits, gate.times["image"][-1], impl, n_layers)
        if layer is None:
            image_mass, text_mass = cap.image_mass, cap.text_mass  # also with layers on several GPUs
            if not all_finite(image_mass + text_mass):
                return rows, cond
            row["attn_image_mass"], row["attn_text_mass"] = json_list(image_mass), json_list(text_mass)
            r = rq1.get(key)
            if r is not None:
                row["rq1_p_yes"] = float(r["p_yes"])
                row["rq1_abs_diff_p_yes"] = abs(row["p_yes"] - float(r["p_yes"]))
                if row["rq1_abs_diff_p_yes"] > RQ1_TOLERANCE:
                    log.warning("%s: eager p_yes %.6f vs RQ1 sdpa p_yes %.6f (%s): |diff| %.4g > %g", where,
                                row["p_yes"], r["p_yes"], r["dtype"], row["rq1_abs_diff_p_yes"], RQ1_TOLERANCE)
            ref_logp = float(row["logp_gt"])
        else:
            if ref_logp is None:
                raise RuntimeError(f"{where} {cond}: no {UNMASKED} reference (neither in rows.csv nor scored first)")
            row["delta_logp_gt"] = row["logp_gt"] - ref_logp
        rows.append(row)
    return rows, None


def log_question(rows: Sequence[Mapping[str, Any]]) -> None:
    """One INFO line with a question's unmasked p_yes, image mass by layer and knockout deltas (log only)."""
    by_cond = {r["condition"]: r for r in rows}
    u = by_cond.get(UNMASKED)
    deltas = [f"{r['delta_logp_gt']:.3g}" for c, r in by_cond.items() if c != UNMASKED]
    if u is not None:
        mass = [f"{v:.3g}" for v in json.loads(u["attn_image_mass"])]
        log.info("%s q%s: unmasked p_yes %.6f (RQ1 sdpa %s), gt %s, %d visual of %d input tokens; image mass by "
                 "layer %s", u["split"], u["question_id"], u["p_yes"], u["rq1_p_yes"] if u["rq1_p_yes"] != "" else
                 "n/a", u["gt_answer"], u["n_visual_tokens"], u["n_input_tokens"], mass)
    if deltas:
        log.info("delta log p(gt) by knocked-out layer: %s", deltas)


# --------------------------------------------------------------------------- run

def run(args: argparse.Namespace, cmd: list[str], paths: rp.OutputPaths, splits: list[str], loader: Loader,
        dataset: Any | None, n_layers_of: LayerCount) -> int:
    started = utc_now()
    git = git_state()  # the code that runs: the meta must not pick up a commit made during the run
    t_run = time.perf_counter()
    log.info("command: %s", shlex.join(cmd))
    log.info("git at start: %s", git)
    expected_model_id = models.model_id(args.model)
    manifest_file = M.manifest_path(args.manifest)
    selected = rp.select_rows(M.load_manifest(manifest_file), splits, args.limit, args.limit_per_split)
    if selected.empty:
        raise ValueError(f"no rows of {manifest_file.as_posix()} in splits {splits}")
    n_layers = int(n_layers_of(args.model))
    conditions = rq2_conditions(n_layers)
    log.info("manifest %s: %d question(s) selected (splits %s, limit per split %s, limit %s); %d LLM layers -> %d "
             "rows per question", manifest_file.as_posix(), len(selected), splits, args.limit_per_split, args.limit,
             n_layers, len(conditions))

    device = resolve_device(args.device)
    try:
        dtype = rq2_dtype(args.dtype, device, "--dtype")
        fallback = rq2_dtype(args.fallback_dtype, device, "--fallback-dtype")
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
    if len(gpus_start) > 1:
        log.info("visible GPUs: %s", [(g["index"], g["name"], round(g["vram_free_gib"], 2)) for g in gpus_start])
    log.info("env: %s", env_start)
    previous = rp.read_previous_meta(paths.meta)
    if previous.get("n_layers") is not None and int(previous["n_layers"]) != n_layers:
        raise ValueError(f"{paths.rows} holds rows for {previous['n_layers']} layers (its meta), not {n_layers}; "
                         "one file per (model, experiment)")
    rq1, rq1_info = load_rq1_reference(rq1_rows_path(args.rq1_rows, args.model), expected_model_id)

    writer = ResumableCSV(paths.rows, ROW_COLUMNS, row_ok=rp.finite_p_yes)
    existing = read_results(paths.rows, ROW_COLUMNS, row_ok=rp.finite_p_yes)
    other_models = sorted(set(existing["model"]) - {expected_model_id}) if not existing.empty else []
    if other_models:
        writer.close()
        raise ValueError(f"{paths.rows} holds rows of model(s) {other_models}, not {expected_model_id}; "
                         "one file per (model, experiment)")
    stored_ref = unmasked_logp(existing)
    todo = rp.plan_todo(selected, conditions, writer.done_keys)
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
    n_written = 0
    n_scored = 0
    guard = MemoryGuard(device, guarded, read=cuda_memory)
    aborted: str | None = None

    def load(dt: str) -> Any:
        t0 = time.perf_counter()
        b = loader(args.model, device, dt, **rp.loader_kwargs(IMAGE_MODE, device_map))
        loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
        log.info("loaded %s in %s in %.1f s (device_map %s)", args.model, dt, loads[-1]["load_s"], device_map)
        if int(b.n_layers) != n_layers:
            raise RuntimeError(f"the loaded {args.model} has {b.n_layers} LLM layers, its config says {n_layers}")
        att.decoder_layers(b)  # the hook points exist and match n_layers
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
            if dataset is None:
                ds = pope.load_pope_split()
                dataset_info = {"dataset_id": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT,
                                "revision": pope.dataset_revision(ds)}
            else:
                ds = dataset
                dataset_info = {"dataset_id": "injected", "hf_split": None, "revision": None}
            dataset_info.update({"n_rows": len(ds), "fingerprint": getattr(ds, "_fingerprint", None)})
            todo_df = selected.iloc[[pos for pos, _ in todo]].reset_index(drop=True)
            src = rp.ImageSource()  # the original condition draws nothing at random

            # Warm-up forwards (eager, with capture; first N_PROBE questions to score) that double as the fp16
            # finiteness probe; finite_probe reloads the model in the fallback dtype on NaN/inf.
            probe_records = list(pope.iter_records(todo_df.head(rp.N_PROBE), ds))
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
                    inputs = bundle.build_inputs(rec["question"], rp.show_image(bundle, rec, IMAGE_CONDITION, src))
                    with att.capture_attention(bundle, inputs.image_token_positions) as cap:
                        logits = bundle.next_token_logits(inputs)
                    out.append(logits)
                    if all_finite(logits):  # the attention mass must be finite too
                        out.append(cap.image_mass)
                    attn_record = {"attn_implementation": cap.attn_implementation,
                                   "previous_attn_implementation": cap.previous_attn_implementation}
                return out

            dtypes = [dtype] if dtype == fallback else [dtype, fallback]
            chosen = finite_probe(probe, dtypes)
            probe_info = {"dtypes_tried": dtypes[: dtypes.index(chosen) + 1], "chosen": chosen,
                          "n_probe_questions": len(probe_records), "n_probe_forwards_per_dtype": len(probe_records),
                          "probe_forward": f"{UNMASKED} (eager, capture)", "loaded": loaded}
            log.info("token ids: %s; %d LLM layers; attention %s", bundle.token_report, bundle.n_layers, attn_record)
            rp.log_first_inputs(bundle, probe_records[0], [IMAGE_CONDITION], src)
            guard.set_baseline()

            t_start = time.perf_counter()
            records = pope.iter_records(todo_df, ds)
            for k, ((pos, missing), record) in enumerate(zip(todo, records, strict=True), 1):
                want = (str(selected.at[pos, "split"]), str(selected.at[pos, "question_id"]))
                if (record["split"], record["question_id"]) != want:
                    raise RuntimeError(f"record {record['split']} q{record['question_id']} != selected {want}")
                where = f"{record['split']} q{record['question_id']}"
                key = (str(record["benchmark"]), str(record["split"]), str(record["question_id"]))
                ref = None if UNMASKED in missing else stored_ref.get(key)
                rows, bad = score_question(bundle, record, missing, src, gate, n_layers, ref, rq1)
                if bad is not None:
                    # Only this question is re-scored in the fallback dtype; the run then reloads the primary dtype
                    # (P1-9: a whole-run fp32 fallback doubles the weights and spills on a 12 GB GPU).
                    primary = bundle.dtype
                    if primary == fallback:
                        raise RuntimeError(f"non-finite logits or attention in {primary} on {where} ({bad})")
                    log.warning("%s gave NaN/inf on %s (condition %s): FALLING BACK TO %s for this question only, "
                                "then reloading %s", primary, where, bad, fallback, primary)
                    fallbacks.append({"split": record["split"], "question_id": record["question_id"],
                                      "from": primary, "to": fallback, "conditions": [bad],
                                      "scope": rp.FALLBACK_SCOPE})
                    bundle.unload()
                    bundle = load(fallback)
                    rows, bad = score_question(bundle, record, missing, src, gate, n_layers, ref, rq1)
                    if bad is not None:
                        raise RuntimeError(f"non-finite logits or attention in {bundle.dtype} on {where} ({bad})")
                    bundle.unload()
                    bundle = load(primary)
                n_written += writer.write_rows(rows)  # one write + fsync per question
                n_scored = k
                if k == 1:
                    log_question(rows)
                try:
                    guard.check(where)  # between questions: an abort leaves only complete questions
                except VRAMExhausted as e:
                    aborted = str(e)
                    log.error("ABORTING the run: %s", e)
                if aborted or k % PROGRESS_EVERY == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_start) / k
                    log.info("[%d/%d] %.2f s per question (%d forwards), ETA %.1f min%s", k, len(todo), rate,
                             len(conditions), rate * (len(todo) - k) / 60, rp.progress_memory(guard.last))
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
    df = rp.rows_for_selection(read_results(paths.rows, ROW_COLUMNS, row_ok=rp.finite_p_yes), selected, conditions)
    unmasked = df[df["condition"] == UNMASKED] if not df.empty else df
    speed = forward_time_summary(df)
    comparison = rq1_comparison(unmasked, rq1)
    q_counts = question_counts(df, len(conditions))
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
    params = rp.run_condition_params([IMAGE_CONDITION], IMAGE_MODE, side, fill, None)
    if params is None and isinstance(previous.get("condition_params"), dict):
        params = previous["condition_params"]
    this_run = {"started_at_utc": started, **git, "command": shlex.join(cmd), "device": device,
                "device_map": device_map, "dtype": run_dtype, "gpu_name": env_start["gpu_name"],
                "n_gpus_visible": len(gpus_start), "n_questions_scored": n_scored, "n_rows_written": n_written,
                "mean_s_forward": timing_run.get("image", {}).get("mean_s"), "model_loads": loads,
                "max_memory_allocated_gib": max_alloc, "max_memory_allocated_gib_per_gpu": max_alloc_devices,
                "fallbacks": fallbacks, "memory_guard": memory, "aborted": aborted}
    runs = previous.get("runs") if isinstance(previous.get("runs"), list) else []
    n_expected = len(selected) * len(conditions)
    meta = {
        "script": SCRIPT,
        "experiment": paths.rows.parent.name,
        "benchmark": M.BENCHMARK,
        "model": args.model,
        "model_id": expected_model_id,
        "n_layers": n_layers,
        "conditions": conditions,
        "image_condition": IMAGE_CONDITION,
        "image_mode": IMAGE_MODE,
        "splits": splits,
        "limit": args.limit,
        "limit_per_split": args.limit_per_split,
        "random_choices": "none (the original condition; the manifest's own seed is in its meta, SPEC I3)",
        "rows_format": ROWS_FORMAT,
        "attention": {**ATTENTION_PROTOCOL, **(attn_record or {})},
        "condition_params": params,
        "device": device,
        "device_map": device_map,
        "dtype": run_dtype if run_dtype is not None else (rows_dtypes[0] if len(rows_dtypes) == 1 else None),
        "dtype_this_run": run_dtype,
        "dtype_requested": args.dtype,
        "fallback_dtype": fallback,
        "dtype_rule": {"allowed": {k: list(v) for k, v in RQ2_DTYPES.items()}, "auto": RQ2_AUTO_DTYPE,
                       "rule": BF16_RULE},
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
        "s_per_forward": {"unmasked": speed["unmasked"]["mean_s"], "knockout": speed["knockout"]["mean_s"],
                          "per_question": speed["per_question"]["mean_s"],
                          "source": "mean runtime_s of this selection's rows in rows.csv", "detail": speed},
        "timing_this_run": timing_run,
        "memory_guard_this_run": memory,
        "aborted": aborted,
        "rq1_reference": rq1_info,
        "rq1_comparison": comparison,
        "attention_mass_sum_max_abs_err": mass_sum_error(unmasked),
        "counts": {"n_selected_questions": len(selected), "rows_per_question": len(conditions),
                   "n_expected_rows": n_expected, "n_rows_done": len(df), "complete": len(df) == n_expected,
                   **q_counts, "n_questions_scored_this_run": n_scored, "n_questions_todo_this_run": len(todo),
                   "n_rows_written_this_run": n_written},
        "dataset": dataset_info,
        "outputs": {"rows": rp._display(paths.rows), "meta": rp._display(paths.meta), "log": rp._display(paths.log)},
        "wall_s_this_run": time.perf_counter() - t_run,
        "runs": [*runs, this_run],
    }
    write_meta(paths.meta, meta, manifest=manifest_file, env=env_start, argv=cmd, started_at=started, git=git)
    log.info("rows: %d of %d done (%d written this run; %d of %d questions complete) in %s", len(df), n_expected,
             n_written, q_counts["n_questions_complete"], len(selected), rp._display(paths.rows))
    log.info("s per forward (rows): unmasked %s, knockout %s; s per question %s", speed["unmasked"]["mean_s"],
             speed["knockout"]["mean_s"], speed["per_question"]["mean_s"])
    log.info("eager vs RQ1 sdpa p_yes: %d matched, max |diff| %s, %d over %g", comparison["n_matched"],
             comparison["max_abs_diff"], comparison["n_over_tolerance"], RQ1_TOLERANCE)
    log.info("meta written to %s", rp._display(paths.meta))
    if aborted:
        log.error("stopped by the memory guard after %d of %d questions; exit code %d. Rerun the same command to "
                  "resume", n_scored, len(todo), EXIT_VRAM_ABORT)
        return EXIT_VRAM_ABORT
    return 0


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, dataset: Any | None = None,
         n_layers_of: LayerCount | None = None) -> int:
    """CLI entry point. `loader(name, device, dtype, image_mode=..[, device_map=..])`, `dataset` and
    `n_layers_of(name)` (the LLM layer count, default from the model config) are injectable (tests use fakes)."""
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    models.model_id(args.model)  # NotImplementedError before any output is created
    try:
        splits = rp.parse_splits(args.splits)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.exists():
        print(f"ERROR: manifest {manifest_file.as_posix()} not found", file=sys.stderr)
        return 1
    paths = rp.output_paths(args.out, args.model, EXPERIMENT)
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths.log)
    try:
        return run(args, cmd, paths, splits, loader or models.load_model, dataset, n_layers_of or config_n_layers)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


if __name__ == "__main__":
    sys.exit(main())
