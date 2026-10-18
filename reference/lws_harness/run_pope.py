#!/usr/bin/env python3
"""Score a model on POPE under any of the seven image conditions.

Every question is scored by reading the yes/no logits at the first assistant position
(the smoke test's method). Rows stream to results/pope/<model>.csv; a rerun skips rows
already there, so a crash or Ctrl-C loses at most one question.

    # Harness check: reproduce the smoke test (adversarial, with/without image)
    python run_pope.py --model qwen2.5-vl-3b --splits adversarial --conditions smoke --limit 50

    # POPE baseline (Sep 28 - Oct 4): with_image on 500 questions from each split
    python run_pope.py --model qwen2.5-vl-3b --conditions baseline

    # RQ1 (Oct 5 - 11): all seven conditions on the same 1,500 questions
    python run_pope.py --model qwen2.5-vl-3b --conditions rq1

    # Split one run over three laptops: each runs one shard, then analyze.py merges them
    python run_pope.py --model qwen2.5-vl-3b --conditions rq1 --shard 1/3

Conditions: with_image, gray, blur_mild, blur_strong, patch_shuffle, random_image, no_image,
or the presets baseline (with_image), smoke (with_image,no_image), rq1 (all seven).
"""
from __future__ import annotations

import lws  # noqa: F401  (sets PYTORCH_ENABLE_MPS_FALLBACK before torch loads)

import argparse
import csv
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import datasets
import torch
import transformers

from lws.conditions import CONDITIONS, ConditionContext, parse_conditions
from lws.data import POPE_ID, POPE_SPLITS, Pope, load_pope
from lws.models import (DTYPES, MODELS, ModelBundle, build_inputs, first_word, greedy_generate, load_model,
                        reload_model, resolve_model, score_yes_no)
from lws.results import CSV_COLUMNS, prepare_results_file

log = logging.getLogger("lws")


def resolve_device(name: str) -> str:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available (needs Apple silicon, macOS 12.3+, and an arm64 Python)")
    if name == "cpu":
        log.warning("running on CPU; fine for testing, far too slow for the real run")
    return name


def context(bundle: ModelBundle, pope: Pope, row: dict, seed: int) -> tuple[ConditionContext, dict]:
    swap_holder: dict = {}

    def swap():
        swap_holder["id"] = pope.swap_source(row)
        return pope.image(swap_holder["id"])

    return ConditionContext(key=row["key"], side=bundle.image_side, fill=bundle.pad_fill, swap=swap, seed=seed), \
        swap_holder


def score_question(bundle: ModelBundle, pope: Pope, row: dict, conditions: list[str], greedy: bool,
                   seed: int) -> tuple[list[dict], bool]:
    rows, all_finite = [], True
    image = pope.ds[row["row"]]["image"]
    for cond in conditions:
        ctx, swap_holder = context(bundle, pope, row, seed)
        inputs = build_inputs(bundle, row["question"], image, cond, ctx)
        s = score_yes_no(bundle, inputs)
        all_finite &= s["finite"]
        pred = "yes" if s["p_yes"] > 0.5 else "no"
        greedy_text = ""
        if greedy and s["finite"]:
            new_ids, text = greedy_generate(bundle, inputs)
            greedy_text = repr(text)
            if first_word(text) != pred:
                log.warning("greedy check DISAGREES %s %s: generated %r, logit answer %s (p_yes=%.3f, "
                            "yes/no mass=%.3f, top token %r)", row["key"], cond, text, pred,
                            s["p_yes"], s["yes_no_mass"], s["top_token"])
            if new_ids and new_ids[0] != s["top_id"]:
                log.warning("greedy first token %r != forward-pass argmax %r (%s %s)",
                            bundle.tokenizer.convert_ids_to_tokens(new_ids[0]), s["top_token"], row["key"], cond)
        rows.append({
            "question_id": row["question_id"], "image_id": row["image_source"], "split": row["split"],
            "condition": cond, "question": row["question"], "gt_answer": row["answer"], "pred_answer": pred,
            "yes_logit": s["yes_logit"], "no_logit": s["no_logit"], "p_yes": s["p_yes"],
            "correct": int(pred == row["answer"]), "model": bundle.model_id, "prompt_template": inputs.prompt,
            "dtype": bundle.dtype_name, "runtime_s": round(s["runtime_s"], 5),
            "yes_no_mass": s["yes_no_mass"], "top_token": s["top_token"],
            "n_visual_tokens": inputs.n_visual_tokens, "greedy_text": greedy_text,
            "swap_image_id": swap_holder.get("id", ""), "device": bundle.device_map,
        })
    return rows, all_finite


def check_dtype(bundle: ModelBundle, pope: Pope, probe_rows: list[dict], conditions: list[str], fallback: str,
                seed: int) -> ModelBundle:
    """Warm-up passes (the first MPS passes compile kernels) that double as the NaN/inf check."""
    while True:
        bad = None
        for row in probe_rows:
            image = pope.ds[row["row"]]["image"]
            for cond in conditions:
                ctx, _ = context(bundle, pope, row, seed)
                s = score_yes_no(bundle, build_inputs(bundle, row["question"], image, cond, ctx))
                if not s["finite"]:
                    bad = (row["key"], cond)
                    break
            if bad:
                break
        if bad is None:
            log.info("dtype %s gives finite logits on %d probe question(s) x %d condition(s)",
                     bundle.dtype_name, len(probe_rows), len(conditions))
            return bundle
        if bundle.dtype_name == fallback:
            raise RuntimeError(f"non-finite logits in {fallback} as well ({bad[0]} {bad[1]}); not a precision issue")
        log.warning("%s gave NaN/inf logits on probe %s (%s): FALLING BACK TO %s", bundle.dtype_name, bad[0], bad[1],
                    fallback)
        bundle = reload_model(bundle, fallback)


def check_versions() -> None:
    if int(transformers.__version__.split(".")[0]) < 5:
        raise SystemExit(f"transformers {transformers.__version__} is too old; install requirements.txt into a fresh "
                         "virtual environment and run with that environment's python.")


def setup_logging(path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):  # non-UTF-8 consoles (e.g. Windows) choke on some BPE tokens
        sys.stdout.reconfigure(errors="backslashreplace")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 1, 1
    i, n = (int(x) for x in spec.split("/"))
    if not 1 <= i <= n:
        raise SystemExit("--shard must be i/n with 1 <= i <= n")
    return i, n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"one of {list(MODELS)}, a Hub id, or a local path")
    p.add_argument("--dataset", default=POPE_ID)
    p.add_argument("--splits", default=",".join(POPE_SPLITS))
    p.add_argument("--n", default="500", help="questions per split, balanced yes/no; 'all' = the full 3,000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conditions", default="baseline")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--device-map", default=None,
                   help="'auto' spreads the model over all GPUs (LLaVA-7B on Kaggle's 2x T4); default: --device")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on mps/cuda, bfloat16 on cpu (CPU float16 kernels are very slow)")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used if --dtype gives NaN/inf logits; float32 needs ~15 GB for a 3B model")
    p.add_argument("--image-side", type=int, default=None, help="Qwen only: canvas side in px, multiple of 28")
    p.add_argument("--probe", type=int, default=2, help="questions used for warm-up and the dtype check")
    p.add_argument("--greedy-check", type=int, default=10, help="questions per split that also get a greedy generation")
    p.add_argument("--limit", type=int, default=None, help="only the first K sampled questions of each split")
    p.add_argument("--shard", default=None, help="i/n: score every n-th question starting at the i-th")
    p.add_argument("--out-dir", default="results/pope")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    check_versions()
    model_id, short = resolve_model(args.model)
    shard_i, shard_n = parse_shard(args.shard)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = short if shard_n == 1 else f"{short}.shard{shard_i}of{shard_n}"
    out_csv = out_dir / f"{stem}.csv"
    setup_logging(out_csv.with_suffix(".log"))
    conditions = parse_conditions(args.conditions)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    n = None if args.n == "all" else int(args.n)
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "transformers": transformers.__version__, "datasets": datasets.__version__,
           "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")}
    log.info("env: %s", env)
    log.info("model %s | splits %s | n=%s seed=%d | conditions %s | shard %d/%d -> %s",
             model_id, splits, args.n, args.seed, conditions, shard_i, shard_n, out_csv)

    pope = load_pope(splits, n, args.seed, args.dataset)
    work = []  # (row, greedy?)
    for split in splits:
        rows = pope.questions[split][: args.limit]
        work += [(r, r["pos"] < args.greedy_check) for r in rows if r["pos"] % shard_n == shard_i - 1]

    device = resolve_device(args.device)
    done = prepare_results_file(out_csv)
    todo = [(r, g) for r, g in work if any((r["split"], r["question_id"], c) not in done for c in conditions)]
    log.info("%d of %d questions need scoring", len(todo), len(work))
    if todo:
        dtype = args.dtype if args.dtype != "auto" else ("bfloat16" if device == "cpu" else "float16")
        bundle = load_model(model_id, device, dtype, args.image_side, args.device_map)
        first = todo[0][0]
        image = pope.ds[first["row"]]["image"]
        for cond in conditions:
            ctx, _ = context(bundle, pope, first, args.seed)
            inp = build_inputs(bundle, first["question"], image, cond, ctx)
            log.info("%s: %d visual tokens, %d input tokens; prompt_template=%r", cond, inp.n_visual_tokens,
                     inp.tensors["input_ids"].shape[1], inp.prompt)
        for kind in ("yes", "no"):
            log.info("%s variants -> token ids %s; single-token ids used: %s", kind,
                     bundle.token_report[kind], bundle.token_report[f"{kind}_ids_used"])
        bundle = check_dtype(bundle, pope, [r for r, _ in todo[:max(1, args.probe)]], conditions,
                             args.fallback_dtype, args.seed)
        (out_dir / f"{stem}.meta.json").write_text(json.dumps({
            "model": model_id, "family": bundle.family, "image_side": bundle.image_side, "splits": splits,
            "n": args.n, "seed": args.seed, "conditions": conditions, "shard": f"{shard_i}/{shard_n}",
            "token_ids": bundle.token_report, "env": env}, indent=2, default=str))

        t_start = time.perf_counter()
        with out_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
            if f.tell() == 0:
                writer.writeheader()
            for k, (row, greedy) in enumerate(todo, 1):
                missing = [c for c in conditions if (row["split"], row["question_id"], c) not in done]
                rows, finite = score_question(bundle, pope, row, missing, greedy, args.seed)
                if not finite:
                    if bundle.dtype_name == args.fallback_dtype:
                        raise RuntimeError(f"non-finite logits in {bundle.dtype_name} on {row['key']}")
                    log.warning("%s gave NaN/inf logits on %s: FALLING BACK TO %s and re-scoring the question",
                                bundle.dtype_name, row["key"], args.fallback_dtype)
                    bundle = reload_model(bundle, args.fallback_dtype)
                    rows, finite = score_question(bundle, pope, row, missing, greedy, args.seed)
                    if not finite:
                        raise RuntimeError(f"non-finite logits in {bundle.dtype_name} on {row['key']}")
                writer.writerows(rows)  # one write per question, so a question never ends up half-written
                f.flush()
                os.fsync(f.fileno())
                if k % 25 == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_start) / k
                    log.info("[%d/%d] %.2f s per question, ETA %.1f min", k, len(todo), rate,
                             rate * (len(todo) - k) / 60)
    log.info("done: %s. Next: python analyze.py", out_csv)
    return out_csv


if __name__ == "__main__":
    main()
