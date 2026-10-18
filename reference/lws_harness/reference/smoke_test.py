#!/usr/bin/env python3
"""Visual-reliance smoke test: Qwen2.5-VL-3B-Instruct on POPE (adversarial split).

Every sampled question is scored twice, with its COCO image and as a text-only chat,
by reading the next-token logits at the first assistant position. No generated text
is parsed. Rows stream to results/smoke_qwen25vl3b.csv, and a rerun skips rows that
are already there. The summary is printed and saved to results/smoke_summary.json.

    python smoke_test.py                  # 500 questions x 2 conditions
    python smoke_test.py --limit 20       # quick timing check; a later full run resumes
    python smoke_test.py --summary-only   # recompute the summary from the CSV

Adding an image condition: write a function (canvas, key) -> PIL image and register it
in CONDITIONS, then pass its name in --conditions. Adding a model: give load_model()
and build_inputs() a branch for it; score_yes_no() and summarize() are model-agnostic.
"""
from __future__ import annotations

import os

# PyTorch reads this when it initializes, so it has to be set before `import torch`.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import ast
import csv
import gc
import json
import logging
import math
import platform
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

log = logging.getLogger("smoke")

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DATASET_ID = "lmms-lab/POPE"
# The default config is one 9,000-row "test" split; `category` says which POPE split
# (adversarial/popular/random, 3,000 rows each) a row belongs to. The repo's "Full" config
# has them as real splits, but datasets < 2.14 can't see configs declared in the dataset
# card, so filtering the default split is the path that works on every version.
DATASET_SPLIT = "test"
PROMPT_SUFFIX = "Answer the question using a single word."
# Qwen2.5-VL: 14 px patches merged 2x2, so one visual token per 28x28 px.
# A 448x448 canvas is 16x16 = 256 visual tokens for every image.
IMAGE_SIDE = 448
YES_VARIANTS = ("Yes", "yes", " Yes")
NO_VARIANTS = ("No", "no", " No")
N_GREEDY_CHECK = 10
N_BOOT = 1000
# Next stage: 500 questions x 3 splits, conditions with_image, gray, blur, patch_shuffle,
# random_image (5 with an image) plus no_image (text-only). Text-only passes are far
# cheaper, so the projection weights the two kinds separately.
PROJECTION = {"questions": 1500, "image_conditions": 5, "text_conditions": 1}
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

CSV_COLUMNS = [
    "question_id", "image_id", "split", "condition", "question", "gt_answer", "pred_answer",
    "yes_logit", "no_logit", "p_yes", "correct", "model", "prompt_template", "dtype", "runtime_s",
    # Diagnostics beyond the spec:
    # yes_no_mass: full-vocab softmax probability on the yes/no tokens (is the 2-way softmax meaningful?)
    # top_token: argmax token at the scored position, as the BPE token string
    # n_visual_tokens: count of <|image_pad|> tokens (0 for text-only)
    # greedy_text: repr() of the greedy generation for the sanity-check rows, empty elsewhere
    "yes_no_mass", "top_token", "n_visual_tokens", "greedy_text",
]


# --------------------------------------------------------------------------- conditions

def letterbox(image: Image.Image, side: int, fill: tuple[int, int, int]) -> Image.Image:
    """Fit the whole image into a side x side canvas, keeping its aspect ratio, and pad the rest.

    Nothing is cropped, so the queried object can't be cut out (which would change the
    ground truth), and shapes aren't stretched.
    """
    image = image.convert("RGB")  # COCO has some grayscale images
    w, h = image.size
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image.resize((nw, nh), Image.Resampling.BICUBIC), ((side - nw) // 2, (side - nh) // 2))
    return canvas


def _original(canvas: Image.Image, key: str) -> Image.Image:
    return canvas


# Condition name -> function(canvas, key) returning the image the model sees, or None for a
# text-only chat (no image entry in the message, so no placeholder tokens at all).
# `canvas` is the letterboxed image; `key` is the question_id, for seeding stochastic
# conditions (patch shuffle, random image) reproducibly. Example for later:
#     "blur": lambda canvas, key: canvas.filter(ImageFilter.GaussianBlur(8)),
CONDITIONS: dict[str, Callable[[Image.Image, str], Image.Image] | None] = {
    "with_image": _original,
    "no_image": None,
}


# --------------------------------------------------------------------------- model

@dataclass
class ModelBundle:
    model_id: str
    model: torch.nn.Module | None
    processor: object
    device: torch.device
    dtype_name: str
    image_side: int
    pad_fill: tuple[int, int, int]
    yes_ids: list[int]
    no_ids: list[int]
    token_report: dict
    image_token_id: int

    @property
    def tokenizer(self):
        return self.processor.tokenizer


@dataclass
class ModelInputs:
    tensors: dict
    prompt: str  # chat-template output, before the processor expands <|image_pad|>
    n_visual_tokens: int


def _single_token_ids(tokenizer, variants: tuple[str, ...]) -> tuple[list[int], dict[str, list[int]]]:
    report = {v: tokenizer.encode(v, add_special_tokens=False) for v in variants}
    ids = sorted({enc[0] for enc in report.values() if len(enc) == 1})
    if not ids:
        raise RuntimeError(f"none of {variants} encodes to a single token: {report}")
    return ids, report


def load_model(model_id: str = MODEL_ID, device: str = "mps", dtype: str = "float16",
               image_side: int = IMAGE_SIDE) -> ModelBundle:
    if image_side % 28:
        raise ValueError("image_side must be a multiple of 28 (14 px patches, 2x2 merge)")
    pixels = image_side * image_side
    # Inputs are already image_side x image_side canvases; min == max == that area makes
    # the processor's smart_resize map them to themselves. On their own, equal min/max
    # pixels do NOT fix the token count, because smart_resize keeps the aspect ratio.
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=pixels, max_pixels=pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=DTYPES[dtype], attn_implementation="sdpa", device_map=device,
    ).eval()
    yes_ids, yes_report = _single_token_ids(processor.tokenizer, YES_VARIANTS)
    no_ids, no_report = _single_token_ids(processor.tokenizer, NO_VARIANTS)
    if set(yes_ids) & set(no_ids):
        raise RuntimeError(f"yes and no token ids overlap: {yes_ids} {no_ids}")
    # Pad with the normalization mean so padded pixels normalize to ~0.
    pad_fill = tuple(int(round(255 * m)) for m in processor.image_processor.image_mean)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("loaded %s: %.2fB params, %s on %s, attention=%s, image processor=%s",
             model_id, n_params / 1e9, dtype, device, model.config._attn_implementation,
             type(processor.image_processor).__name__)
    return ModelBundle(
        model_id=model_id, model=model, processor=processor, device=torch.device(device), dtype_name=dtype,
        image_side=image_side, pad_fill=pad_fill, yes_ids=yes_ids, no_ids=no_ids,
        token_report={"yes": yes_report, "no": no_report, "yes_ids_used": yes_ids, "no_ids_used": no_ids},
        image_token_id=model.config.image_token_id,
    )


def reload_model(bundle: ModelBundle, dtype: str) -> ModelBundle:
    n_params = sum(p.numel() for p in bundle.model.parameters())
    bundle.model = None
    gc.collect()
    if bundle.device.type == "mps":
        torch.mps.empty_cache()
    if dtype == "float32":
        log.warning("float32 weights need about %.0f GB of memory; on a 16 GB Mac use --fallback-dtype bfloat16",
                    n_params * 4 / 1e9)
    return load_model(bundle.model_id, bundle.device.type, dtype, bundle.image_side)


def build_inputs(bundle: ModelBundle, question: str, image: Image.Image | None, condition: str,
                 key: str = "") -> ModelInputs:
    transform = CONDITIONS[condition]
    shown = None
    if transform is not None:
        shown = transform(letterbox(image, bundle.image_side, bundle.pad_fill), key)
    text = f"{question.strip()}\n{PROMPT_SUFFIX}"
    content = ([{"type": "image"}] if shown is not None else []) + [{"type": "text", "text": text}]
    prompt = bundle.processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    enc = bundle.processor(text=[prompt], images=None if shown is None else [shown], return_tensors="pt")
    tensors = {k: v.to(bundle.device) for k, v in enc.items()}
    if "pixel_values" in tensors:
        tensors["pixel_values"] = tensors["pixel_values"].to(DTYPES[bundle.dtype_name])
    n_visual = int((enc["input_ids"] == bundle.image_token_id).sum())
    return ModelInputs(tensors=tensors, prompt=prompt, n_visual_tokens=n_visual)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def score_yes_no(bundle: ModelBundle, inputs: ModelInputs) -> dict:
    """One forward pass; yes/no logits at the first assistant position (the last prompt token)."""
    _sync(bundle.device)
    t0 = time.perf_counter()
    out = bundle.model(**inputs.tensors, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1].float().cpu()  # copying to the CPU waits for the device
    runtime = time.perf_counter() - t0
    finite = bool(torch.isfinite(logits).all())
    yes_logit = torch.logsumexp(logits[bundle.yes_ids], 0).item()
    no_logit = torch.logsumexp(logits[bundle.no_ids], 0).item()
    p_yes = torch.softmax(torch.tensor([yes_logit, no_logit], dtype=torch.float64), 0)[0].item()
    log_probs = torch.log_softmax(logits.double(), 0)
    yes_no_mass = log_probs[bundle.yes_ids + bundle.no_ids].logsumexp(0).exp().item()
    top_id = int(logits.argmax())
    return {"yes_logit": yes_logit, "no_logit": no_logit, "p_yes": p_yes, "yes_no_mass": yes_no_mass,
            "top_id": top_id, "top_token": bundle.tokenizer.convert_ids_to_tokens(top_id),
            "finite": finite, "runtime_s": runtime}


@torch.inference_mode()
def greedy_generate(bundle: ModelBundle, inputs: ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
    # Qwen's generation_config ships do_sample=True and repetition_penalty=1.05; override
    # both so this is plain argmax decoding, comparable with the forward-pass logits.
    out = bundle.model.generate(**inputs.tensors, max_new_tokens=max_new_tokens, do_sample=False,
                                num_beams=1, repetition_penalty=1.0)
    new_ids = out[0, inputs.tensors["input_ids"].shape[1]:].tolist()
    return new_ids, bundle.tokenizer.decode(new_ids, skip_special_tokens=True)


def first_word(text: str) -> str:
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else ""


# --------------------------------------------------------------------------- data

def load_pope(split: str = "adversarial", n: int = 500, seed: int = 0,
              dataset_id: str = DATASET_ID) -> datasets.Dataset:
    """Balanced sample from one POPE split: n // 2 'yes' and n - n // 2 'no', shuffled, fixed seed."""
    ds = load_dataset(dataset_id, split=DATASET_SPLIT)
    log.info("%s [%s]: %d rows, columns %s", dataset_id, DATASET_SPLIT, len(ds), ds.column_names)
    first = ds[0]
    img = first.get("image")
    log.info("sample row: %s | image %s %s", {k: v for k, v in first.items() if k != "image"},
             getattr(img, "size", None), getattr(img, "mode", None))
    missing = {"question_id", "question", "answer", "image_source", "image", "category"} - set(ds.column_names)
    if missing:
        raise RuntimeError(f"POPE schema changed, missing columns: {sorted(missing)}")
    categories = [str(c) for c in ds["category"]]
    keep = [i for i, c in enumerate(categories) if c == split]
    if not keep:
        raise RuntimeError(f"no rows with category {split!r}; found {sorted(set(categories))}")
    ds = ds.select(keep)
    log.info("category %r: %d rows", split, len(ds))
    answers = np.array([str(a).strip().lower() for a in ds["answer"]])
    if set(answers) - {"yes", "no"}:
        raise RuntimeError(f"unexpected answers: {set(answers) - {'yes', 'no'}}")
    rng = np.random.default_rng(seed)
    n_yes = n // 2
    pick = np.concatenate([rng.choice(np.flatnonzero(answers == "yes"), n_yes, replace=False),
                           rng.choice(np.flatnonzero(answers == "no"), n - n_yes, replace=False)])
    rng.shuffle(pick)
    sample = ds.select(pick.tolist())
    log.info("sampled %d questions (seed %d): %d yes / %d no, %d distinct images",
             len(sample), seed, n_yes, n - n_yes, len(set(sample["image_source"])))
    return sample


# --------------------------------------------------------------------------- results file

def _row_complete(r: dict) -> bool:
    if None in r or any(r.get(c) is None for c in CSV_COLUMNS):
        return False
    try:
        return r["pred_answer"] in ("yes", "no") and math.isfinite(float(r["p_yes"])) \
            and math.isfinite(float(r["runtime_s"]))
    except ValueError:
        return False


def prepare_results_file(path: Path) -> set[tuple[str, str, str]]:
    """Return the (split, question_id, condition) keys already done.

    Rows cut off by a crash are dropped and the file is rewritten so appends stay clean.
    """
    if not path.exists() or path.stat().st_size == 0:
        return set()
    rows, dropped = [], 0
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_COLUMNS:
            raise SystemExit(f"{path} has different columns than this script writes; move it aside first")
        try:
            for r in reader:
                if _row_complete(r):
                    rows.append(r)
                else:
                    dropped += 1
        except csv.Error:
            dropped += 1
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        ends_clean = f.read(1) == b"\n"
    if dropped or not ends_clean:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
        log.warning("dropped %d incomplete row(s) from %s", dropped, path)
    log.info("resuming: %d rows already in %s", len(rows), path)
    return {(r["split"], r["question_id"], r["condition"]) for r in rows}


def read_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=CSV_COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in ("yes_logit", "no_logit", "p_yes", "runtime_s", "yes_no_mass"):
        df[c] = pd.to_numeric(df[c])
    for c in ("correct", "n_visual_tokens"):
        df[c] = pd.to_numeric(df[c]).astype(int)
    return df.drop_duplicates(subset=["model", "split", "question_id", "condition"], keep="last")


# --------------------------------------------------------------------------- statistics

def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [math.nan, math.nan]
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    """95% CI for mean(a) - mean(b), resampling the two groups independently."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return [math.nan, math.nan]
    diff = (a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
            - b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1))
    return [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


def kl_two_way(yes_p, no_p, yes_q, no_q) -> np.ndarray:
    """KL(P || Q) in nats between the 2-way softmaxes of (yes, no) logit pairs."""
    lp = np.stack([np.asarray(yes_p, float), np.asarray(no_p, float)], axis=1)
    lq = np.stack([np.asarray(yes_q, float), np.asarray(no_q, float)], axis=1)
    lp = lp - np.logaddexp(lp[:, :1], lp[:, 1:])
    lq = lq - np.logaddexp(lq[:, :1], lq[:, 1:])
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def mcnemar(b: int, c: int) -> dict:
    """b: correct only in the reference condition; c: correct only in the other condition."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_exact": 1.0, "chi2_cc": 0.0, "p_chi2_cc": 1.0}
    p_exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "p_exact": p_exact, "chi2_cc": chi2, "p_chi2_cc": math.erfc(math.sqrt(chi2 / 2))}


def _classification(g: pd.DataFrame, rng: np.random.Generator, n_boot: int) -> dict:
    y = g["gt_answer"].eq("yes").to_numpy()
    p = g["pred_answer"].eq("yes").to_numpy()
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else math.nan
    return {
        "n": len(g), "accuracy": (tp + tn) / len(g), "accuracy_ci95": bootstrap_ci(y == p, rng, n_boot),
        "precision": precision, "recall": recall, "f1": f1, "yes_ratio": float(p.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "mean_yes_no_mass": float(g["yes_no_mass"].mean()),
        "frac_yes_no_mass_below_0.5": float((g["yes_no_mass"] < 0.5).mean()),
        "top_tokens": g["top_token"].value_counts().head(5).to_dict(),
        "n_visual_tokens": sorted(int(v) for v in g["n_visual_tokens"].unique()),
    }


def _paired(both: pd.DataFrame, rng: np.random.Generator, n_boot: int) -> dict:
    """`both` joins the reference (_ref) and other (_cond) condition rows of the same questions."""
    kl = kl_two_way(both["yes_logit_ref"], both["no_logit_ref"], both["yes_logit_cond"], both["no_logit_cond"])
    gt_yes = both["gt_answer_ref"].eq("yes").to_numpy()
    pred_yes = both["pred_answer_ref"].eq("yes").to_numpy()
    groups = {
        "all": np.ones(len(both), dtype=bool),
        "correct": gt_yes == pred_yes,
        "false_positive": ~gt_yes & pred_yes,  # hallucination: said yes, object absent
        "false_negative": gt_yes & ~pred_yes,
        "true_positive": gt_yes & pred_yes,
        "true_negative": ~gt_yes & ~pred_yes,
    }
    kl_stats = {
        name: {"n": int(m.sum()),
               "mean": float(kl[m].mean()) if m.any() else math.nan,
               "mean_ci95": bootstrap_ci(kl[m], rng, n_boot),
               "median": float(np.median(kl[m])) if m.any() else math.nan}
        for name, m in groups.items()
    }
    fp_kl, tn_kl = kl[groups["false_positive"]], kl[groups["true_negative"]]
    ref_ok = both["correct_ref"].to_numpy() == 1
    cond_ok = both["correct_cond"].to_numpy() == 1
    return {
        "n_pairs": len(both),
        "flip_rate": float((both["pred_answer_ref"] != both["pred_answer_cond"]).mean()),
        "kl_definition": "KL(P_ref || P_cond) in nats on the 2-way yes/no softmax; groups use the ref outcome",
        "kl_by_ref_outcome": kl_stats,
        # Clean hallucination contrast: FP and TN are both absent-object questions.
        "kl_fp_minus_tn": {
            "diff": float(fp_kl.mean() - tn_kl.mean()) if len(fp_kl) and len(tn_kl) else math.nan,
            "ci95": bootstrap_diff_ci(fp_kl, tn_kl, rng, n_boot),
        },
        "mcnemar": mcnemar(int((ref_ok & ~cond_ok).sum()), int((~ref_ok & cond_ok).sum())),
    }


def summarize(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0, reference: str = "with_image") -> dict:
    rng = np.random.default_rng(seed)
    present = set(df["condition"])
    order = [c for c in CONDITIONS if c in present] + sorted(present - set(CONDITIONS))
    out: dict = {"per_condition": {}, "paired": {}, "timing": {}}
    for cond in order:
        out["per_condition"][cond] = _classification(df[df["condition"] == cond], rng, n_boot)

    keyed = {c: df[df["condition"] == c].set_index(["split", "question_id"]) for c in order}
    if reference in keyed:
        for cond in order:
            if cond == reference:
                continue
            both = keyed[reference].join(keyed[cond], how="inner", lsuffix="_ref", rsuffix="_cond")
            if len(both):
                out["paired"][f"{reference}_vs_{cond}"] = _paired(both, rng, n_boot)

    image_rows = df[df["n_visual_tokens"] > 0]["runtime_s"]
    text_rows = df[df["n_visual_tokens"] == 0]["runtime_s"]
    t_img = float(image_rows.mean()) if len(image_rows) else math.nan
    t_txt = float(text_rows.mean()) if len(text_rows) else math.nan
    proj = PROJECTION["questions"] * (PROJECTION["image_conditions"] * t_img + PROJECTION["text_conditions"] * t_txt)
    out["timing"] = {
        "mean_s_per_forward": {c: float(df[df["condition"] == c]["runtime_s"].mean()) for c in order},
        "median_s_per_forward": {c: float(df[df["condition"] == c]["runtime_s"].median()) for c in order},
        "mean_s_per_forward_all": float(df["runtime_s"].mean()),
        "projection": {**PROJECTION, "s_per_image_forward": t_img, "s_per_text_forward": t_txt,
                       "seconds": proj, "hours": proj / 3600,
                       "note": "forward passes for one model only; excludes model load, preprocessing, greedy checks"},
    }
    out["dtype_counts"] = {f"{c}/{d}": int(n) for (c, d), n in df.groupby(["condition", "dtype"]).size().items()}

    g = df[df["greedy_text"] != ""]
    disagreements = []
    for r in g.itertuples():
        text = ast.literal_eval(r.greedy_text)
        if first_word(text) != r.pred_answer:
            disagreements.append({"question_id": r.question_id, "condition": r.condition, "greedy_text": text,
                                  "logit_answer": r.pred_answer, "p_yes": r.p_yes, "yes_no_mass": r.yes_no_mass})
    out["greedy_check"] = {"n": len(g), "agree": len(g) - len(disagreements), "disagreements": disagreements}
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _f(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def print_summary(s: dict) -> None:
    m = s.get("meta", {})
    lines = [f"\n=== {m.get('model')} | POPE {m.get('split')} | n={m.get('n')} seed={m.get('seed')} ==="]
    lines.append(f"{'condition':<12}{'n':>5}{'acc':>7}  {'95% CI':<16}{'prec':>6}{'rec':>7}{'F1':>7}"
                 f"{'yes%':>7}{'y/n mass':>10}{'s/pass':>8}")
    for cond, r in s["per_condition"].items():
        ci = r["accuracy_ci95"]
        lines.append(f"{cond:<12}{r['n']:>5}{_f(r['accuracy']):>7}  [{_f(ci[0])}, {_f(ci[1])}]  "
                     f"{_f(r['precision']):>6}{_f(r['recall']):>7}{_f(r['f1']):>7}{_f(r['yes_ratio']):>7}"
                     f"{_f(r['mean_yes_no_mass']):>10}{_f(s['timing']['mean_s_per_forward'][cond], 2):>8}")
    for name, p in s["paired"].items():
        mc = p["mcnemar"]
        lines.append(f"\n{name}  (paired n={p['n_pairs']})")
        lines.append(f"  flip rate {_f(p['flip_rate'])} | McNemar b={mc['b']} c={mc['c']} "
                     f"exact p={mc['p_exact']:.3g} (chi2 cc p={mc['p_chi2_cc']:.3g})")
        lines.append("  KL(with || other), nats, by with_image outcome:")
        for g, k in p["kl_by_ref_outcome"].items():
            lines.append(f"    {g:<15} n={k['n']:<4} mean {_f(k['mean'])} [{_f(k['mean_ci95'][0])}, "
                         f"{_f(k['mean_ci95'][1])}]  median {_f(k['median'])}")
        d = p["kl_fp_minus_tn"]
        lines.append(f"  FP - TN mean KL: {_f(d['diff'])} [{_f(d['ci95'][0])}, {_f(d['ci95'][1])}]"
                     "  (< 0 means hallucinations lean on the image less)")
    gc_ = s["greedy_check"]
    lines.append(f"\ngreedy check: {gc_['agree']}/{gc_['n']} agree with the logit answer")
    for d in gc_["disagreements"]:
        lines.append(f"  q{d['question_id']} {d['condition']}: generated {d['greedy_text']!r}, "
                     f"logits say {d['logit_answer']} (p_yes={_f(d['p_yes'])}, yes/no mass={_f(d['yes_no_mass'])})")
    pr = s["timing"]["projection"]
    lines.append(f"\ntiming: {_f(pr['s_per_image_forward'], 3)} s per image pass, "
                 f"{_f(pr['s_per_text_forward'], 3)} s per text-only pass")
    lines.append(f"projected {pr['questions']} questions x ({pr['image_conditions']} image + "
                 f"{pr['text_conditions']} text-only) conditions: {_f(pr['hours'], 2)} h of forward passes per model")
    lines.append(f"dtype rows: {s['dtype_counts']}")
    print("\n".join(lines), flush=True)


# --------------------------------------------------------------------------- run

def resolve_device(name: str) -> str:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available (needs Apple silicon, macOS 12.3+, and an arm64 Python)")
    if name == "cpu":
        log.warning("running on CPU; fine for testing, far too slow for the real run")
    return name


def score_question(bundle: ModelBundle, row: dict, split: str, conditions: list[str],
                   greedy: bool) -> tuple[list[dict], bool]:
    rows, all_finite = [], True
    gt = str(row["answer"]).strip().lower()
    for cond in conditions:
        inputs = build_inputs(bundle, row["question"], row["image"], cond, key=row["question_id"])
        s = score_yes_no(bundle, inputs)
        all_finite &= s["finite"]
        pred = "yes" if s["p_yes"] > 0.5 else "no"
        greedy_text = ""
        if greedy and s["finite"]:
            new_ids, text = greedy_generate(bundle, inputs)
            greedy_text = repr(text)
            if first_word(text) != pred:
                log.warning("greedy check DISAGREES q%s %s: generated %r, logit answer %s (p_yes=%.3f, "
                            "yes/no mass=%.3f, top token %r)", row["question_id"], cond, text, pred,
                            s["p_yes"], s["yes_no_mass"], s["top_token"])
            if new_ids and new_ids[0] != s["top_id"]:
                log.warning("greedy first token %r != forward-pass argmax %r (q%s %s)",
                            bundle.tokenizer.convert_ids_to_tokens(new_ids[0]), s["top_token"],
                            row["question_id"], cond)
        rows.append({
            "question_id": row["question_id"], "image_id": row["image_source"], "split": split,
            "condition": cond, "question": row["question"], "gt_answer": gt, "pred_answer": pred,
            "yes_logit": s["yes_logit"], "no_logit": s["no_logit"], "p_yes": s["p_yes"],
            "correct": int(pred == gt), "model": bundle.model_id, "prompt_template": inputs.prompt,
            "dtype": bundle.dtype_name, "runtime_s": round(s["runtime_s"], 5),
            "yes_no_mass": s["yes_no_mass"], "top_token": s["top_token"],
            "n_visual_tokens": inputs.n_visual_tokens, "greedy_text": greedy_text,
        })
    return rows, all_finite


def check_dtype(bundle: ModelBundle, probe_rows: list[dict], split: str, conditions: list[str],
                fallback: str) -> ModelBundle:
    """Warm-up passes (the first MPS passes compile kernels) that double as the NaN/inf check."""
    while True:
        bad = None
        for row in probe_rows:
            for cond in conditions:
                s = score_yes_no(bundle, build_inputs(bundle, row["question"], row["image"], cond, row["question_id"]))
                if not s["finite"]:
                    bad = (row["question_id"], cond)
                    break
            if bad:
                break
        if bad is None:
            log.info("dtype %s gives finite logits on %d probe question(s) x %d condition(s)",
                     bundle.dtype_name, len(probe_rows), len(conditions))
            return bundle
        if bundle.dtype_name == fallback:
            raise RuntimeError(f"non-finite logits in {fallback} as well (q{bad[0]} {bad[1]}); not a precision issue")
        log.warning("%s gave NaN/inf logits on probe q%s (%s): FALLING BACK TO %s",
                    bundle.dtype_name, bad[0], bad[1], fallback)
        bundle = reload_model(bundle, fallback)


def check_versions() -> None:
    """Stop before any download if the environment can't run this script."""
    if int(transformers.__version__.split(".")[0]) < 5:
        raise SystemExit(
            f"transformers {transformers.__version__} is too old for this script, which needs 5.x "
            "(from_pretrained(dtype=...), logits_to_keep). Install requirements.txt into a fresh "
            "virtual environment and run the script with that environment's python.")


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--dataset", default=DATASET_ID)
    p.add_argument("--split", default="adversarial", choices=["adversarial", "popular", "random"])
    p.add_argument("--n", type=int, default=500, help="questions to sample, balanced yes/no")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conditions", default="with_image,no_image")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES],
                   help="auto = float16 on mps/cuda, bfloat16 on cpu (CPU float16 kernels are very slow)")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES),
                   help="used if --dtype gives NaN/inf logits; float32 needs ~15 GB, bfloat16 fits a 16 GB Mac")
    p.add_argument("--image-side", type=int, default=IMAGE_SIDE, help="canvas side in px, multiple of 28")
    p.add_argument("--probe", type=int, default=2, help="questions used for warm-up and the dtype check")
    p.add_argument("--limit", type=int, default=None, help="only process the first K sampled questions")
    p.add_argument("--out", default="results/smoke_qwen25vl3b.csv")
    p.add_argument("--summary-out", default="results/smoke_summary.json")
    p.add_argument("--summary-only", action="store_true", help="skip the model; summarize the existing CSV")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    check_versions()
    out_csv, summary_path = Path(args.out), Path(args.summary_out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(out_csv.with_suffix(".log"))
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown condition(s) {unknown}; known: {list(CONDITIONS)}")
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "transformers": transformers.__version__, "datasets": datasets.__version__,
           "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")}
    log.info("env: %s", env)

    data = load_pope(args.split, args.n, args.seed, args.dataset)
    qids = [str(q) for q in data["question_id"]]
    positions = list(range(len(data) if args.limit is None else min(args.limit, len(data))))
    token_report, model_dtype = None, None

    if not args.summary_only:
        device = resolve_device(args.device)
        done = prepare_results_file(out_csv)
        todo = [i for i in positions if any((args.split, qids[i], c) not in done for c in conditions)]
        log.info("%d of %d questions need scoring", len(todo), len(positions))
        if todo:
            dtype = args.dtype if args.dtype != "auto" else ("bfloat16" if device == "cpu" else "float16")
            bundle = load_model(args.model, device, dtype, args.image_side)
            first = data[todo[0]]
            for cond in conditions:
                inp = build_inputs(bundle, first["question"], first["image"], cond, first["question_id"])
                extra = ""
                if "image_grid_thw" in inp.tensors:
                    t, gh, gw = inp.tensors["image_grid_thw"][0].tolist()
                    extra = f", {bundle.image_side}x{bundle.image_side} canvas -> {gh}x{gw} patches -> 2x2 merge"
                log.info("%s: %d visual tokens%s, %d input tokens; prompt_template=%r", cond, inp.n_visual_tokens,
                         extra, inp.tensors["input_ids"].shape[1], inp.prompt)
            for kind in ("yes", "no"):
                log.info("%s variants -> token ids %s; single-token ids used: %s", kind,
                         bundle.token_report[kind], bundle.token_report[f"{kind}_ids_used"])
            bundle = check_dtype(bundle, [data[i] for i in todo[:max(1, args.probe)]], args.split, conditions,
                                 args.fallback_dtype)

            t_start = time.perf_counter()
            with out_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
                if f.tell() == 0:
                    writer.writeheader()
                for k, pos in enumerate(todo, 1):
                    row = data[pos]
                    missing = [c for c in conditions if (args.split, qids[pos], c) not in done]
                    greedy = pos < N_GREEDY_CHECK
                    rows, finite = score_question(bundle, row, args.split, missing, greedy)
                    if not finite:
                        if bundle.dtype_name == args.fallback_dtype:
                            raise RuntimeError(f"non-finite logits in {bundle.dtype_name} on q{qids[pos]}")
                        log.warning("%s gave NaN/inf logits on q%s: FALLING BACK TO %s and re-scoring the question",
                                    bundle.dtype_name, qids[pos], args.fallback_dtype)
                        bundle = reload_model(bundle, args.fallback_dtype)
                        rows, finite = score_question(bundle, row, args.split, missing, greedy)
                        if not finite:
                            raise RuntimeError(f"non-finite logits in {bundle.dtype_name} on q{qids[pos]}")
                    writer.writerows(rows)  # one write per question, so a pair never ends up half-written
                    f.flush()
                    os.fsync(f.fileno())
                    if k % 25 == 0 or k == len(todo):
                        rate = (time.perf_counter() - t_start) / k
                        log.info("[%d/%d] %.2f s per question, ETA %.1f min", k, len(todo), rate,
                                 rate * (len(todo) - k) / 60)
            token_report, model_dtype = bundle.token_report, bundle.dtype_name

    df = read_results(out_csv)
    keys = {(args.split, qids[i]) for i in positions}
    df = df[[(s, q) in keys for s, q in zip(df["split"], df["question_id"], strict=True)]]
    df = df[df["model"].eq(args.model) & df["condition"].isin(conditions)]
    if df.empty:
        raise SystemExit(f"no rows for this sample in {out_csv}")
    if token_report is None:  # summary-only, or nothing left to score: the tokenizer alone is enough
        try:
            tok = AutoTokenizer.from_pretrained(args.model)
            (yes_ids, yes_rep), (no_ids, no_rep) = (_single_token_ids(tok, YES_VARIANTS),
                                                    _single_token_ids(tok, NO_VARIANTS))
            token_report = {"yes": yes_rep, "no": no_rep, "yes_ids_used": yes_ids, "no_ids_used": no_ids}
        except Exception as e:  # noqa: BLE001 - informational only
            log.warning("could not load tokenizer for the token-id report: %s", e)
    summary = summarize(df, seed=args.seed)
    summary["meta"] = {
        "model": args.model, "dataset": f"{args.dataset} [{DATASET_SPLIT}]", "split": args.split,
        "n": args.n, "seed": args.seed, "limit": args.limit, "conditions": conditions,
        "image_side": args.image_side, "prompt_suffix": PROMPT_SUFFIX, "token_ids": token_report,
        "dtype_this_run": model_dtype, "env": env, "results_csv": str(out_csv),
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    print_summary(summary)
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2))
    log.info("summary written to %s", summary_path)


if __name__ == "__main__":
    main()
