"""Resumable per-model CSV output.

The columns are the smoke test's, plus `swap_image_id` (the replacement image shown in
random_image) and `device`. A smoke-test CSV (old columns) is read as-is, with the two
new columns left blank, so its rows can be compared with or merged into a harness run.
"""
from __future__ import annotations

import csv
import logging
import math
import os
from pathlib import Path

import pandas as pd

log = logging.getLogger("lws")

SMOKE_COLUMNS = [
    "question_id", "image_id", "split", "condition", "question", "gt_answer", "pred_answer",
    "yes_logit", "no_logit", "p_yes", "correct", "model", "prompt_template", "dtype", "runtime_s",
    # yes_no_mass: full-vocab softmax probability on the yes/no tokens (is the 2-way softmax meaningful?)
    # top_token: argmax token at the scored position, as the BPE token string
    # n_visual_tokens: count of image placeholder tokens (0 for text-only)
    # greedy_text: repr() of the greedy generation for the sanity-check rows, empty elsewhere
    "yes_no_mass", "top_token", "n_visual_tokens", "greedy_text",
]
CSV_COLUMNS = SMOKE_COLUMNS + ["swap_image_id", "device"]
NUMERIC = ("yes_logit", "no_logit", "p_yes", "runtime_s", "yes_no_mass")


def _row_complete(r: dict) -> bool:
    if None in r or any(r.get(c) is None for c in SMOKE_COLUMNS):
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
            raise SystemExit(f"{path} has different columns than this harness writes; move it aside first")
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


def read_results(paths: Path | list[Path]) -> pd.DataFrame:
    """One or more result CSVs (e.g. the shards of one run) as one de-duplicated frame."""
    paths = [paths] if isinstance(paths, Path) else list(paths)
    frames = []
    for p in paths:
        if p.exists() and p.stat().st_size:
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            for c in CSV_COLUMNS:
                if c not in df.columns:
                    df[c] = ""
            frames.append(df[CSV_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=CSV_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c])
    for c in ("correct", "n_visual_tokens"):
        df[c] = pd.to_numeric(df[c]).astype(int)
    return df.drop_duplicates(subset=["model", "split", "question_id", "condition"], keep="last")
