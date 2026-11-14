"""MME perception (SPEC H2, H3): the full-list manifest mme_perception and its H2 loader.

Source: lmms-lab/MME (now lmms-lab-encoder/MME) at a pinned revision, split `test`: 2,374 rows over 14
subtasks (`category`). Only the 10 perception subtasks are kept (2,114 rows); the 4 cognition subtasks are
excluded. Every MME image has two questions, one "Yes" and one "No", in adjacent rows; the dataset's
`question_id` is the image path (e.g. "existence/000000006040.jpg"), so it is our image_id, and our
question_id adds a hash of the question text: "<image path>#<first 8 hex of sha256(question)>" (an ordinal
would encode the answer, since the "Yes" row always comes first). row_index is the row's index in the split
(the four parquet files in order); iter_records loads the image by it and checks the row is the one the
manifest names.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.data import (
    CORE_COLUMNS,
    as_manifest,
    finish_manifest,
    hf_parquet_files,
    hf_source_info,
    load_parquet_split,
    make_record,
    manifest_iter,
)

DATASET_ID = "lmms-lab/MME"  # redirects to lmms-lab-encoder/MME
REVISION = "d6c9023f017b564f7b3ccccf5348166bce8fdbcd"
HF_SPLIT = "test"
# repo path -> sha256 (the HF LFS oids at REVISION), in split order
PARQUET_FILES: dict[str, str] = {
    "data/test-00000-of-00004-a25dbe3b44c4fda6.parquet":
        "1563fd59c8049dbbabe211a049c38b2e20a6d58da94a75c90cfc937d1f6c52e3",
    "data/test-00001-of-00004-7d22c7f1aba6fca4.parquet":
        "3623728c0c98807cc7eef9cbd10dfa18c21654321c4b02b7b19bc8e6fc86d830",
    "data/test-00002-of-00004-594798fd3f5b029c.parquet":
        "c169d85bdf84e21b005170698217e96380bef172e8bd7432fc75ddce51dcaabe",
    "data/test-00003-of-00004-53ae1794f93b1e35.parquet":
        "aec84886b2bb6dd7bffc94eb3bbca9319e0671f3ee989a08e0758bc2de6c67f6",
}

BENCHMARK = "mme"
NAME = "mme_perception"
PERCEPTION_SUBTASKS: tuple[str, ...] = ("existence", "count", "position", "color", "posters", "celebrity",
                                        "scene", "landmark", "artwork", "OCR")
COGNITION_SUBTASKS: tuple[str, ...] = ("commonsense_reasoning", "numerical_calculation", "text_translation",
                                       "code_reasoning")
SOURCE_COLUMNS: tuple[str, ...] = ("question_id", "question", "answer", "category")
REQUIRED_COLUMNS: tuple[str, ...] = (*SOURCE_COLUMNS, "image")
COLUMNS: tuple[str, ...] = (*CORE_COLUMNS, "row_index")
RULE = ("every row of the 10 MME perception subtasks (existence, count, position, color, posters, celebrity, "
        "scene, landmark, artwork, OCR) of lmms-lab/MME split test at the pinned revision; cognition excluded; "
        "no sampling; rows ordered by subtask in that order, then dataset order; split = subtask; image_id = the "
        "dataset question_id (the image path); question_id = image_id + '#' + first 8 hex of sha256(question, "
        "UTF-8); answer = lowercased Yes/No; row_index = index in the split (parquet files in order)")


def question_hash(question: str) -> str:
    return hashlib.sha256(str(question).encode("utf-8")).hexdigest()[:8]


def make_question_id(image_path: str, question: str) -> str:
    return f"{image_path}#{question_hash(question)}"


def check_schema(ds: Any) -> None:
    missing = set(REQUIRED_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"MME schema changed, missing columns: {sorted(missing)}")


def load_split() -> Any:
    """The whole MME test split (all 14 subtasks) as a datasets.Dataset, from sha256-checked parquet files."""
    ds = load_parquet_split(hf_parquet_files(DATASET_ID, REVISION, PARQUET_FILES))
    check_schema(ds)
    return ds


def source_info(ds: Any) -> dict[str, Any]:
    return {**hf_source_info(DATASET_ID, REVISION, PARQUET_FILES, len(ds)), "hf_split": HF_SPLIT}


def source_table(ds: Any) -> pd.DataFrame:
    """One manifest-format row per dataset row (all subtasks), in dataset order; the image column is not read.

    Raises if the schema changed, a subtask is unknown, an answer is not Yes/No, or a question_id repeats.
    """
    missing = set(SOURCE_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"MME schema changed, missing columns: {sorted(missing)}")
    raw = {c: [str(v) for v in ds[c]] for c in SOURCE_COLUMNS}
    unknown = set(raw["category"]) - set(PERCEPTION_SUBTASKS) - set(COGNITION_SUBTASKS)
    if unknown:
        raise RuntimeError(f"unexpected MME subtasks: {sorted(unknown)}")
    answers = [a.strip().lower() for a in raw["answer"]]
    bad = set(answers) - {"yes", "no"}
    if bad:
        raise RuntimeError(f"unexpected MME answers: {sorted(bad)}")
    df = pd.DataFrame({
        "benchmark": BENCHMARK,
        "split": raw["category"],
        "question_id": [make_question_id(i, q) for i, q in zip(raw["question_id"], raw["question"], strict=True)],
        "image_id": raw["question_id"],
        "question": raw["question"],
        "answer": answers,
        "row_index": np.arange(len(answers), dtype=np.int64),
    })
    return finish_manifest(df, COLUMNS, "MME source")


def build_manifest(src: pd.DataFrame) -> pd.DataFrame:
    """mme_perception: the perception rows of the source table, by subtask (PERCEPTION_SUBTASKS order), then
    dataset order."""
    rank = {s: i for i, s in enumerate(PERCEPTION_SUBTASKS)}
    keep = src[src["split"].isin(rank)]
    order = np.lexsort((keep["row_index"].to_numpy(dtype=np.int64), keep["split"].map(rank).to_numpy()))
    return finish_manifest(keep.iloc[order], COLUMNS, NAME)


def iter_records(manifest: pd.DataFrame | str | Path = NAME, dataset: Any | None = None, *,
                 limit: int | None = None, with_images: bool = True) -> Iterator[dict[str, Any]]:
    """Yield H2 records in manifest order; meta = {row_index}.

    `dataset` defaults to load_split() (only loaded if with_images). Each image is read by row_index; raises if
    that dataset row's question_id, subtask, question or answer differs from the manifest row.
    with_images=False yields image=None and does not touch the dataset unless one is passed.
    """
    df = as_manifest(manifest, COLUMNS)
    ds = dataset if dataset is not None else (load_split() if with_images else None)
    if ds is not None:
        check_schema(ds)
    for row in manifest_iter(df, limit):
        idx = int(row.row_index)
        image = None
        if ds is not None:
            if not 0 <= idx < len(ds):
                raise IndexError(f"row_index {idx} is outside the dataset ({len(ds)} rows)")
            src = ds[idx]
            got = (make_question_id(str(src["question_id"]), str(src["question"])), str(src["category"]),
                   str(src["answer"]).strip().lower())
            want = (str(row.question_id), str(row.split), str(row.answer))
            if got != want:
                raise ValueError(f"dataset row {idx} has (question_id, subtask, answer) {got}, the manifest says "
                                 f"{want}; wrong dataset revision?")
            image = src["image"] if with_images else None
        yield make_record(benchmark=row.benchmark, split=row.split, question_id=row.question_id,
                          image_id=row.image_id, image=image, question=row.question, answer=row.answer,
                          meta={"row_index": idx})
