"""HallusionBench (SPEC H2, H3): the full-list manifest hallusionbench and its H2 loader.

Source: lmms-lab/HallusionBench (now lmms-lab-encoder/HallusionBench) at a pinned revision, splits `image`
(951 questions with a figure, visual_input 1 = original, 2 = edited) and `non_image` (178 questions asked
without a figure, visual_input 0). Both are kept (1,129 rows), since the question-pair and figure metrics
group questions across figures. split = the HF split; question_id =
"<category>_<subcategory>_<set_id>_<figure_id>_<question_id>" (unique over both splits); answer = yes for
gt_answer "1", no for "0"; image_id = the figure's filename without "./" ("" without a figure, and the
record's image is None). row_index is the row's index in its HF split.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.data import (
    CORE_COLUMNS,
    as_manifest,
    finish_manifest,
    hf_parquet_files,
    load_parquet_split,
    make_record,
    manifest_iter,
)

DATASET_ID = "lmms-lab/HallusionBench"  # redirects to lmms-lab-encoder/HallusionBench
REVISION = "cd417161857aefb23d878d42cf1bb53aa9dd646f"
HF_SPLITS: tuple[str, ...] = ("image", "non_image")
# HF split -> {repo path: sha256 (the HF LFS oid at REVISION)}
PARQUET_FILES: dict[str, dict[str, str]] = {
    "image": {"data/image-00000-of-00001.parquet":
              "fd46946fa6b3f15ab8c8e2e0dacf54bc801db7915f17a47cec5ca872f30de2a9"},
    "non_image": {"data/non_image-00000-of-00001.parquet":
                  "a5e4a0030188432ae0766ae75161e06d74cbe05476db9b98124107e64659d114"},
}

BENCHMARK = "hallusionbench"
NAME = "hallusionbench"
SOURCE_COLUMNS: tuple[str, ...] = ("category", "subcategory", "visual_input", "set_id", "figure_id", "question_id",
                                   "question", "gt_answer", "filename")
REQUIRED_COLUMNS: tuple[str, ...] = (*SOURCE_COLUMNS, "image")
GROUP_COLUMNS: tuple[str, ...] = ("category", "subcategory", "set_id", "figure_id", "hb_question_id", "visual_input")
COLUMNS: tuple[str, ...] = (*CORE_COLUMNS, *GROUP_COLUMNS, "row_index")
ANSWERS: dict[str, str] = {"1": "yes", "0": "no"}
RULE = ("every row of lmms-lab/HallusionBench splits image then non_image at the pinned revision, dataset order "
        "within a split; no sampling; split = the HF split; question_id = category_subcategory_set_id_figure_id_"
        "question_id; answer = yes if gt_answer is 1, no if 0; image_id = filename without './' ('' for "
        "non_image rows); hb_question_id = the dataset question_id; row_index = index in the HF split")


def check_schema(ds: Any) -> None:
    missing = set(REQUIRED_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"HallusionBench schema changed, missing columns: {sorted(missing)}")


def load_splits() -> dict[str, Any]:
    """{HF split: datasets.Dataset} for both splits, from sha256-checked parquet files."""
    out = {}
    for split in HF_SPLITS:
        ds = load_parquet_split(hf_parquet_files(DATASET_ID, REVISION, PARQUET_FILES[split]))
        check_schema(ds)
        out[split] = ds
    return out


def source_info(splits: Mapping[str, Any]) -> dict[str, Any]:
    files = [{"path": k, "sha256": v} for s in HF_SPLITS for k, v in PARQUET_FILES[s].items()]
    return {"kind": "hf", "dataset_id": DATASET_ID, "revision": REVISION, "files": files,
            "n_source_rows": {s: len(ds) for s, ds in splits.items()}}


def make_question_id(category: Any, subcategory: Any, set_id: Any, figure_id: Any, question_id: Any) -> str:
    return "_".join(str(x) for x in (category, subcategory, set_id, figure_id, question_id))


def image_id_of(filename: Any) -> str:
    if filename is None:
        return ""
    name = str(filename)
    return name[2:] if name.startswith("./") else name


def source_table(ds: Any, hf_split: str) -> pd.DataFrame:
    """One manifest-format row per row of one HF split, in dataset order; the image column is not read.

    Raises if the schema changed, a gt_answer is not 0/1, a figure row lacks a filename or a non_image row has
    one, or a question_id repeats.
    """
    if hf_split not in HF_SPLITS:
        raise ValueError(f"unknown HallusionBench split {hf_split!r}; expected one of {list(HF_SPLITS)}")
    missing = set(SOURCE_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"HallusionBench schema changed, missing columns: {sorted(missing)}")
    raw = {c: list(ds[c]) for c in SOURCE_COLUMNS}
    gt = [str(a).strip() for a in raw["gt_answer"]]
    bad = set(gt) - set(ANSWERS)
    if bad:
        raise RuntimeError(f"unexpected HallusionBench gt_answer values: {sorted(bad)}")
    has_file = [f is not None and str(f) != "" for f in raw["filename"]]
    if hf_split == "image" and not all(has_file):
        raise RuntimeError("HallusionBench image split has rows without a filename")
    if hf_split == "non_image" and any(has_file):
        raise RuntimeError("HallusionBench non_image split has rows with a filename")
    s = {c: [str(v) for v in raw[c]] for c in ("category", "subcategory", "visual_input", "set_id", "figure_id",
                                               "question_id", "question")}
    df = pd.DataFrame({
        "benchmark": BENCHMARK,
        "split": hf_split,
        "question_id": [make_question_id(*t) for t in zip(s["category"], s["subcategory"], s["set_id"],
                                                          s["figure_id"], s["question_id"], strict=True)],
        "image_id": [image_id_of(f) for f in raw["filename"]],
        "question": s["question"],
        "answer": [ANSWERS[a] for a in gt],
        "category": s["category"],
        "subcategory": s["subcategory"],
        "set_id": s["set_id"],
        "figure_id": s["figure_id"],
        "hb_question_id": s["question_id"],
        "visual_input": s["visual_input"],
        "row_index": np.arange(len(gt), dtype=np.int64),
    })
    return finish_manifest(df, COLUMNS, f"HallusionBench {hf_split}")


def build_manifest(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """hallusionbench: the image split's rows, then the non_image split's, each in dataset order."""
    missing = [s for s in HF_SPLITS if s not in tables]
    if missing:
        raise ValueError(f"missing HallusionBench split table(s) {missing}")
    return finish_manifest(pd.concat([tables[s] for s in HF_SPLITS], ignore_index=True), COLUMNS, NAME)


def iter_records(manifest: pd.DataFrame | str | Path = NAME, splits: Mapping[str, Any] | None = None, *,
                 limit: int | None = None, with_images: bool = True) -> Iterator[dict[str, Any]]:
    """Yield H2 records in manifest order; meta = the grouping columns + row_index.

    `splits` ({HF split: Dataset}) defaults to load_splits() (only loaded if with_images). Each row is read by
    (split, row_index); raises if its question_id or answer differs from the manifest. image is None for
    non_image rows, and for every row if with_images=False.
    """
    df = as_manifest(manifest, COLUMNS)
    dss = splits if splits is not None else (load_splits() if with_images else None)
    if dss is not None:
        for ds in dss.values():
            check_schema(ds)
    for row in manifest_iter(df, limit):
        idx = int(row.row_index)
        image = None
        if dss is not None:
            ds = dss[str(row.split)]
            if not 0 <= idx < len(ds):
                raise IndexError(f"row_index {idx} is outside the {row.split} split ({len(ds)} rows)")
            src = ds[idx]
            got = (make_question_id(src["category"], src["subcategory"], src["set_id"], src["figure_id"],
                                    src["question_id"]), ANSWERS.get(str(src["gt_answer"]).strip(), "?"))
            want = (str(row.question_id), str(row.answer))
            if got != want:
                raise ValueError(f"{row.split} row {idx} has (question_id, answer) {got}, the manifest says {want}; "
                                 "wrong dataset revision?")
            image = src["image"] if with_images else None
        meta = {c: str(getattr(row, c)) for c in GROUP_COLUMNS}
        meta["row_index"] = idx
        yield make_record(benchmark=row.benchmark, split=row.split, question_id=row.question_id,
                          image_id=row.image_id, image=image, question=row.question, answer=row.answer, meta=meta)
