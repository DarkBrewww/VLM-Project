"""POPE loader (SPEC H2): uniform records from a frozen manifest (I3).

The HF test split of lmms-lab/POPE holds all 9,000 questions; the POPE split is its `category` column
and the image ID its `image_source` column (as in smoke_test.load_pope). Manifests store each row's
index into that split (row_index); iter_records loads the image by it and checks that the dataset row
is the one the manifest names.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from vlmhall.manifests import BENCHMARK, MANIFEST_COLUMNS, POPE_SOURCE_COLUMNS, load_manifest

DATASET_ID = "lmms-lab/POPE"
DATASET_SPLIT = "test"
REQUIRED_COLUMNS: tuple[str, ...] = (*POPE_SOURCE_COLUMNS, "image")
H2_KEYS: tuple[str, ...] = ("benchmark", "split", "question_id", "image_id", "image", "question", "answer", "meta")

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def check_schema(ds: Any) -> None:
    missing = set(REQUIRED_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"POPE schema changed, missing columns: {sorted(missing)}")


def load_pope_split(dataset_id: str = DATASET_ID, hf_split: str = DATASET_SPLIT, revision: str | None = None) -> Any:
    """The whole HF split (all three POPE categories) as a datasets.Dataset, schema-checked."""
    from datasets import load_dataset  # imported here so manifest-only code does not need it

    ds = load_dataset(dataset_id, split=hf_split, revision=revision)
    check_schema(ds)
    return ds


def dataset_revision(ds: Any, dataset_id: str = DATASET_ID, hub_cache: str | Path | None = None) -> str | None:
    """The dataset's commit sha if it can be found offline, else None.

    Looks for a 40-hex directory in the dataset's arrow cache paths, then at the HF hub cache's
    datasets--<org>--<name>/refs/main.
    """
    for f in getattr(ds, "cache_files", None) or []:
        for part in Path(str(f.get("filename", ""))).parts:
            if _SHA_RE.match(part):
                return part
    if hub_cache is None:
        try:
            from huggingface_hub import constants
        except ImportError:
            return None
        hub_cache = constants.HF_HUB_CACHE
    ref = Path(hub_cache) / f"datasets--{dataset_id.replace('/', '--')}" / "refs" / "main"
    try:
        sha = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return sha if _SHA_RE.match(sha) else None


def iter_records(manifest: pd.DataFrame | str | Path, dataset: Any | None = None, *,
                 limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield H2 records {benchmark, split, question_id, image_id, image, question, answer, meta} in manifest order.

    `manifest` is a DataFrame, a manifest name or a CSV path; `dataset` defaults to load_pope_split(). Each
    image is loaded by row_index; raises if that dataset row's question_id, category or image_source does
    not match the manifest row. meta = {item_key, row_index}.
    """
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns {missing}")
    ds = load_pope_split() if dataset is None else dataset
    check_schema(ds)
    n_rows = len(ds)
    for i, row in enumerate(df[list(MANIFEST_COLUMNS)].itertuples(index=False)):
        if limit is not None and i >= limit:
            break
        idx = int(row.row_index)
        if not 0 <= idx < n_rows:
            raise IndexError(f"row_index {idx} is outside the dataset ({n_rows} rows)")
        src = ds[idx]
        got = (str(src["question_id"]), str(src["category"]), str(src["image_source"]))
        want = (str(row.question_id), str(row.split), str(row.image_id))
        if got != want:
            raise ValueError(f"dataset row {idx} has (question_id, split, image_id) {got}, the manifest says {want}; "
                             "wrong dataset revision?")
        yield {
            "benchmark": BENCHMARK,
            "split": str(row.split),
            "question_id": str(row.question_id),
            "image_id": str(row.image_id),
            "image": src["image"],
            "question": str(row.question),
            "answer": str(row.answer),
            "meta": {"item_key": str(row.item_key), "row_index": idx},
        }
