"""COCO val2014 (SPEC H2, H3): the chair_500 manifest, its H2 loader, and the image cache shared with VQAv2.

Sources (official files, external/benchmarks.md): the COCO 2014 train/val annotations zip, from which
captions_val2014.json gives the 40,504 val2014 images (instances_val2014.json in the same zip is the CHAIR
ground truth), and the val2014 images by URL, fetched into <data cache>/coco/val2014/ on first use.

chair_500: 500 val2014 images drawn with seed 0 from all val2014 images except the 500 POPE images (the
image_ids of manifests/pope_full_9000.csv). One caption question per image, with the CHAIR prompt of the
PAI code (PAI_CHAIR_PROMPT); answer is empty, since CHAIR is scored from the COCO annotations.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.data import (
    CORE_COLUMNS,
    SEED,
    as_manifest,
    data_cache_dir,
    download_file,
    finish_manifest,
    make_record,
    manifest_iter,
    open_image,
)

log = logging.getLogger(__name__)

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
ANNOTATIONS_SHA256 = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"  # 252,872,794 bytes
ANNOTATIONS_ZIP = "annotations_trainval2014.zip"
CAPTIONS_MEMBER = "annotations/captions_val2014.json"
INSTANCES_MEMBER = "annotations/instances_val2014.json"
IMAGE_URL = "http://images.cocodataset.org/val2014/{file_name}"
VAL2014_N_IMAGES = 40504
POPE_MANIFEST = "pope_full_9000"

# PAI (Liu et al., ECCV 2024), github.com/LALBJ/PAI chair_eval.py line 94 at commit 9bbd8bd5:
# query = ["Please help me describe the image in detail."] * batch_size
PAI_CHAIR_PROMPT = "Please help me describe the image in detail."

BENCHMARK = "chair"
NAME = "chair_500"
SPLIT = "val2014"
N = 500
COLUMNS: tuple[str, ...] = (*CORE_COLUMNS, "coco_id", "file_name")
RULE = ("population = every COCO val2014 image in captions_val2014.json (annotations_trainval2014.zip) whose id is "
        "not a POPE image (image_ids of pope_full_9000), sorted by numeric image id; rng = "
        "numpy.random.default_rng(seed); pick = rng.choice(len(population), n, replace=False); rows in sampled "
        "order; question = the PAI CHAIR prompt; answer empty (scored from the COCO annotations); question_id = the "
        "numeric COCO id; image_id = the file stem COCO_val2014_<12-digit id>")

_ID_RE = re.compile(r"^(?:COCO_val2014_)?0*(\d+)(?:\.jpg)?$")


def file_name_for(coco_id: int) -> str:
    return f"COCO_val2014_{int(coco_id):012d}.jpg"


def image_id_for(coco_id: int) -> str:
    """The image_id used by the POPE and benchmark manifests: the file stem."""
    return f"COCO_val2014_{int(coco_id):012d}"


def coco_id_of(image_id: Any) -> int:
    """Numeric COCO id of "COCO_val2014_000000310196", "COCO_val2014_000000310196.jpg" or "310196"."""
    m = _ID_RE.match(str(image_id).strip())
    if not m:
        raise ValueError(f"not a COCO val2014 image id: {image_id!r}")
    return int(m.group(1))


def coco_dir(cache: str | Path | None = None) -> Path:
    return data_cache_dir(cache) / "coco"


def fetch_annotations(cache: str | Path | None = None, *, download: bool = True,
                      url: str = ANNOTATIONS_URL, sha256: str | None = ANNOTATIONS_SHA256) -> Path:
    """The annotations zip in the data cache (downloaded and sha256-checked if needed)."""
    return download_file(url, coco_dir(cache) / ANNOTATIONS_ZIP, sha256=sha256, download=download)


def val2014_images(captions: Mapping[str, Any]) -> pd.DataFrame:
    """(coco_id, file_name) of every image in a captions_val2014.json dict, sorted by coco_id.

    Raises if an id repeats or a file name is not COCO_val2014_<12-digit id>.jpg.
    """
    rows = [(int(im["id"]), str(im["file_name"])) for im in captions["images"]]
    df = pd.DataFrame(rows, columns=["coco_id", "file_name"]).sort_values("coco_id", kind="stable")
    if df["coco_id"].duplicated().any():
        raise RuntimeError("captions_val2014.json repeats an image id")
    bad = [f for i, f in zip(df["coco_id"], df["file_name"], strict=True) if f != file_name_for(i)]
    if bad:
        raise RuntimeError(f"unexpected val2014 file names, e.g. {bad[:3]}")
    return df.reset_index(drop=True)


def pope_coco_ids(pope_manifest: pd.DataFrame | str | Path = POPE_MANIFEST) -> set[int]:
    """Numeric COCO ids of the images in a POPE manifest (default pope_full_9000: the 500 POPE images)."""
    from vlmhall.manifests import load_manifest

    df = pope_manifest if isinstance(pope_manifest, pd.DataFrame) else load_manifest(pope_manifest)
    return {coco_id_of(i) for i in df["image_id"]}


def sample_images(images: pd.DataFrame, exclude: Iterable[int], n: int = N, seed: int = SEED) -> pd.DataFrame:
    """n rows of `images` (sorted by coco_id) minus `exclude`, drawn by rng.choice without replacement, in
    sampled order."""
    excl = {int(i) for i in exclude}
    pool = images.sort_values("coco_id", kind="stable")
    pool = pool[~pool["coco_id"].isin(excl)].reset_index(drop=True)
    if len(pool) < n:
        raise ValueError(f"need {n} images outside the excluded set, have {len(pool)}")
    pick = np.random.default_rng(seed).choice(len(pool), n, replace=False)
    return pool.iloc[pick].reset_index(drop=True)


def build_chair(images: pd.DataFrame, exclude: Iterable[int], n: int = N, seed: int = SEED) -> pd.DataFrame:
    """chair_500 (RULE): n images disjoint from `exclude`, one PAI-prompt caption question each."""
    picked = sample_images(images, exclude, n, seed)
    ids = picked["coco_id"].astype(np.int64)
    df = pd.DataFrame({
        "benchmark": BENCHMARK,
        "split": SPLIT,
        "question_id": [str(i) for i in ids],
        "image_id": [image_id_for(i) for i in ids],
        "question": PAI_CHAIR_PROMPT,
        "answer": "",
        "coco_id": [str(i) for i in ids],
        "file_name": picked["file_name"].astype(str).to_list(),
    })
    return finish_manifest(df, COLUMNS, NAME)


# --------------------------------------------------------------------------- images

def image_path(file_name: str, cache: str | Path | None = None) -> Path:
    return coco_dir(cache) / "val2014" / str(file_name)


def fetch_image(file_name: str, cache: str | Path | None = None, *, download: bool = True,
                url_template: str = IMAGE_URL) -> Path:
    """Path of a val2014 image in the data cache, downloaded on first use (no pinned sha256 per image)."""
    return download_file(url_template.format(file_name=file_name), image_path(file_name, cache), download=download)


def load_image(file_name: str, cache: str | Path | None = None, *, download: bool = True,
               url_template: str = IMAGE_URL) -> Any:
    """The val2014 image as an RGB PIL image (fetched into the cache first if needed)."""
    return open_image(fetch_image(file_name, cache, download=download, url_template=url_template))


def prefetch_images(file_names: Iterable[str], cache: str | Path | None = None, *, workers: int = 8,
                    url_template: str = IMAGE_URL) -> dict[str, Any]:
    """Download every listed image not yet in the cache; returns counts (and the first failures)."""
    names = sorted({str(f) for f in file_names})
    todo = [f for f in names if not image_path(f, cache).exists()]

    def one(f: str) -> str | None:
        try:
            fetch_image(f, cache, url_template=url_template)
            return None
        except (OSError, RuntimeError) as e:
            return f"{f}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        errors = [e for e in pool.map(one, todo) if e is not None]
    for e in errors[:5]:
        log.error("prefetch failed: %s", e)
    return {"n_images": len(names), "n_cached_before": len(names) - len(todo),
            "n_downloaded": len(todo) - len(errors), "n_failed": len(errors), "failed_examples": errors[:5]}


def iter_records(manifest: pd.DataFrame | str | Path = NAME, *, cache: str | Path | None = None,
                 limit: int | None = None, with_images: bool = True,
                 download: bool = True) -> Iterator[dict[str, Any]]:
    """Yield H2 records in manifest order; meta = {coco_id, file_name}. Images come from the data cache
    (fetched by URL on first use unless download=False)."""
    df = as_manifest(manifest, COLUMNS)
    for row in manifest_iter(df, limit):
        image = load_image(row.file_name, cache, download=download) if with_images else None
        yield make_record(benchmark=row.benchmark, split=row.split, question_id=row.question_id,
                          image_id=row.image_id, image=image, question=row.question, answer=row.answer,
                          meta={"coco_id": int(row.coco_id), "file_name": str(row.file_name)})
