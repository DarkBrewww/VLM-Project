"""Benchmark loaders that return uniform records (SPEC H2), and the helpers they share.

Every loader's iter_records(manifest, ...) yields H2 records {benchmark, split, question_id, image_id, image,
question, answer, meta} in manifest order. A record's image is loaded only when the record is yielded (lazily),
from a local cache:
- MME, HallusionBench (and POPE): parquet files at a pinned revision in the Hugging Face hub cache;
- CHAIR-500, VQAv2-1000: COCO val2014 images in the data cache, fetched by URL on first use;
- AMBER: images placed in the data cache by hand (the official copy is a Google Drive file).

The data cache is data_cache_dir(): an explicit path, else $VLMHALL_DATA_CACHE, else checks/data_cache
(git-ignored). Source files with a pinned sha256 are verified when downloaded and when found in the cache.

Benchmark manifests (SPEC H3; I3) start with CORE_COLUMNS, then benchmark-specific columns, are keyed by
(split, question_id) like the POPE manifests, and are written byte-deterministically with
vlmhall.manifests.manifest_csv_bytes. See manifests/README.md and external/benchmarks.md.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from vlmhall.io import PROJECT_ROOT, sha256_file

log = logging.getLogger(__name__)

H2_KEYS: tuple[str, ...] = ("benchmark", "split", "question_id", "image_id", "image", "question", "answer", "meta")
CORE_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "image_id", "question", "answer")
SEED = 0

DATA_CACHE_ENV = "VLMHALL_DATA_CACHE"
DEFAULT_DATA_CACHE = PROJECT_ROOT / "checks" / "data_cache"
USER_AGENT = "vlmhall-data-fetch/1.0"
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT_S = 120


# --------------------------------------------------------------------------- records and manifests

def make_record(*, benchmark: str, split: str, question_id: str, image_id: str, image: Any, question: str,
                answer: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    """One H2 record; every field but image and meta is a str."""
    return {"benchmark": str(benchmark), "split": str(split), "question_id": str(question_id),
            "image_id": str(image_id), "image": image, "question": str(question), "answer": str(answer),
            "meta": dict(meta)}


def check_columns(df: pd.DataFrame, columns: Sequence[str], name: str = "manifest") -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")


def as_manifest(manifest: pd.DataFrame | str | Path, columns: Sequence[str]) -> pd.DataFrame:
    """A manifest DataFrame, or one read from a manifest name / CSV path (vlmhall.manifests.load_manifest)."""
    from vlmhall.manifests import load_manifest

    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    check_columns(df, columns)
    return df


def finish_manifest(df: pd.DataFrame, columns: Sequence[str], name: str) -> pd.DataFrame:
    """The manifest columns in order, index reset; raises if question_id repeats (it is unique per benchmark)."""
    check_columns(df, columns, name)
    out = df[list(columns)].reset_index(drop=True)
    dup = out["question_id"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{name}: {int(dup.sum())} rows share a question_id, e.g. "
                         f"{out.loc[dup, 'question_id'].head(5).tolist()}")
    return out


def limit_per_split(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first k rows of each split, in manifest order (for --limit dry runs)."""
    if k < 1:
        raise ValueError(f"limit must be >= 1, got {k}")
    return df.groupby("split", sort=False).head(k).reset_index(drop=True)


def manifest_counts(df: pd.DataFrame, count_columns: Sequence[str] = ()) -> dict[str, Any]:
    """Rows, images and splits of a manifest for its meta.json; yes/no answer counts when every answer is yes/no.

    count_columns: more columns whose value counts are added (e.g. answer_type).
    """
    yes_no = len(df) > 0 and set(df["answer"]) <= {"yes", "no"}
    by_split: dict[str, Any] = {}
    for split, part in df.groupby("split", sort=False):
        entry: dict[str, Any] = {"n": len(part)}
        if yes_no:
            entry.update({"yes": int((part["answer"] == "yes").sum()), "no": int((part["answer"] == "no").sum())})
        by_split[str(split)] = entry
    images = df["image_id"].astype(str)
    out: dict[str, Any] = {"n_rows": len(df), "n_images": int(images[images != ""].nunique()),
                           "n_rows_without_image": int((images == "").sum()), "by_split": by_split}
    if yes_no:
        out.update({"n_yes": int((df["answer"] == "yes").sum()), "n_no": int((df["answer"] == "no").sum())})
    for c in count_columns:
        out[f"by_{c}"] = {str(k): int(v) for k, v in df[c].value_counts().sort_index().items()}
    return out


def manifest_iter(df: pd.DataFrame, limit: int | None) -> Iterable[Any]:
    """Manifest rows as namedtuples, at most `limit` of them."""
    rows = df.itertuples(index=False)
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            return
        yield row


# --------------------------------------------------------------------------- cache and downloads

def data_cache_dir(cache: str | Path | None = None) -> Path:
    """The data cache: `cache`, else $VLMHALL_DATA_CACHE, else checks/data_cache; relative paths are under the
    project root."""
    raw = cache if cache is not None else os.environ.get(DATA_CACHE_ENV) or DEFAULT_DATA_CACHE
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


def check_sha256(path: str | Path, expected: str | None) -> str:
    """sha256 of `path`; raises if `expected` is given and differs."""
    got = sha256_file(path)
    if expected is not None and got != expected:
        raise RuntimeError(f"{Path(path).as_posix()} has sha256 {got}, expected {expected}; the source changed "
                           "or the file is corrupt (move it aside to download again)")
    return got


def download_file(url: str, dest: str | Path, *, sha256: str | None = None, download: bool = True,
                  attempts: int = DOWNLOAD_ATTEMPTS, timeout: float = DOWNLOAD_TIMEOUT_S) -> Path:
    """`dest`, downloaded from `url` if it is not there yet (temporary file + fsync + os.replace).

    A cached file is checked against `sha256` when given; a fresh download is checked before it is moved into
    place, so a failed or torn download never leaves a file at `dest`. download=False raises FileNotFoundError
    instead of fetching. Network errors are retried `attempts` times.
    """
    dest = Path(dest)
    if dest.exists():
        check_sha256(dest, sha256)
        return dest
    if not download:
        raise FileNotFoundError(f"{dest.as_posix()} is not in the data cache (source: {url})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    done = False
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as f:
                while block := resp.read(1 << 20):
                    f.write(block)
                f.flush()
                os.fsync(f.fileno())
            done = True
            break
        except (OSError, http.client.HTTPException) as e:  # URLError, HTTPError and timeouts are OSErrors
            last = e
            tmp.unlink(missing_ok=True)
            log.warning("download %s failed (attempt %d/%d): %s", url, attempt, attempts, e)
            permanent = (isinstance(e, urllib.error.HTTPError) and e.code < 500) or isinstance(
                getattr(e, "reason", None), FileNotFoundError)
            if permanent:
                break
            if attempt < attempts:
                time.sleep(2.0 * attempt)
    if not done:
        raise RuntimeError(f"could not download {url}: {last}") from last
    try:
        check_sha256(tmp, sha256)
    except RuntimeError:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dest)
    log.info("downloaded %s -> %s", url, dest.as_posix())
    return dest


def read_json(path: str | Path, member: str | None = None) -> Any:
    """JSON from a .json file, or from `member` of a .zip (default: its only .json member)."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return json.loads(path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(path) as zf:
        if member is None:
            names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            if len(names) != 1:
                raise ValueError(f"{path.name}: pass member=, it has {len(names)} .json members")
            member = names[0]
        return json.loads(zf.read(member).decode("utf-8"))


def open_image(path: str | Path) -> Any:
    """A fully loaded RGB PIL image (the file is closed on return)."""
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


# --------------------------------------------------------------------------- Hugging Face parquet sources

def hf_parquet_files(dataset_id: str, revision: str, files: Mapping[str, str | None]) -> list[Path]:
    """Local paths of `files` (repo path -> sha256) of a HF dataset repo at `revision`, in the given order.

    Downloads into the HF hub cache if needed (a cached file at a commit-sha revision is used offline) and
    checks every file's sha256.
    """
    from huggingface_hub import hf_hub_download

    out = []
    for name, sha in files.items():
        p = Path(hf_hub_download(dataset_id, name, repo_type="dataset", revision=revision))
        check_sha256(p, sha)
        out.append(p)
    return out


def load_parquet_split(paths: Sequence[str | Path]) -> Any:
    """The rows of these parquet files, in order, as one datasets.Dataset (features from the files' metadata)."""
    from datasets import load_dataset

    return load_dataset("parquet", data_files=[Path(p).as_posix() for p in paths], split="train")


def hf_source_info(dataset_id: str, revision: str, files: Mapping[str, str | None], n_rows: int) -> dict[str, Any]:
    return {"kind": "hf", "dataset_id": dataset_id, "revision": revision,
            "files": [{"path": k, "sha256": v} for k, v in files.items()], "n_source_rows": n_rows}
