"""AMBER (SPEC H2, H3): the full-list manifests amber_disc and amber_gen and their H2 loader.

Sources: the AMBER repo (github.com/junyangwang0410/AMBER) at a pinned commit: data/annotations.json (ground
truth for every id) and the query files per task / dimension, fetched from raw.githubusercontent.com into
<data cache>/amber/<commit>/ and sha256-checked. The 1,004 images (AMBER_<n>.jpg) are only distributed as a
Google Drive file (IMAGES_URL), which needs a manual download: extract it so that
<data cache>/amber/image/AMBER_1.jpg exists (external/benchmarks.md). Building the manifests needs no images.

amber_gen: the 1,004 generative queries (ids 1-1004, "Describe this image."), split "generative", answer empty
(scored by the AMBER scorer from annotations.json). amber_disc: the 14,216 discriminative queries (ids
1005-15220), split = the dimension file that lists the id (existence, attribute, relation), answer = the
annotation's truth (yes/no), amber_type = the annotation's type. question_id = the AMBER id.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from vlmhall.data import (
    CORE_COLUMNS,
    as_manifest,
    data_cache_dir,
    download_file,
    finish_manifest,
    make_record,
    manifest_iter,
    open_image,
    read_json,
)

REPO = "junyangwang0410/AMBER"
COMMIT = "534babf6bbfcce2e735c26289dedfb21cef3c939"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
IMAGES_URL = "https://drive.google.com/file/d/1MaCHgtupcZUjf007anNl4_MV0o4DjXvl/view?usp=sharing"  # manual
N_IMAGES = 1004

ANNOTATIONS_FILE = "data/annotations.json"
GENERATIVE_FILE = "data/query/query_generative.json"
DIMENSION_FILES: dict[str, str] = {
    "existence": "data/query/query_discriminative-existence.json",
    "attribute": "data/query/query_discriminative-attribute.json",
    "relation": "data/query/query_discriminative-relation.json",
}
# repo path -> sha256 at COMMIT
SOURCE_FILES: dict[str, str] = {
    ANNOTATIONS_FILE: "db22a436c4836fbb295e60b4e80d519573077579fb7032f01b193c1bd022b797",
    GENERATIVE_FILE: "b7e4c36596126ee36d2c3922638b7fa98743c26efda78fea2315f4425258d087",
    DIMENSION_FILES["existence"]: "657cce3b3ccd02303998d7d27d1ce06bd210a7a55aa6c888b1b86d5a9dfd9849",
    DIMENSION_FILES["attribute"]: "35c0fe71290789c5eb198e9a3f5732533bcb35f1d963b57539aab5d1b41dd827",
    DIMENSION_FILES["relation"]: "36e08860653a1562acb657c250604c3d4e26f8a5f99a376fd53c67f9242be20f",
}
# annotation type -> dimension (the AMBER scorer's types; "relation" and "discriminative-relation" both occur)
TYPE_DIMENSION: dict[str, str] = {
    "discriminative-hallucination": "existence",
    "discriminative-attribute-state": "attribute",
    "discriminative-attribute-number": "attribute",
    "discriminative-attribute-action": "attribute",
    "discriminative-relation": "relation",
    "relation": "relation",
}
GENERATIVE_TYPE = "generative"

BENCHMARK = "amber"
DISC_NAME = "amber_disc"
GEN_NAME = "amber_gen"
GEN_SPLIT = "generative"
DIMENSIONS: tuple[str, ...] = tuple(DIMENSION_FILES)
COLUMNS: tuple[str, ...] = (*CORE_COLUMNS, "amber_type", "image_file")
DISC_RULE = ("every query of the three AMBER discriminative dimension files (existence, attribute, relation) at the "
             "pinned commit, sorted by AMBER id; no sampling; split = the dimension file listing the id (checked "
             "against the annotation type); question = the query; answer = the annotation truth (yes/no); "
             "amber_type = the annotation type; question_id = the AMBER id; image_id = the image file stem")
GEN_RULE = ("every query of query_generative.json at the pinned commit, sorted by AMBER id; no sampling; split = "
            "generative; question = the query; answer empty (scored by the AMBER scorer from annotations.json); "
            "amber_type = generative; question_id = the AMBER id; image_id = the image file stem")


def amber_dir(cache: str | Path | None = None) -> Path:
    return data_cache_dir(cache) / "amber"


def image_dir(cache: str | Path | None = None) -> Path:
    """Where the manually downloaded AMBER images go: <data cache>/amber/image/AMBER_<n>.jpg."""
    return amber_dir(cache) / "image"


def fetch_sources(cache: str | Path | None = None, *, download: bool = True, base_url: str = RAW_BASE,
                  files: Mapping[str, str | None] = SOURCE_FILES) -> dict[str, Path]:
    """{repo path: local path} of the AMBER json files, downloaded into <cache>/amber/<commit>/ and
    sha256-checked."""
    root = amber_dir(cache) / COMMIT
    return {f: download_file(base_url + f, root / f, sha256=sha, download=download) for f, sha in files.items()}


def source_info() -> dict[str, Any]:
    return {"kind": "github", "repo": REPO, "commit": COMMIT,
            "files": [{"url": RAW_BASE + f, "sha256": s} for f, s in SOURCE_FILES.items()],
            "images": {"url": IMAGES_URL, "manual_download": True, "n_images": N_IMAGES}}


def read_sources(paths: Mapping[str, str | Path]) -> dict[str, Any]:
    """{"annotations": list, "generative": list, "dimensions": {dimension: list}} from fetch_sources paths."""
    return {"annotations": read_json(paths[ANNOTATIONS_FILE]), "generative": read_json(paths[GENERATIVE_FILE]),
            "dimensions": {d: read_json(paths[f]) for d, f in DIMENSION_FILES.items()}}


def _annotations_by_id(annotations: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    out: dict[int, Mapping[str, Any]] = {}
    for a in annotations:
        i = int(a["id"])
        if i in out:
            raise RuntimeError(f"AMBER annotations repeat id {i}")
        out[i] = a
    return out


def _image_id(image_file: str) -> str:
    name = str(image_file)
    if not (name.startswith("AMBER_") and name.endswith(".jpg")):
        raise RuntimeError(f"unexpected AMBER image file {name!r}")
    return name[: -len(".jpg")]


def _rows(queries: Sequence[Mapping[str, Any]], ann: Mapping[int, Mapping[str, Any]], split_of: Mapping[int, str]
          ) -> pd.DataFrame:
    rows = []
    for q in queries:
        i = int(q["id"])
        a = ann.get(i)
        if a is None:
            raise RuntimeError(f"AMBER query {i} has no annotation")
        rows.append((i, split_of[i], _image_id(q["image"]), str(q["query"]), str(a["type"]), str(q["image"]),
                     a.get("truth")))
    df = pd.DataFrame(rows, columns=["id", "split", "image_id", "question", "amber_type", "image_file", "truth"])
    return df.sort_values("id", kind="stable").reset_index(drop=True)


def build_disc(annotations: Sequence[Mapping[str, Any]], dimensions: Mapping[str, Sequence[Mapping[str, Any]]]
               ) -> pd.DataFrame:
    """amber_disc (DISC_RULE). Raises if an id is in two dimension files, its annotation type maps to another
    dimension (TYPE_DIMENSION), or its truth is not yes/no."""
    ann = _annotations_by_id(annotations)
    split_of: dict[int, str] = {}
    queries = []
    for dim in DIMENSIONS:
        for q in dimensions[dim]:
            i = int(q["id"])
            if i in split_of:
                raise RuntimeError(f"AMBER id {i} is in the {split_of[i]} and {dim} files")
            split_of[i] = dim
            queries.append(q)
    df = _rows(queries, ann, split_of)
    wrong = df[df["amber_type"].map(TYPE_DIMENSION) != df["split"]]
    if len(wrong):
        raise RuntimeError(f"{len(wrong)} AMBER ids have a type outside their dimension, e.g. "
                           f"{wrong[['id', 'split', 'amber_type']].head(3).to_dict('records')}")
    answers = df["truth"].map(lambda t: str(t).strip().lower())
    bad = set(answers) - {"yes", "no"}
    if bad:
        raise RuntimeError(f"unexpected AMBER discriminative truth values {sorted(bad)}")
    out = df.assign(benchmark=BENCHMARK, question_id=df["id"].astype(str), answer=answers)
    return finish_manifest(out, COLUMNS, DISC_NAME)


def build_gen(annotations: Sequence[Mapping[str, Any]], generative: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """amber_gen (GEN_RULE). Raises if a query's annotation is not of the generative type."""
    ann = _annotations_by_id(annotations)
    df = _rows(generative, ann, {int(q["id"]): GEN_SPLIT for q in generative})
    wrong = df[df["amber_type"] != GENERATIVE_TYPE]
    if len(wrong):
        raise RuntimeError(f"{len(wrong)} generative queries have a non-generative annotation, e.g. "
                           f"{wrong['id'].head(3).tolist()}")
    out = df.assign(benchmark=BENCHMARK, question_id=df["id"].astype(str), answer="")
    return finish_manifest(out, COLUMNS, GEN_NAME)


def image_status(manifest: pd.DataFrame, images: str | Path | None = None, cache: str | Path | None = None
                 ) -> dict[str, Any]:
    """How many of the manifest's image files are in the AMBER image directory."""
    d = Path(images) if images is not None else image_dir(cache)
    names = sorted(set(manifest["image_file"].astype(str)))
    missing = [n for n in names if not (d / n).exists()]
    return {"image_dir": d.as_posix(), "n_images": len(names), "n_present": len(names) - len(missing),
            "n_missing": len(missing), "missing_examples": missing[:5], "manual_download": IMAGES_URL}


def load_image(image_file: str, images: str | Path | None = None, cache: str | Path | None = None) -> Any:
    d = Path(images) if images is not None else image_dir(cache)
    p = d / str(image_file)
    if not p.exists():
        raise FileNotFoundError(f"AMBER image {p.as_posix()} is missing; the images need a manual download from "
                                f"{IMAGES_URL}, extracted so that {d.as_posix()}/AMBER_1.jpg exists")
    return open_image(p)


def iter_records(manifest: pd.DataFrame | str | Path, *, cache: str | Path | None = None,
                 images: str | Path | None = None, limit: int | None = None,
                 with_images: bool = True) -> Iterator[dict[str, Any]]:
    """Yield H2 records of amber_disc or amber_gen in manifest order; meta = {amber_id, amber_type, image_file}.

    Images are read from `images` (default image_dir(cache)); a missing image raises FileNotFoundError naming the
    manual download.
    """
    df = as_manifest(manifest, COLUMNS)
    for row in manifest_iter(df, limit):
        image = load_image(row.image_file, images, cache) if with_images else None
        yield make_record(benchmark=row.benchmark, split=row.split, question_id=row.question_id,
                          image_id=row.image_id, image=image, question=row.question, answer=row.answer,
                          meta={"amber_id": int(row.question_id), "amber_type": str(row.amber_type),
                                "image_file": str(row.image_file)})
