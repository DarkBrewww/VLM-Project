"""Loaders for the other benchmarks in the proposal (used from Oct 19 on).

Every loader returns a list of Item with the same fields, so the scoring code does not
care which benchmark it runs on. Images are loaded lazily (Item.load_image()), so a
loader call is cheap even for thousands of items.

    hallusionbench()   lmms-lab/HallusionBench, 951 image + 178 no-image questions (yes/no)
    mme()              lmms-lab/MME, perception subtasks by default (yes/no)
    vqav2(n=1000)      lmms-lab/VQAv2 validation, a seeded random sample (open-ended, 10 answers)
    amber(root)        AMBER from its GitHub repo + image zip (discriminative yes/no or generative)
    coco_chair(root)   COCO val2014 images + instance annotations, for CHAIR captioning (500 images)

Schemas were checked against the dataset cards and the AMBER repo in October 2026; each
loader validates the columns it needs and fails loudly if a schema changes.
Run `python check_benchmarks.py` to load each one and print a sample.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger("lws")


@dataclass
class Item:
    benchmark: str
    item_id: str
    question: str
    answer: str | list[str] | None          # 'yes'/'no' for yes/no tasks; list for VQAv2; None for captioning
    image: Callable[[], Image.Image] | None   # None = text-only question
    meta: dict = field(default_factory=dict)

    def load_image(self) -> Image.Image | None:
        return None if self.image is None else self.image()


def _require(columns, needed: set[str], name: str) -> None:
    missing = needed - set(columns)
    if missing:
        raise RuntimeError(f"{name} schema changed, missing columns: {sorted(missing)}")


def _row_image(ds, i: int) -> Callable[[], Image.Image]:
    return lambda: ds[i]["image"]


def _load_hf(dataset_id: str, split: str, **kw):
    from datasets import load_dataset
    return load_dataset(dataset_id, split=split, **kw)


# --------------------------------------------------------------------------- HallusionBench

HALLUSION_ID = "lmms-lab/HallusionBench"
HALLUSION_COLUMNS = {"category", "subcategory", "visual_input", "set_id", "figure_id", "sample_note",
                     "question_id", "question", "gt_answer", "gt_answer_details", "filename"}


def hallusionbench(dataset_id: str = HALLUSION_ID) -> list[Item]:
    """Splits 'image' (951) and 'non_image' (178). gt_answer is '1' (yes) or '0' (no).

    meta['pair_key'] groups the questions that HallusionBench's pair accuracy (qAcc/fAcc)
    is computed over: same category, subcategory, set and question, different figures.
    """
    items = []
    for split in ("image", "non_image"):
        ds = _load_hf(dataset_id, split)
        _require(ds.column_names, HALLUSION_COLUMNS, f"{dataset_id}[{split}]")
        meta_ds = ds.remove_columns([c for c in ds.column_names if c == "image"])
        for i, r in enumerate(meta_ds):
            has_image = split == "image" and str(r["visual_input"]) != "0"
            items.append(Item(
                benchmark="hallusionbench",
                item_id=f"{r['category']}_{r['subcategory']}_{r['set_id']}_{r['figure_id']}_{r['question_id']}",
                question=r["question"], answer="yes" if str(r["gt_answer"]).strip() == "1" else "no",
                image=_row_image(ds, i) if has_image else None,
                meta={"split": split, "category": r["category"], "subcategory": r["subcategory"],
                      "set_id": r["set_id"], "figure_id": r["figure_id"], "visual_input": r["visual_input"],
                      "pair_key": f"{r['category']}_{r['subcategory']}_{r['set_id']}_{r['question_id']}",
                      "filename": r["filename"]}))
    log.info("HallusionBench: %d questions (%d with an image)", len(items), sum(i.image is not None for i in items))
    return items


# --------------------------------------------------------------------------- MME

MME_ID = "lmms-lab/MME"
MME_PERCEPTION = ("existence", "count", "position", "color", "posters", "celebrity", "scene", "landmark",
                  "artwork", "OCR")
MME_COGNITION = ("commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning")


def mme(subtasks: tuple[str, ...] = MME_PERCEPTION, dataset_id: str = MME_ID) -> list[Item]:
    """Questions already end with 'Please answer yes or no.' Scoring: MME's acc + acc+ per image."""
    ds = _load_hf(dataset_id, "test")
    _require(ds.column_names, {"question_id", "question", "answer", "category", "image"}, dataset_id)
    cats = [str(c) for c in ds["category"]]
    unknown = set(subtasks) - set(cats)
    if unknown == set(subtasks):
        raise RuntimeError(f"MME has none of {sorted(subtasks)}; found {sorted(set(cats))}")
    if unknown:
        log.warning("MME is missing categories %s (found %s)", sorted(unknown), sorted(set(cats)))
    meta_ds = ds.remove_columns(["image"])
    items = []
    for i, r in enumerate(meta_ds):
        if r["category"] in subtasks:
            items.append(Item("mme", f"{r['category']}/{r['question_id']}#{i}", r["question"],
                              str(r["answer"]).strip().lower(), _row_image(ds, i),
                              {"category": r["category"], "image_key": r["question_id"]}))
    log.info("MME: %d questions in %d subtasks", len(items), len({i.meta['category'] for i in items}))
    return items


# --------------------------------------------------------------------------- VQAv2

VQAV2_ID = "lmms-lab/VQAv2"


def vqav2(n: int = 1000, seed: int = 0, dataset_id: str = VQAV2_ID, buffer_size: int = 10_000) -> list[Item]:
    """A seeded sample of the validation split, streamed so the 214k-row split is never fully downloaded.

    The sample is a shuffle-buffer sample (reproducible for a fixed seed, buffer size and
    dataset revision), not a uniform draw over the whole split. Scoring is the standard VQA
    accuracy min(#humans that gave the answer / 3, 1) over meta['answers'].
    """
    stream = _load_hf(dataset_id, "validation", streaming=True).shuffle(seed=seed, buffer_size=buffer_size)
    items = []
    for r in stream.take(n):
        _require(r.keys(), {"question_id", "question", "answers", "multiple_choice_answer", "answer_type",
                            "image"}, dataset_id)
        img = r["image"]
        items.append(Item("vqav2", str(r["question_id"]), r["question"],
                          [a["answer"] for a in r["answers"]], (lambda im=img: im),
                          {"answer_type": r["answer_type"], "question_type": r.get("question_type"),
                           "multiple_choice_answer": r["multiple_choice_answer"], "image_id": r.get("image_id")}))
    log.info("VQAv2: %d questions (seed %d)", len(items), seed)
    return items


# --------------------------------------------------------------------------- AMBER

def amber(root: str | Path, kind: str = "discriminative", images_dir: str | Path | None = None) -> list[Item]:
    """AMBER, from a clone of github.com/junyangwang0410/AMBER plus its image zip (Google Drive link in the README).

    kind: 'discriminative' (14,216 yes/no questions), 'generative' (1,004 'Describe this image.'),
    or one dimension: 'discriminative-existence' / '-attribute' / '-relation'.
    Queries come from data/query/query_<kind>.json and labels from data/annotations.json
    (entry id - 1). Images are looked up in images_dir, default <root>/image or <root>/images.
    """
    root = Path(root)
    queries = json.loads((root / "data" / "query" / f"query_{kind}.json").read_text())
    ann = json.loads((root / "data" / "annotations.json").read_text())
    if images_dir is None:
        images_dir = next((root / d for d in ("image", "images", "AMBER_image") if (root / d).is_dir()), root / "image")
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        log.warning("AMBER images not found at %s; items load, but load_image() will fail", images_dir)
    items = []
    for q in queries:
        a = ann[q["id"] - 1]
        if a["id"] != q["id"]:
            raise RuntimeError(f"AMBER annotations out of order at id {q['id']}")
        path = images_dir / q["image"]
        answer = a["truth"] if a["type"] != "generative" else None
        items.append(Item("amber", str(q["id"]), q["query"], answer, (lambda p=path: Image.open(p)),
                          {"type": a["type"], "image": q["image"],
                           **({"truth_objects": a["truth"], "hallu_objects": a.get("hallu", [])}
                              if a["type"] == "generative" else {})}))
    log.info("AMBER %s: %d items, images from %s", kind, len(items), images_dir)
    return items


# --------------------------------------------------------------------------- COCO for CHAIR

def coco_chair(root: str | Path, n: int = 500, seed: int = 0, exclude: set[str] | None = None) -> list[Item]:
    """n COCO val2014 images for CHAIR captioning, with their ground-truth object categories.

    root holds annotations/instances_val2014.json and val2014/ (from cocodataset.org).
    `exclude` takes image names to leave out, e.g. POPE's 500 images (COCO_val2014_<12 digits>),
    so the captioning set does not overlap the analysis set.
    """
    root = Path(root)
    inst = json.loads((root / "annotations" / "instances_val2014.json").read_text())
    names = {c["id"]: c["name"] for c in inst["categories"]}
    objects: dict[int, set[str]] = {}
    for a in inst["annotations"]:
        objects.setdefault(a["image_id"], set()).add(names[a["category_id"]])
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    exclude = exclude or set()
    ids = sorted(i for i in objects if Path(files[i]).stem not in exclude)
    pick = np.random.default_rng(seed).choice(ids, size=min(n, len(ids)), replace=False)
    items = []
    for i in sorted(int(x) for x in pick):
        path = root / "val2014" / files[i]
        items.append(Item("coco_chair", str(i), "Please describe this image in detail.", None,
                          (lambda p=path: Image.open(p)), {"file_name": files[i], "gt_objects": sorted(objects[i])}))
    log.info("COCO/CHAIR: %d images (seed %d, %d excluded)", len(items), seed, len(exclude))
    return items
