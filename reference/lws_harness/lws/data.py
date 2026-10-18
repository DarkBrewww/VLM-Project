"""POPE loader.

Sampling is the smoke test's load_pope(), unchanged and run once per split with the same
seed, so the adversarial 500-question sample is the exact sample the smoke test used.

The random_image condition needs replacement images. They come from POPE's own 500 COCO
images: never the question's own image, and never an image that POPE itself marks as
containing the queried object (any 'yes' row for that image and object, in any split).
The choice is seeded from the question key, so it is the same for every model.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import datasets
import numpy as np
from datasets import load_dataset, load_from_disk
from PIL import Image

from .conditions import key_rng

log = logging.getLogger("lws")

POPE_ID = "lmms-lab/POPE"
# The default config is one 9,000-row "test" split; `category` says which POPE split
# (adversarial/popular/random, 3,000 rows each) a row belongs to.
POPE_HF_SPLIT = "test"
POPE_SPLITS = ("adversarial", "popular", "random")
POPE_COLUMNS = {"question_id", "question", "answer", "image_source", "image", "category"}
_OBJECT_RE = re.compile(r"is there (?:a|an) (.+?) in the (?:image|picture)", re.I)


def question_object(question: str) -> str:
    m = _OBJECT_RE.search(question)
    return m.group(1).strip().lower() if m else ""


def load_full_pope(dataset_id: str = POPE_ID) -> datasets.Dataset:
    """All 9,000 rows. `dataset_id` may also be a local save_to_disk() directory (used by the tests)."""
    if Path(dataset_id).exists():
        ds = load_from_disk(dataset_id)
        if isinstance(ds, datasets.DatasetDict):
            ds = ds[POPE_HF_SPLIT]
    else:
        ds = load_dataset(dataset_id, split=POPE_HF_SPLIT)
    log.info("%s [%s]: %d rows, columns %s", dataset_id, POPE_HF_SPLIT, len(ds), ds.column_names)
    missing = POPE_COLUMNS - set(ds.column_names)
    if missing:
        raise RuntimeError(f"POPE schema changed, missing columns: {sorted(missing)}")
    return ds


def sample_split(ds: datasets.Dataset, split: str, n: int | None, seed: int) -> list[int]:
    """Row indices into `ds`. n=None takes the whole split in dataset order.

    Otherwise a balanced sample, n // 2 'yes' and n - n // 2 'no', shuffled, fixed seed:
    the smoke test's algorithm, step for step.
    """
    categories = [str(c) for c in ds["category"]]
    keep = np.array([i for i, c in enumerate(categories) if c == split])
    if not len(keep):
        raise RuntimeError(f"no rows with category {split!r}; found {sorted(set(categories))}")
    if n is None:
        return keep.tolist()
    answers = np.array([str(a).strip().lower() for a in ds.select(keep.tolist())["answer"]])
    if set(answers) - {"yes", "no"}:
        raise RuntimeError(f"unexpected answers: {set(answers) - {'yes', 'no'}}")
    rng = np.random.default_rng(seed)
    n_yes = n // 2
    pick = np.concatenate([rng.choice(np.flatnonzero(answers == "yes"), n_yes, replace=False),
                           rng.choice(np.flatnonzero(answers == "no"), n - n_yes, replace=False)])
    rng.shuffle(pick)
    return keep[pick].tolist()


@dataclass
class Pope:
    ds: datasets.Dataset
    seed: int
    questions: dict[str, list[dict]] = field(default_factory=dict)   # split -> rows without the image
    _image_row: dict[str, int] = field(default_factory=dict)          # image_source -> a row holding it
    _present: dict[str, set[str]] = field(default_factory=dict)       # image_source -> objects POPE says are there

    def image(self, image_source: str) -> Image.Image:
        return self.ds[self._image_row[image_source]]["image"]

    def swap_source(self, row: dict) -> str:
        """The replacement image for random_image: deterministic per question, same for every model."""
        obj = question_object(row["question"])
        pool = sorted(s for s in self._image_row if s != row["image_source"] and obj not in self._present.get(s, ()))
        if not pool:
            raise RuntimeError(f"no replacement image for {row['key']}")
        return pool[int(key_rng(self.seed, row["key"], "swap").integers(len(pool)))]


def load_pope(splits: list[str], n: int | None, seed: int = 0, dataset_id: str = POPE_ID) -> Pope:
    ds = load_full_pope(dataset_id)
    meta = ds.remove_columns([c for c in ds.column_names if c not in POPE_COLUMNS - {"image"}])
    first = meta[0]
    log.info("sample row: %s", first)
    pope = Pope(ds=ds, seed=seed)
    sources = [str(s) for s in meta["image_source"]]
    for i, s in enumerate(sources):
        pope._image_row.setdefault(s, i)
    for q, a, s in zip(meta["question"], meta["answer"], sources, strict=True):
        if str(a).strip().lower() == "yes":
            pope._present.setdefault(s, set()).add(question_object(q))
    for split in splits:
        idx = sample_split(meta, split, n, seed)
        rows = []
        for pos, i in enumerate(idx):
            r = meta[i]
            rows.append({"pos": pos, "row": i, "split": split, "question_id": str(r["question_id"]),
                         "question": r["question"], "answer": str(r["answer"]).strip().lower(),
                         "image_source": str(r["image_source"]), "key": f"{split}:{r['question_id']}"})
        n_yes = sum(r["answer"] == "yes" for r in rows)
        log.info("POPE %s: %d questions (seed %d, %s): %d yes / %d no, %d distinct images", split, len(rows), seed,
                 "full split" if n is None else "balanced sample", n_yes, len(rows) - n_yes,
                 len({r['image_source'] for r in rows}))
        pope.questions[split] = rows
    log.info("random_image pool: %d distinct POPE images", len(pope._image_row))
    return pope
