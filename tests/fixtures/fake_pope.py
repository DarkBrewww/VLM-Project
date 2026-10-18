"""In-memory fixture with the lmms-lab/POPE test-split schema (no download).

n_images images x 3 splits x 6 questions: each image's 3 "yes" questions are identical in every split
(as in POPE), its 3 "no" questions differ per split. question_id runs 1..6*n_images within each split
(so IDs repeat across splits), and the rows are shuffled with a fixed seed, so splits interleave and
dataset order within a split is not question_id order. Each image is a small solid-colour PNG.
"""

from __future__ import annotations

import datasets
import numpy as np
from PIL import Image

SPLITS = ("adversarial", "popular", "random")
OBJECTS = ("person", "car", "dog", "cat", "chair", "cup", "bottle", "book", "bird", "horse",
           "bus", "truck", "bench", "clock", "tv", "laptop", "bowl", "pizza", "kite", "sink")
N_YES = 3
N_NO = 3
FEATURES = datasets.Features({
    "id": datasets.Value("string"),
    "question_id": datasets.Value("string"),
    "question": datasets.Value("string"),
    "answer": datasets.Value("string"),
    "image_source": datasets.Value("string"),
    "image": datasets.Image(),
    "category": datasets.Value("string"),
})


def image_id(i: int) -> str:
    return f"COCO_val2014_{100000 + i:012d}"


def image_color(i: int) -> tuple[int, int, int]:
    return ((37 * i + 11) % 256, (91 * i + 7) % 256, (53 * i + 29) % 256)


def fake_pope_columns(n_images: int = 8, seed: int = 0) -> dict[str, list]:
    """Column dict (without the image column; `_image` holds each row's image number)."""
    rows: list[dict] = []
    for k, split in enumerate(SPLITS):
        qid = 0
        for i in range(n_images):
            yes = [OBJECTS[(3 * i + j) % len(OBJECTS)] for j in range(N_YES)]
            no = [OBJECTS[(3 * i + 10 + 3 * k + j) % len(OBJECTS)] for j in range(N_NO)]  # never a yes object
            for obj, ans in [(o, "yes") for o in yes] + [(o, "no") for o in no]:
                qid += 1
                rows.append({"question_id": str(qid), "question": f"Is there a {obj} in the image?",
                             "answer": ans, "image_source": image_id(i), "category": split, "_image": i})
    order = np.random.default_rng(seed).permutation(len(rows))
    rows = [rows[j] for j in order]
    cols: dict[str, list] = {"id": [str(r) for r in range(len(rows))]}
    for c in ("question_id", "question", "answer", "image_source", "category", "_image"):
        cols[c] = [r[c] for r in rows]
    return cols


def make_fake_pope(n_images: int = 8, seed: int = 0, with_images: bool = True, image_size: int = 8) -> datasets.Dataset:
    """A datasets.Dataset with the POPE schema; with_images=False drops the image column (large, fast tables)."""
    cols = fake_pope_columns(n_images, seed)
    image_numbers = cols.pop("_image")
    if not with_images:
        features = datasets.Features({k: v for k, v in FEATURES.items() if k != "image"})
        return datasets.Dataset.from_dict(cols, features=features)
    images = {i: Image.new("RGB", (image_size, image_size), image_color(i)) for i in range(n_images)}
    data = {c: cols[c] for c in ("id", "question_id", "question", "answer", "image_source")}
    data["image"] = [images[i] for i in image_numbers]
    data["category"] = cols["category"]
    return datasets.Dataset.from_dict(data, features=FEATURES)
