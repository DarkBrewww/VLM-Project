"""A small synthetic dataset with POPE's schema, saved with save_to_disk, for offline tests.

    python tests/fake_pope.py OUT_DIR
"""
from __future__ import annotations

import sys

import datasets
import numpy as np
from PIL import Image

OBJECTS = ["person", "car", "dog", "cat", "chair", "table", "cup", "bottle", "bird", "book", "bench", "truck"]


def build(out: str, n_images: int = 12, seed: int = 0) -> datasets.Dataset:
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n_images):
        w, h = int(rng.integers(200, 640)), int(rng.integers(200, 640))
        arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        images.append(img.convert("L") if i % 5 == 0 else img)  # COCO has some grayscale images
    rows = []
    for split in ("adversarial", "popular", "random"):
        qid = 0
        for i, img in enumerate(images):
            present = [OBJECTS[i % len(OBJECTS)], OBJECTS[(i + 3) % len(OBJECTS)]]
            absent = [OBJECTS[(i + 1) % len(OBJECTS)], OBJECTS[(i + 5) % len(OBJECTS)]]
            for obj, ans in [(present[0], "yes"), (absent[0], "no"), (present[1], "yes"), (absent[1], "no")]:
                qid += 1
                art = "an" if obj[0] in "aeiou" else "a"
                rows.append({"id": str(len(rows)), "question_id": str(qid),
                             "question": f"Is there {art} {obj} in the image?", "answer": ans,
                             "image_source": f"COCO_val2014_{i:012d}", "image": img, "category": split})
    feats = datasets.Features({k: datasets.Value("string") for k in rows[0] if k != "image"} |
                              {"image": datasets.Image()})
    ds = datasets.Dataset.from_list(rows, features=feats)
    ds.save_to_disk(out)
    return ds


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "tests/_fake_pope"))
