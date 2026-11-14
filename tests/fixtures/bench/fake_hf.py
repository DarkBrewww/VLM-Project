"""In-memory fixtures with the lmms-lab/MME and lmms-lab/HallusionBench schemas (no download).

MME: per subtask, n_images images x 2 questions (the "Yes" row first, as in the dataset), for 3 perception and
1 cognition subtask, interleaved by subtask. HallusionBench: an `image` split (2 sets x 2 figures x 2
questions) and a `non_image` split (the same 2 sets, figure 0, no image). Each image is a small solid-colour
PNG whose colour encodes its row (row_colour).
"""

from __future__ import annotations

import datasets
from PIL import Image

MME_SUBTASKS = ("existence", "commonsense_reasoning", "OCR", "count")  # commonsense_reasoning is cognition
MME_FEATURES = datasets.Features({
    "question_id": datasets.Value("string"),
    "image": datasets.Image(),
    "question": datasets.Value("string"),
    "answer": datasets.Value("string"),
    "category": datasets.Value("string"),
})
HB_FEATURES = datasets.Features({
    "category": datasets.Value("string"),
    "subcategory": datasets.Value("string"),
    "visual_input": datasets.Value("string"),
    "set_id": datasets.Value("string"),
    "figure_id": datasets.Value("string"),
    "sample_note": datasets.Value("string"),
    "question_id": datasets.Value("string"),
    "question": datasets.Value("string"),
    "gt_answer_details": datasets.Value("string"),
    "gt_answer": datasets.Value("string"),
    "filename": datasets.Value("string"),
    "image": datasets.Image(),
})


def row_colour(i: int) -> tuple[int, int, int]:
    return ((41 * i + 3) % 256, (17 * i + 101) % 256, (73 * i + 59) % 256)


def _image(i: int, size: int = 8) -> Image.Image:
    return Image.new("RGB", (size, size), row_colour(i))


def mme_rows(n_images: int = 2) -> list[dict]:
    """Rows without images; the subtasks interleave (subtask k's image j comes after every subtask's image j-1)."""
    rows = []
    for j in range(n_images):
        for task in MME_SUBTASKS:
            qid = f"{task}/{1000 + j}.jpg"
            rows.append({"question_id": qid, "question": f"Is there a thing {j} in {task}? Please answer yes or no.",
                         "answer": "Yes", "category": task})
            rows.append({"question_id": qid, "question": f"Is there a cat {j} in {task}? Please answer yes or no.",
                         "answer": "No", "category": task})
    return rows


def make_fake_mme(n_images: int = 2) -> datasets.Dataset:
    rows = mme_rows(n_images)
    data = {c: [r[c] for r in rows] for c in ("question_id", "question", "answer", "category")}
    data["image"] = [_image(i) for i in range(len(rows))]
    return datasets.Dataset.from_dict(data, features=MME_FEATURES)


def hb_rows(split: str) -> list[dict]:
    rows = []
    for set_id in range(2):
        figures = [0] if split == "non_image" else [1, 2]
        for fig in figures:
            for q in range(2):
                rows.append({
                    "category": "VS" if set_id == 0 else "VD", "subcategory": "chart" if set_id == 0 else "illusion",
                    "visual_input": "0" if split == "non_image" else str(fig), "set_id": str(set_id),
                    "figure_id": str(fig), "sample_note": "note", "question_id": str(q),
                    "question": f"Is claim {q} of set {set_id} true for figure {fig}?",
                    "gt_answer_details": "details", "gt_answer": "1" if (q + fig) % 2 else "0",
                    "filename": None if split == "non_image" else f"./VS/chart/{set_id}_{fig}.png",
                })
    return rows


def make_fake_hallusionbench(split: str) -> datasets.Dataset:
    rows = hb_rows(split)
    data = {c: [r[c] for r in rows] for c in HB_FEATURES if c != "image"}
    data["image"] = [None if split == "non_image" else _image(i) for i in range(len(rows))]
    return datasets.Dataset.from_dict(data, features=HB_FEATURES)
