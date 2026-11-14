"""VQAv2 (SPEC H2, H3): the vqav2_1000 manifest and its H2 loader.

Sources (official files, external/benchmarks.md): the VQA v2 val2014 questions and annotations zips from
visualqa.org (cvmlp S3 bucket), sha256-pinned; images are COCO val2014, fetched by URL into the data cache
(vlmhall.data.coco).

vqav2_1000: 1,000 val questions, seed 0, stratified by answer_type (yes/no, number, other) with quotas
proportional to the pool (largest remainder), from the questions whose image is not a POPE image.
answer = multiple_choice_answer; answers = the 10 annotator answers (JSON list, answer_id order) for the
VQA accuracy.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.data import (
    CORE_COLUMNS,
    SEED,
    as_manifest,
    coco,
    data_cache_dir,
    download_file,
    finish_manifest,
    make_record,
    manifest_iter,
)

QUESTIONS_URL = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip"
QUESTIONS_SHA256 = "e71f6c5c3e97a51d050f28243e262b28cd0c48d11a6b4632d769d30d3f93222a"  # 3,494,929 bytes
QUESTIONS_MEMBER = "v2_OpenEnded_mscoco_val2014_questions.json"
ANNOTATIONS_URL = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip"
ANNOTATIONS_SHA256 = "0caae7c8d1dafd852727f5ac046bc1efca9b72026bd6ffa34fc489f3a7b3291e"  # 10,518,930 bytes
ANNOTATIONS_MEMBER = "v2_mscoco_val2014_annotations.json"
DATA_SUBTYPE = "val2014"

BENCHMARK = "vqav2"
NAME = "vqav2_1000"
SPLIT = "val2014"
N = 1000
ANSWER_TYPES: tuple[str, ...] = ("yes/no", "number", "other")
COLUMNS: tuple[str, ...] = (*CORE_COLUMNS, "answer_type", "question_type", "answers", "coco_id", "file_name")
RULE = ("pool = every VQAv2 val2014 question whose image is not a POPE image (image_ids of pope_full_9000), sorted "
        "by numeric question_id; quotas per answer_type proportional to the pool (n * count / pool size, floors, "
        "then the remaining rows one each to the largest remainders, ties in the order yes/no, number, other); one "
        "rng = numpy.random.default_rng(seed); per answer_type in that order rng.choice(pool positions of that "
        "type, quota, replace=False); concatenated; rng.shuffle; rows in sampled order; answer = "
        "multiple_choice_answer; answers = the 10 annotator answers as a JSON list in answer_id order")


def vqa_dir(cache: str | Path | None = None) -> Path:
    return data_cache_dir(cache) / "vqav2"


def fetch_sources(cache: str | Path | None = None, *, download: bool = True) -> dict[str, Path]:
    """{"questions": zip, "annotations": zip} in the data cache (downloaded and sha256-checked if needed)."""
    d = vqa_dir(cache)
    return {"questions": download_file(QUESTIONS_URL, d / Path(QUESTIONS_URL).name, sha256=QUESTIONS_SHA256,
                                       download=download),
            "annotations": download_file(ANNOTATIONS_URL, d / Path(ANNOTATIONS_URL).name,
                                         sha256=ANNOTATIONS_SHA256, download=download)}


def source_info(n_rows: int) -> dict[str, Any]:
    return {"kind": "url", "files": [
        {"url": QUESTIONS_URL, "sha256": QUESTIONS_SHA256, "member": QUESTIONS_MEMBER},
        {"url": ANNOTATIONS_URL, "sha256": ANNOTATIONS_SHA256, "member": ANNOTATIONS_MEMBER}],
        "n_source_rows": n_rows}


def source_table(questions: Mapping[str, Any], annotations: Mapping[str, Any]) -> pd.DataFrame:
    """One row per val question (manifest columns), sorted by numeric question_id.

    Raises if a file is not val2014, a question has no (or more than one) annotation, the image ids disagree,
    an answer_type is unknown, or a question does not have 10 answers.
    """
    for name, d in (("questions", questions), ("annotations", annotations)):
        if d.get("data_subtype") != DATA_SUBTYPE:
            raise RuntimeError(f"VQAv2 {name} file is {d.get('data_subtype')!r}, not {DATA_SUBTYPE}")
    ann: dict[int, Mapping[str, Any]] = {}
    for a in annotations["annotations"]:
        qid = int(a["question_id"])
        if qid in ann:
            raise RuntimeError(f"VQAv2 annotations repeat question_id {qid}")
        ann[qid] = a
    rows = []
    for q in questions["questions"]:
        qid = int(q["question_id"])
        a = ann.pop(qid, None)
        if a is None:
            raise RuntimeError(f"VQAv2 question {qid} has no annotation")
        if int(a["image_id"]) != int(q["image_id"]):
            raise RuntimeError(f"VQAv2 question {qid}: image_id {q['image_id']} != annotation's {a['image_id']}")
        answers = [str(x["answer"]) for x in sorted(a["answers"], key=lambda x: int(x["answer_id"]))]
        if len(answers) != 10:
            raise RuntimeError(f"VQAv2 question {qid} has {len(answers)} answers, not 10")
        cid = int(q["image_id"])
        rows.append((qid, cid, str(q["question"]), str(a["multiple_choice_answer"]), str(a["answer_type"]),
                     str(a["question_type"]), json.dumps(answers, ensure_ascii=False)))
    if ann:
        raise RuntimeError(f"{len(ann)} VQAv2 annotations have no question, e.g. {sorted(ann)[:3]}")
    df = pd.DataFrame(rows, columns=["qid", "cid", "question", "answer", "answer_type", "question_type", "answers"])
    unknown = set(df["answer_type"]) - set(ANSWER_TYPES)
    if unknown:
        raise RuntimeError(f"unexpected VQAv2 answer types {sorted(unknown)}")
    df = df.sort_values("qid", kind="stable").reset_index(drop=True)
    out = pd.DataFrame({
        "benchmark": BENCHMARK,
        "split": SPLIT,
        "question_id": df["qid"].astype(str),
        "image_id": [coco.image_id_for(c) for c in df["cid"]],
        "question": df["question"],
        "answer": df["answer"],
        "answer_type": df["answer_type"],
        "question_type": df["question_type"],
        "answers": df["answers"],
        "coco_id": df["cid"].astype(str),
        "file_name": [coco.file_name_for(c) for c in df["cid"]],
    })
    return finish_manifest(out, COLUMNS, "VQAv2 source")


def stratified_quotas(counts: Mapping[str, int], n: int, order: Sequence[str] = ANSWER_TYPES) -> dict[str, int]:
    """Largest-remainder (Hamilton) allocation of n rows over strata proportional to `counts`.

    Each stratum gets floor(n * count / total); the remaining rows go one each to the largest remainders,
    ties in `order`. Exact integer arithmetic. Raises if n exceeds the total.
    """
    strata = [s for s in order if counts.get(s, 0) > 0]
    extra = sorted(set(counts) - set(order))
    if extra:
        raise ValueError(f"counts has strata {extra} not in order {list(order)}")
    total = sum(int(counts[s]) for s in strata)
    if n < 0 or n > total:
        raise ValueError(f"cannot draw n={n} rows from {total}")
    quotas = {s: n * int(counts[s]) // total for s in strata}
    rem = {s: n * int(counts[s]) % total for s in strata}
    left = n - sum(quotas.values())
    for s in sorted(strata, key=lambda s: (-rem[s], strata.index(s)))[:left]:
        quotas[s] += 1
    return {s: quotas.get(s, 0) for s in order}


def pool(src: pd.DataFrame, exclude: Iterable[int]) -> pd.DataFrame:
    """The source rows (sorted by numeric question_id) whose image is not in `exclude`."""
    excl = {int(i) for i in exclude}
    p = src.assign(_qid=src["question_id"].astype(np.int64)).sort_values("_qid", kind="stable")
    keep = ~p["coco_id"].astype(np.int64).isin(excl)
    return p[keep].drop(columns="_qid").reset_index(drop=True)


def pool_quotas(src: pd.DataFrame, exclude: Iterable[int], n: int = N) -> dict[str, int]:
    p = pool(src, exclude)
    return stratified_quotas({str(k): int(v) for k, v in p["answer_type"].value_counts().items()}, n)


def build_vqav2(src: pd.DataFrame, exclude: Iterable[int], n: int = N, seed: int = SEED) -> pd.DataFrame:
    """vqav2_1000 (RULE): n questions, stratified by answer_type, images disjoint from `exclude`."""
    p = pool(src, exclude)
    quotas = stratified_quotas({str(k): int(v) for k, v in p["answer_type"].value_counts().items()}, n)
    types = p["answer_type"].to_numpy(dtype=str)
    rng = np.random.default_rng(seed)
    parts = [rng.choice(np.flatnonzero(types == t), quotas[t], replace=False) for t in ANSWER_TYPES if quotas[t]]
    pick = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
    rng.shuffle(pick)
    return finish_manifest(p.iloc[pick], COLUMNS, NAME)


def iter_records(manifest: pd.DataFrame | str | Path = NAME, *, cache: str | Path | None = None,
                 limit: int | None = None, with_images: bool = True,
                 download: bool = True) -> Iterator[dict[str, Any]]:
    """Yield H2 records in manifest order; meta = {answers (list), answer_type, question_type, coco_id,
    file_name}. Images come from the data cache (fetched by URL on first use unless download=False)."""
    df = as_manifest(manifest, COLUMNS)
    for row in manifest_iter(df, limit):
        image = coco.load_image(row.file_name, cache, download=download) if with_images else None
        meta = {"answers": json.loads(row.answers), "answer_type": str(row.answer_type),
                "question_type": str(row.question_type), "coco_id": int(row.coco_id), "file_name": str(row.file_name)}
        yield make_record(benchmark=row.benchmark, split=row.split, question_id=row.question_id,
                          image_id=row.image_id, image=image, question=row.question, answer=row.answer, meta=meta)
