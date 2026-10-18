"""Deterministic POPE manifest builders (SPEC H3, H3a; I3, I4) and manifest file I/O.

Every builder is a pure function of a source table (one row per lmms-lab/POPE test row, see
`source_table`) and an explicit seed, so it is testable on a tiny in-memory fixture. Manifest CSVs are
written byte-deterministically (csv module, "\\n" line ends, UTF-8) so their sha256 identifies them.

Manifest columns: benchmark, split, question_id, image_id, question, answer, item_key, row_index.
- split is the POPE category (adversarial / popular / random); question IDs repeat across splits, so
  (split, question_id) is the key (SPEC §0 harness rules).
- item_key = image_id + "|" + normalized question; POPE asks each image's 3 "yes" questions in every
  split, so those rows share an item_key across splits.
- row_index is the row's index in the HF test split; vlmhall.data.pope.iter_records loads images by it.

pope_rq2_300 (build_rq2_manifest) is one manifest shared by all models: the union of the models' FPs on
pope_analysis_1500 (at most 100) plus a TP/TN fill correct for every model; it adds outcome_<model> and
is_fp_any columns (RQ2_COLUMNS).
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vlmhall.io import PROJECT_ROOT, sha256_file

MANIFEST_DIR = PROJECT_ROOT / "manifests"

BENCHMARK = "pope"
POPE_SPLITS: tuple[str, ...] = ("adversarial", "popular", "random")
POPE_SOURCE_COLUMNS: tuple[str, ...] = ("question_id", "question", "answer", "image_source", "category")
MANIFEST_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "image_id", "question", "answer",
                                     "item_key", "row_index")
PARTITION_COLUMNS: tuple[str, ...] = ("image_id", "partition")
KEY: tuple[str, str] = ("split", "question_id")

# pope_rq2_300 is shared by every model (user decision 2026-10-18): built from all three models' RQ1 rows
RQ2_MODELS: tuple[str, ...] = ("qwen", "internvl", "llava")
RQ2_CONDITION = "original"
IS_FP_ANY = "is_fp_any"


def outcome_column(model: str) -> str:
    """Column of pope_rq2_300 holding one model's outcome (TP / FP / TN / FN) on the original condition."""
    return f"outcome_{model}"


def rq2_columns(models: Sequence[str] = RQ2_MODELS) -> tuple[str, ...]:
    return (*MANIFEST_COLUMNS, *(outcome_column(m) for m in models), IS_FP_ANY)


RQ2_COLUMNS: tuple[str, ...] = rq2_columns()

SEED = 0
FULL_N = 9000
ANALYSIS_N = 1500
TUNE_N = 500
API_N = 500
RQ2_N = 300
RQ2_MAX_FP = 100
API_SPLIT = "adversarial"

FULL_NAME = "pope_full_9000"
ANALYSIS_NAME = "pope_analysis_1500"
TUNE_NAME = "pope_tune_500"
API_NAME = "api_500"
PARTITION_NAME = "pope_h3a_partition"
RQ2_NAME = "pope_rq2_300"

RULES: dict[str, str] = {
    FULL_NAME: "all rows of the POPE test split; splits ordered adversarial, popular, random; dataset order "
               "within a split",
    ANALYSIS_NAME: "per split (adversarial, popular, random), exactly smoke_test.load_pope: the split's rows in "
                   "dataset order, rng = numpy.random.default_rng(seed) (fresh per split), "
                   "rng.choice(yes positions, n//2, replace=False), rng.choice(no positions, n - n//2, "
                   "replace=False), concatenated, rng.shuffle; rows in sampled order; n = 500 per split",
    TUNE_NAME: "drawn from pope_full_9000 minus pope_analysis_1500 by (split, question_id); stratified by split "
               "(n//3 per split, the remainder to the first splits: 167/167/166), n//2 yes in total (an odd "
               "split's extra row goes to yes, then no, alternately); one rng = numpy.random.default_rng(seed); "
               "per split rng.choice(yes candidates), rng.choice(no candidates) in full-manifest order, then "
               "rng.shuffle; splits ordered adversarial, popular, random",
    API_NAME: "the adversarial rows of pope_analysis_1500 in sampled order (= the smoke-test sample)",
    PARTITION_NAME: "every POPE image_id, sorted; rng = numpy.random.default_rng(seed); perm = "
                    "rng.permutation(n_images); ids at perm[:n_images // 2] are train, the rest test",
    RQ2_NAME: "one manifest shared by qwen, internvl and llava (user decision 2026-10-18), built from each "
              "model's original-condition RQ1 rows on pope_analysis_1500; questions keyed by (split, "
              "question_id); outcome per model TP/FP/TN/FN with yes as the positive class. Candidates are "
              "ordered by split (adversarial, popular, random) then row_index; one rng = "
              "numpy.random.default_rng(seed). FP union = questions that are an FP for at least one model; "
              "priority = rng.permutation(size of the union), always drawn. If the union has at most max_fp "
              "(100) questions, all are kept. Otherwise max_fp are kept by greedy water-filling over models, "
              "so each model keeps as many of its own FPs as possible: repeat max_fp times: among the models "
              "that still have unkept FPs, the one with the fewest kept FPs (ties: model order qwen, "
              "internvl, llava) keeps its unkept FP that is an FP for the most models (ties: lowest "
              "priority). Fill: n_fill = n - n_fp questions correct for every model (TP for all = gt yes, TN "
              "for all = gt no), ceil(n_fill/2) TP and floor(n_fill/2) TN, stratified by split: split sizes "
              "n_fill//3 with the remainder to the first splits, floor(size/2) TP per split and the missing "
              "TP rows to the odd-sized splits in order; per split rng.choice(TP candidates, k_tp, "
              "replace=False), then rng.choice(TN candidates, k_tn, replace=False). A yes question may be "
              "drawn in more than one split (POPE repeats it; counted by (split, question_id)); the meta "
              "reports the distinct item_keys. Output: kept FP rows, then fill TP, then fill TN, each in "
              "(split, row_index) order; columns = the manifest columns + outcome_<model> + is_fp_any (1 = FP "
              "for at least one model). Dry runs only (--allow-missing-models): models without rows are left "
              "out (empty outcome column), candidates are the keys every remaining model covers, and the "
              "strata are the splits among them",
}
RQ4_EXCLUSION_RULE = (f"the final RQ4 POPE score excludes every {FULL_NAME} row whose item_key is in {TUNE_NAME}, "
                      "not only the same (split, question_id): a tuned yes question is shared by all three splits")


# --------------------------------------------------------------------------- source table

def normalize_question(question: Any) -> str:
    """Lowercase and collapse whitespace (the question part of item_key)."""
    return " ".join(str(question).lower().split())


def normalize_answer(answer: Any) -> str:
    return str(answer).strip().lower()  # as smoke_test.load_pope


def make_item_key(image_id: Any, question: Any) -> str:
    return f"{image_id}|{normalize_question(question)}"


def check_unique_keys(df: pd.DataFrame, name: str = "manifest") -> None:
    """Raise if (split, question_id) repeats (question IDs repeat across POPE splits, never within one)."""
    dup = df.duplicated(list(KEY), keep=False)
    if dup.any():
        sample = df.loc[dup, list(KEY)].head(5).to_dict("records")
        raise ValueError(f"{name}: {int(dup.sum())} rows share a (split, question_id), e.g. {sample}")


def source_table(ds: Any) -> pd.DataFrame:
    """One manifest-format row per row of the POPE test split (a datasets.Dataset), in dataset order.

    Raises if the schema changed, an answer is not yes/no, a category is not a POPE split, or
    (split, question_id) repeats. The image column is not read.
    """
    missing = set(POPE_SOURCE_COLUMNS) - set(ds.column_names)
    if missing:
        raise RuntimeError(f"POPE schema changed, missing columns: {sorted(missing)}")
    raw = {c: [str(v) for v in ds[c]] for c in POPE_SOURCE_COLUMNS}
    df = pd.DataFrame({
        "benchmark": [BENCHMARK] * len(raw["question_id"]),
        "split": raw["category"],
        "question_id": raw["question_id"],
        "image_id": raw["image_source"],
        "question": raw["question"],
        "answer": [normalize_answer(a) for a in raw["answer"]],
        "item_key": [make_item_key(i, q) for i, q in zip(raw["image_source"], raw["question"], strict=True)],
        "row_index": np.arange(len(raw["question_id"]), dtype=np.int64),
    })
    bad_answers = set(df["answer"]) - {"yes", "no"}
    if bad_answers:
        raise RuntimeError(f"unexpected answers: {sorted(bad_answers)}")
    bad_splits = set(df["split"]) - set(POPE_SPLITS)
    if bad_splits:
        raise RuntimeError(f"unexpected categories {sorted(bad_splits)}; expected {list(POPE_SPLITS)}")
    check_unique_keys(df, "POPE source")
    return df


def limit_per_split(src: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first k rows of each split, in dataset order (for --limit dry runs)."""
    if k < 1:
        raise ValueError(f"limit must be >= 1, got {k}")
    out = src.sort_values("row_index", kind="stable").groupby("split", sort=False).head(k)
    return out.sort_values("row_index", kind="stable").reset_index(drop=True)


def _split_rank(df: pd.DataFrame) -> np.ndarray:
    return df["split"].map({s: i for i, s in enumerate(POPE_SPLITS)}).to_numpy(dtype=np.int64)


def _canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Rows ordered by split (adversarial, popular, random), then row_index (dataset order)."""
    order = np.lexsort((df["row_index"].to_numpy(dtype=np.int64), _split_rank(df)))
    return df.iloc[order].reset_index(drop=True)


def _split_rows(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[df["split"] == split].sort_values("row_index", kind="stable").reset_index(drop=True)


def _answers(df: pd.DataFrame) -> np.ndarray:
    return np.array([str(a) for a in df["answer"]])


def _finish(df: pd.DataFrame, name: str, columns: Sequence[str] = MANIFEST_COLUMNS) -> pd.DataFrame:
    out = df[list(columns)].reset_index(drop=True)
    check_unique_keys(out, name)
    return out


# --------------------------------------------------------------------------- builders

def build_full(src: pd.DataFrame, n: int | None = FULL_N) -> pd.DataFrame:
    """pope_full_9000: every row; splits ordered adversarial, popular, random; dataset order within a split.

    `n` is the expected row count (None: no check, for --limit dry runs).
    """
    full = _finish(_canonical(src), FULL_NAME)
    if n is not None and len(full) != n:
        raise ValueError(f"{FULL_NAME}: expected {n} rows, the source has {len(full)}")
    return full


def smoke_sample_positions(answers: np.ndarray, n: int, seed: int) -> np.ndarray:
    """The rng calls of smoke_test.load_pope: positions (into `answers`) of n//2 yes + n - n//2 no, shuffled."""
    n_yes = n // 2
    have_yes, have_no = int((answers == "yes").sum()), int((answers == "no").sum())
    if have_yes < n_yes or have_no < n - n_yes:
        raise ValueError(f"need {n_yes} yes / {n - n_yes} no rows, have {have_yes} / {have_no}")
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(np.flatnonzero(answers == "yes"), n_yes, replace=False),
                           rng.choice(np.flatnonzero(answers == "no"), n - n_yes, replace=False)])
    rng.shuffle(pick)
    return pick


def build_analysis(src: pd.DataFrame, n: int = ANALYSIS_N, seed: int = SEED) -> pd.DataFrame:
    """pope_analysis_1500: n // 3 rows per split, each drawn exactly as smoke_test.load_pope(split, n // 3, seed)."""
    if n % len(POPE_SPLITS):
        raise ValueError(f"{ANALYSIS_NAME}: n={n} is not divisible by {len(POPE_SPLITS)} splits")
    per_split = n // len(POPE_SPLITS)
    parts = []
    for split in POPE_SPLITS:
        rows = _split_rows(src, split)  # = ds.select(rows with category == split), dataset order
        try:
            pick = smoke_sample_positions(_answers(rows), per_split, seed)
        except ValueError as e:
            raise ValueError(f"{ANALYSIS_NAME} [{split}]: {e}") from None
        parts.append(rows.iloc[pick])
    return _finish(pd.concat(parts, ignore_index=True), ANALYSIS_NAME)


def tune_quotas(n: int = TUNE_N, splits: Sequence[str] = POPE_SPLITS) -> dict[str, tuple[int, int]]:
    """(n_yes, n_no) per split: n//len(splits) per split (remainder to the first splits), n//2 yes in total.

    Each split gets floor(size/2) yes; the yes rows still missing go to the odd-sized splits in order, so
    n=500 gives adversarial 84/83, popular 83/84, random 83/83.
    """
    return _split_quotas(n, n // 2, splits)


def _split_quotas(n: int, n_yes: int, splits: Sequence[str]) -> dict[str, tuple[int, int]]:
    """(n_yes, n_no) per split: sizes n//k (remainder to the first splits), floor(size/2) yes, then the yes rows
    still missing one each to the odd-sized splits in order. n_yes must be n//2 or n - n//2."""
    if n_yes not in (n // 2, n - n // 2):
        raise ValueError(f"n_yes must be floor or ceil of n/2, got n={n}, n_yes={n_yes}")
    k = len(splits)
    if k == 0:
        raise ValueError("no splits to stratify by")
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    yes = [s // 2 for s in sizes]
    extra = n_yes - sum(yes)
    for i, s in enumerate(sizes):
        if extra > 0 and s % 2:
            yes[i] += 1
            extra -= 1
    return {sp: (y, s - y) for sp, s, y in zip(splits, sizes, yes, strict=True)}


def rq2_fill_quotas(n_fill: int, splits: Sequence[str] = POPE_SPLITS) -> dict[str, tuple[int, int]]:
    """(n_tp, n_tn) per split for the pope_rq2_300 fill: ceil(n_fill/2) TP in total, split sizes within 1."""
    if n_fill < 0:
        raise ValueError(f"n_fill must be >= 0, got {n_fill}")
    return _split_quotas(n_fill, n_fill - n_fill // 2, splits)


def build_tune(full: pd.DataFrame, analysis: pd.DataFrame, n: int = TUNE_N, seed: int = SEED) -> pd.DataFrame:
    """pope_tune_500: from full minus analysis (by split, question_id), stratified by split, n//2 yes (I4)."""
    taken = set(zip(analysis["split"], analysis["question_id"], strict=True))
    keep = [(s, q) not in taken for s, q in zip(full["split"], full["question_id"], strict=True)]
    pool = full[np.array(keep, dtype=bool)]
    rng = np.random.default_rng(seed)
    parts = []
    for split, (n_yes, n_no) in tune_quotas(n).items():
        rows = pool[pool["split"] == split].reset_index(drop=True)  # full-manifest order
        answers = _answers(rows)
        yes_pos, no_pos = np.flatnonzero(answers == "yes"), np.flatnonzero(answers == "no")
        if len(yes_pos) < n_yes or len(no_pos) < n_no:
            raise ValueError(f"{TUNE_NAME} [{split}]: need {n_yes} yes / {n_no} no rows outside the analysis "
                             f"manifest, have {len(yes_pos)} / {len(no_pos)}")
        pick = np.concatenate([rng.choice(yes_pos, n_yes, replace=False), rng.choice(no_pos, n_no, replace=False)])
        rng.shuffle(pick)
        parts.append(rows.iloc[pick])
    return _finish(pd.concat(parts, ignore_index=True), TUNE_NAME)


def build_api(analysis: pd.DataFrame, n: int = API_N, split: str = API_SPLIT) -> pd.DataFrame:
    """api_500: the adversarial rows of the analysis manifest, in sampled order (the smoke-test sample)."""
    api = _finish(analysis[analysis["split"] == split], API_NAME)
    if len(api) != n:
        raise ValueError(f"{API_NAME}: expected {n} {split} rows in the analysis manifest, found {len(api)}")
    return api


def build_h3a_partition(src: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """pope_h3a_partition: every image_id once, sorted, half train / half test by a seeded permutation (H3a)."""
    ids = np.array(sorted({str(i) for i in src["image_id"]}))
    perm = np.random.default_rng(seed).permutation(len(ids))
    partition = np.full(len(ids), "test", dtype=object)
    partition[perm[: len(ids) // 2]] = "train"
    return pd.DataFrame({"image_id": ids, "partition": partition.astype(str)})


def outcome_labels(gt: Iterable[Any], pred: Iterable[Any]) -> np.ndarray:
    """TP / FP / TN / FN per row, with "yes" as the positive class."""
    labels = {("yes", "yes"): "TP", ("no", "yes"): "FP", ("no", "no"): "TN", ("yes", "no"): "FN"}
    out = []
    for g, p in zip(gt, pred, strict=True):
        pair = (normalize_answer(g), normalize_answer(p))
        if pair not in labels:
            raise ValueError(f"gt/pred must be yes or no, got {pair}")
        out.append(labels[pair])
    return np.array(out)


class MissingModelsError(ValueError):
    """Some models' rows do not cover every manifest key; `models` names them, the message gives the counts."""

    def __init__(self, models: Sequence[str], message: str) -> None:
        super().__init__(message)
        self.models = list(models)


_FINITE_COLUMNS: tuple[str, ...] = ("yes_logit", "no_logit", "p_yes")
_ROW_COLUMNS: tuple[str, ...] = (*KEY, "condition", "gt_answer", "pred_answer")
_MAX_EXAMPLES = 5


def _key_examples(df: pd.DataFrame, limit: int = _MAX_EXAMPLES) -> list[str]:
    return [f"{s}/{q}" for s, q in zip(df["split"].head(limit), df["question_id"].head(limit), strict=True)]


def model_outcomes(rows: pd.DataFrame | None, manifest: pd.DataFrame, condition: str = RQ2_CONDITION
                   ) -> tuple[np.ndarray, dict[str, Any]]:
    """One model's outcome (TP / FP / TN / FN) per manifest row, in manifest order, and its coverage.

    rows: RQ1 rows (scripts/run_pope.py output, any conditions and keys); only `condition` rows with a manifest
    (split, question_id) are used. A row is valid if pred_answer is yes / no and yes_logit, no_logit, p_yes
    (those present) are finite; a key without a valid row gets "". coverage["status"] is "complete" (every key
    valid), "partial" or "missing" (none). Raises if a key repeats, a gt_answer disagrees with the manifest
    answer, a benchmark differs from the manifest's, or the rows hold more than one model id.
    """
    n = len(manifest)
    man = manifest[["benchmark", *KEY, "answer"]].astype(str).reset_index(drop=True)
    man["_pos"] = np.arange(n)
    out = np.full(n, "", dtype=object)
    cov: dict[str, Any] = {"status": "missing", "n_expected": n, "n_valid": 0, "n_invalid": 0, "n_missing": n,
                           "missing_examples": _key_examples(man), "invalid_examples": [], "n_rows_outside": 0,
                           "model_ids": []}
    if rows is None or len(rows) == 0:
        return out, cov
    missing_cols = [c for c in _ROW_COLUMNS if c not in rows.columns]
    if missing_cols:
        raise ValueError(f"rows lack column(s) {missing_cols}")
    r = rows[rows["condition"].astype(str) == condition].copy()
    for c in (*KEY, "gt_answer", "pred_answer", *(c for c in ("benchmark", "model") if c in r.columns)):
        r[c] = r[c].astype(str)
    sel = r.drop(columns=[c for c in ("answer", "_pos", "_man_benchmark") if c in r.columns]).merge(
        man.rename(columns={"benchmark": "_man_benchmark"}), on=list(KEY), how="inner")
    cov["n_rows_outside"] = int(len(r) - len(sel))
    dup = sel.duplicated(list(KEY), keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} {condition} rows repeat a (split, question_id), e.g. "
                         f"{_key_examples(sel[dup])}")
    if "benchmark" in sel.columns:
        bad = sel["benchmark"] != sel["_man_benchmark"]
        if bad.any():
            raise ValueError(f"{int(bad.sum())} row(s) have a benchmark other than the manifest's, e.g. "
                             f"{_key_examples(sel[bad])}")
    gt_bad = sel["gt_answer"].map(normalize_answer) != sel["answer"].map(normalize_answer)
    if gt_bad.any():
        raise ValueError(f"{int(gt_bad.sum())} row(s) have gt_answer != the manifest answer, e.g. "
                         f"{_key_examples(sel[gt_bad])}")
    model_ids = sorted(set(sel["model"])) if "model" in sel.columns else []
    if len(model_ids) > 1:
        raise ValueError(f"rows hold more than one model: {model_ids}")
    pred = sel["pred_answer"].map(normalize_answer)
    valid = np.array(pred.isin(("yes", "no")).to_numpy(), dtype=bool)  # a writable copy
    finite_cols = [c for c in _FINITE_COLUMNS if c in sel.columns]
    if finite_cols:
        num = sel[finite_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid = valid & np.isfinite(num).all(axis=1)
    ok_pos = sel.loc[valid, "_pos"].to_numpy(dtype=np.int64)
    out[ok_pos] = outcome_labels(sel.loc[valid, "answer"], pred[valid])
    have = np.zeros(n, dtype=bool)
    have[ok_pos] = True
    n_valid, n_invalid = int(have.sum()), int((~valid).sum())
    cov.update({"status": "complete" if n_valid == n else ("missing" if n_valid == 0 else "partial"),
                "n_valid": n_valid, "n_invalid": n_invalid, "n_missing": n - n_valid - n_invalid,
                "missing_examples": _key_examples(man[~have]), "invalid_examples": _key_examples(sel[~valid]),
                "model_ids": model_ids})
    return out, cov


def coverage_message(model: str, cov: Mapping[str, Any]) -> str:
    """One line naming a model whose rows do not cover the manifest."""
    if cov["n_valid"] == 0 and cov["n_invalid"] == 0:
        return f"{model}: no {RQ2_CONDITION} rows for any of the {cov['n_expected']} manifest keys"
    return (f"{model}: {cov['n_valid']} of {cov['n_expected']} manifest keys have a valid {RQ2_CONDITION} row "
            f"({cov['n_missing']} missing, {cov['n_invalid']} invalid), e.g. "
            f"{(cov['missing_examples'] + cov['invalid_examples'])[:3]}")


def select_fp_union(fp: ArrayLike, max_fp: int, priority: ArrayLike) -> np.ndarray:
    """Sorted row positions of the FP questions kept for pope_rq2_300 (RULES[RQ2_NAME]).

    fp: bool (n_questions, n_models), True where the question is an FP for that model; its columns are in model
    order (the tie-break). priority: a permutation of range(n_union) over the union rows (questions with any
    FP) in row order; lower wins ties. All of the union is kept if it has at most max_fp questions; otherwise
    max_fp by greedy water-filling: repeatedly, among the models with unkept FPs, the one with the fewest kept
    FPs keeps its unkept FP that is an FP for the most models (then lowest priority).
    """
    f_all = np.asarray(fp, dtype=bool)
    if f_all.ndim != 2:
        raise ValueError(f"fp must be 2-D (questions x models), got shape {f_all.shape}")
    if max_fp < 0:
        raise ValueError(f"max_fp must be >= 0, got {max_fp}")
    union = np.flatnonzero(f_all.any(axis=1))
    prio = np.asarray(priority, dtype=np.int64)
    if prio.shape != (len(union),) or not np.array_equal(np.sort(prio), np.arange(len(union))):
        raise ValueError(f"priority must be a permutation of range({len(union)}) (the FP union size)")
    if len(union) <= max_fp:
        return union
    f = f_all[union]
    rank = np.lexsort((prio, -f.sum(axis=1)))  # union positions, best first: most models, then lowest priority
    kept = np.zeros(len(union), dtype=bool)
    counts = np.zeros(f.shape[1], dtype=np.int64)
    for _ in range(max_fp):
        open_models = np.flatnonzero((f & ~kept[:, None]).any(axis=0))
        m = min(open_models, key=lambda j: counts[j])  # first minimum = earliest model in model order
        best = rank[f[rank, m] & ~kept[rank]][0]
        kept[best] = True
        counts += f[best]
    return union[np.flatnonzero(kept)]


def _multiplicity(f: np.ndarray) -> dict[str, int]:
    """FP questions by the number of models they are an FP for: {"1": .., "2": .., ...}."""
    k = f.sum(axis=1)
    return {str(i): int((k == i).sum()) for i in range(1, f.shape[1] + 1)}


def build_rq2_manifest(model_rows: Mapping[str, pd.DataFrame | None], manifest: pd.DataFrame, n: int = RQ2_N,
                       max_fp: int = RQ2_MAX_FP, seed: int = SEED, *, models: Sequence[str] = RQ2_MODELS,
                       allow_missing_models: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """pope_rq2_300, shared by all models: the union of their FPs (at most max_fp) + an all-correct TP/TN fill.

    model_rows: model name -> its RQ1 rows (any conditions; only the original condition on the manifest keys
    is read), or None if it has none. manifest: pope_analysis_1500 (MANIFEST_COLUMNS). Returns (rows, info):
    rows has rq2_columns(models), see RULES[RQ2_NAME]; info has the coverage per model, per-model FP counts
    available / included, the fill quotas and candidate counts, and item_key counts.

    Raises MissingModelsError (naming the models) if any model lacks a valid original row for a manifest key,
    unless allow_missing_models (dry runs only): then models without rows are left out and the candidates are
    the keys every remaining model covers. Raises ValueError if a stratum has too few fill candidates.
    """
    models = tuple(models)
    if not models or len(set(models)) != len(models):
        raise ValueError(f"models must be distinct and non-empty, got {list(models)}")
    unknown = sorted(set(model_rows) - set(models))
    if unknown:
        raise ValueError(f"model_rows has models {unknown} not in {list(models)}")
    if n < 1 or max_fp < 0:
        raise ValueError(f"need n >= 1 and max_fp >= 0, got n={n}, max_fp={max_fp}")
    missing_cols = [c for c in MANIFEST_COLUMNS if c not in manifest.columns]
    if missing_cols:
        raise ValueError(f"manifest lacks column(s) {missing_cols}")
    man = manifest[list(MANIFEST_COLUMNS)].copy()
    man["question_id"] = man["question_id"].astype(str)
    man["row_index"] = man["row_index"].astype(np.int64)
    check_unique_keys(man, "manifest")
    man = _canonical(man)

    coverage: dict[str, dict[str, Any]] = {}
    for m in models:
        man[outcome_column(m)], coverage[m] = model_outcomes(model_rows.get(m), man)
    incomplete = [m for m in models if coverage[m]["status"] != "complete"]
    if incomplete and not allow_missing_models:
        raise MissingModelsError(incomplete, f"{RQ2_NAME} needs every model's {RQ2_CONDITION} rows for all "
                                 f"{len(man)} manifest keys; incomplete: "
                                 + "; ".join(coverage_message(m, coverage[m]) for m in incomplete))
    used = [m for m in models if coverage[m]["status"] != "missing"]
    if not used:
        raise MissingModelsError(list(models), f"{RQ2_NAME}: no model has a valid {RQ2_CONDITION} row")

    oc = man[[outcome_column(m) for m in used]].to_numpy(dtype=str)
    in_pool = (oc != "").all(axis=1)
    pool, o = man[in_pool].reset_index(drop=True), oc[in_pool]
    fp = o == "FP"
    union = np.flatnonzero(fp.any(axis=1))
    rng = np.random.default_rng(seed)
    priority = rng.permutation(len(union))
    fp_pos = select_fp_union(fp, min(max_fp, n), priority)

    n_fill = n - len(fp_pos)
    strata = [s for s in POPE_SPLITS if (pool["split"] == s).any()]
    if n_fill and not strata:
        raise ValueError(f"{RQ2_NAME}: no fill candidates")
    quotas = rq2_fill_quotas(n_fill, strata) if strata else {}
    splits = pool["split"].to_numpy(dtype=str)
    candidates = {"TP": (o == "TP").all(axis=1), "TN": (o == "TN").all(axis=1)}
    picks: dict[str, list[np.ndarray]] = {"TP": [], "TN": []}
    available: dict[str, dict[str, int]] = {}
    for split in strata:
        available[split] = {}
        for label, k in zip(("TP", "TN"), quotas[split], strict=True):
            cand = np.flatnonzero((splits == split) & candidates[label])
            available[split][label] = len(cand)
            if len(cand) < k:
                raise ValueError(f"{RQ2_NAME} [{split}]: need {k} {label} fill rows (correct for "
                                 f"{', '.join(used)}), have {len(cand)}")
            if k:
                picks[label].append(rng.choice(cand, k, replace=False))
    fill = {lab: np.sort(np.concatenate(p)) if p else np.array([], dtype=np.int64) for lab, p in picks.items()}
    order = np.concatenate([fp_pos, fill["TP"], fill["TN"]]).astype(np.int64)
    out = pool.iloc[order].copy()
    out[IS_FP_ANY] = fp.any(axis=1)[order].astype(np.int64)
    out = _finish(out, RQ2_NAME, rq2_columns(models))

    is_fp = out[IS_FP_ANY].to_numpy() == 1
    info: dict[str, Any] = {
        "models": list(models), "models_used": used, "models_missing": [m for m in models if m not in used],
        "models_partial": [m for m in used if coverage[m]["status"] == "partial"],
        "allow_missing_models": allow_missing_models, "condition": RQ2_CONDITION, "n": n, "max_fp": max_fp,
        "seed": seed, "coverage": coverage, "n_candidates": len(pool), "n_fp_union": len(union),
        "n_fp_included": len(fp_pos), "fp_truncated": len(fp_pos) < len(union),
        "fp_per_model": {m: {"available": int(fp[:, j].sum()), "included": int(fp[fp_pos, j].sum())}
                         for j, m in enumerate(used)},
        "fp_multiplicity": {"available": _multiplicity(fp[union]), "included": _multiplicity(fp[fp_pos])},
        "n_fill": n_fill, "fill_strata": strata,
        "fill_quotas": {s: {"TP": q[0], "TN": q[1]} for s, q in quotas.items()}, "fill_available": available,
        "outcomes_in_manifest": {m: {k: int(v) for k, v in out[outcome_column(m)].value_counts().sort_index().items()}
                                 for m in used},
        "n_rows": len(out), "n_item_keys": int(out["item_key"].nunique()),
        "n_item_keys_fp": int(out.loc[is_fp, "item_key"].nunique()),
        "n_item_keys_fill": int(out.loc[~is_fp, "item_key"].nunique()),
    }
    return out, info


# --------------------------------------------------------------------------- summaries and checks

def manifest_counts(df: pd.DataFrame) -> dict[str, Any]:
    """Row, answer, split, image and item_key counts for a manifest's meta.json."""
    yes = df["answer"] == "yes"
    by_split = {s: {"n": int((df["split"] == s).sum()), "yes": int(((df["split"] == s) & yes).sum()),
                    "no": int(((df["split"] == s) & ~yes).sum())} for s in POPE_SPLITS}
    return {"n_rows": len(df), "n_yes": int(yes.sum()), "n_no": int((~yes).sum()), "by_split": by_split,
            "n_images": int(df["image_id"].nunique()), "n_item_keys": int(df["item_key"].nunique()),
            "n_item_keys_yes": int(df.loc[yes, "item_key"].nunique())}


def rq4_exclusion_mask(full: pd.DataFrame, tune: pd.DataFrame) -> np.ndarray:
    """True for the rows of `full` that the final RQ4 POPE score excludes: item_key in `tune` (I4)."""
    return full["item_key"].isin(set(tune["item_key"])).to_numpy(dtype=bool)


def rq4_exclusion_counts(full: pd.DataFrame, tune: pd.DataFrame) -> dict[str, Any]:
    """The I4 exclusion of `full` by the item_keys of `tune` (RQ4_EXCLUSION_RULE), for pope_tune_500.meta.json."""
    mask = rq4_exclusion_mask(full, tune)
    by_split = {s: int((mask & (full["split"] == s).to_numpy()).sum()) for s in POPE_SPLITS}
    return {"rule": RQ4_EXCLUSION_RULE, "n_tune_item_keys": int(tune["item_key"].nunique()),
            "n_excluded_full_rows": int(mask.sum()), "n_remaining_full_rows": int((~mask).sum()),
            "excluded_by_split": by_split}


def partition_counts(part: pd.DataFrame) -> dict[str, int]:
    return {"n_images": len(part), "n_train": int((part["partition"] == "train").sum()),
            "n_test": int((part["partition"] == "test").sum())}


def smoke_sample_keys(smoke_csv: str | Path) -> list[tuple[str, str]]:
    """(split, question_id) in first-appearance order in a smoke-test results CSV (its sample order)."""
    seen: dict[tuple[str, str], None] = {}
    with Path(smoke_csv).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seen.setdefault((row["split"], str(row["question_id"])), None)
    return list(seen)


def compare_with_smoke(api: pd.DataFrame, smoke_csv: str | Path) -> dict[str, Any]:
    """Does api_500 equal the smoke-test sample (same (split, question_id) rows, same order)?"""
    smoke = smoke_sample_keys(smoke_csv)
    ours = list(zip(api["split"], api["question_id"].astype(str), strict=True))
    return {"smoke_csv": Path(smoke_csv).as_posix(), "n_smoke": len(smoke), "n_api": len(ours),
            "same_set": set(smoke) == set(ours), "same_order": smoke == ours}


# --------------------------------------------------------------------------- files

def manifest_csv_bytes(df: pd.DataFrame, columns: Sequence[str] | None = None) -> bytes:
    """Byte-deterministic CSV (header + rows, every value str(), "\\n" line ends, UTF-8)."""
    cols = list(columns) if columns is not None else list(df.columns)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(cols)
    for row in df[cols].itertuples(index=False, name=None):
        writer.writerow([str(v) for v in row])
    return buf.getvalue().encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_path(name_or_path: str | Path, manifest_dir: str | Path = MANIFEST_DIR) -> Path:
    """A manifest name ("pope_tune_500") resolves to manifest_dir/<name>.csv; a path is returned as is."""
    p = Path(name_or_path)
    if p.suffix == ".csv" or p.exists():
        return p
    return Path(manifest_dir) / f"{p.name}.csv"


def meta_path_for(csv_path: str | Path) -> Path:
    p = Path(csv_path)
    return p.with_name(f"{p.stem}.meta.json")


def manifest_sha256(name_or_path: str | Path, manifest_dir: str | Path = MANIFEST_DIR) -> str:
    return sha256_file(manifest_path(name_or_path, manifest_dir))


def load_manifest(name_or_path: str | Path, manifest_dir: str | Path = MANIFEST_DIR) -> pd.DataFrame:
    """Read a manifest CSV: every column as str, except row_index as int64; checks (split, question_id)."""
    path = manifest_path(name_or_path, manifest_dir)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if "row_index" in df.columns:
        df["row_index"] = df["row_index"].astype(np.int64)
    if set(KEY) <= set(df.columns):
        check_unique_keys(df, path.name)
    return df


def overwrite_status(path: str | Path, data: bytes) -> tuple[str, str | None, str]:
    """("new" | "same" | "differs", existing sha256 or None, new sha256) for writing `data` to `path`."""
    new = sha256_bytes(data)
    p = Path(path)
    if not p.exists():
        return "new", None, new
    old = sha256_file(p)
    return ("same" if old == new else "differs"), old, new


def write_bytes_atomic(path: str | Path, data: bytes) -> None:
    """Write via a temporary file + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
