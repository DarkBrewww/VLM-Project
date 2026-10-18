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
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmhall.io import PROJECT_ROOT, sha256_file

MANIFEST_DIR = PROJECT_ROOT / "manifests"

BENCHMARK = "pope"
POPE_SPLITS: tuple[str, ...] = ("adversarial", "popular", "random")
POPE_SOURCE_COLUMNS: tuple[str, ...] = ("question_id", "question", "answer", "image_source", "category")
MANIFEST_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "image_id", "question", "answer",
                                     "item_key", "row_index")
PARTITION_COLUMNS: tuple[str, ...] = ("image_id", "partition")
RQ2_COLUMNS: tuple[str, ...] = (*MANIFEST_COLUMNS, "outcome")
KEY: tuple[str, str] = ("split", "question_id")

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
    RQ2_NAME: "every FP (gt no, pred yes) up to max_fp (a seeded sample if there are more), the remaining "
              "n - n_fp rows split between TP and TN (TP gets the odd row), each a seeded sample without "
              "replacement; one rng = numpy.random.default_rng(seed) drawing FP, TP, TN in that order from "
              "rows ordered by split then row_index; output FP rows, then TP, then TN (each in split, "
              "row_index order) with an outcome column",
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
    k = len(splits)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    yes = [s // 2 for s in sizes]
    extra = n // 2 - sum(yes)
    for i, s in enumerate(sizes):
        if extra > 0 and s % 2:
            yes[i] += 1
            extra -= 1
    return {sp: (y, s - y) for sp, s, y in zip(splits, sizes, yes, strict=True)}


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


def build_rq2_manifest(results_df: pd.DataFrame, n: int = RQ2_N, max_fp: int = RQ2_MAX_FP, seed: int = SEED,
                       *, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """pope_rq2_300 from one model's POPE results (one condition): every FP up to max_fp, the rest TP / TN.

    results_df needs split, question_id, pred_answer and the ground truth as `answer` or `gt_answer`. The
    manifest columns come from `manifest` (joined on split, question_id) or, if None, from results_df.
    Returns MANIFEST_COLUMNS + outcome (FP, TP or TN); see RULES[RQ2_NAME].
    """
    if n < 1 or max_fp < 0:
        raise ValueError(f"need n >= 1 and max_fp >= 0, got n={n}, max_fp={max_fp}")
    res = results_df.copy()
    if "condition" in res.columns and res["condition"].nunique() > 1:
        raise ValueError(f"results_df has conditions {sorted(res['condition'].unique())}; filter to one first")
    gt_col = "answer" if "answer" in res.columns else "gt_answer"
    missing = [c for c in (*KEY, "pred_answer", gt_col) if c not in res.columns]
    if missing:
        raise ValueError(f"results_df is missing columns {missing}")
    res["question_id"] = res["question_id"].astype(str)
    check_unique_keys(res, "results_df")
    if manifest is not None:
        man = manifest.copy()
        man["question_id"] = man["question_id"].astype(str)
        merged = res[[*KEY, "pred_answer", gt_col]].rename(columns={gt_col: "_gt"}).merge(
            man[list(MANIFEST_COLUMNS)], on=list(KEY), how="left", validate="one_to_one")
        if merged["row_index"].isna().any():
            raise ValueError(f"{int(merged['row_index'].isna().sum())} result rows are not in the manifest")
        if (merged["_gt"].map(normalize_answer) != merged["answer"]).any():
            raise ValueError("results_df ground truth disagrees with the manifest answers")
        res = merged
    else:
        missing = [c for c in MANIFEST_COLUMNS if c not in res.columns]
        if missing:
            raise ValueError(f"results_df is missing manifest columns {missing}; pass manifest=")
    res["row_index"] = res["row_index"].astype(np.int64)
    res = _canonical(res)
    res["outcome"] = outcome_labels(res["answer"], res["pred_answer"])
    rng = np.random.default_rng(seed)
    fp = np.flatnonzero(res["outcome"].to_numpy() == "FP")
    n_fp = min(len(fp), max_fp, n)
    rest = n - n_fp
    quotas = {"FP": n_fp, "TP": rest - rest // 2, "TN": rest // 2}
    picks = []
    for label, k in quotas.items():
        pos = np.flatnonzero(res["outcome"].to_numpy() == label)
        if len(pos) < k:
            raise ValueError(f"{RQ2_NAME}: need {k} {label} rows, results have {len(pos)}")
        picks.append(np.sort(rng.choice(pos, k, replace=False)))
    return _finish(res.iloc[np.concatenate(picks)], RQ2_NAME, RQ2_COLUMNS)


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
