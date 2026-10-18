"""vlmhall.manifests, scripts/build_manifests.py and scripts/build_rq2_manifest.py on in-memory POPE fixtures
(SPEC H3, H3a, I3, I4, R2.4)."""

from __future__ import annotations

import ast
import csv
import importlib.util
import inspect
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pytest

from tests.fixtures.fake_pope import make_fake_pope
from vlmhall import manifests as M
from vlmhall.data import pope
from vlmhall.io import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE = PROJECT_ROOT / "smoke_test" / "smoke_test.py"
N_IMAGES = 8  # fixture: 8 images x 3 splits x 6 questions = 144 rows, 48 per split (24 yes / 24 no)
N_ANALYSIS = 30  # 10 per split
N_TUNE = 14  # quotas 5/5/4 per split
MANIFEST_NAMES = [M.FULL_NAME, M.ANALYSIS_NAME, M.TUNE_NAME, M.API_NAME]


@pytest.fixture(scope="module")
def fake_ds() -> datasets.Dataset:
    return make_fake_pope(N_IMAGES)


@pytest.fixture(scope="module")
def src(fake_ds: datasets.Dataset) -> pd.DataFrame:
    return M.source_table(fake_ds)


@pytest.fixture(scope="module")
def built(src: pd.DataFrame) -> dict[str, pd.DataFrame]:
    full = M.build_full(src, n=len(src))
    analysis = M.build_analysis(src, n=N_ANALYSIS, seed=0)
    return {M.FULL_NAME: full, M.ANALYSIS_NAME: analysis, M.TUNE_NAME: M.build_tune(full, analysis, n=N_TUNE),
            M.API_NAME: M.build_api(analysis, n=N_ANALYSIS // 3)}


def keys(df: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(df["split"], df["question_id"], strict=True))


# --------------------------------------------------------------------------- smoke_test.load_pope, parsed

def smoke_load_pope(ds: datasets.Dataset, calls: list) -> object:
    """smoke_test.load_pope compiled from the smoke_test.py source (no import), reading `ds` instead of the hub."""
    tree = ast.parse(SMOKE.read_text(encoding="utf-8"))

    def wanted(node: ast.stmt) -> bool:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            return True
        if isinstance(node, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id in {"DATASET_ID", "DATASET_SPLIT"} for t in node.targets)
        return isinstance(node, ast.FunctionDef) and node.name == "load_pope"

    body = [node for node in tree.body if wanted(node)]
    assert [type(b).__name__ for b in body].count("FunctionDef") == 1

    def fake_load_dataset(dataset_id: str, split: str) -> datasets.Dataset:
        calls.append((dataset_id, split))
        return ds

    ns: dict = {"np": np, "datasets": datasets, "load_dataset": fake_load_dataset,
                "log": logging.getLogger("smoke_reimpl")}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SMOKE), "exec"), ns)
    return ns["load_pope"]


@pytest.mark.parametrize("per_split,seed", [(10, 0), (16, 0), (7, 3)])
def test_analysis_reproduces_smoke_load_pope_exactly(fake_ds: datasets.Dataset, src: pd.DataFrame,
                                                     per_split: int, seed: int) -> None:
    calls: list = []
    load_pope = smoke_load_pope(fake_ds, calls)
    analysis = M.build_analysis(src, n=3 * per_split, seed=seed)
    for split in M.POPE_SPLITS:
        sample = load_pope(split, n=per_split, seed=seed)
        ours = analysis[analysis["split"] == split]
        assert ours["question_id"].tolist() == [str(q) for q in sample["question_id"]]
        assert ours["image_id"].tolist() == list(sample["image_source"])
        assert ours["question"].tolist() == list(sample["question"])
        # row_index points at the same dataset rows the smoke sampler picked
        assert [fake_ds[int(i)]["id"] for i in ours["row_index"]] == list(sample["id"])
    assert set(calls) == {(pope.DATASET_ID, pope.DATASET_SPLIT)}


def test_api_is_the_adversarial_smoke_sample(fake_ds: datasets.Dataset, built: dict) -> None:
    sample = smoke_load_pope(fake_ds, [])("adversarial", n=N_ANALYSIS // 3, seed=0)
    api = built[M.API_NAME]
    assert api["question_id"].tolist() == [str(q) for q in sample["question_id"]]
    assert (api["split"] == "adversarial").all()
    analysis = built[M.ANALYSIS_NAME]
    pd.testing.assert_frame_equal(api, analysis[analysis["split"] == "adversarial"].reset_index(drop=True))
    with pytest.raises(ValueError, match="expected 11"):
        M.build_api(analysis, n=11)


def test_compare_with_smoke_csv(tmp_path: Path, built: dict) -> None:
    api = built[M.API_NAME]
    smoke = tmp_path / "smoke.csv"

    def write(order: list[tuple[str, str]]) -> None:
        with smoke.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["question_id", "image_id", "split", "condition"])
            for s, q in order:  # both conditions per question, as the smoke run writes them
                w.writerows([[q, "img", s, "with_image"], [q, "img", s, "no_image"]])

    write(keys(api))
    assert M.compare_with_smoke(api, smoke) | {"smoke_csv": None} == {
        "smoke_csv": None, "n_smoke": len(api), "n_api": len(api), "same_set": True, "same_order": True}
    write(keys(api)[::-1])
    got = M.compare_with_smoke(api, smoke)
    assert got["same_set"] and not got["same_order"]


# --------------------------------------------------------------------------- source table and full

def test_source_table_schema_and_item_keys(fake_ds: datasets.Dataset, src: pd.DataFrame) -> None:
    assert list(src.columns) == list(M.MANIFEST_COLUMNS)
    assert len(src) == 3 * 6 * N_IMAGES
    assert src["row_index"].tolist() == list(range(len(fake_ds)))
    assert set(src["answer"]) == {"yes", "no"} and (src["benchmark"] == "pope").all()
    assert src["item_key"].iloc[0] == f"{src['image_id'].iloc[0]}|{src['question'].iloc[0].lower()}"
    # the 3 yes questions per image are shared across splits, so their item_keys are; the no questions are not
    yes_keys = {s: set(src.loc[(src["split"] == s) & (src["answer"] == "yes"), "item_key"]) for s in M.POPE_SPLITS}
    no_keys = {s: set(src.loc[(src["split"] == s) & (src["answer"] == "no"), "item_key"]) for s in M.POPE_SPLITS}
    assert yes_keys["adversarial"] == yes_keys["popular"] == yes_keys["random"]
    assert len(yes_keys["random"]) == 3 * N_IMAGES
    assert not (no_keys["adversarial"] & no_keys["popular"]) and not (no_keys["popular"] & no_keys["random"])
    assert src.duplicated("question_id").any()  # IDs repeat across splits ...
    assert not src.duplicated(["split", "question_id"]).any()  # ... never within one


def test_normalize_question_and_answer() -> None:
    assert M.normalize_question("  Is there a  Car in\tthe image? ") == "is there a car in the image?"
    assert M.make_item_key("COCO_1", "Is there a CAR?") == "COCO_1|is there a car?"
    assert M.normalize_answer(" Yes ") == "yes"


def test_source_table_rejects_schema_changes(fake_ds: datasets.Dataset) -> None:
    with pytest.raises(RuntimeError, match="missing columns.*category"):
        M.source_table(fake_ds.remove_columns("category"))
    bad = fake_ds.map(lambda r, i: {"answer": "maybe" if i == 0 else r["answer"]}, with_indices=True)
    with pytest.raises(RuntimeError, match="unexpected answers"):
        M.source_table(bad)
    dup = fake_ds.map(lambda r: {"question_id": "1"})
    with pytest.raises(ValueError, match="share a"):
        M.source_table(dup)


def test_full_orders_splits_then_dataset_order(src: pd.DataFrame, built: dict) -> None:
    full = built[M.FULL_NAME]
    assert len(full) == len(src)
    assert full["split"].drop_duplicates().tolist() == list(M.POPE_SPLITS)
    for split in M.POPE_SPLITS:
        rows = full.loc[full["split"] == split, "row_index"].tolist()
        assert rows == sorted(rows)  # dataset order (the fixture's question_ids are not in that order)
    assert full["question_id"].tolist()[:20] != sorted(full["question_id"].tolist()[:20], key=int)
    with pytest.raises(ValueError, match="expected 9000"):
        M.build_full(src)


# --------------------------------------------------------------------------- analysis, tune, partition

def test_analysis_balanced_per_split(built: dict, src: pd.DataFrame) -> None:
    analysis = built[M.ANALYSIS_NAME]
    assert len(analysis) == N_ANALYSIS
    for split in M.POPE_SPLITS:
        part = analysis[analysis["split"] == split]
        assert len(part) == N_ANALYSIS // 3 and (part["answer"] == "yes").sum() == (N_ANALYSIS // 3) // 2
    assert analysis["split"].drop_duplicates().tolist() == list(M.POPE_SPLITS)
    odd = M.build_analysis(src, n=21, seed=0)  # 7 per split: 3 yes, 4 no (smoke: n//2 yes)
    assert odd.groupby("split")["answer"].apply(lambda a: (a == "yes").sum()).tolist() == [3, 3, 3]
    pd.testing.assert_frame_equal(M.build_analysis(src, n=N_ANALYSIS, seed=0), analysis)
    assert not M.build_analysis(src, n=N_ANALYSIS, seed=1).equals(analysis)
    with pytest.raises(ValueError, match="not divisible"):
        M.build_analysis(src, n=31)
    with pytest.raises(ValueError, match="need 25 yes"):
        M.build_analysis(src, n=150)


def test_tune_quotas_production_and_scaled() -> None:
    assert M.tune_quotas(500) == {"adversarial": (84, 83), "popular": (83, 84), "random": (83, 83)}
    for n in range(1, 60):
        q = M.tune_quotas(n)
        sizes = [y + k for y, k in q.values()]
        assert sum(sizes) == n and max(sizes) - min(sizes) <= 1
        assert sum(y for y, _ in q.values()) == n // 2


def test_tune_disjoint_balanced_stratified(built: dict) -> None:
    full, analysis, tune = built[M.FULL_NAME], built[M.ANALYSIS_NAME], built[M.TUNE_NAME]
    assert len(tune) == N_TUNE
    assert not set(keys(tune)) & set(keys(analysis))
    assert set(keys(tune)) <= set(keys(full))
    assert (tune["answer"] == "yes").sum() == N_TUNE // 2
    for split, (n_yes, n_no) in M.tune_quotas(N_TUNE).items():
        part = tune[tune["split"] == split]
        assert ((part["answer"] == "yes").sum(), (part["answer"] == "no").sum()) == (n_yes, n_no)
    assert tune["split"].drop_duplicates().tolist() == list(M.POPE_SPLITS)
    pd.testing.assert_frame_equal(M.build_tune(full, analysis, n=N_TUNE, seed=0), tune)
    with pytest.raises(ValueError, match="outside the analysis"):
        M.build_tune(full, analysis, n=120)


def test_rq4_exclusion_by_item_key_not_only_key(built: dict) -> None:
    full, tune = built[M.FULL_NAME], built[M.TUNE_NAME]
    mask = M.rq4_exclusion_mask(full, tune)
    assert mask.dtype == bool and len(mask) == len(full)
    excluded = full[mask]
    assert set(keys(tune)) <= set(keys(excluded))  # every tune row itself ...
    assert set(excluded["item_key"]) == set(tune["item_key"])  # ... and exactly the rows sharing its item_keys
    # a tuned yes question is shared by all 3 splits, so its rows in the other splits are excluded too
    yes_key = tune.loc[tune["answer"] == "yes", "item_key"].iloc[0]
    assert sorted(excluded.loc[excluded["item_key"] == yes_key, "split"]) == sorted(M.POPE_SPLITS)
    assert mask.sum() > len(tune)
    c = M.rq4_exclusion_counts(full, tune)
    assert c["n_excluded_full_rows"] == int(mask.sum()) and c["n_remaining_full_rows"] == len(full) - int(mask.sum())
    assert c["n_tune_item_keys"] == tune["item_key"].nunique() and sum(c["excluded_by_split"].values()) == mask.sum()
    assert c["rule"] == M.RQ4_EXCLUSION_RULE
    # by hand on a 4-row table: tune holds one row; the other row with its item_key is excluded, the rest are not
    tiny = pd.DataFrame({"split": ["adversarial", "popular", "random", "random"], "question_id": ["1", "1", "1", "2"],
                         "item_key": ["a|q", "a|q", "b|q", "a|r"]})
    assert M.rq4_exclusion_mask(tiny, tiny.iloc[[1]]).tolist() == [True, True, False, False]


def test_partition_every_image_once_half_half(src: pd.DataFrame) -> None:
    part = M.build_h3a_partition(src, seed=0)
    assert list(part.columns) == list(M.PARTITION_COLUMNS)
    assert sorted(part["image_id"]) == sorted(set(src["image_id"])) and part["image_id"].is_unique
    assert part["image_id"].tolist() == sorted(part["image_id"])
    assert M.partition_counts(part) == {"n_images": N_IMAGES, "n_train": N_IMAGES // 2, "n_test": N_IMAGES // 2}
    pd.testing.assert_frame_equal(M.build_h3a_partition(src.iloc[::-1], seed=0), part)  # order-independent
    assert not M.build_h3a_partition(src, seed=1).equals(part)


@pytest.mark.parametrize("name", MANIFEST_NAMES)
def test_split_question_id_unique_in_every_manifest(built: dict, name: str) -> None:
    df = built[name]
    assert list(df.columns) == list(M.MANIFEST_COLUMNS)
    assert not df.duplicated(["split", "question_id"]).any()


def test_production_defaults_on_full_size_fixture() -> None:
    for fn, n in [(M.build_full, 9000), (M.build_analysis, 1500), (M.build_tune, 500), (M.build_api, 500)]:
        assert inspect.signature(fn).parameters["n"].default == n
    assert inspect.signature(M.build_rq2_manifest).parameters["n"].default == 300
    big = M.source_table(make_fake_pope(500, with_images=False))  # 500 images x 18 = 9000 rows, as POPE
    full = M.build_full(big)
    analysis = M.build_analysis(big)
    tune = M.build_tune(full, analysis)
    api = M.build_api(analysis)
    part = M.build_h3a_partition(full)
    assert (len(full), len(analysis), len(tune), len(api)) == (9000, 1500, 500, 500)
    counts = M.manifest_counts(analysis)
    assert all(v == {"n": 500, "yes": 250, "no": 250} for v in counts["by_split"].values())
    tc = M.manifest_counts(tune)
    assert [tc["by_split"][s]["n"] for s in M.POPE_SPLITS] == [167, 167, 166] and tc["n_yes"] == 250
    assert not set(keys(tune)) & set(keys(analysis))
    assert M.partition_counts(part) == {"n_images": 500, "n_train": 250, "n_test": 250}


# --------------------------------------------------------------------------- rq2 builder (shared by all models)

MODEL_IDS = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf",
             "llava": "llava-hf/llava-1.5-7b-hf"}


def fake_rows(man: pd.DataFrame, model: str, fp: Sequence[tuple[str, str]] = (),
              fn: Sequence[tuple[str, str]] = ()) -> pd.DataFrame:
    """RQ1-style rows on `man`: original predicts gt except FP keys (no -> yes) and FN keys (yes -> no); every
    no_image row predicts the opposite, so outcomes must come from the original condition."""
    fp_set, fn_set = set(fp), set(fn)
    gt = man["answer"].astype(str).to_numpy()
    k = keys(man)
    assert all(g == "no" for g, key in zip(gt, k, strict=True) if key in fp_set)
    assert all(g == "yes" for g, key in zip(gt, k, strict=True) if key in fn_set)
    flip = fp_set | fn_set
    pred = np.array([("no" if g == "yes" else "yes") if key in flip else g for g, key in zip(gt, k, strict=True)])

    def frame(condition: str, p: np.ndarray) -> pd.DataFrame:
        yes_logit = np.where(p == "yes", 2.0, 1.0)
        return pd.DataFrame({"benchmark": "pope", "split": man["split"].to_numpy(),
                             "question_id": man["question_id"].astype(str).to_numpy(), "condition": condition,
                             "gt_answer": gt, "pred_answer": p, "yes_logit": yes_logit, "no_logit": 3.0 - yes_logit,
                             "p_yes": np.where(p == "yes", 0.73, 0.27), "model": MODEL_IDS[model]})

    return pd.concat([frame("original", pred), frame("no_image", np.where(pred == "yes", "no", "yes"))],
                     ignore_index=True)


def shuffled_keys(man: pd.DataFrame, answer: str, seed: int = 7) -> list[tuple[str, str]]:
    ks = [key for key, a in zip(keys(man), man["answer"], strict=True) if a == answer]
    return [ks[i] for i in np.random.default_rng(seed).permutation(len(ks))]


@pytest.fixture(scope="module")
def rq2_man(built: dict) -> pd.DataFrame:
    return built[M.FULL_NAME]  # 144 rows: 48 per split, 24 yes / 24 no each


def small_union(man: pd.DataFrame) -> tuple[dict, dict, dict]:
    """8 FP questions in the union (2 shared by two models), 4 FN questions."""
    no, yes = shuffled_keys(man, "no"), shuffled_keys(man, "yes")
    fps = {"qwen": no[0:3], "internvl": no[2:6], "llava": no[5:8]}
    fns = {"qwen": yes[0:2], "internvl": yes[1:3], "llava": yes[10:11]}
    return {m: fake_rows(man, m, fps[m], fns[m]) for m in M.RQ2_MODELS}, fps, fns


def in_canonical_order(df: pd.DataFrame) -> bool:
    order = list(zip(df["split"].map(M.POPE_SPLITS.index), df["row_index"], strict=True))
    return order == sorted(order)


def test_rq2_keeps_a_small_fp_union_whole_then_fills_all_correct(rq2_man: pd.DataFrame) -> None:
    rows, fps, fns = small_union(rq2_man)
    out, info = M.build_rq2_manifest(rows, rq2_man, n=40, max_fp=10, seed=0)
    assert list(out.columns) == list(M.RQ2_COLUMNS) and len(out) == 40
    assert not out.duplicated(["split", "question_id"]).any()
    union = set().union(*map(set, fps.values()))
    assert len(union) == 8 and info["n_fp_union"] == info["n_fp_included"] == 8 and not info["fp_truncated"]
    assert out[M.IS_FP_ANY].tolist() == [1] * 8 + [0] * 32  # FP rows first
    fp_rows, fill = out[out[M.IS_FP_ANY] == 1], out[out[M.IS_FP_ANY] == 0]
    assert set(keys(fp_rows)) == union and (fp_rows["answer"] == "no").all()
    assert info["fp_multiplicity"]["available"] == {"1": 6, "2": 2, "3": 0}
    for m in M.RQ2_MODELS:
        col = out[M.outcome_column(m)]
        assert set(keys(out[col == "FP"])) == set(fps[m])
        assert info["fp_per_model"][m] == {"available": len(fps[m]), "included": len(fps[m])}
        assert (fill[M.outcome_column(m)] == np.where(fill["answer"] == "yes", "TP", "TN")).all()  # all correct
    assert not set(keys(fill)) & set().union(*map(set, fns.values()))
    quotas = M.rq2_fill_quotas(32)
    for split, (k_tp, k_tn) in quotas.items():
        part = fill[fill["split"] == split]
        assert ((part["answer"] == "yes").sum(), (part["answer"] == "no").sum()) == (k_tp, k_tn)
    assert info["fill_quotas"] == {s: {"TP": a, "TN": b} for s, (a, b) in quotas.items()}
    tp, tn = fill[fill["answer"] == "yes"], fill[fill["answer"] == "no"]
    assert fill["answer"].tolist() == ["yes"] * len(tp) + ["no"] * len(tn)  # fill TP, then fill TN
    assert all(in_canonical_order(part) for part in (fp_rows, tp, tn))
    merged = out.merge(rq2_man, on=["split", "question_id"], suffixes=("", "_man"))  # columns from the manifest
    for c in ("image_id", "question", "answer", "item_key", "row_index"):
        assert (merged[c] == merged[f"{c}_man"]).all()


def test_rq2_deterministic_and_independent_of_input_order(rq2_man: pd.DataFrame) -> None:
    rows, _, _ = small_union(rq2_man)
    out, info = M.build_rq2_manifest(rows, rq2_man, n=40, max_fp=10, seed=0)
    perm = {m: np.random.default_rng(3).permutation(len(r)) for m, r in rows.items()}
    shuffled = {m: rows[m].iloc[perm[m]] for m in reversed(M.RQ2_MODELS)}
    again, info2 = M.build_rq2_manifest(shuffled, rq2_man.iloc[::-1], n=40, max_fp=10, seed=0)
    pd.testing.assert_frame_equal(again, out)
    assert info2 == info
    other, _ = M.build_rq2_manifest(rows, rq2_man, n=40, max_fp=10, seed=1)
    assert not other.equals(out)  # another seed draws another fill ...
    assert other[M.IS_FP_ANY].tolist() == out[M.IS_FP_ANY].tolist()  # ... the small union is kept whole either way
    assert set(keys(other[other[M.IS_FP_ANY] == 1])) == set(keys(out[out[M.IS_FP_ANY] == 1]))


def test_rq2_truncates_the_union_by_water_filling_over_models(rq2_man: pd.DataFrame) -> None:
    no = shuffled_keys(rq2_man, "no")
    shared = no[0:3]
    fps = {"qwen": no[3:5], "internvl": no[5:13] + shared, "llava": no[13:25] + shared}
    rows = {m: fake_rows(rq2_man, m, fps[m]) for m in M.RQ2_MODELS}
    out, info = M.build_rq2_manifest(rows, rq2_man, n=40, max_fp=10, seed=0)
    assert info["n_fp_union"] == 25 and info["n_fp_included"] == 10 and info["fp_truncated"]
    kept = set(keys(out[out[M.IS_FP_ANY] == 1]))
    assert len(kept) == 10 and set(shared) <= kept and set(fps["qwen"]) <= kept
    # by hand: qwen (fewest) keeps both of its 2; the 3 shared FPs go first; then internvl / llava alternate
    want = {"qwen": 2, "internvl": 6, "llava": 5}
    assert {m: c["included"] for m, c in info["fp_per_model"].items()} == want
    assert {m: c["available"] for m, c in info["fp_per_model"].items()} == {"qwen": 2, "internvl": 11, "llava": 15}
    assert info["fp_multiplicity"] == {"available": {"1": 22, "2": 3, "3": 0}, "included": {"1": 7, "2": 3, "3": 0}}
    for m in M.RQ2_MODELS:
        assert int((out[M.outcome_column(m)] == "FP").sum()) == want[m]
    assert len(out) == 40 and int((out[M.IS_FP_ANY] == 0).sum()) == 30
    _, info1 = M.build_rq2_manifest(rows, rq2_man, n=40, max_fp=10, seed=1)
    assert {m: c["included"] for m, c in info1["fp_per_model"].items()} == want  # the seed breaks ties only
    only_fp, info5 = M.build_rq2_manifest(rows, rq2_man, n=5, max_fp=10, seed=0)  # n below the cap: no fill
    assert len(only_fp) == 5 and (only_fp[M.IS_FP_ANY] == 1).all() and info5["n_fill"] == 0


def test_select_fp_union_by_hand() -> None:
    fp = np.array([[1, 0], [1, 1], [0, 1], [0, 1], [0, 0]], dtype=bool)  # union = rows 0..3; row 1 is shared
    prio = np.arange(4)
    assert M.select_fp_union(fp, 4, prio).tolist() == [0, 1, 2, 3]  # the union fits: kept whole
    assert M.select_fp_union(fp, 9, prio).tolist() == [0, 1, 2, 3]
    assert M.select_fp_union(fp, 0, prio).tolist() == []
    # model 0 starts (model order), takes the shared row 1 (FP for 2 models); counts 1/1, model 0 again: row 0
    assert M.select_fp_union(fp, 1, prio).tolist() == [1]
    assert M.select_fp_union(fp, 2, prio).tolist() == [0, 1]
    # then model 1 (1 < 2) takes the lower-priority of its rows 2, 3
    assert M.select_fp_union(fp, 3, prio).tolist() == [0, 1, 2]
    assert M.select_fp_union(fp, 3, prio[::-1]).tolist() == [0, 1, 3]
    # a model whose FPs are all kept drops out: model 0 has only 1 FP, model 1 gets the rest
    fp2 = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=bool)
    assert M.select_fp_union(fp2, 3, np.array([3, 2, 1, 0])).tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="permutation"):
        M.select_fp_union(fp, 2, np.array([0, 0, 1, 2]))
    with pytest.raises(ValueError, match="2-D"):
        M.select_fp_union(fp[:, 0], 2, prio)


def test_rq2_fill_quotas() -> None:
    assert M.rq2_fill_quotas(200) == {"adversarial": (34, 33), "popular": (33, 34), "random": (33, 33)}
    assert M.rq2_fill_quotas(5, ["adversarial"]) == {"adversarial": (3, 2)}
    assert M.rq2_fill_quotas(0) == {s: (0, 0) for s in M.POPE_SPLITS}
    for n in range(0, 60):
        q = M.rq2_fill_quotas(n)
        sizes = [a + b for a, b in q.values()]
        assert sum(sizes) == n and max(sizes) - min(sizes) <= 1
        assert sum(a for a, _ in q.values()) == n - n // 2
        assert all(abs(a - b) <= 1 for a, b in q.values())
    assert M.tune_quotas(500) == {"adversarial": (84, 83), "popular": (83, 84), "random": (83, 83)}  # unchanged


def test_rq2_refuses_incomplete_models_and_names_them(rq2_man: pd.DataFrame) -> None:
    rows, _, _ = small_union(rq2_man)

    def build(r: dict) -> tuple[pd.DataFrame, dict]:
        return M.build_rq2_manifest(r, rq2_man, n=40, max_fp=10)

    with pytest.raises(M.MissingModelsError, match="internvl: no original rows") as e:
        build({**rows, "internvl": None})
    assert e.value.models == ["internvl"]
    llava = rows["llava"]
    no_random = llava[~((llava["condition"] == "original") & (llava["split"] == "random"))]
    with pytest.raises(M.MissingModelsError, match=r"llava: 96 of 144 manifest keys .*48 missing") as e:
        build({**rows, "llava": no_random})
    assert e.value.models == ["llava"]
    qwen = rows["qwen"].copy()  # rows 0 and 1 are original-condition rows
    qwen.loc[0, "p_yes"] = float("nan")
    qwen.loc[1, "pred_answer"] = "maybe"
    with pytest.raises(M.MissingModelsError, match=r"qwen: 142 of 144 .*2 invalid"):
        build({**rows, "qwen": qwen})
    with pytest.raises(M.MissingModelsError) as e:
        build({"qwen": rows["qwen"]})
    assert e.value.models == ["internvl", "llava"]


def test_rq2_allow_missing_models_builds_from_what_exists(rq2_man: pd.DataFrame) -> None:
    rows, fps, _ = small_union(rq2_man)
    llava = rows["llava"][rows["llava"]["split"] != "random"]
    out, info = M.build_rq2_manifest({"qwen": rows["qwen"], "llava": llava}, rq2_man, n=40, max_fp=10,
                                     allow_missing_models=True)
    assert info["models_used"] == ["qwen", "llava"] and info["models_missing"] == ["internvl"]
    assert info["models_partial"] == ["llava"] and info["coverage"]["llava"]["n_valid"] == 96
    assert list(out.columns) == list(M.RQ2_COLUMNS) and (out["outcome_internvl"] == "").all()
    assert info["n_candidates"] == 96 and info["fill_strata"] == ["adversarial", "popular"]
    assert set(out["split"]) <= {"adversarial", "popular"} and len(out) == 40
    want = {k for k in set(fps["qwen"]) | set(fps["llava"]) if k[0] != "random"}
    assert set(keys(out[out[M.IS_FP_ANY] == 1])) == want
    with pytest.raises(M.MissingModelsError, match="no model"):
        M.build_rq2_manifest({}, rq2_man, n=40, allow_missing_models=True)


def test_rq2_input_errors(rq2_man: pd.DataFrame) -> None:
    rows, _, _ = small_union(rq2_man)

    def build(r: dict, n: int = 40) -> tuple[pd.DataFrame, dict]:
        return M.build_rq2_manifest(r, rq2_man, n=n, max_fp=10)

    q = rows["qwen"]
    with pytest.raises(ValueError, match="gt_answer != the manifest"):
        build({**rows, "qwen": q.assign(gt_answer=np.where(q["gt_answer"] == "yes", "no", "yes"))})
    with pytest.raises(ValueError, match="repeat a"):
        build({**rows, "qwen": pd.concat([q, q.head(1)])})
    two = q.copy()
    two.loc[0, "model"] = "other/model"
    with pytest.raises(ValueError, match="more than one model"):
        build({**rows, "qwen": two})
    with pytest.raises(ValueError, match="lack column"):
        build({**rows, "qwen": q.drop(columns="pred_answer")})
    with pytest.raises(ValueError, match="not in"):
        build({**rows, "gpt": q})
    with pytest.raises(ValueError, match=r"need \d+ T[PN] fill rows"):  # 132 all-correct questions < 136
        build(rows, n=144)


def test_rq2_counts_questions_by_split_and_question_id(rq2_man: pd.DataFrame) -> None:
    rows, _, _ = small_union(rq2_man)
    out, info = M.build_rq2_manifest(rows, rq2_man, n=80, max_fp=10)  # 36 fill TP > 24 distinct yes item_keys
    assert not out.duplicated(["split", "question_id"]).any()
    tp = out[(out[M.IS_FP_ANY] == 0) & (out["answer"] == "yes")]
    assert len(tp) == 36 and tp["item_key"].nunique() < len(tp)  # a yes question drawn in several splits
    assert info["n_item_keys"] == out["item_key"].nunique() < len(out)
    assert info["n_item_keys_fill"] == out.loc[out[M.IS_FP_ANY] == 0, "item_key"].nunique()
    assert info["n_item_keys_fp"] == out.loc[out[M.IS_FP_ANY] == 1, "item_key"].nunique()


@pytest.fixture(scope="module")
def big() -> dict:
    """Production-size fixture: pope_full_9000 / pope_analysis_1500 analogues and 3 models' rows (qwen on full)."""
    src = M.source_table(make_fake_pope(500, with_images=False))
    full, analysis = M.build_full(src), M.build_analysis(src)
    rng = np.random.default_rng(11)
    no, yes = shuffled_keys(analysis, "no"), shuffled_keys(analysis, "yes")
    in_analysis = set(keys(analysis))
    outside_no = [k for k, a in zip(keys(full), full["answer"], strict=True) if a == "no" and k not in in_analysis]
    rows = {}
    for m, n_fp in zip(M.RQ2_MODELS, (40, 55, 70), strict=True):
        fp = [no[i] for i in rng.choice(len(no), n_fp, replace=False)]
        fn = [yes[i] for i in rng.choice(len(yes), 60, replace=False)]
        if m == "qwen":  # qwen runs pope_full_9000: its FPs outside pope_analysis_1500 must be ignored
            extra = [outside_no[i] for i in rng.choice(len(outside_no), 20, replace=False)]
            rows[m] = fake_rows(full, m, fp + extra, fn)
        else:
            rows[m] = fake_rows(analysis, m, fp, fn)
    return {"full": full, "analysis": analysis, "rows": rows}


def test_rq2_production_size(big: dict) -> None:
    analysis, rows = big["analysis"], big["rows"]
    out, info = M.build_rq2_manifest(rows, analysis)
    assert len(out) == 300 and info["n_fp_included"] == 100 and info["fp_truncated"]
    assert set(keys(out)) <= set(keys(analysis)) and info["coverage"]["qwen"]["n_rows_outside"] == 7500
    assert info["fill_quotas"] == {"adversarial": {"TP": 34, "TN": 33}, "popular": {"TP": 33, "TN": 34},
                                   "random": {"TP": 33, "TN": 33}}
    fill = out[out[M.IS_FP_ANY] == 0]
    assert ((fill["answer"] == "yes").sum(), (fill["answer"] == "no").sum()) == (100, 100)
    c = {m: info["fp_per_model"][m] for m in M.RQ2_MODELS}
    assert [c[m]["available"] for m in M.RQ2_MODELS] == [40, 55, 70]
    # water-filling guarantee: each model keeps at least min(its FPs, max_fp // n_models)
    assert all(v["included"] >= min(v["available"], 100 // 3) for v in c.values())
    pd.testing.assert_frame_equal(M.build_rq2_manifest(rows, analysis)[0], out)


# --------------------------------------------------------------------------- rq2 CLI

def load_rq2_cli():
    spec = importlib.util.spec_from_file_location("build_rq2_manifest",
                                                  PROJECT_ROOT / "scripts" / "build_rq2_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_rq2_inputs(root: Path, analysis: pd.DataFrame, rows: dict) -> Path:
    man_csv = root / "manifests" / f"{M.ANALYSIS_NAME}.csv"
    M.write_bytes_atomic(man_csv, M.manifest_csv_bytes(analysis, M.MANIFEST_COLUMNS))
    for m, r in rows.items():
        path = root / "results" / m / "rq1" / "rows.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        r.to_csv(path, index=False, lineterminator="\n")
    return man_csv


def test_rq2_cli_writes_manifest_and_meta_and_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                            big: dict) -> None:
    man_csv = write_rq2_inputs(tmp_path, big["analysis"], big["rows"])
    cli = load_rq2_cli()
    out = tmp_path / "out"
    args = ["--results-root", str(tmp_path / "results"), "--manifest", str(man_csv), "--out", str(out)]
    assert cli.main(args) == 0
    printed = capsys.readouterr().out
    csv_path = out / f"{M.RQ2_NAME}.csv"
    meta_path = M.meta_path_for(csv_path)
    expected, info = M.build_rq2_manifest(big["rows"], big["analysis"])
    assert csv_path.read_bytes() == M.manifest_csv_bytes(expected, M.RQ2_COLUMNS)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["rule"] == M.RULES[M.RQ2_NAME] and meta["seed"] == 0 and meta["dry_run"] is False
    assert meta["sha256"] == M.manifest_sha256(csv_path) == meta["manifest"]["sha256"]
    assert meta["derived_from"] == {M.ANALYSIS_NAME: sha256_file(man_csv)}
    for m in M.RQ2_MODELS:
        assert meta["inputs"][m]["sha256"] == sha256_file(tmp_path / "results" / m / "rq1" / "rows.csv")
        assert meta["fp_per_model"][m] == info["fp_per_model"][m]
    assert meta["n_item_keys"] == expected["item_key"].nunique() == meta["counts"]["n_item_keys"]
    assert f"{M.RQ2_NAME}: 300 rows, {meta['n_item_keys']} distinct item_keys" in printed
    before = (csv_path.read_bytes(), meta_path.read_bytes())
    assert cli.main(args) == 0  # identical output: files left alone
    assert "unchanged" in capsys.readouterr().out
    assert (csv_path.read_bytes(), meta_path.read_bytes()) == before
    csv_path.write_bytes(before[0].replace(b",1\n", b",0\n", 1))
    assert cli.main(args) == 1
    assert "REFUSING" in capsys.readouterr().out


def test_rq2_cli_refuses_missing_models_and_guards_dry_runs(tmp_path: Path, capsys: pytest.CaptureFixture,
                                                            monkeypatch: pytest.MonkeyPatch, big: dict) -> None:
    rows = {m: r for m, r in big["rows"].items() if m != "llava"}
    man_csv = write_rq2_inputs(tmp_path, big["analysis"], rows)
    cli = load_rq2_cli()
    base = ["--results-root", str(tmp_path / "results"), "--manifest", str(man_csv)]
    out = tmp_path / "out"
    assert cli.main([*base, "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "llava: no rows file" in printed and "nothing written" in printed
    assert not (out / f"{M.RQ2_NAME}.csv").exists()
    assert cli.main([*base, "--out", str(out), "--allow-missing-models"]) == 2  # dry runs: checks/ only
    assert cli.main([*base, "--out", str(out), "--n", "60"]) == 2  # non-default sizes: dry runs only
    assert capsys.readouterr().out.count("dry runs") == 2
    monkeypatch.setattr(cli, "CHECKS_DIR", tmp_path / "checks")
    dry = tmp_path / "checks" / "rq2_dry"
    assert cli.main([*base, "--out", str(dry), "--allow-missing-models"]) == 0
    meta = json.loads((dry / f"{M.RQ2_NAME}.meta.json").read_text(encoding="utf-8"))
    assert meta["dry_run"] and meta["models_missing"] == ["llava"] and meta["allow_missing_models"]
    assert meta["inputs"]["llava"]["exists"] is False and meta["inputs"]["llava"]["sha256"] is None
    got = M.load_manifest(dry / f"{M.RQ2_NAME}.csv")
    assert len(got) == 300 and (got["outcome_llava"] == "").all()
    assert set(got["outcome_qwen"]) <= {"TP", "FP", "TN", "FN"}
    lim = tmp_path / "checks" / "lim"
    assert cli.main([*base, "--out", str(lim), "--limit", "40", "--n", "30", "--max-fp", "6"]) == 1  # llava missing
    assert cli.main([*base, "--out", str(lim), "--limit", "40", "--n", "30", "--max-fp", "6",
                     "--allow-missing-models"]) == 0
    first = big["analysis"].groupby("split", sort=False).head(40)
    got = M.load_manifest(lim / f"{M.RQ2_NAME}.csv")
    assert len(got) == 30 and set(keys(got)) <= set(keys(first))


def test_rq2_cli_subprocess(tmp_path: Path, rq2_man: pd.DataFrame) -> None:
    """Run as a script (checks the sys.path bootstrap): refuses, naming the model without rows."""
    rows, _, _ = small_union(rq2_man)
    man_csv = write_rq2_inputs(tmp_path, rq2_man, {m: r for m, r in rows.items() if m != "internvl"})
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "build_rq2_manifest.py"),
                           "--results-root", str(tmp_path / "results"), "--manifest", str(man_csv),
                           "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "internvl: no rows file" in proc.stdout and not (tmp_path / "out" / f"{M.RQ2_NAME}.csv").exists()


# --------------------------------------------------------------------------- files

def test_csv_bytes_roundtrip_and_hash(tmp_path: Path, built: dict) -> None:
    df = built[M.ANALYSIS_NAME]
    data = M.manifest_csv_bytes(df, M.MANIFEST_COLUMNS)
    assert data == M.manifest_csv_bytes(df.copy(), M.MANIFEST_COLUMNS) and b"\r\n" not in data
    path = tmp_path / f"{M.ANALYSIS_NAME}.csv"
    assert M.overwrite_status(path, data) == ("new", None, M.sha256_bytes(data))
    M.write_bytes_atomic(path, data)
    assert M.manifest_sha256(path) == M.sha256_bytes(data)
    assert M.manifest_sha256(M.ANALYSIS_NAME, manifest_dir=tmp_path) == M.sha256_bytes(data)
    pd.testing.assert_frame_equal(M.load_manifest(M.ANALYSIS_NAME, manifest_dir=tmp_path), df)
    assert M.overwrite_status(path, data)[0] == "same"
    assert M.overwrite_status(path, data + b"x")[0] == "differs"
    assert M.meta_path_for(path).name == f"{M.ANALYSIS_NAME}.meta.json"


# --------------------------------------------------------------------------- CLI, end to end on the fixture

def load_cli():
    spec = importlib.util.spec_from_file_location("build_manifests", PROJECT_ROOT / "scripts" / "build_manifests.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


FIXTURE_ARGS = ["--source", "fixture", "--n-full", str(3 * 6 * N_IMAGES), "--n-analysis", str(N_ANALYSIS),
                "--n-tune", str(N_TUNE)]


def test_cli_builds_fixture_manifests_with_meta(tmp_path: Path, capsys: pytest.CaptureFixture, built: dict) -> None:
    cli = load_cli()
    out = tmp_path / "m"
    assert cli.main([*FIXTURE_ARGS, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    for name in [*MANIFEST_NAMES, M.PARTITION_NAME]:
        csv_path = out / f"{name}.csv"
        meta = json.loads(M.meta_path_for(csv_path).read_text(encoding="utf-8"))
        assert {"seed", "rule", "counts", "sha256"} <= set(meta)
        assert meta["sha256"] == M.manifest_sha256(csv_path) == meta["manifest"]["sha256"]
        assert meta["rule"] == M.RULES[name] and meta["source"]["kind"] == "fixture"
        assert "--source fixture" in meta["command"]
        if name != M.PARTITION_NAME:
            pd.testing.assert_frame_equal(M.load_manifest(csv_path), built[name])
            assert meta["counts"]["n_rows"] == len(built[name])
            assert meta["seed"] == (None if name == M.FULL_NAME else 0)
    assert M.load_manifest(out / f"{M.PARTITION_NAME}.csv")["image_id"].is_unique
    analysis = built[M.ANALYSIS_NAME]
    n_keys = analysis.loc[analysis["answer"] == "yes", "item_key"].nunique()
    assert f"{M.ANALYSIS_NAME}: {N_ANALYSIS // 2} yes rows, {n_keys} distinct item_keys among them" in printed
    tune_meta = json.loads((out / f"{M.TUNE_NAME}.meta.json").read_text(encoding="utf-8"))
    n_excluded = int(M.rq4_exclusion_mask(built[M.FULL_NAME], built[M.TUNE_NAME]).sum())
    assert tune_meta["rq4_exclusion"]["n_excluded_full_rows"] == n_excluded
    assert f"RQ4 final score excludes {n_excluded} {M.FULL_NAME} rows" in printed

    # a rerun with identical output leaves the files alone
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert cli.main([*FIXTURE_ARGS, "--out", str(out)]) == 0
    assert "unchanged" in capsys.readouterr().out
    assert all((out / k).read_bytes() == v for k, v in before.items() if not k.endswith(".log"))


def test_cli_refuses_to_overwrite_a_different_manifest(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    cli = load_cli()
    out = tmp_path / "m"
    assert cli.main([*FIXTURE_ARGS, "--out", str(out)]) == 0
    capsys.readouterr()
    tune = out / f"{M.TUNE_NAME}.csv"
    tampered = tune.read_bytes().replace(b",yes,", b",no,", 1)
    tune.write_bytes(tampered)
    old_sha = M.sha256_bytes(tampered)
    full_before = (out / f"{M.FULL_NAME}.csv").read_bytes()
    assert cli.main([*FIXTURE_ARGS, "--out", str(out), "--seed", "1"]) == 1
    printed = capsys.readouterr().out
    assert "REFUSING" in printed and old_sha in printed
    new_sha = M.sha256_bytes(M.manifest_csv_bytes(
        M.build_tune(M.build_full(M.source_table(make_fake_pope(N_IMAGES)), n=None),
                     M.build_analysis(M.source_table(make_fake_pope(N_IMAGES)), n=N_ANALYSIS, seed=1),
                     n=N_TUNE, seed=1), M.MANIFEST_COLUMNS))
    assert new_sha in printed
    assert tune.read_bytes() == tampered and (out / f"{M.FULL_NAME}.csv").read_bytes() == full_before


def test_cli_dry_runs_never_write_to_manifests_dir(capsys: pytest.CaptureFixture) -> None:
    cli = load_cli()
    before = sorted(p.name for p in M.MANIFEST_DIR.iterdir())
    assert cli.main(["--source", "fixture"]) == 2
    assert cli.main(["--limit", "5"]) == 2
    assert "must not write" in capsys.readouterr().out
    assert sorted(p.name for p in M.MANIFEST_DIR.iterdir()) == before


def test_cli_limit_subprocess(tmp_path: Path) -> None:
    """--limit K: first K rows per split, scaled sizes; run as a script (checks the sys.path bootstrap)."""
    out = tmp_path / "dry"
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "build_manifests.py"), "--source",
                           "fixture", "--limit", "24", "--out", str(out)], capture_output=True, text=True,
                          timeout=120, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    full = M.load_manifest(out / f"{M.FULL_NAME}.csv")
    assert len(full) == 3 * 24
    src = M.source_table(make_fake_pope(N_IMAGES))
    first = src.groupby("split").head(24)
    assert set(keys(full)) == set(keys(first))
    analysis = M.load_manifest(out / f"{M.ANALYSIS_NAME}.csv")
    assert len(analysis) == 24 and len(M.load_manifest(out / f"{M.TUNE_NAME}.csv")) == 12
    meta = json.loads((out / f"{M.FULL_NAME}.meta.json").read_text(encoding="utf-8"))
    assert meta["limit_per_split"] == 24 and meta["n"] is None
