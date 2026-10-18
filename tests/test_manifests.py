"""vlmhall.manifests and scripts/build_manifests.py on the in-memory POPE fixture (SPEC H3, H3a, I3, I4)."""

from __future__ import annotations

import ast
import csv
import importlib.util
import inspect
import json
import logging
import subprocess
import sys
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pytest

from tests.fixtures.fake_pope import make_fake_pope
from vlmhall import manifests as M
from vlmhall.data import pope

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


# --------------------------------------------------------------------------- rq2 builder

def fake_results(full: pd.DataFrame, n_fp: int, seed: int = 5) -> pd.DataFrame:
    """Predictions on `full`: n_fp FPs among the no rows, every yes row TP except 3 FNs, other no rows TN."""
    rng = np.random.default_rng(seed)
    pred = full["answer"].to_numpy().copy()
    no = np.flatnonzero(full["answer"].to_numpy() == "no")
    pred[rng.choice(no, n_fp, replace=False)] = "yes"
    yes = np.flatnonzero(full["answer"].to_numpy() == "yes")
    pred[rng.choice(yes, 3, replace=False)] = "no"
    return pd.DataFrame({"split": full["split"], "question_id": full["question_id"], "condition": "original",
                         "gt_answer": full["answer"], "pred_answer": pred})


@pytest.mark.parametrize("n_fp", [4, 30])
def test_rq2_takes_every_fp_up_to_max_then_tp_tn(built: dict, n_fp: int) -> None:
    full = built[M.FULL_NAME]
    res = fake_results(full, n_fp)
    rq2 = M.build_rq2_manifest(res, n=40, max_fp=10, seed=0, manifest=full)
    assert list(rq2.columns) == list(M.RQ2_COLUMNS) and len(rq2) == 40
    want_fp = min(n_fp, 10)
    rest = 40 - want_fp
    assert rq2["outcome"].value_counts().to_dict() == {"FP": want_fp, "TP": rest - rest // 2, "TN": rest // 2}
    assert not rq2.duplicated(["split", "question_id"]).any()
    fp_keys = {k for k, o in zip(keys(res), M.outcome_labels(res["gt_answer"], res["pred_answer"]), strict=True)
               if o == "FP"}
    got_fp = set(keys(rq2[rq2["outcome"] == "FP"]))
    assert got_fp == fp_keys if n_fp <= 10 else got_fp < fp_keys
    pd.testing.assert_frame_equal(M.build_rq2_manifest(res.iloc[::-1], n=40, max_fp=10, manifest=full), rq2)
    # manifest columns come from the full manifest
    merged = rq2.merge(full, on=["split", "question_id"], suffixes=("", "_full"))
    assert (merged["row_index"] == merged["row_index_full"]).all()


def test_rq2_without_manifest_and_errors(built: dict) -> None:
    full = built[M.FULL_NAME]
    res = fake_results(full, 4)
    with_cols = full.assign(pred_answer=res["pred_answer"].to_numpy())
    pd.testing.assert_frame_equal(M.build_rq2_manifest(with_cols, n=40, max_fp=10),
                                  M.build_rq2_manifest(res, n=40, max_fp=10, manifest=full))
    with pytest.raises(ValueError, match="pass manifest"):
        M.build_rq2_manifest(res, n=40)
    two = pd.concat([res, res.assign(condition="no_image")])
    with pytest.raises(ValueError, match="filter to one"):
        M.build_rq2_manifest(two, n=40, manifest=full)
    with pytest.raises(ValueError, match=r"need \d+ T[PN] rows"):
        M.build_rq2_manifest(res, n=len(full), manifest=full)
    wrong = res.assign(gt_answer=np.where(res["gt_answer"] == "yes", "no", "yes"))
    with pytest.raises(ValueError, match="disagrees"):
        M.build_rq2_manifest(wrong, n=40, manifest=full)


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
