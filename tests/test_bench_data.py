"""Benchmark loaders and manifests (SPEC H2, H3): MME, HallusionBench, AMBER, CHAIR-500, VQAv2-1000.

Offline: tiny in-memory HF datasets (tests/fixtures/bench/fake_hf.py), tiny JSON fixtures in the official
formats (tests/fixtures/bench/{amber,vqav2,coco}), file:// URLs for the downloader and pre-filled image caches.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.fixtures.bench.fake_hf import (
    make_fake_hallusionbench,
    make_fake_mme,
    mme_rows,
    row_colour,
)
from vlmhall import manifests as M
from vlmhall.data import (
    CORE_COLUMNS,
    DATA_CACHE_ENV,
    H2_KEYS,
    amber,
    coco,
    data_cache_dir,
    download_file,
    hallusionbench,
    limit_per_split,
    make_record,
    manifest_counts,
    mme,
    read_json,
    vqav2,
)
from vlmhall.io import PROJECT_ROOT, sha256_file

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bench"
AMBER_FIX = FIXTURES / "amber"
SCRIPT = PROJECT_ROOT / "scripts" / "build_bench_manifests.py"
NO_GIT = {"git_commit": None, "git_dirty": None, "git_dirty_paths": None}


def check_h2(rec: dict) -> None:
    assert tuple(rec) == H2_KEYS
    for k in ("benchmark", "split", "question_id", "image_id", "question", "answer"):
        assert isinstance(rec[k], str), k
    assert isinstance(rec["meta"], dict)


def solid_image(path: Path, colour: tuple[int, int, int]) -> None:
    """A 4x4 image file (PNG content under any name; PIL opens files by content)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), colour).save(path, format="PNG")


def zip_json(src: Path, dest: Path, member: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr(member, src.read_text(encoding="utf-8"))
    return dest


# --------------------------------------------------------------------------- shared helpers

def test_make_record_has_the_h2_keys_in_order() -> None:
    rec = make_record(benchmark="b", split="s", question_id=1, image_id="i", image=None, question="q", answer="a",
                      meta={"x": 1})
    check_h2(rec)
    assert rec["question_id"] == "1"


def test_data_cache_dir_explicit_then_env_then_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(DATA_CACHE_ENV, raising=False)
    assert data_cache_dir() == PROJECT_ROOT / "checks" / "data_cache"
    monkeypatch.setenv(DATA_CACHE_ENV, str(tmp_path / "env"))
    assert data_cache_dir() == tmp_path / "env"
    assert data_cache_dir(tmp_path / "explicit") == tmp_path / "explicit"
    assert data_cache_dir("rel/dir") == PROJECT_ROOT / "rel" / "dir"


def test_download_file_checks_sha256_and_never_leaves_a_bad_file(tmp_path: Path) -> None:
    src = tmp_path / "src" / "file.json"
    src.parent.mkdir()
    src.write_bytes(b'{"a": 1}')
    good = sha256_file(src)
    url = src.as_uri()
    dest = tmp_path / "cache" / "file.json"
    with pytest.raises(FileNotFoundError):
        download_file(url, dest, download=False)
    with pytest.raises(RuntimeError, match="sha256"):
        download_file(url, dest, sha256="0" * 64)
    assert not dest.exists() and not dest.with_name("file.json.part").exists()
    assert download_file(url, dest, sha256=good) == dest
    assert dest.read_bytes() == b'{"a": 1}'
    src.write_bytes(b"changed")  # a cached file is used (and checked), not downloaded again
    assert download_file(url, dest, sha256=good, download=False).read_bytes() == b'{"a": 1}'
    dest.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="sha256"):
        download_file(url, dest, sha256=good)


def test_read_json_reads_plain_files_and_zip_members(tmp_path: Path) -> None:
    src = FIXTURES / "coco" / "captions_val2014.json"
    z = zip_json(src, tmp_path / "a.zip", coco.CAPTIONS_MEMBER)
    assert read_json(z, coco.CAPTIONS_MEMBER) == read_json(src) == read_json(z)


def test_limit_per_split_keeps_manifest_order() -> None:
    df = pd.DataFrame({"split": ["b", "a", "b", "a", "b"], "question_id": list("12345")})
    assert limit_per_split(df, 2)["question_id"].tolist() == ["1", "2", "3", "4"]
    with pytest.raises(ValueError):
        limit_per_split(df, 0)


def test_manifest_counts_yes_no_and_extra_columns() -> None:
    df = pd.DataFrame({"split": ["s", "s", "t"], "answer": ["yes", "no", "yes"], "image_id": ["i1", "i1", ""],
                       "kind": ["x", "y", "x"]})
    c = manifest_counts(df, ["kind"])
    assert c["n_rows"] == 3 and c["n_images"] == 1 and c["n_rows_without_image"] == 1
    assert c["by_split"] == {"s": {"n": 2, "yes": 1, "no": 1}, "t": {"n": 1, "yes": 1, "no": 0}}
    assert (c["n_yes"], c["n_no"], c["by_kind"]) == (2, 1, {"x": 2, "y": 1})
    for answers in (["blue", "2", "yes"], ["", "", ""]):  # free-text (VQAv2) and empty (generative) answers
        free = manifest_counts(df.assign(answer=answers))
        assert "n_yes" not in free and free["by_split"]["s"] == {"n": 2}


# --------------------------------------------------------------------------- MME

@pytest.fixture(scope="module")
def fake_mme():
    return make_fake_mme(n_images=2)


def test_mme_manifest_keeps_perception_only_in_subtask_order(fake_mme) -> None:
    src = mme.source_table(fake_mme)
    assert len(src) == len(fake_mme)
    man = mme.build_manifest(src)
    assert tuple(man.columns) == mme.COLUMNS
    assert set(man["split"]) == {"existence", "OCR", "count"}  # commonsense_reasoning (cognition) dropped
    order = [mme.PERCEPTION_SUBTASKS.index(s) for s in man["split"]]
    assert order == sorted(order)
    for _, part in man.groupby("split"):
        assert part["row_index"].is_monotonic_increasing
    assert set(man["answer"]) == {"yes", "no"}
    assert man["question_id"].is_unique
    rows = mme_rows(2)
    for r in man.itertuples(index=False):
        raw = rows[r.row_index]
        assert r.image_id == raw["question_id"]
        assert r.question_id == f"{raw['question_id']}#{mme.question_hash(raw['question'])}"
        assert r.answer == raw["answer"].lower()


def test_mme_source_table_rejects_schema_drift(fake_mme) -> None:
    with pytest.raises(RuntimeError, match="subtasks"):
        mme.source_table(fake_mme.map(lambda r: {"category": "new_task"}))
    with pytest.raises(RuntimeError, match="answers"):
        mme.source_table(fake_mme.map(lambda r: {"answer": "maybe"}))


def test_mme_iter_records_loads_the_right_image_and_checks_rows(fake_mme) -> None:
    man = mme.build_manifest(mme.source_table(fake_mme))
    recs = list(mme.iter_records(man, fake_mme))
    assert len(recs) == len(man)
    for rec, row in zip(recs, man.itertuples(index=False), strict=True):
        check_h2(rec)
        assert (rec["benchmark"], rec["split"], rec["question_id"], rec["answer"]) == (
            "mme", row.split, row.question_id, row.answer)
        assert rec["meta"] == {"row_index": row.row_index}
        assert rec["image"].convert("RGB").getpixel((0, 0)) == row_colour(row.row_index)
    assert [r["image"] for r in mme.iter_records(man, limit=3, with_images=False)] == [None] * 3
    bad = man.copy()
    bad.loc[0, "row_index"] = int(man.loc[1, "row_index"])
    with pytest.raises(ValueError, match="manifest says"):
        list(mme.iter_records(bad, fake_mme))


# --------------------------------------------------------------------------- HallusionBench

@pytest.fixture(scope="module")
def fake_hb():
    return {s: make_fake_hallusionbench(s) for s in hallusionbench.HF_SPLITS}


def test_hallusionbench_manifest_has_both_splits_and_mapped_answers(fake_hb) -> None:
    tables = {s: hallusionbench.source_table(ds, s) for s, ds in fake_hb.items()}
    man = hallusionbench.build_manifest(tables)
    assert tuple(man.columns) == hallusionbench.COLUMNS
    assert man["split"].tolist() == ["image"] * len(fake_hb["image"]) + ["non_image"] * len(fake_hb["non_image"])
    first = fake_hb["image"][0]
    assert man.loc[0, "question_id"] == "_".join([first["category"], first["subcategory"], first["set_id"],
                                                  first["figure_id"], first["question_id"]])
    assert man.loc[0, "image_id"] == first["filename"][2:]
    assert (man.loc[man["split"] == "non_image", "image_id"] == "").all()
    gt = list(fake_hb["image"]["gt_answer"]) + list(fake_hb["non_image"]["gt_answer"])
    assert man["answer"].tolist() == [{"1": "yes", "0": "no"}[g] for g in gt]
    with pytest.raises(RuntimeError, match="filename"):
        hallusionbench.source_table(fake_hb["non_image"], "image")


def test_hallusionbench_iter_records(fake_hb) -> None:
    man = hallusionbench.build_manifest({s: hallusionbench.source_table(ds, s) for s, ds in fake_hb.items()})
    recs = list(hallusionbench.iter_records(man, fake_hb))
    assert len(recs) == len(man)
    for rec, row in zip(recs, man.itertuples(index=False), strict=True):
        check_h2(rec)
        assert rec["meta"]["set_id"] == row.set_id and rec["meta"]["row_index"] == row.row_index
        if row.split == "image":
            assert rec["image"].convert("RGB").getpixel((0, 0)) == row_colour(row.row_index)
        else:
            assert rec["image"] is None
    bad = man.copy()
    bad.loc[0, "answer"] = "yes" if man.loc[0, "answer"] == "no" else "no"
    with pytest.raises(ValueError, match="manifest says"):
        list(hallusionbench.iter_records(bad, fake_hb))


# --------------------------------------------------------------------------- AMBER

@pytest.fixture(scope="module")
def amber_src() -> dict:
    return amber.read_sources({f: AMBER_FIX / f for f in amber.SOURCE_FILES})


def test_amber_disc_splits_by_dimension_file_sorted_by_id(amber_src: dict) -> None:
    disc = amber.build_disc(amber_src["annotations"], amber_src["dimensions"])
    assert tuple(disc.columns) == amber.COLUMNS
    assert disc["question_id"].tolist() == [str(i) for i in range(3, 12)]
    assert disc["split"].tolist() == ["attribute"] * 3 + ["existence"] * 3 + ["relation"] * 3
    truth = {a["id"]: a["truth"] for a in amber_src["annotations"]}
    assert disc["answer"].tolist() == [truth[i] for i in range(3, 12)]
    assert disc.loc[disc["question_id"] == "10", "amber_type"].item() == "relation"
    assert (disc["image_id"] + ".jpg" == disc["image_file"]).all()


def test_amber_disc_rejects_inconsistent_sources(amber_src: dict) -> None:
    dims = {d: list(q) for d, q in amber_src["dimensions"].items()}
    dims["existence"] = dims["existence"] + [dims["attribute"][0]]
    with pytest.raises(RuntimeError, match="files"):
        amber.build_disc(amber_src["annotations"], dims)
    swapped = {"existence": amber_src["dimensions"]["attribute"], "attribute": amber_src["dimensions"]["existence"],
               "relation": amber_src["dimensions"]["relation"]}
    with pytest.raises(RuntimeError, match="type outside"):
        amber.build_disc(amber_src["annotations"], swapped)


def test_amber_gen_manifest(amber_src: dict) -> None:
    gen = amber.build_gen(amber_src["annotations"], amber_src["generative"])
    assert gen["question_id"].tolist() == ["1", "2"]
    assert set(gen["split"]) == {"generative"} and set(gen["answer"]) == {""}
    assert set(gen["question"]) == {"Describe this image."}


def test_amber_fetch_sources_from_a_file_url(tmp_path: Path) -> None:
    paths = amber.fetch_sources(tmp_path, base_url=AMBER_FIX.as_uri() + "/",
                                files={f: None for f in amber.SOURCE_FILES})
    assert all(p.is_relative_to(tmp_path / "amber" / amber.COMMIT) for p in paths.values())
    assert amber.read_sources(paths)["generative"] == read_json(AMBER_FIX / amber.GENERATIVE_FILE)


def test_amber_iter_records_reads_local_images_and_names_the_manual_download(amber_src: dict,
                                                                              tmp_path: Path) -> None:
    disc = amber.build_disc(amber_src["annotations"], amber_src["dimensions"])
    st = amber.image_status(disc, cache=tmp_path)
    assert (st["n_images"], st["n_present"], st["n_missing"]) == (2, 0, 2)
    with pytest.raises(FileNotFoundError, match="manual download"):
        list(amber.iter_records(disc, cache=tmp_path, limit=1))
    for n, colour in ((1, (10, 20, 30)), (2, (40, 50, 60))):
        solid_image(amber.image_dir(tmp_path) / f"AMBER_{n}.jpg", colour)
    recs = list(amber.iter_records(disc, cache=tmp_path))
    assert len(recs) == len(disc)
    for rec in recs:
        check_h2(rec)
        assert rec["image"].mode == "RGB"
        assert rec["image"].getpixel((0, 0)) == ((10, 20, 30) if rec["image_id"] == "AMBER_1" else (40, 50, 60))
        assert rec["meta"]["amber_id"] == int(rec["question_id"])
    assert amber.image_status(disc, cache=tmp_path)["n_missing"] == 0


# --------------------------------------------------------------------------- COCO / CHAIR-500

@pytest.fixture(scope="module")
def coco_images() -> pd.DataFrame:
    return coco.val2014_images(read_json(FIXTURES / "coco" / "captions_val2014.json"))


def test_coco_ids_and_file_names() -> None:
    for s in ("COCO_val2014_000000310196", "COCO_val2014_000000310196.jpg", "310196"):
        assert coco.coco_id_of(s) == 310196
    with pytest.raises(ValueError):
        coco.coco_id_of("COCO_train2014_000000310196")
    assert coco.file_name_for(42) == "COCO_val2014_000000000042.jpg"
    assert coco.image_id_for(42) == "COCO_val2014_000000000042"
    pope = pd.DataFrame({"image_id": ["COCO_val2014_000000000073", "COCO_val2014_000000000073",
                                      "COCO_val2014_000000000136"]})
    assert coco.pope_coco_ids(pope) == {73, 136}


def test_val2014_images_sorted_and_checked(coco_images: pd.DataFrame) -> None:
    assert coco_images["coco_id"].is_monotonic_increasing and len(coco_images) == 12
    with pytest.raises(RuntimeError, match="file names"):
        coco.val2014_images({"images": [{"id": 1, "file_name": "COCO_val2014_000000000002.jpg"}]})


def test_chair_sample_follows_the_rule_and_is_disjoint(coco_images: pd.DataFrame) -> None:
    exclude = {73, 136, 241}
    man = coco.build_chair(coco_images, exclude, n=5, seed=0)
    assert tuple(man.columns) == coco.COLUMNS
    pool = sorted(set(coco_images["coco_id"]) - exclude)
    want = [pool[i] for i in np.random.default_rng(0).choice(len(pool), 5, replace=False)]
    assert man["coco_id"].astype(int).tolist() == want
    assert not set(man["coco_id"].astype(int)) & exclude
    assert set(man["question"]) == {coco.PAI_CHAIR_PROMPT} and set(man["answer"]) == {""}
    assert man["image_id"].tolist() == [coco.image_id_for(i) for i in want]
    assert coco.build_chair(coco_images, exclude, n=5, seed=0).equals(man)
    assert not coco.build_chair(coco_images, exclude, n=5, seed=1).equals(man)
    with pytest.raises(ValueError, match="need"):
        coco.build_chair(coco_images, exclude, n=10)


def test_chair_iter_records_uses_the_cache_without_network(coco_images: pd.DataFrame, tmp_path: Path) -> None:
    man = coco.build_chair(coco_images, set(), n=3, seed=0)
    with pytest.raises(FileNotFoundError):
        list(coco.iter_records(man, cache=tmp_path, download=False))
    for i, f in enumerate(man["file_name"]):
        solid_image(coco.image_path(f, tmp_path), (i, 2 * i, 3 * i))
    recs = list(coco.iter_records(man, cache=tmp_path, download=False))
    for i, rec in enumerate(recs):
        check_h2(rec)
        assert rec["image"].getpixel((0, 0)) == (i, 2 * i, 3 * i)
        assert rec["meta"] == {"coco_id": int(man.loc[i, "coco_id"]), "file_name": man.loc[i, "file_name"]}


def test_prefetch_images_downloads_from_a_url_template(tmp_path: Path) -> None:
    server = tmp_path / "server"
    for f in ("COCO_val2014_000000000042.jpg", "COCO_val2014_000000000073.jpg"):
        solid_image(server / f, (1, 2, 3))
    template = server.as_uri() + "/{file_name}"
    names = ["COCO_val2014_000000000042.jpg", "COCO_val2014_000000000073.jpg", "COCO_val2014_000000000999.jpg"]
    res = coco.prefetch_images(names, tmp_path / "cache", workers=2, url_template=template)
    assert (res["n_images"], res["n_downloaded"], res["n_failed"]) == (3, 2, 1)
    again = coco.prefetch_images(names[:2], tmp_path / "cache", url_template=template)
    assert (again["n_cached_before"], again["n_downloaded"]) == (2, 0)


# --------------------------------------------------------------------------- VQAv2

@pytest.fixture(scope="module")
def vqa_src() -> pd.DataFrame:
    return vqav2.source_table(read_json(FIXTURES / "vqav2" / "questions.json"),
                              read_json(FIXTURES / "vqav2" / "annotations.json"))


def test_stratified_quotas_largest_remainder() -> None:
    assert vqav2.stratified_quotas({"yes/no": 4, "number": 3, "other": 3}, 5) == {"yes/no": 2, "number": 2,
                                                                                  "other": 1}
    rng = np.random.default_rng(0)
    for _ in range(50):
        counts = {t: int(rng.integers(0, 50)) for t in vqav2.ANSWER_TYPES}
        total = sum(counts.values())
        if total == 0:
            continue
        n = int(rng.integers(0, total + 1))
        q = vqav2.stratified_quotas(counts, n)
        assert sum(q.values()) == n
        assert all(abs(q[t] - n * counts[t] / total) < 1 and q[t] <= counts[t] for t in counts)
    with pytest.raises(ValueError):
        vqav2.stratified_quotas({"yes/no": 1}, 2)
    with pytest.raises(ValueError):
        vqav2.stratified_quotas({"color": 3}, 1)


def test_vqav2_source_table(vqa_src: pd.DataFrame) -> None:
    assert tuple(vqa_src.columns) == vqav2.COLUMNS
    assert vqa_src["question_id"].astype(int).is_monotonic_increasing and len(vqa_src) == 12
    row = vqa_src[vqa_src["question_id"] == "42001"].iloc[0]
    assert json.loads(row["answers"]) == ["2", "2", "alt3", "2", "2", "alt6", "2", "2", "alt9", "2"]  # answer_id order
    assert (row["image_id"], row["file_name"], row["coco_id"]) == (
        "COCO_val2014_000000000042", "COCO_val2014_000000000042.jpg", "42")
    q = read_json(FIXTURES / "vqav2" / "questions.json")
    a = read_json(FIXTURES / "vqav2" / "annotations.json")
    with pytest.raises(RuntimeError, match="no annotation"):
        vqav2.source_table(q, {**a, "annotations": a["annotations"][1:]})
    with pytest.raises(RuntimeError, match="not val2014"):
        vqav2.source_table({**q, "data_subtype": "train2014"}, a)


def test_vqav2_sample_is_stratified_disjoint_and_deterministic(vqa_src: pd.DataFrame) -> None:
    man = vqav2.build_vqav2(vqa_src, {73}, n=5, seed=0)
    assert tuple(man.columns) == vqav2.COLUMNS
    assert not (man["coco_id"] == "73").any()
    assert man["answer_type"].value_counts().to_dict() == {"yes/no": 2, "number": 2, "other": 1}
    assert vqav2.pool_quotas(vqa_src, {73}, 5) == {"yes/no": 2, "number": 2, "other": 1}
    pool = vqav2.pool(vqa_src, {73})
    rng = np.random.default_rng(0)
    types = pool["answer_type"].to_numpy(dtype=str)
    pick = np.concatenate([rng.choice(np.flatnonzero(types == t), k, replace=False)
                           for t, k in (("yes/no", 2), ("number", 2), ("other", 1))])
    rng.shuffle(pick)
    assert man["question_id"].tolist() == pool["question_id"].iloc[pick].tolist()
    assert vqav2.build_vqav2(vqa_src, {73}, n=5, seed=0).equals(man)


def test_vqav2_iter_records(vqa_src: pd.DataFrame, tmp_path: Path) -> None:
    man = vqav2.build_vqav2(vqa_src, set(), n=4, seed=0)
    for f in man["file_name"]:
        solid_image(coco.image_path(f, tmp_path), (9, 9, 9))
    for rec, row in zip(vqav2.iter_records(man, cache=tmp_path, download=False), man.itertuples(index=False),
                        strict=True):
        check_h2(rec)
        assert rec["answer"] == row.answer and rec["meta"]["answers"] == json.loads(row.answers)
        assert rec["meta"]["answer_type"] == row.answer_type and rec["image"].size == (4, 4)


# --------------------------------------------------------------------------- the build script

@pytest.fixture()
def script() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("build_bench_manifests", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


def test_script_refuses_dry_runs_into_manifests(script: ModuleType) -> None:
    assert script.main(["--limit", "3", "--out", "manifests"]) == 2


@pytest.fixture()
def offline_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point every loader of the script at the fixtures; returns a POPE manifest CSV excluding image 73."""
    monkeypatch.setattr(mme, "load_split", lambda: make_fake_mme(2))
    monkeypatch.setattr(hallusionbench, "load_splits",
                        lambda: {s: make_fake_hallusionbench(s) for s in hallusionbench.HF_SPLITS})
    monkeypatch.setattr(amber, "fetch_sources", lambda cache=None: {f: AMBER_FIX / f for f in amber.SOURCE_FILES})
    cap = zip_json(FIXTURES / "coco" / "captions_val2014.json", tmp_path / "src" / "coco.zip", coco.CAPTIONS_MEMBER)
    monkeypatch.setattr(coco, "fetch_annotations", lambda cache=None: cap)
    vq = {"questions": zip_json(FIXTURES / "vqav2" / "questions.json", tmp_path / "src" / "q.zip",
                                vqav2.QUESTIONS_MEMBER),
          "annotations": zip_json(FIXTURES / "vqav2" / "annotations.json", tmp_path / "src" / "a.zip",
                                  vqav2.ANNOTATIONS_MEMBER)}
    monkeypatch.setattr(vqav2, "fetch_sources", lambda cache=None: vq)
    monkeypatch.setattr(coco, "N", 4)
    monkeypatch.setattr(vqav2, "N", 6)
    pope = tmp_path / "src" / "pope.csv"
    pope.write_text("image_id\nCOCO_val2014_000000000073\n", encoding="utf-8")
    return pope


def test_script_builds_all_six_manifests_and_refuses_to_overwrite(script: ModuleType, offline_sources: Path,
                                                                  tmp_path: Path,
                                                                  capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "out"
    args = ["--out", str(out), "--pope-manifest", str(offline_sources), "--cache", str(tmp_path / "cache")]
    assert script.main(args) == 0
    for name in script.NAMES:
        df = M.load_manifest(out / f"{name}.csv")
        assert tuple(df.columns[: len(CORE_COLUMNS)]) == CORE_COLUMNS
        meta = json.loads((out / f"{name}.meta.json").read_text(encoding="utf-8"))
        assert meta["sha256"] == sha256_file(out / f"{name}.csv") == meta["manifest"]["sha256"]
        assert meta["n"] == len(df) and "seed" in meta and meta["rule"]
    chair = M.load_manifest(out / "chair_500.csv")
    vqa = M.load_manifest(out / "vqav2_1000.csv")
    assert len(chair) == 4 and len(vqa) == 6 and "73" not in set(chair["coco_id"]) | set(vqa["coco_id"])
    assert json.loads((out / "chair_500.meta.json").read_text(encoding="utf-8"))["seed"] == 0
    assert json.loads((out / "mme_perception.meta.json").read_text(encoding="utf-8"))["seed"] is None
    capsys.readouterr()
    assert script.main(args) == 0  # identical rebuild: unchanged
    assert "unchanged" in capsys.readouterr().out
    before = (out / "chair_500.csv").read_bytes()
    assert script.main([*args, "--seed", "1"]) == 1  # a different sample is refused, nothing written
    assert "REFUSING" in capsys.readouterr().out
    assert (out / "chair_500.csv").read_bytes() == before


def test_script_limit_keeps_the_first_rows_of_each_split(script: ModuleType, offline_sources: Path,
                                                         tmp_path: Path) -> None:
    full, dry = tmp_path / "full", tmp_path / "dry"
    common = ["--pope-manifest", str(offline_sources), "--cache", str(tmp_path / "cache")]
    assert script.main(["--out", str(full), *common]) == 0
    assert script.main(["--out", str(dry), "--limit", "2", *common, "--only", "hallusionbench", "vqav2_1000"]) == 0
    assert sorted(p.name for p in dry.glob("*.csv")) == ["hallusionbench.csv", "vqav2_1000.csv"]
    for name in ("hallusionbench", "vqav2_1000"):
        got = M.load_manifest(dry / f"{name}.csv")
        want = limit_per_split(M.load_manifest(full / f"{name}.csv"), 2)
        pd.testing.assert_frame_equal(got, want)
        assert json.loads((dry / f"{name}.meta.json").read_text(encoding="utf-8"))["dry_run"] is True


def test_script_prefetch_reports_missing_amber_images(script: ModuleType, offline_sources: Path,
                                                      tmp_path: Path, capsys: pytest.CaptureFixture,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    server = tmp_path / "server"
    for f in coco.val2014_images(read_json(FIXTURES / "coco" / "captions_val2014.json"))["file_name"]:
        solid_image(server / f, (5, 5, 5))
    orig = coco.prefetch_images

    def local_prefetch(names, cache_dir=None, *, workers=8):  # the real downloader, from a file:// "server"
        return orig(names, cache_dir, workers=workers, url_template=server.as_uri() + "/{file_name}")

    monkeypatch.setattr(coco, "prefetch_images", local_prefetch)
    code = script.main(["--out", str(tmp_path / "out"), "--pope-manifest", str(offline_sources), "--cache",
                        str(cache), "--prefetch", "--only", "chair_500", "vqav2_1000", "amber_gen"])
    out = capsys.readouterr().out
    assert code == script.EXIT_AMBER_IMAGES_MISSING
    assert "MANUAL DOWNLOAD NEEDED" in out and "'n_failed': 0" in out
    chair = M.load_manifest(tmp_path / "out" / "chair_500.csv")
    assert all(coco.image_path(f, cache).exists() for f in chair["file_name"])
