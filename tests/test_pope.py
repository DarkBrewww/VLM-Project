"""vlmhall.data.pope: H2 records from a manifest on the in-memory POPE fixture (no download)."""

from __future__ import annotations

from pathlib import Path

import datasets
import pandas as pd
import pytest
from PIL import Image

from tests.fixtures.fake_pope import N_NO, N_YES, image_color, image_id, make_fake_pope
from vlmhall import manifests as M
from vlmhall.data import pope

N_IMAGES = 4


@pytest.fixture(scope="module")
def fake_ds() -> datasets.Dataset:
    return make_fake_pope(N_IMAGES)


@pytest.fixture(scope="module")
def analysis(fake_ds: datasets.Dataset) -> pd.DataFrame:
    return M.build_analysis(M.source_table(fake_ds), n=12, seed=0)


def test_iter_records_yields_h2_records_with_the_right_image(fake_ds: datasets.Dataset,
                                                             analysis: pd.DataFrame) -> None:
    records = list(pope.iter_records(analysis, fake_ds))
    assert len(records) == len(analysis)
    colour = {image_id(i): image_color(i) for i in range(N_IMAGES)}
    for rec, row in zip(records, analysis.itertuples(index=False), strict=True):
        assert set(rec) == set(pope.H2_KEYS)
        assert (rec["benchmark"], rec["split"], rec["question_id"], rec["image_id"], rec["question"],
                rec["answer"]) == ("pope", row.split, row.question_id, row.image_id, row.question, row.answer)
        assert rec["meta"] == {"item_key": row.item_key, "row_index": row.row_index}
        assert isinstance(rec["image"], Image.Image)
        assert rec["image"].convert("RGB").getpixel((0, 0)) == colour[row.image_id]
    assert [r["question_id"] for r in pope.iter_records(analysis, fake_ds, limit=3)] == \
        analysis["question_id"].tolist()[:3]


def test_iter_records_reads_a_manifest_file(tmp_path: Path, fake_ds: datasets.Dataset,
                                            analysis: pd.DataFrame) -> None:
    path = tmp_path / f"{M.ANALYSIS_NAME}.csv"
    M.write_bytes_atomic(path, M.manifest_csv_bytes(analysis, M.MANIFEST_COLUMNS))
    from_file = [(r["split"], r["question_id"], r["meta"]["row_index"]) for r in pope.iter_records(path, fake_ds)]
    from_df = [(r["split"], r["question_id"], r["meta"]["row_index"]) for r in pope.iter_records(analysis, fake_ds)]
    assert from_file == from_df


def test_iter_records_rejects_a_mismatched_row(fake_ds: datasets.Dataset, analysis: pd.DataFrame) -> None:
    wrong_row = analysis.copy()
    wrong_row.loc[0, "row_index"] = int(analysis.loc[1, "row_index"])
    with pytest.raises(ValueError, match="manifest says"):
        list(pope.iter_records(wrong_row, fake_ds))
    wrong_split = analysis.copy()
    wrong_split.loc[0, "split"] = "random" if analysis.loc[0, "split"] != "random" else "popular"
    with pytest.raises(ValueError, match="manifest says"):
        list(pope.iter_records(wrong_split, fake_ds))
    out_of_range = analysis.copy()
    out_of_range.loc[0, "row_index"] = len(fake_ds)
    with pytest.raises(IndexError):
        list(pope.iter_records(out_of_range, fake_ds))
    with pytest.raises(ValueError, match="missing columns"):
        list(pope.iter_records(analysis.drop(columns="item_key"), fake_ds))


def test_schema_check_and_load_pope_split(monkeypatch: pytest.MonkeyPatch, fake_ds: datasets.Dataset) -> None:
    with pytest.raises(RuntimeError, match="image"):
        pope.check_schema(fake_ds.remove_columns("image"))
    calls = []

    def fake_load_dataset(dataset_id: str, split: str, revision: str | None = None) -> datasets.Dataset:
        calls.append((dataset_id, split, revision))
        return fake_ds

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    assert pope.load_pope_split() is fake_ds
    assert calls == [("lmms-lab/POPE", "test", None)]
    assert len(fake_ds) == N_IMAGES * 3 * (N_YES + N_NO)


def test_dataset_revision(tmp_path: Path, fake_ds: datasets.Dataset) -> None:
    sha = "0123456789abcdef0123456789abcdef01234567"

    class Cached:
        cache_files = [{"filename": f"/hf/datasets/lmms-lab___pope/default/0.0.0/{sha}/pope-test.arrow"}]

    assert pope.dataset_revision(Cached(), hub_cache=tmp_path) == sha
    assert pope.dataset_revision(fake_ds, hub_cache=tmp_path) is None  # in memory, nothing cached
    ref = tmp_path / "datasets--lmms-lab--POPE" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(sha[::-1] + "\n", encoding="utf-8")
    assert pope.dataset_revision(fake_ds, hub_cache=tmp_path) == sha[::-1]
