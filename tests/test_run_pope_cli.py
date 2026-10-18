"""scripts/run_pope.py and scripts/run_rq1.py offline: CLI parsing, output paths, selection, the image provider,
and end-to-end runs with a fake bundle.

The fake bundle gives deterministic logits from the prompt text and the pixels it is shown, so run_pope runs on
the T4a fixture manifest (tests.fixtures.fake_pope + vlmhall.manifests.build_analysis) into a tmp dir with no
download and no GPU; random_image draws from the fixture's full manifest (the pope_full_9000 stand-in).
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from tests.fixtures.fake_pope import FEATURES, fake_pope_columns, image_color, image_id, make_fake_pope
from vlmhall import io as vio
from vlmhall import manifests as M
from vlmhall import models
from vlmhall.io import sha256_file
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_pope.py"
RQ1_SCRIPT = PROJECT_ROOT / "scripts" / "run_rq1.py"
R1_1_NAMES = ["original", "gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image"]
N_IMAGES = 4  # 24 rows per split
N_ANALYSIS = 36  # 12 per split
VOCAB = 8
YES_IDS, NO_IDS = [1, 2], [3]


@pytest.fixture(scope="module")
def rp() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_pope", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def rq1() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_rq1", RQ1_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def fake_ds() -> datasets.Dataset:
    return make_fake_pope(N_IMAGES)


@pytest.fixture(scope="module")
def noisy_ds() -> datasets.Dataset:
    """The fake POPE fixture with seeded 24x16 noise images instead of solid colours (so blur and shuffle4
    change the pixels the fake bundle hashes); same rows, so the same manifests apply."""
    cols = fake_pope_columns(N_IMAGES)
    numbers = cols.pop("_image")
    images = {i: Image.fromarray(np.random.default_rng(i).integers(0, 256, (16, 24, 3), dtype=np.uint8), "RGB")
              for i in range(N_IMAGES)}
    data = {c: cols[c] for c in ("id", "question_id", "question", "answer", "image_source")}
    data["image"] = [images[i] for i in numbers]
    data["category"] = cols["category"]
    return datasets.Dataset.from_dict(data, features=FEATURES)


@pytest.fixture(scope="module")
def fake_full(fake_ds: datasets.Dataset) -> pd.DataFrame:
    return M.build_full(M.source_table(fake_ds), n=None)


@pytest.fixture()
def pool_file(tmp_path: Path, fake_full: pd.DataFrame) -> Path:
    """The fixture's pope_full_9000 stand-in: the random_image pool."""
    path = tmp_path / "manifests" / "pope_full_fixture.csv"
    M.write_bytes_atomic(path, M.manifest_csv_bytes(fake_full, M.MANIFEST_COLUMNS))
    return path


@pytest.fixture(scope="module")
def analysis(fake_ds: datasets.Dataset) -> pd.DataFrame:
    return M.build_analysis(M.source_table(fake_ds), n=N_ANALYSIS, seed=0)


@pytest.fixture()
def manifest_file(tmp_path: Path, analysis: pd.DataFrame) -> Path:
    path = tmp_path / "manifests" / "pope_analysis_fixture.csv"
    M.write_bytes_atomic(path, M.manifest_csv_bytes(analysis, M.MANIFEST_COLUMNS))
    return path


# --------------------------------------------------------------------------- fake bundle

@dataclass
class FakeState:
    nan_dtypes: set[str] = field(default_factory=set)
    # questions whose image-condition logits are NaN in float16 only (a per-question fp16 overflow)
    nan_fp16_questions: set[str] = field(default_factory=set)
    flips: int = 0  # the first `flips` greedy generations contradict the logit answer
    loads: list[tuple[str, str, str]] = field(default_factory=list)
    image_modes: list[str] = field(default_factory=list)
    forwards: int = 0
    unloads: int = 0


class FakeTokenizer:
    def convert_ids_to_tokens(self, i: int) -> str:
        return f"tok{i}"


def native_tokens(image: Any) -> int:
    """Fake native-resolution token count: one merged token per started 28 px, times 4."""
    w, h = image.size
    return 4 * ((w + 27) // 28) * ((h + 27) // 28)


class FakeBundle:
    def __init__(self, dtype: str, state: FakeState, image_mode: str = "letterbox") -> None:
        self.name, self.model_id, self.dtype = "qwen", models.MODEL_IDS["qwen"], dtype
        self.device = torch.device("cpu")
        self.image_side, self.pad_fill, self.n_layers = 448, (0, 0, 0), 3
        self.image_mode = image_mode
        self.yes_ids, self.no_ids = YES_IDS, NO_IDS
        self.token_report = {"yes_ids_used": YES_IDS, "no_ids_used": NO_IDS}
        self.tokenizer = FakeTokenizer()
        self.state = state

    def build_inputs(self, question: str, image: Any) -> ModelInputs:
        digest = 0
        if image is None:
            n = 0
        elif self.image_mode == "native":
            n = native_tokens(image)
            digest = zlib.crc32(image.convert("RGB").tobytes())
        else:
            assert image.size == (448, 448)
            n = 256
            digest = zlib.crc32(image.tobytes())
        return ModelInputs(tensors={"input_ids": torch.zeros(1, n + 10, dtype=torch.long),
                                    "digest": torch.tensor([digest], dtype=torch.long)},
                           prompt=("<img>" if image is not None else "") + question, n_visual_tokens=n,
                           image_token_positions=list(range(5, 5 + n)))

    def _logits(self, inputs: ModelInputs) -> torch.Tensor:
        if self.dtype in self.state.nan_dtypes:
            return torch.full((VOCAB,), float("nan"))
        if (self.dtype == "float16" and inputs.prompt.startswith("<img>")
                and inputs.prompt.removeprefix("<img>") in self.state.nan_fp16_questions):
            return torch.full((VOCAB,), float("nan"))
        key = f"{inputs.prompt}|{int(inputs.tensors['digest'][0])}"
        gap = (zlib.crc32(key.encode()) % 2001) / 100.0 - 10.0
        logits = torch.full((VOCAB,), -20.0)
        logits[1], logits[2], logits[3] = gap, gap - 1.0, 0.0
        return logits

    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        self.state.forwards += 1
        return self._logits(inputs)

    def greedy_generate(self, inputs: ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
        logits = self._logits(inputs)
        yes = bool(torch.logsumexp(logits[YES_IDS], 0) > logits[NO_IDS[0]])
        if self.state.flips > 0:
            self.state.flips -= 1
            yes = not yes
        return ([1], "Yes") if yes else ([3], "No")

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "n_layers": self.n_layers,
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "image_mode": self.image_mode,
                "token_ids": self.token_report}

    def unload(self) -> None:
        self.state.unloads += 1


def make_loader(state: FakeState) -> Any:
    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> FakeBundle:
        state.loads.append((name, device, dtype))
        state.image_modes.append(image_mode)
        return FakeBundle(dtype, state, image_mode)

    return loader


def run_cli(rp: ModuleType, manifest: Path, out: Path, state: FakeState, ds: datasets.Dataset,
            *extra: str, limit: int | None = 12, pool: Path | None = None) -> int:
    argv = ["--model", "qwen", "--manifest", str(manifest), "--out", str(out),
            "--device", "cpu", "--dtype", "float16", "--fallback-dtype", "float32", *extra]
    if limit is not None:
        argv += ["--limit", str(limit)]
    return rp.main(argv, loader=make_loader(state), dataset=ds, pool_manifest=pool)


def read_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def read_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- CLI and pure helpers

def test_parse_args_defaults(rp: ModuleType) -> None:
    a = rp.parse_args(["--model", "qwen", "--manifest", "pope_analysis_1500"])
    assert (a.model, a.manifest, a.conditions, a.splits) == ("qwen", "pope_analysis_1500", "original,no_image",
                                                             "adversarial,popular,random")
    assert (a.limit, a.out, a.device, a.dtype, a.fallback_dtype, a.min_free_gb, a.seed) == \
        (None, None, "auto", "auto", "float32", None, 0)
    assert (a.image_mode, a.limit_per_split) == ("letterbox", None)
    a = rp.parse_args(["--model", "qwen", "--manifest", "m", "--limit", "20", "--min-free-gb", "0", "--seed", "3",
                       "--device", "cuda", "--dtype", "bfloat16", "--splits", "popular", "--image-mode", "native",
                       "--limit-per-split", "100"])
    assert (a.limit, a.min_free_gb, a.seed, a.device, a.dtype, a.splits) == (20, 0.0, 3, "cuda", "bfloat16", "popular")
    assert (a.image_mode, a.limit_per_split) == ("native", 100)
    assert rp.parse_args(["--model", "qwen", "--manifest", "m"], default_conditions="rq1").conditions == "rq1"
    for bad in (["--limit", "0"], ["--device", "tpu"], ["--dtype", "int8"], ["--fallback-dtype", "auto"],
                ["--limit-per-split", "0"], ["--image-mode", "crop"], ["--seed", "-1"]):
        with pytest.raises(SystemExit):
            rp.parse_args(["--model", "qwen", "--manifest", "m", *bad])
    with pytest.raises(SystemExit):
        rp.parse_args(["--manifest", "m"])  # --model is required


def test_parse_splits(rp: ModuleType) -> None:
    assert rp.parse_splits("adversarial,popular,random") == ["adversarial", "popular", "random"]
    assert rp.parse_splits(" random , adversarial") == ["random", "adversarial"]
    for bad in ("", "adversarial,,random", "train", "popular,popular"):
        with pytest.raises(ValueError):
            rp.parse_splits(bad)


def test_output_paths(rp: ModuleType, tmp_path: Path) -> None:
    p = rp.output_paths(None, "qwen", "pope_analysis_1500")
    assert p.rows == PROJECT_ROOT / "results" / "qwen" / "pope_analysis_1500" / "rows.csv"
    assert p.meta.name == "rows.meta.json" and p.log.name == "rows.log" and p.meta.parent == p.rows.parent
    p = rp.output_paths("results/qwen/regression20/rows.csv", "qwen", "pope_analysis_1500")
    assert p.rows == PROJECT_ROOT / "results" / "qwen" / "regression20" / "rows.csv"
    assert p.meta == PROJECT_ROOT / "results" / "qwen" / "regression20" / "rows.meta.json"
    assert p.log == PROJECT_ROOT / "results" / "qwen" / "regression20" / "rows.log"
    p = rp.output_paths(tmp_path / "exp", "qwen", "x")
    assert (p.rows, p.meta, p.log) == (tmp_path / "exp" / "rows.csv", tmp_path / "exp" / "rows.meta.json",
                                       tmp_path / "exp" / "rows.log")
    p = rp.output_paths(tmp_path / "a" / "scores.csv", "qwen", "x")
    assert (p.rows.name, p.meta.name, p.log.name) == ("scores.csv", "scores.meta.json", "scores.log")
    assert rp.default_experiment("pope_analysis_1500", "letterbox") == "pope_analysis_1500"
    assert rp.default_experiment("pope_analysis_1500", "native") == "pope_analysis_1500_native"
    p = rp.output_paths(None, "qwen", rp.default_experiment("rq1", "letterbox"))
    assert p.rows == PROJECT_ROOT / "results" / "qwen" / "rq1" / "rows.csv"


def test_select_rows_keeps_manifest_order(rp: ModuleType, analysis: pd.DataFrame) -> None:
    first = rp.select_rows(analysis, list(M.POPE_SPLITS), 5)
    assert first.equals(analysis.head(5).reset_index(drop=True))
    assert set(first["split"]) == {"adversarial"}  # the analysis manifest lists adversarial first
    pop = rp.select_rows(analysis, ["popular"], 3)
    assert pop.equals(analysis[analysis["split"] == "popular"].head(3).reset_index(drop=True))
    assert len(rp.select_rows(analysis, ["random", "popular"], None)) == 2 * N_ANALYSIS // 3


def test_select_rows_limit_per_split(rp: ModuleType, analysis: pd.DataFrame) -> None:
    sel = rp.select_rows(analysis, list(M.POPE_SPLITS), None, 2)
    want = pd.concat([analysis[analysis["split"] == s].head(2) for s in M.POPE_SPLITS])
    assert list(zip(sel["split"], sel["question_id"], strict=True)) == \
        list(zip(want["split"], want["question_id"], strict=True))  # manifest order, first 2 of each split
    assert rp.select_rows(analysis, ["popular", "random"], None, 3)["split"].value_counts().to_dict() == \
        {"popular": 3, "random": 3}
    assert rp.select_rows(analysis, list(M.POPE_SPLITS), 4, 2).equals(sel.head(4))  # --limit applies after
    shuffled = analysis.sample(frac=1.0, random_state=0)  # splits interleaved: still the first K per split
    sel2 = rp.select_rows(shuffled, list(M.POPE_SPLITS), None, 2)
    assert sel2.equals(shuffled.groupby("split", sort=False).head(2).reset_index(drop=True))


def test_image_row_index_and_provider(rp: ModuleType, fake_ds: datasets.Dataset, fake_full: pd.DataFrame) -> None:
    rows = rp.image_row_index(fake_full)
    assert len(rows) == N_IMAGES
    for img, idx in rows.items():
        assert idx == int(fake_full.loc[fake_full["image_id"] == img, "row_index"].min())
        assert fake_ds[idx]["image_source"] == img
    provide = rp.make_image_provider(fake_ds, rows)
    img0 = image_id(0)
    assert provide(img0).convert("RGB").getpixel((0, 0)) == image_color(0)
    with pytest.raises(KeyError):
        provide("COCO_val2014_missing")
    bad = rp.make_image_provider(fake_ds, {img0: rows[image_id(1)]})
    with pytest.raises(ValueError, match="wrong dataset revision"):
        bad(img0)


def test_check_image_mode(rp: ModuleType) -> None:
    rp.check_image_mode("qwen", "letterbox", R1_1_NAMES)
    rp.check_image_mode("qwen", "native", ["original"])
    with pytest.raises(ValueError, match="only the condition"):
        rp.check_image_mode("qwen", "native", ["original", "no_image"])
    with pytest.raises(ValueError, match="qwen"):
        rp.check_image_mode("llava", "native", ["original"])


def test_plan_todo(rp: ModuleType, analysis: pd.DataFrame) -> None:
    sel = rp.select_rows(analysis, list(M.POPE_SPLITS), 3)
    r0, r1 = sel.iloc[0], sel.iloc[1]
    done = {("pope", r0.split, r0.question_id, "original"), ("pope", r0.split, r0.question_id, "no_image"),
            ("pope", r1.split, r1.question_id, "original")}
    assert rp.plan_todo(sel, ["original", "no_image"], done) == [(1, ["no_image"]), (2, ["original", "no_image"])]


def test_greedy_and_forward_time_summaries(rp: ModuleType) -> None:
    df = pd.DataFrame({
        "split": ["adversarial"] * 4, "question_id": ["1", "1", "2", "2"],
        "condition": ["original", "no_image", "original", "no_image"],
        "pred_answer": ["yes", "no", "no", "yes"],
        "greedy_text": [repr("Yes"), repr("No."), repr("Yes"), ""],
        "runtime_s": ["0.5", "0.1", "0.25", "0.3"],
    })
    g = rp.greedy_summary(df)
    assert (g["n"], g["agree"], g["n_items"], g["passed"]) == (3, 2, 2, False)
    assert g["by_condition"] == {"original": {"n": 2, "agree": 1}, "no_image": {"n": 1, "agree": 1}}
    assert g["disagreements"] == [{"split": "adversarial", "question_id": "2", "condition": "original",
                                   "greedy_text": "Yes", "pred_answer": "no"}]
    t = rp.forward_time_summary(df)
    assert t["image"] == {"n": 2, "mean_s": pytest.approx(0.375), "max_s": 0.5}
    assert t["text"] == {"n": 2, "mean_s": pytest.approx(0.2), "max_s": 0.3}
    assert t["by_condition"] == {"original": {"n": 2, "mean_s": pytest.approx(0.375), "max_s": 0.5},
                                 "no_image": {"n": 2, "mean_s": pytest.approx(0.2), "max_s": 0.3}}
    empty = rp.forward_time_summary(df.iloc[0:0])
    assert empty["image"] == {"n": 0, "mean_s": None, "max_s": None} and empty["by_condition"] == {}
    v = rp.visual_token_summary(df.assign(n_visual_tokens=["256", "0", "391", "0"]))
    assert v == {"original": {"n_rows": 2, "min": 256, "max": 391, "mean": 323.5},
                 "no_image": {"n_rows": 2, "min": 0, "max": 0, "mean": 0.0}}


def test_peak_alloc_gib(rp: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 3 * 2**29)
    assert rp.peak_alloc_gib("cuda", True) == pytest.approx(1.5)
    assert rp.peak_alloc_gib("cuda", False) is None  # a resume that loaded no model: not 0.0
    assert rp.peak_alloc_gib("cpu", True) is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert rp.peak_alloc_gib("cuda", True) is None


def test_cli_rejects_bad_names_before_writing(rp: ModuleType, tmp_path: Path, manifest_file: Path) -> None:
    out = tmp_path / "out" / "rows.csv"
    with pytest.raises(NotImplementedError, match="unknown model 'not_a_model'"):
        rp.main(["--model", "not_a_model", "--manifest", str(manifest_file), "--out", str(out)])
    assert rp.main(["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out),
                    "--conditions", "original,bogus"]) == 1
    assert rp.main(["--model", "qwen", "--manifest", str(tmp_path / "missing.csv"), "--out", str(out)]) == 1
    for bad in (["--conditions", "original,no_image", "--image-mode", "native"],
                ["--conditions", "rq1", "--image-mode", "native"]):
        assert rp.main(["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out), *bad]) == 1
    assert rp.main(["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out), "--conditions", "rq1"],
                   pool_manifest=tmp_path / "no_pool.csv") == 1
    assert not out.parent.exists()


def test_script_help_runs_standalone() -> None:
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120,
                          cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stderr
    assert "--min-free-gb" in proc.stdout and "--fallback-dtype" in proc.stdout
    assert "--image-mode" in proc.stdout and "--limit-per-split" in proc.stdout


def test_rq1_script_help_runs_standalone() -> None:
    proc = subprocess.run([sys.executable, str(RQ1_SCRIPT), "--help"], capture_output=True, text=True, timeout=120,
                          cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stderr
    assert "run_rq1.py" in proc.stdout and "default rq1" in proc.stdout
    assert "results/<model>/rq1/rows.csv" in proc.stdout


# --------------------------------------------------------------------------- end to end with the fake bundle

def test_end_to_end_rows_resume_and_meta(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                         analysis: pd.DataFrame, fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "results" / "qwen" / "exp" / "rows.csv"
    state = FakeState()
    assert run_cli(rp, manifest_file, out, state, fake_ds) == 0
    assert state.loads == [("qwen", "cpu", "float16")]

    rows = read_rows(out)
    assert list(rows.columns) == list(rp.ROW_COLUMNS) and rp.ROW_COLUMNS[0] == "benchmark"
    assert len(rows) == 24
    want = analysis.head(12)
    assert set(want["split"]) == {"adversarial"}
    order = list(dict.fromkeys(zip(rows["split"], rows["question_id"], strict=True)))
    assert order == list(zip(want["split"], want["question_id"], strict=True))  # manifest order
    assert rows["condition"].tolist() == ["original", "no_image"] * 12
    assert set(rows["benchmark"]) == {"pope"} and set(rows["dtype"]) == {"float16"}
    assert set(rows["model"]) == {"Qwen/Qwen2.5-VL-3B-Instruct"}
    assert rows.loc[rows["condition"] == "original", "n_visual_tokens"].eq("256").all()
    assert rows.loc[rows["condition"] == "no_image", "n_visual_tokens"].eq("0").all()
    for r in rows.itertuples(index=False):
        p, y, n = float(r.p_yes), float(r.yes_logit), float(r.no_logit)
        assert math.isfinite(p) and p == pytest.approx(1 / (1 + math.exp(n - y)), abs=1e-12)
        assert r.pred_answer == ("yes" if p > 0.5 else "no") and int(r.correct) == int(r.pred_answer == r.gt_answer)
    assert (rows["greedy_text"] != "").tolist() == [True] * 20 + [False] * 4  # first 10 questions

    meta_path = out.with_name("rows.meta.json")
    meta = read_meta(meta_path)
    assert meta["manifest"]["sha256"] == sha256_file(manifest_file)
    assert meta["manifest"]["name"] == "pope_analysis_fixture"
    assert {"name", "vram_total_gib", "vram_free_gib_start", "max_memory_allocated_gib_end"} <= set(meta["gpu"])
    assert {"gpu_name", "vram_total_gib", "vram_free_gib", "python", "torch"} <= set(meta["env"])
    assert meta["dtype"] == "float16" and meta["dtype_this_run"] == "float16"
    assert meta["dtype_probe"]["chosen"] == "float16" and meta["dtype_probe"]["dtypes_tried"] == ["float16"]
    for kind in ("image", "text"):
        assert isinstance(meta["s_per_forward"][kind], float) and meta["s_per_forward"][kind] >= 0
        assert meta["timing_this_run"][kind]["n"] == 12
    assert (meta["greedy_check"]["n"], meta["greedy_check"]["agree"], meta["greedy_check"]["passed"]) == (20, 20, True)
    assert meta["token_ids"] == {"yes_ids_used": YES_IDS, "no_ids_used": NO_IDS}
    assert meta["counts"]["n_rows_done"] == 24 and meta["counts"]["complete"] is True
    assert meta["counts"]["n_rows_written_this_run"] == 24
    assert meta["seed"] == 0 and meta["conditions"] == ["original", "no_image"] and meta["limit"] == 12
    assert meta["image_mode"] == "letterbox" and meta["limit_per_split"] is None and state.image_modes == ["letterbox"]
    assert meta["condition_params"]["original"] == {"canvas": "letterbox", "side": 448, "pad_fill": [0, 0, 0]}
    assert meta["condition_params"]["no_image"] == {"text_only": True}
    assert meta["visual_tokens"]["original"]["min"] == meta["visual_tokens"]["original"]["max"] == 256
    assert "run_pope.py" in meta["command"] and "--limit 12" in meta["command"]
    assert len(meta["runs"]) == 1
    assert "greedy check: 20/20 agree" in out.with_name("rows.log").read_text(encoding="utf-8")
    loads = meta["model_loads_this_run"]
    assert [d["dtype"] for d in loads] == ["float16"] and loads[0]["load_s"] >= 0
    assert meta["runs"][0]["model_loads"] == loads
    assert meta["gpu"]["max_memory_allocated_gib_end"] is None  # cpu
    assert "max_memory_allocated_gib" in meta["runs"][0]

    # Resume: nothing left to score, so no model load and no new rows; the meta keeps rows-based numbers.
    before = out.read_bytes()
    assert run_cli(rp, manifest_file, out, state, fake_ds) == 0
    assert out.read_bytes() == before
    assert state.loads == [("qwen", "cpu", "float16")]
    meta2 = read_meta(meta_path)
    assert meta2["counts"]["n_rows_written_this_run"] == 0 and meta2["counts"]["n_questions_scored_this_run"] == 0
    assert meta2["dtype"] == "float16" and meta2["dtype_this_run"] is None
    assert meta2["model_info_source"] == "previous meta" and meta2["token_ids"] == meta["token_ids"]
    assert meta2["s_per_forward"]["image"] == meta["s_per_forward"]["image"]
    assert meta2["greedy_check"]["agree"] == 20 and len(meta2["runs"]) == 2
    assert meta2["model_loads_this_run"] == [] and meta2["runs"][1]["model_loads"] == []
    assert meta2["runs"][0]["model_loads"] == loads  # the scoring run's load time survives the resume
    assert meta2["condition_params"] == meta["condition_params"]

    # A larger --limit scores only the new questions (no greedy check past the first 10).
    assert run_cli(rp, manifest_file, out, state, fake_ds, limit=14) == 0
    rows3 = read_rows(out)
    assert len(rows3) == 28 and rows3.iloc[:24].equals(rows)
    assert (rows3["greedy_text"].iloc[24:] == "").all()
    assert read_meta(meta_path)["counts"]["n_rows_written_this_run"] == 4


def test_resume_rescores_only_a_torn_row(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                         fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "exp" / "rows.csv"
    state = FakeState()
    assert run_cli(rp, manifest_file, out, state, fake_ds, limit=4) == 0
    full = read_rows(out)
    data = out.read_bytes()
    out.write_bytes(data[:-15])  # crash in the middle of the last row
    assert run_cli(rp, manifest_file, out, state, fake_ds, limit=4) == 0
    assert read_meta(out.with_name("rows.meta.json"))["counts"]["n_rows_written_this_run"] == 1
    again = read_rows(out)
    cols = ["split", "question_id", "condition", "p_yes", "pred_answer", "greedy_text"]
    assert again[cols].equals(full[cols])


@pytest.mark.parametrize(("flips", "code", "agree"), [(3, 2, 17), (2, 0, 18)])
def test_greedy_check_exit_code(rp: ModuleType, tmp_path: Path, manifest_file: Path, fake_ds: datasets.Dataset,
                                flips: int, code: int, agree: int) -> None:
    out = tmp_path / "exp" / "rows.csv"
    assert run_cli(rp, manifest_file, out, FakeState(flips=flips), fake_ds) == code
    g = read_meta(out.with_name("rows.meta.json"))["greedy_check"]
    assert (g["n"], g["agree"], g["passed"]) == (20, agree, code == 0)
    assert len(g["disagreements"]) == flips
    assert len(read_rows(out)) == 24  # rows are kept either way


def test_fp16_probe_falls_back(rp: ModuleType, tmp_path: Path, manifest_file: Path, fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "exp" / "rows.csv"
    state = FakeState(nan_dtypes={"float16"})
    assert run_cli(rp, manifest_file, out, state, fake_ds, limit=3) == 0
    assert [d for _, _, d in state.loads] == ["float16", "float32"] and state.unloads >= 1
    assert set(read_rows(out)["dtype"]) == {"float32"}
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["dtype"] == "float32" and meta["dtype_probe"]["dtypes_tried"] == ["float16", "float32"]
    assert [d["dtype"] for d in meta["model_loads_this_run"]] == ["float16", "float32"]
    with pytest.raises(RuntimeError, match="non-finite"):
        run_cli(rp, manifest_file, tmp_path / "exp2" / "rows.csv", FakeState(nan_dtypes={"float16", "float32"}),
                fake_ds, limit=3)


def test_nonfinite_question_falls_back_for_that_question_only(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                                              analysis: pd.DataFrame,
                                                              fake_ds: datasets.Dataset) -> None:
    limit = 6
    head = analysis.head(limit)
    counts = head["question"].value_counts()
    # a question past the N_PROBE warm-up questions whose text is unique in the selection
    pos = next(p for p in range(rp.N_PROBE, limit) if counts[head["question"].iloc[p]] == 1)
    bad = head.iloc[pos]
    state = FakeState(nan_fp16_questions={str(bad["question"])})
    out = tmp_path / "fb" / "rows.csv"
    assert run_cli(rp, manifest_file, out, state, fake_ds, limit=limit) == 0
    assert [d for _, _, d in state.loads] == ["float16", "float32", "float16"]  # back to fp16 afterwards
    assert state.unloads == 3  # fp16 before the fallback, fp32 after it, fp16 at the end
    rows = read_rows(out)
    assert len(rows) == 2 * limit and all(math.isfinite(float(v)) for v in rows["p_yes"])
    is_bad = (rows["split"] == bad["split"]) & (rows["question_id"] == bad["question_id"])
    assert set(rows.loc[is_bad, "dtype"]) == {"float32"} and set(rows.loc[~is_bad, "dtype"]) == {"float16"}
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["fallbacks"] == [{"split": bad["split"], "question_id": bad["question_id"], "from": "float16",
                                  "to": "float32", "conditions": ["original"], "scope": "question"}]
    assert meta["fallback_scope"] == "question" and meta["dtype"] == "float16"
    assert meta["dtypes_in_rows"] == ["float16", "float32"]
    assert [d["dtype"] for d in meta["model_loads_this_run"]] == ["float16", "float32", "float16"]
    assert meta["memory_guard_this_run"]["enabled"] is False and meta["aborted"] is None  # cpu
    assert "for this question only" in out.with_name("rows.log").read_text(encoding="utf-8")
    # every other question is scored exactly as in a run without the NaN question
    clean = tmp_path / "clean" / "rows.csv"
    assert run_cli(rp, manifest_file, clean, FakeState(), fake_ds, limit=limit) == 0
    c = read_rows(clean)
    cols = [col for col in rp.ROW_COLUMNS if col != "runtime_s"]  # wall time differs between runs
    assert rows.loc[~is_bad, cols].reset_index(drop=True).equals(c.loc[~is_bad, cols].reset_index(drop=True))
    # no fallback dtype to go to: the non-finite question is an error
    with pytest.raises(RuntimeError, match="non-finite logits in float16"):
        run_cli(rp, manifest_file, tmp_path / "same" / "rows.csv",
                FakeState(nan_fp16_questions=state.nan_fp16_questions), fake_ds, "--fallback-dtype", "float16",
                limit=limit)


def test_progress_memory(rp: ModuleType) -> None:
    m = {"allocated_gib": 7.02, "reserved_gib": 7.1, "max_allocated_gib": 7.07, "free_gib": 3.63, "total_gib": 11.94}
    assert rp.progress_memory({}) == ""
    assert rp.progress_memory({0: m}) == "; alloc 7.02 GiB, reserved 7.10 GiB, peak 7.07 GiB, free 3.63 of 11.94 GiB"
    two = rp.progress_memory({1: m, 0: m})
    assert two.startswith("; GPU 0: alloc 7.02 GiB") and "; GPU 1: alloc 7.02 GiB" in two


class FakeMemory:
    """A fake cuda_memory() for run_pope: one snapshot per call from `free` / `reserved` lists (last repeats)."""

    def __init__(self, free: list[float], reserved: list[float] | None = None) -> None:
        self.free, self.reserved = list(free), list(reserved or [7.1])
        self.calls = 0

    def __call__(self, index: int = 0) -> dict[str, float]:
        self.calls += 1
        free = self.free.pop(0) if len(self.free) > 1 else self.free[0]
        reserved = self.reserved.pop(0) if len(self.reserved) > 1 else self.reserved[0]
        return {"allocated_gib": 7.0, "reserved_gib": reserved, "max_allocated_gib": 7.05, "free_gib": free,
                "total_gib": 11.94}


@pytest.fixture()
def fake_cuda_run(rp: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run on a pretend CUDA device without touching a GPU; returns a setter for the fake memory readings."""
    monkeypatch.setattr(rp, "resolve_device", lambda name: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(rp, "check_free_vram", lambda min_gb, device_index=0: 14.5)

    def set_memory(fake: FakeMemory) -> FakeMemory:
        monkeypatch.setattr(rp, "cuda_memory", fake)
        return fake

    return set_memory


def cuda_argv(manifest: Path, out: Path, limit: int) -> list[str]:
    return ["--model", "qwen", "--manifest", str(manifest), "--out", str(out), "--device", "cuda", "--dtype",
            "float16", "--limit", str(limit)]


def test_memory_guard_stops_cleanly_and_the_run_resumes(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                                        fake_ds: datasets.Dataset, fake_cuda_run: Any) -> None:
    out = tmp_path / "guard" / "rows.csv"
    # baseline after warm-up, then one reading per question: free VRAM drops below 0.5 GiB after question 4
    fake = fake_cuda_run(FakeMemory(free=[3.6, 3.6, 3.6, 3.6, 0.3]))
    assert rp.main(cuda_argv(manifest_file, out, 6), loader=make_loader(FakeState()), dataset=fake_ds) == \
        rp.EXIT_VRAM_ABORT == 3
    assert fake.calls == 5
    rows = read_rows(out)
    assert len(rows) == 4 * 2  # only whole questions
    meta = read_meta(out.with_name("rows.meta.json"))
    assert "only 0.30 GiB VRAM free on GPU 0 after" in meta["aborted"]
    assert meta["runs"][-1]["aborted"] == meta["aborted"]
    assert meta["counts"]["complete"] is False and meta["counts"]["n_rows_done"] == 8
    assert (meta["counts"]["n_questions_scored_this_run"], meta["counts"]["n_questions_todo_this_run"]) == (4, 6)
    g = meta["memory_guard_this_run"]
    assert (g["enabled"], g["n_checks"], g["device_indices"], g["baseline_reserved_gib"]) == (True, 4, [0], {"0": 7.1})
    assert g["last"]["0"]["free_gib"] == 0.3
    log_text = out.with_name("rows.log").read_text(encoding="utf-8")
    assert "ABORTING the run" in log_text and "[4/6]" in log_text and "free 0.30 of 11.94 GiB" in log_text
    assert "exit code 3" in log_text

    # Resume with enough free VRAM: only the two missing questions are scored, and the rows equal a straight run.
    fake_cuda_run(FakeMemory(free=[3.6]))
    assert rp.main(cuda_argv(manifest_file, out, 6), loader=make_loader(FakeState()), dataset=fake_ds) == 0
    resumed = read_rows(out)
    assert len(resumed) == 12 and resumed.iloc[:8].equals(rows)
    straight = tmp_path / "straight" / "rows.csv"
    assert rp.main(cuda_argv(manifest_file, straight, 6), loader=make_loader(FakeState()), dataset=fake_ds) == 0
    assert p_yes_by_key(resumed) == p_yes_by_key(read_rows(straight))
    meta2 = read_meta(out.with_name("rows.meta.json"))
    assert meta2["aborted"] is None and meta2["counts"]["complete"] is True
    assert [r["aborted"] for r in meta2["runs"]] == [meta["aborted"], None]


def test_memory_guard_warns_once_on_growth_in_a_run(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                                   fake_ds: datasets.Dataset, fake_cuda_run: Any) -> None:
    out = tmp_path / "growth" / "rows.csv"
    fake_cuda_run(FakeMemory(free=[3.6], reserved=[7.1, 7.1, 8.6, 8.9, 9.4]))
    assert rp.main(cuda_argv(manifest_file, out, 5), loader=make_loader(FakeState()), dataset=fake_ds) == 0
    log_text = out.with_name("rows.log").read_text(encoding="utf-8")
    assert log_text.count("GPU MEMORY GROWTH") == 1 and "reserved 8.60 GiB is 1.50 GiB above" in log_text
    assert "[5/5]" in log_text and "reserved 9.40 GiB" in log_text  # the memory is on the progress line
    g = read_meta(out.with_name("rows.meta.json"))["memory_guard_this_run"]
    assert g["warned_growth"] is True and g["max_reserved_growth_gib"]["0"] == pytest.approx(2.3)
    assert g["aborted"] is None and g["n_checks"] == 5


def test_splits_filter_and_model_guard(rp: ModuleType, tmp_path: Path, manifest_file: Path, analysis: pd.DataFrame,
                                       fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "exp" / "rows.csv"
    assert run_cli(rp, manifest_file, out, FakeState(), fake_ds, "--splits", "popular",
                   "--conditions", "with_image", limit=3) == 0
    rows = read_rows(out)
    want = analysis[analysis["split"] == "popular"].head(3)
    assert list(zip(rows["split"], rows["question_id"], strict=True)) == \
        list(zip(want["split"], want["question_id"], strict=True))
    assert set(rows["condition"]) == {"original"}  # alias mapped
    out.write_text(out.read_text(encoding="utf-8").replace("Qwen/Qwen2.5-VL-3B-Instruct", "other/model"),
                   encoding="utf-8")
    with pytest.raises(ValueError, match="other/model"):
        run_cli(rp, manifest_file, out, FakeState(), fake_ds, "--splits", "popular", limit=3)


# --------------------------------------------------------------------------- RQ1 conditions, run_rq1, native mode

def p_yes_by_key(df: pd.DataFrame) -> dict[tuple[str, str, str], str]:
    return {(r.split, r.question_id, r.condition): r.p_yes for r in df.itertuples(index=False)}


def test_run_rq1_all_conditions_and_meta(rq1: ModuleType, tmp_path: Path, manifest_file: Path, pool_file: Path,
                                         analysis: pd.DataFrame, noisy_ds: datasets.Dataset) -> None:
    out = tmp_path / "rq1" / "rows.csv"
    state = FakeState()
    assert run_cli(rq1, manifest_file, out, state, noisy_ds, limit=4, pool=pool_file) == 0
    rows = read_rows(out)
    assert len(rows) == 4 * 7 and rows["condition"].tolist() == R1_1_NAMES * 4
    assert all(math.isfinite(float(v)) for v in rows["p_yes"])
    vis = rows.groupby("condition")["n_visual_tokens"].agg(set).to_dict()
    assert vis == {c: ({"0"} if c == "no_image" else {"256"}) for c in R1_1_NAMES}
    # the fake logits hash the pixels shown, so the six image conditions show (almost surely) different images
    for _, g in rows.groupby(["split", "question_id"]):
        p = dict(zip(g["condition"], g["p_yes"], strict=True))
        assert len({p[c] for c in R1_1_NAMES[:6]}) >= 5
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["script"] == "scripts/run_rq1.py" and meta["command"].startswith("scripts/run_rq1.py ")
    assert meta["conditions"] == R1_1_NAMES and meta["counts"]["complete"] is True
    cp = meta["condition_params"]
    assert list(cp) == R1_1_NAMES
    assert cp["gray"]["fill"] == [0, 0, 0]  # the bundle's pad fill
    assert (cp["blur_low"]["radius_px"], cp["blur_high"]["radius_px"]) == (4.0, 16.0)
    assert cp["shuffle4"]["tile_px"] == 112 and cp["shuffle4"]["never_identity"] is True
    ri = cp["random_image"]
    assert ri["pool_manifest"] == "pope_full_fixture" and ri["pool_size"] == N_IMAGES
    assert ri["pool_manifest_sha256"] == sha256_file(pool_file) and "own image_id" in ri["exclusion_rule"]
    ex = ri["exclusion_over_selection"]
    assert ex["n_records"] == 4 and 1 <= ex["removed_min"] <= ex["removed_mean"] <= ex["removed_max"] < N_IMAGES
    assert set(meta["s_per_forward"]["detail"]["by_condition"]) == set(R1_1_NAMES)
    assert meta["greedy_check"]["n"] == 28 and meta["greedy_check"]["passed"] is True


def test_rq1_conditions_independent_of_manifest_and_order(rq1: ModuleType, tmp_path: Path, manifest_file: Path,
                                                          pool_file: Path, analysis: pd.DataFrame,
                                                          fake_full: pd.DataFrame,
                                                          noisy_ds: datasets.Dataset) -> None:
    out_a = tmp_path / "a" / "rows.csv"
    assert run_cli(rq1, manifest_file, out_a, FakeState(), noisy_ds, "--limit-per-split", "2", limit=None,
                   pool=pool_file) == 0
    a = read_rows(out_a)
    assert len(a) == 3 * 2 * 7
    # Manifest B: the same questions in reverse order, mixed with other rows of the full fixture manifest.
    keys = set(zip(a["split"], a["question_id"], strict=True))
    shared = fake_full[[k in keys for k in zip(fake_full["split"], fake_full["question_id"], strict=True)]]
    others = fake_full[[k not in keys for k in zip(fake_full["split"], fake_full["question_id"], strict=True)]]
    other = pd.concat([others.head(3), shared.iloc[::-1]])
    path_b = tmp_path / "manifests" / "other_order.csv"
    M.write_bytes_atomic(path_b, M.manifest_csv_bytes(other, M.MANIFEST_COLUMNS))
    out_b = tmp_path / "b" / "rows.csv"
    assert run_cli(rq1, path_b, out_b, FakeState(), noisy_ds, limit=None, pool=pool_file) == 0
    pa, pb = p_yes_by_key(a), p_yes_by_key(read_rows(out_b))
    assert set(pa) <= set(pb)
    assert {k: pb[k] for k in pa} == pa  # every condition, incl. shuffle4 and random_image, is the same


def test_native_mode_rows_meta_and_guard(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                         fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "native" / "rows.csv"
    state = FakeState()
    assert run_cli(rp, manifest_file, out, state, fake_ds, "--conditions", "original", "--image-mode", "native",
                   limit=5) == 0
    assert state.image_modes == ["native"]
    rows = read_rows(out)
    assert len(rows) == 5 and set(rows["condition"]) == {"original"}
    want = native_tokens(fake_ds[0]["image"])  # every fixture image has the same size
    assert set(rows["n_visual_tokens"]) == {str(want)} and want != 256
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["image_mode"] == "native" and meta["model_info"]["image_mode"] == "native"
    assert meta["visual_tokens"]["original"] == {"n_rows": 5, "min": want, "max": want, "mean": float(want)}
    assert meta["condition_params"]["original"]["canvas"].startswith("native")
    # one file per image mode: a letterbox run into the native file is refused (and vice versa)
    with pytest.raises(ValueError, match="image mode"):
        run_cli(rp, manifest_file, out, FakeState(), fake_ds, "--conditions", "original", limit=5)
    lb = tmp_path / "letterbox" / "rows.csv"
    assert run_cli(rp, manifest_file, lb, FakeState(), fake_ds, "--conditions", "original", limit=2) == 0
    with pytest.raises(ValueError, match="image mode"):
        run_cli(rp, manifest_file, lb, FakeState(), fake_ds, "--conditions", "original", "--image-mode", "native",
                limit=2)


# --------------------------------------------------------------------------- --device-map

def test_parse_args_device_map(rp: ModuleType) -> None:
    assert rp.parse_args(["--model", "llava", "--manifest", "m"]).device_map == "none"
    assert rp.parse_args(["--model", "llava", "--manifest", "m", "--device-map", "auto"]).device_map == "auto"
    with pytest.raises(SystemExit):
        rp.parse_args(["--model", "llava", "--manifest", "m", "--device-map", "balanced"])
    assert rp.device_map_value("none") is None and rp.device_map_value("auto") == "auto"
    assert rp.loader_kwargs("letterbox", None) == {"image_mode": "letterbox"}  # injected loaders need no kwarg
    assert rp.loader_kwargs("letterbox", "auto") == {"image_mode": "letterbox", "device_map": "auto"}


def test_vram_guard_checks_every_gpu_under_a_device_map(rp: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    free = {0: 14.5, 1: 14.5}
    checked: list[tuple[float, int]] = []

    def fake_check(min_gb: float, device_index: int = 0) -> float:
        checked.append((min_gb, device_index))
        if free[device_index] < min_gb:
            raise RuntimeError(f"only {free[device_index]} GiB free on GPU {device_index}")
        return free[device_index]

    monkeypatch.setattr(rp, "check_free_vram", fake_check)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert rp.guarded_gpus(None) == [0] and rp.guarded_gpus("auto") == [0, 1]
    assert rp.vram_guard(9.0, None) == [14.5] and checked == [(9.0, 0)]
    assert rp.vram_guard(9.0, "auto") == [14.5, 14.5] and checked[-2:] == [(9.0, 0), (9.0, 1)]
    free[1] = 4.0  # the second T4 busy: the spread model would not fit
    with pytest.raises(RuntimeError, match="GPU 1"):
        rp.vram_guard(9.0, "auto")
    assert rp.vram_guard(9.0, None) == [14.5]  # the single-device guard only looks at GPU 0


def test_device_map_auto_is_passed_to_the_loader_and_recorded(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                                              fake_ds: datasets.Dataset,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    # Pretend to be on CUDA with two GPUs, without touching a GPU (is_available False: no CUDA queries).
    monkeypatch.setattr(rp, "resolve_device", lambda name: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    checked: list[int] = []
    monkeypatch.setattr(rp, "check_free_vram", lambda min_gb, device_index=0: checked.append(device_index) or 14.5)
    state, maps = FakeState(), []
    base = make_loader(state)

    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox",
               device_map: str | None = None) -> FakeBundle:
        maps.append(device_map)
        return base(name, device, dtype, image_mode)

    out = tmp_path / "auto" / "rows.csv"
    argv = ["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out), "--device", "cuda",
            "--dtype", "float16", "--device-map", "auto", "--limit", "3"]
    assert rp.main(argv, loader=loader, dataset=fake_ds) == 0
    assert maps == ["auto"] and state.loads == [("qwen", "cuda", "float16")] and checked == [0, 1]
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["device_map"] == "auto" and meta["runs"][-1]["device_map"] == "auto"
    assert meta["gpu"]["min_free_gb_required"] == 9.0 and meta["gpu"]["min_free_gb_checked_on"] == [0, 1]
    assert len(read_rows(out)) == 6
    # --device-map none (default): the loader gets no device_map kwarg and only GPU 0 is guarded
    state2, checked[:] = FakeState(), []
    out2 = tmp_path / "single" / "rows.csv"
    argv2 = ["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out2), "--device", "cuda",
             "--dtype", "float16", "--limit", "3"]
    assert rp.main(argv2, loader=make_loader(state2), dataset=fake_ds) == 0
    assert checked == [0] and read_meta(out2.with_name("rows.meta.json"))["device_map"] is None


def test_device_map_auto_needs_cuda(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                    fake_ds: datasets.Dataset) -> None:
    state = FakeState()
    out = tmp_path / "cpu_auto" / "rows.csv"
    assert run_cli(rp, manifest_file, out, state, fake_ds, "--device-map", "auto", limit=2) == 1
    assert state.loads == [] and not out.exists()


# --------------------------------------------------------------------------- git state at run start (H4)

def _git(repo: Path, *args: str) -> str:
    # Identity and signing set per command, so the user's git config is neither needed nor changed.
    cmd = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
           "-c", "init.defaultBranch=main", "-c", "core.autocrlf=false", *args]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True, timeout=60).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_meta_records_the_git_state_of_each_run_start(rp: ModuleType, tmp_path: Path, manifest_file: Path,
                                                      fake_ds: datasets.Dataset,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "proj"  # stands in for the project repo; outputs and the manifest live outside it
    code = repo / "vlmhall" / "mod.py"
    code.parent.mkdir(parents=True)
    code.write_text("v = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    start_head = _git(repo, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(vio, "PROJECT_ROOT", repo)
    state = FakeState()
    base = make_loader(state)

    def loader_that_commits(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> FakeBundle:
        # Mid-run (after the start, before the meta is written): a new commit, then an uncommitted edit.
        code.write_text("v = 2\n", encoding="utf-8")
        _git(repo, "commit", "-q", "-am", "during the run")
        code.write_text("v = 3\n", encoding="utf-8")
        return base(name, device, dtype, image_mode)

    out = tmp_path / "git" / "rows.csv"
    argv = ["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out), "--device", "cpu",
            "--dtype", "float16"]
    assert rp.main([*argv, "--limit", "2"], loader=loader_that_commits, dataset=fake_ds) == 0
    mid_head = _git(repo, "rev-parse", "HEAD").strip()
    assert mid_head != start_head and len(state.loads) == 1
    later = {"git_commit": mid_head, "git_dirty": True, "git_dirty_paths": 1}
    assert vio.git_state() == later  # what capturing at write time would have recorded

    meta = read_meta(out.with_name("rows.meta.json"))
    first = {"git_commit": start_head, "git_dirty": False, "git_dirty_paths": 0}
    assert {k: meta[k] for k in vio.GIT_FIELDS} == first
    assert len(meta["runs"]) == 1 and {k: meta["runs"][0][k] for k in vio.GIT_FIELDS} == first

    # Resume with a larger --limit from the newer (dirty) code: top level and the new runs[] entry record it,
    # the first segment keeps its own commit.
    assert rp.main([*argv, "--limit", "3"], loader=make_loader(state), dataset=fake_ds) == 0
    meta2 = read_meta(out.with_name("rows.meta.json"))
    assert {k: meta2[k] for k in vio.GIT_FIELDS} == later
    assert [{k: r[k] for k in vio.GIT_FIELDS} for r in meta2["runs"]] == [first, later]
    assert meta2["counts"]["n_rows_written_this_run"] == 2 and len(read_rows(out)) == 6
    assert "git at start: " in out.with_name("rows.log").read_text(encoding="utf-8")
