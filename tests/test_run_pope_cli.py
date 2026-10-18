"""scripts/run_pope.py offline: CLI parsing, output paths, selection, and end-to-end runs with a fake bundle.

The fake bundle gives deterministic logits from the prompt text, so run_pope runs on the T4a fixture manifest
(tests.fixtures.fake_pope + vlmhall.manifests.build_analysis) into a tmp dir with no download and no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
import pandas as pd
import pytest
import torch

from tests.fixtures.fake_pope import make_fake_pope
from vlmhall import manifests as M
from vlmhall import models
from vlmhall.io import sha256_file
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_pope.py"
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
def fake_ds() -> datasets.Dataset:
    return make_fake_pope(N_IMAGES)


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
    flips: int = 0  # the first `flips` greedy generations contradict the logit answer
    loads: list[tuple[str, str, str]] = field(default_factory=list)
    forwards: int = 0
    unloads: int = 0


class FakeTokenizer:
    def convert_ids_to_tokens(self, i: int) -> str:
        return f"tok{i}"


class FakeBundle:
    def __init__(self, dtype: str, state: FakeState) -> None:
        self.name, self.model_id, self.dtype = "qwen", models.MODEL_IDS["qwen"], dtype
        self.device = torch.device("cpu")
        self.image_side, self.pad_fill, self.n_layers = 448, (0, 0, 0), 3
        self.yes_ids, self.no_ids = YES_IDS, NO_IDS
        self.token_report = {"yes_ids_used": YES_IDS, "no_ids_used": NO_IDS}
        self.tokenizer = FakeTokenizer()
        self.state = state

    def build_inputs(self, question: str, image: Any) -> ModelInputs:
        n = 0 if image is None else 256
        if image is not None:
            assert image.size == (448, 448)
        return ModelInputs(tensors={"input_ids": torch.zeros(1, n + 10, dtype=torch.long)},
                           prompt=("<img>" if image is not None else "") + question, n_visual_tokens=n,
                           image_token_positions=list(range(5, 5 + n)))

    def _logits(self, inputs: ModelInputs) -> torch.Tensor:
        if self.dtype in self.state.nan_dtypes:
            return torch.full((VOCAB,), float("nan"))
        gap = (zlib.crc32(inputs.prompt.encode()) % 2001) / 100.0 - 10.0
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
                "image_side": self.image_side, "token_ids": self.token_report}

    def unload(self) -> None:
        self.state.unloads += 1


def make_loader(state: FakeState) -> Any:
    def loader(name: str, device: str, dtype: str) -> FakeBundle:
        state.loads.append((name, device, dtype))
        return FakeBundle(dtype, state)

    return loader


def run_cli(rp: ModuleType, manifest: Path, out: Path, state: FakeState, ds: datasets.Dataset,
            *extra: str, limit: int = 12) -> int:
    argv = ["--model", "qwen", "--manifest", str(manifest), "--limit", str(limit), "--out", str(out),
            "--device", "cpu", "--dtype", "float16", "--fallback-dtype", "float32", *extra]
    return rp.main(argv, loader=make_loader(state), dataset=ds)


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
    a = rp.parse_args(["--model", "qwen", "--manifest", "m", "--limit", "20", "--min-free-gb", "0", "--seed", "3",
                       "--device", "cuda", "--dtype", "bfloat16", "--splits", "popular"])
    assert (a.limit, a.min_free_gb, a.seed, a.device, a.dtype, a.splits) == (20, 0.0, 3, "cuda", "bfloat16", "popular")
    for bad in (["--limit", "0"], ["--device", "tpu"], ["--dtype", "int8"], ["--fallback-dtype", "auto"]):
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


def test_select_rows_keeps_manifest_order(rp: ModuleType, analysis: pd.DataFrame) -> None:
    first = rp.select_rows(analysis, list(M.POPE_SPLITS), 5)
    assert first.equals(analysis.head(5).reset_index(drop=True))
    assert set(first["split"]) == {"adversarial"}  # the analysis manifest lists adversarial first
    pop = rp.select_rows(analysis, ["popular"], 3)
    assert pop.equals(analysis[analysis["split"] == "popular"].head(3).reset_index(drop=True))
    assert len(rp.select_rows(analysis, ["random", "popular"], None)) == 2 * N_ANALYSIS // 3


def test_item_seed_and_plan_todo(rp: ModuleType, analysis: pd.DataFrame) -> None:
    assert rp.item_seed(0, "adversarial", "7") == rp.item_seed(0, "adversarial", "7")
    assert len({rp.item_seed(0, "adversarial", "7"), rp.item_seed(1, "adversarial", "7"),
                rp.item_seed(0, "popular", "7"), rp.item_seed(0, "adversarial", "8")}) == 4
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
    empty = rp.forward_time_summary(df.iloc[0:0])
    assert empty["image"] == {"n": 0, "mean_s": None, "max_s": None}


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
    with pytest.raises(NotImplementedError, match="Phase 1"):
        rp.main(["--model", "internvl", "--manifest", str(manifest_file), "--out", str(out)])
    assert rp.main(["--model", "qwen", "--manifest", str(manifest_file), "--out", str(out),
                    "--conditions", "original,bogus"]) == 1
    assert rp.main(["--model", "qwen", "--manifest", str(tmp_path / "missing.csv"), "--out", str(out)]) == 1
    assert not out.parent.exists()


def test_script_help_runs_standalone() -> None:
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120,
                          cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stderr
    assert "--min-free-gb" in proc.stdout and "--fallback-dtype" in proc.stdout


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
