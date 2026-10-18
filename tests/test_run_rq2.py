"""scripts/run_rq2.py offline: condition names, log p(gt), the RQ1 comparison, and end-to-end runs on a fake bundle.

The fake bundle wraps a tiny random Qwen2 text backbone (3 decoder layers, float32, sdpa as loaded) built under a fixed
seed: its "image tokens" are designated positions whose token ids come from a CRC of the canvas pixels, so the real
vlmhall.attention capture and knockout hooks run on a real decoder, on CPU, with no download. The RQ1 reference rows
come from scripts/run_pope.py with the same fake model (sdpa), so the eager unmasked p_yes can be compared with them.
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
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from tests.fixtures.fake_pope import make_fake_pope
from vlmhall import attention as att
from vlmhall import manifests as M
from vlmhall import models
from vlmhall.io import sha256_file
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_rq2.py"
SEED = 20261018
N_LAYERS = 3
VOCAB = 64
N_IMG = 6  # designated image-token positions 1..6
N_QUESTION_TOKENS = 5
ANSWER_TOKEN = 5  # the last prompt token (the answer position)
YES_IDS, NO_IDS = [1, 2], [3]
MODEL = "internvl"
MODEL_ID = models.MODEL_IDS[MODEL]
N_IMAGES = 4
N_ANALYSIS = 36


@pytest.fixture(scope="module")
def rq2() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_rq2", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def tiny() -> nn.Module:
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      initializer_range=0.2, bos_token_id=0, eos_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return Qwen2ForCausalLM(cfg).eval()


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
    nan_fp16_questions: set[str] = field(default_factory=set)  # every float16 forward of these questions is NaN
    loads: list[tuple[str, str, str]] = field(default_factory=list)
    device_maps: list[str | None] = field(default_factory=list)
    forwards: int = 0
    unloads: int = 0


class FakeTokenizer:
    def convert_ids_to_tokens(self, i: int) -> str:
        return f"tok{i}"


def _tokens(data: bytes, n: int) -> list[int]:
    gen = torch.Generator().manual_seed(zlib.crc32(data))
    return torch.randint(6, VOCAB, (n,), generator=gen).tolist()


class FakeBundle:
    """A ModelBundle stand-in around the shared tiny model (the dtype is a label; the weights stay float32)."""

    def __init__(self, dtype: str, state: FakeState, model: nn.Module) -> None:
        self.name, self.model_id, self.dtype = MODEL, MODEL_ID, dtype
        self.model = model
        self.device = torch.device("cpu")
        self.image_side, self.pad_fill, self.n_layers = 448, (0, 0, 0), N_LAYERS
        self.image_mode = "letterbox"
        self.yes_ids, self.no_ids = YES_IDS, NO_IDS
        self.token_report = {"yes_ids_used": YES_IDS, "no_ids_used": NO_IDS}
        self.tokenizer = FakeTokenizer()
        self.state = state

    def build_inputs(self, question: str, image: Any) -> ModelInputs:
        assert image is not None and image.size == (448, 448)
        ids = [0, *_tokens(image.tobytes(), N_IMG), *_tokens(question.encode(), N_QUESTION_TOKENS), ANSWER_TOKEN]
        return ModelInputs(tensors={"input_ids": torch.tensor([ids], dtype=torch.long)}, prompt=question,
                           n_visual_tokens=N_IMG, image_token_positions=list(range(1, 1 + N_IMG)))

    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        self.state.forwards += 1
        if self.dtype == "float16" and inputs.prompt in self.state.nan_fp16_questions:
            return torch.full((VOCAB,), float("nan"))
        with torch.inference_mode():
            return self.model(**inputs.tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()

    def greedy_generate(self, inputs: ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
        logits = self.next_token_logits(inputs)
        yes = bool(torch.logsumexp(logits[YES_IDS], 0) > logits[NO_IDS[0]])
        return ([1], "Yes") if yes else ([3], "No")

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "n_layers": self.n_layers,
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "image_mode": self.image_mode,
                "token_ids": self.token_report}

    def unload(self) -> None:
        self.state.unloads += 1


def make_loader(state: FakeState, model: nn.Module) -> Any:
    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox",
               device_map: str | None = None) -> FakeBundle:
        assert image_mode == "letterbox"
        state.loads.append((name, device, dtype))
        state.device_maps.append(device_map)
        return FakeBundle(dtype, state, model)

    return loader


def argv_for(manifest: Path, out: Path, *extra: str, limit: int | None = 3, rq1_rows: Path | None = None,
             device: str = "cpu") -> list[str]:
    """--dtype is left at auto (float16 on cuda, float32 on cpu); --rq1-rows always points into the test's tmp dir,
    never at results/."""
    argv = ["--model", MODEL, "--manifest", str(manifest), "--out", str(out), "--device", device,
            "--rq1-rows", str(rq1_rows if rq1_rows is not None else out.parent / "no_rq1.csv"), *extra]
    return argv + (["--limit", str(limit)] if limit is not None else [])


def run_cli(rq2: ModuleType, manifest: Path, out: Path, state: FakeState, ds: datasets.Dataset, model: nn.Module,
            *extra: str, limit: int | None = 3, rq1_rows: Path | None = None, n_layers: int = N_LAYERS,
            device: str = "cpu") -> int:
    return rq2.main(argv_for(manifest, out, *extra, limit=limit, rq1_rows=rq1_rows, device=device),
                    loader=make_loader(state, model), dataset=ds, n_layers_of=lambda name: n_layers)


def read_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def read_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def hook_snapshot(model: nn.Module) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    return [(tuple(layer.self_attn._forward_hooks), tuple(layer.self_attn._forward_pre_hooks))
            for layer in att.decoder_layers(model)]


def no_runtime(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["runtime_s"]).reset_index(drop=True)


# --------------------------------------------------------------------------- pure helpers

def test_condition_names(rq2: ModuleType) -> None:
    assert rq2.rq2_conditions(3) == ["rq2_unmasked", "knockout_L00", "knockout_L01", "knockout_L02"]
    c36 = rq2.rq2_conditions(36)
    assert len(c36) == 37 and c36[-1] == "knockout_L35" and len(set(c36)) == 37
    assert rq2.knockout_condition(7) == "knockout_L07" and rq2.knockout_condition(123) == "knockout_L123"
    for layer in (0, 9, 35, 123):
        assert rq2.knockout_layer(rq2.knockout_condition(layer)) == layer
    assert rq2.knockout_layer("rq2_unmasked") is None
    for bad in ("knockout_L7", "knockout_L007", "knockout_L", "knockout_Lx1", "knockout_L²3", "original", ""):
        with pytest.raises(ValueError):
            rq2.knockout_layer(bad)
    for bad_n in (0, -1, 2.5):
        with pytest.raises(ValueError):
            rq2.rq2_conditions(bad_n)
    with pytest.raises(ValueError):
        rq2.knockout_condition(-1)


def test_log_p_gt(rq2: ModuleType) -> None:
    y, n = 1.5, -0.5
    lp_yes, lp_no = rq2.log_p_gt(y, n, "yes"), rq2.log_p_gt(y, n, " No ")
    assert lp_yes == pytest.approx(-math.log1p(math.exp(n - y)), abs=1e-12)
    assert lp_no == pytest.approx(-math.log1p(math.exp(y - n)), abs=1e-12)
    assert math.exp(lp_yes) + math.exp(lp_no) == pytest.approx(1.0, abs=1e-12)
    assert math.exp(lp_yes) == pytest.approx(rq2.p_yes(y, n), abs=1e-12)  # the same 2-way softmax as p_yes
    assert rq2.log_p_gt(3.0, 3.0, "yes") == pytest.approx(math.log(0.5), abs=1e-12)
    assert rq2.log_p_gt(100.0, -100.0, "no") == pytest.approx(-200.0, abs=1e-9)  # no underflow to -inf
    with pytest.raises(ValueError):
        rq2.log_p_gt(0.0, 0.0, "maybe")


def test_rq1_reference_and_comparison(rq2: ModuleType) -> None:
    rq1 = pd.DataFrame({"benchmark": ["pope"] * 4, "split": ["adversarial", "adversarial", "popular", "adversarial"],
                        "question_id": ["1", "2", "1", "1"],
                        "condition": ["original", "original", "original", "no_image"],
                        "model": [MODEL_ID, MODEL_ID, "other/model", MODEL_ID],
                        "p_yes": ["0.25", "0.5", "0.9", "0.1"], "dtype": ["float16"] * 4})
    ref = rq2.rq1_reference(rq1, MODEL_ID)
    assert ref == {("pope", "adversarial", "1"): {"p_yes": 0.25, "dtype": "float16"},
                   ("pope", "adversarial", "2"): {"p_yes": 0.5, "dtype": "float16"}}
    assert rq2.rq1_reference(rq1.iloc[0:0], MODEL_ID) == {}
    with pytest.raises(ValueError, match="dtype"):
        rq2.rq1_reference(rq1.drop(columns="dtype"), MODEL_ID)
    un = pd.DataFrame({"benchmark": ["pope"] * 3, "split": ["adversarial", "adversarial", "random"],
                       "question_id": ["1", "2", "1"], "p_yes": ["0.255", "0.52", "0.3"], "dtype": ["bfloat16"] * 3})
    c = rq2.rq1_comparison(un, ref)
    assert (c["n_unmasked_rows"], c["n_matched"], c["n_over_tolerance"], c["within_tolerance"]) == (3, 2, 1, False)
    assert c["max_abs_diff"] == pytest.approx(0.02) and c["mean_abs_diff"] == pytest.approx(0.0125)
    assert (c["rq2_dtypes"], c["rq1_dtypes"], c["tolerance"]) == (["bfloat16"], ["float16"], 1e-2)
    none = rq2.rq1_comparison(un, {})
    assert (none["n_matched"], none["max_abs_diff"], none["mean_abs_diff"], none["within_tolerance"]) == \
        (0, None, None, None)
    assert rq2.rq1_comparison(un.head(1), ref)["within_tolerance"] is True


def test_row_table_helpers(rq2: ModuleType) -> None:
    df = pd.DataFrame({"benchmark": ["pope"] * 4, "split": ["random"] * 4, "question_id": ["1", "1", "1", "2"],
                       "condition": ["rq2_unmasked", "knockout_L00", "knockout_L01", "rq2_unmasked"],
                       "logp_gt": ["-0.5", "-0.75", "-1.5", "-2.0"], "runtime_s": ["0.4", "0.1", "0.3", "0.2"],
                       "attn_image_mass": [json.dumps([0.25, 0.5]), "", "", json.dumps([0.1, 0.0])],
                       "attn_text_mass": [json.dumps([0.75, 0.5]), "", "", json.dumps([0.9, 0.99])]})
    assert rq2.unmasked_logp(df) == {("pope", "random", "1"): -0.5, ("pope", "random", "2"): -2.0}
    assert rq2.unmasked_logp(df.iloc[0:0]) == {}
    assert rq2.question_counts(df, 3) == {"n_questions_with_rows": 2, "n_questions_complete": 1}
    assert rq2.question_counts(df.iloc[0:0], 3) == {"n_questions_with_rows": 0, "n_questions_complete": 0}
    t = rq2.forward_time_summary(df)
    assert t["unmasked"] == {"n": 2, "mean_s": pytest.approx(0.3), "max_s": 0.4}
    assert t["knockout"] == {"n": 2, "mean_s": pytest.approx(0.2), "max_s": 0.3}
    assert t["per_question"] == {"n": 2, "mean_s": pytest.approx(0.5)}  # (0.8 + 0.2) / 2
    empty = rq2.forward_time_summary(df.iloc[0:0])
    assert empty["unmasked"]["n"] == 0 and empty["per_question"]["mean_s"] is None
    u = df[df["condition"] == "rq2_unmasked"]
    assert rq2.mass_sum_error(u) == pytest.approx(0.01)
    assert rq2.mass_sum_error(u.iloc[0:0]) is None
    assert json.loads(rq2.json_list([0.5, 0.25])) == [0.5, 0.25]


def test_parse_args_and_paths(rq2: ModuleType, tmp_path: Path) -> None:
    a = rq2.parse_args(["--model", "qwen"])
    assert (a.manifest, a.out, a.rq1_rows, a.device_map, a.device, a.dtype, a.fallback_dtype) == \
        ("pope_rq2_300", None, None, "none", "auto", "auto", "float32")
    assert (a.limit, a.limit_per_split, a.min_free_gb, a.splits) == (None, None, None, "adversarial,popular,random")
    a = rq2.parse_args(["--model", "llava", "--manifest", "pope_analysis_1500", "--limit", "2", "--device", "cuda",
                        "--device-map", "auto", "--rq1-rows", "checks/x/rows.csv", "--min-free-gb", "0"])
    assert (a.limit, a.device, a.device_map, a.rq1_rows, a.min_free_gb) == \
        (2, "cuda", "auto", "checks/x/rows.csv", 0.0)
    for bad in (["--limit", "0"], ["--limit-per-split", "0"], ["--device", "tpu"], ["--device-map", "balanced"],
                ["--dtype", "int8"], ["--conditions", "rq1"]):
        with pytest.raises(SystemExit):
            rq2.parse_args(["--model", "qwen", *bad])
    with pytest.raises(SystemExit):
        rq2.parse_args([])  # --model is required
    assert rq2.rq1_rows_path(None, "qwen") == PROJECT_ROOT / "results" / "qwen" / "rq1" / "rows.csv"
    assert rq2.rq1_rows_path("checks/x/rows.csv", "qwen") == PROJECT_ROOT / "checks" / "x" / "rows.csv"
    assert rq2.rq1_rows_path(str(tmp_path / "r.csv"), "qwen") == tmp_path / "r.csv"
    assert rq2.rp.output_paths(None, "qwen", rq2.EXPERIMENT).rows == \
        PROJECT_ROOT / "results" / "qwen" / "rq2" / "rows.csv"


def test_rq2_dtype_rule(rq2: ModuleType) -> None:
    assert rq2.rq2_dtype("auto", "cuda") == "float16" and rq2.rq2_dtype("auto", "cpu") == "float32"
    assert rq2.rq2_dtype("auto", "mps") == "float16" and rq2.rq2_dtype("float32", "cuda:0") == "float32"
    assert rq2.rq2_dtype("float16", "cuda") == "float16" and rq2.rq2_dtype("float32", "cpu") == "float32"
    for device in ("cuda", "cpu", "mps"):
        with pytest.raises(ValueError, match="never runs in bfloat16"):
            rq2.rq2_dtype("bfloat16", device)
    with pytest.raises(ValueError, match="--fallback-dtype float16 on cpu: RQ2 runs in float32 on cpu"):
        rq2.rq2_dtype("float16", "cpu", "--fallback-dtype")
    with pytest.raises(ValueError, match="unknown device"):
        rq2.rq2_dtype("auto", "tpu")


def test_cli_refuses_bf16_and_cpu_fp16(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                       fake_ds: datasets.Dataset, tiny: nn.Module,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    for flag in ("--dtype", "--fallback-dtype"):
        with pytest.raises(SystemExit):
            rq2.parse_args(["--model", "qwen", flag, "bfloat16"])
        assert f"{flag} bfloat16: RQ2 never runs in bfloat16" in capsys.readouterr().err
    state = FakeState()
    out = tmp_path / "cpu_fp16" / "rows.csv"
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, "--dtype", "float16", limit=1) == 1
    assert state.loads == [] and not out.exists()
    assert "--dtype float16 on cpu: RQ2 runs in float32 on cpu" in out.with_name("rows.log").read_text(encoding="utf-8")


def test_script_help_runs_standalone() -> None:
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120,
                          cwd=PROJECT_ROOT)
    assert proc.returncode == 0, proc.stderr
    assert "run_rq2.py" in proc.stdout and "pope_rq2_300" in proc.stdout
    assert "--rq1-rows" in proc.stdout and "--device-map" in proc.stdout
    assert "results/<model>/rq2/rows.csv" in proc.stdout


def test_cli_rejects_bad_arguments_before_writing(rq2: ModuleType, tmp_path: Path, manifest_file: Path) -> None:
    out = tmp_path / "bad" / "rows.csv"
    with pytest.raises(NotImplementedError, match="unknown model"):
        rq2.main(["--model", "not_a_model", "--manifest", str(manifest_file), "--out", str(out)])
    assert rq2.main(["--model", MODEL, "--manifest", str(tmp_path / "missing.csv"), "--out", str(out)]) == 1
    assert rq2.main(["--model", MODEL, "--manifest", str(manifest_file), "--out", str(out), "--splits", "train"]) == 1
    assert not out.parent.exists()


# --------------------------------------------------------------------------- end to end with the fake bundle

def test_end_to_end_rows_meta_and_resume(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                         analysis: pd.DataFrame, fake_ds: datasets.Dataset, tiny: nn.Module) -> None:
    hooks = hook_snapshot(tiny)
    # RQ1 reference rows (sdpa, condition original) from run_pope with the same fake model
    rq1_out = tmp_path / "rq1" / "rows.csv"
    rq1_argv = ["--model", MODEL, "--manifest", str(manifest_file), "--out", str(rq1_out), "--device", "cpu",
                "--dtype", "float32", "--conditions", "original", "--limit", "3"]
    assert rq2.rp.main(rq1_argv, loader=make_loader(FakeState(), tiny), dataset=fake_ds) == 0
    rq1_rows = read_rows(rq1_out)
    rq1_p = {(r.split, r.question_id): float(r.p_yes) for r in rq1_rows.itertuples(index=False)}

    out = tmp_path / "results" / MODEL / "rq2" / "rows.csv"
    state = FakeState()
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, rq1_rows=rq1_out) == 0
    assert state.loads == [(MODEL, "cpu", "float32")] and state.device_maps == [None]  # cpu: auto = float32
    conds = rq2.rq2_conditions(N_LAYERS)
    rows = read_rows(out)
    assert list(rows.columns) == list(rq2.ROW_COLUMNS)
    assert len(rows) == 3 * (1 + N_LAYERS)  # acceptance (1): 1 + n_layers rows per question
    assert rows["condition"].tolist() == conds * 3
    want = analysis.head(3)
    order = list(dict.fromkeys(zip(rows["split"], rows["question_id"], strict=True)))
    assert order == list(zip(want["split"], want["question_id"], strict=True))  # manifest order
    assert set(rows["model"]) == {MODEL_ID} and set(rows["dtype"]) == {"float32"}
    assert set(rows["attn_implementation"]) == {"eager"} and set(rows["n_layers"]) == {str(N_LAYERS)}
    assert set(rows["n_visual_tokens"]) == {str(N_IMG)}
    assert set(rows["n_input_tokens"]) == {str(1 + N_IMG + N_QUESTION_TOKENS + 1)}
    knock_deltas = []
    for (split, qid), g in rows.groupby(["split", "question_id"], sort=False):
        man = want[(want["split"] == split) & (want["question_id"] == qid)].iloc[0]
        assert set(g["item_key"]) == {man["item_key"]} and set(g["image_id"]) == {man["image_id"]}
        u = g.iloc[0]
        assert u["condition"] == "rq2_unmasked" and u["layer"] == "" and u["delta_logp_gt"] == ""
        image, text = json.loads(u["attn_image_mass"]), json.loads(u["attn_text_mass"])
        assert len(image) == len(text) == N_LAYERS
        assert all(0.0 < i < 1.0 and abs(i + t - 1.0) <= 1e-5 for i, t in zip(image, text, strict=True))
        # acceptance (3): eager unmasked p_yes vs RQ1 sdpa original for the same key
        assert float(u["rq1_p_yes"]) == rq1_p[(split, qid)]
        assert float(u["rq1_abs_diff_p_yes"]) == pytest.approx(abs(float(u["p_yes"]) - rq1_p[(split, qid)]), abs=1e-15)
        assert float(u["rq1_abs_diff_p_yes"]) <= 1e-5
        for layer, (_, r) in enumerate(g.iloc[1:].iterrows()):
            assert r["condition"] == f"knockout_L{layer:02d}" and r["layer"] == str(layer)
            assert r["attn_image_mass"] == "" and r["attn_text_mass"] == "" and r["rq1_p_yes"] == ""
            assert float(r["delta_logp_gt"]) == pytest.approx(float(r["logp_gt"]) - float(u["logp_gt"]), abs=1e-12)
            knock_deltas.append(float(r["delta_logp_gt"]))
        for _, r in g.iterrows():
            y, n, p = float(r["yes_logit"]), float(r["no_logit"]), float(r["p_yes"])
            assert p == pytest.approx(1 / (1 + math.exp(n - y)), abs=1e-12)
            assert float(r["logp_gt"]) == pytest.approx(rq2.log_p_gt(y, n, r["gt_answer"]), abs=1e-12)
            assert r["pred_answer"] == ("yes" if p > 0.5 else "no")
            assert int(r["correct"]) == int(r["pred_answer"] == r["gt_answer"])
    assert any(abs(d) > 1e-6 for d in knock_deltas)  # knocking out the image keys moves log p(gt)
    assert hook_snapshot(tiny) == hooks and att.llm_attn_implementation(tiny) == "sdpa"  # nothing leaks

    meta_path = out.with_name("rows.meta.json")
    meta = read_meta(meta_path)
    assert meta["script"] == "scripts/run_rq2.py" and "run_rq2.py" in meta["command"] and "--limit 3" in meta["command"]
    assert meta["experiment"] == "rq2" and meta["n_layers"] == N_LAYERS and meta["conditions"] == conds
    assert meta["manifest"]["sha256"] == sha256_file(manifest_file)
    assert meta["counts"] == {"n_selected_questions": 3, "rows_per_question": 4, "n_expected_rows": 12,
                              "n_rows_done": 12, "complete": True, "n_questions_with_rows": 3,
                              "n_questions_complete": 3, "n_questions_scored_this_run": 3,
                              "n_questions_todo_this_run": 3, "n_rows_written_this_run": 12}
    assert meta["attention"]["attn_implementation"] == "eager"
    assert meta["attention"]["previous_attn_implementation"] == "sdpa"
    c = meta["rq1_comparison"]
    assert (c["n_matched"], c["n_over_tolerance"], c["within_tolerance"]) == (3, 0, True) and c["max_abs_diff"] <= 1e-5
    assert meta["rq1_reference"]["sha256"] == sha256_file(rq1_out) and meta["rq1_reference"]["n_reference_rows"] == 3
    assert meta["attention_mass_sum_max_abs_err"] <= 1e-5
    assert meta["dtype"] == "float32" and meta["dtype_probe"]["chosen"] == "float32" and meta["fallbacks"] == []
    assert meta["dtype_rule"]["allowed"] == {"cuda": ["float16", "float32"], "mps": ["float16", "float32"],
                                             "cpu": ["float32"]} and "bfloat16" in meta["dtype_rule"]["rule"]
    assert meta["timing_this_run"]["image"]["n"] == 12  # every scored forward is timed (the probe is not)
    for kind in ("unmasked", "knockout", "per_question"):
        assert isinstance(meta["s_per_forward"][kind], float) and meta["s_per_forward"][kind] >= 0
    assert meta["condition_params"]["original"] == {"canvas": "letterbox", "side": 448, "pad_fill": [0, 0, 0]}
    assert meta["gpu"]["max_memory_allocated_gib_end"] is None and meta["device"] == "cpu"
    assert {"gpu_name", "vram_total_gib", "vram_free_gib", "python", "torch"} <= set(meta["env"])
    assert "rq2_unmasked" in meta["rows_format"]["attn_image_mass"] and len(meta["runs"]) == 1

    # acceptance (2): a resume adds 0 rows and loads no model
    before = out.read_bytes()
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, rq1_rows=rq1_out) == 0
    assert out.read_bytes() == before and len(state.loads) == 1
    meta2 = read_meta(meta_path)
    assert meta2["counts"]["n_rows_written_this_run"] == 0 and meta2["counts"]["complete"] is True
    assert meta2["model_info_source"] == "previous meta" and meta2["attention"]["attn_implementation"] == "eager"
    assert meta2["s_per_forward"]["knockout"] == meta["s_per_forward"]["knockout"] and len(meta2["runs"]) == 2
    assert meta2["rq1_comparison"] == meta["rq1_comparison"]

    # a larger --limit scores only the new question
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, limit=4, rq1_rows=rq1_out) == 0
    rows4 = read_rows(out)
    assert len(rows4) == 16 and rows4.iloc[:12].equals(rows)
    assert (rows4["rq1_p_yes"].iloc[12:] == "").all()  # no RQ1 row for the 4th question
    assert read_meta(meta_path)["rq1_comparison"]["n_matched"] == 3


def test_resume_rescores_only_a_torn_knockout_row(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                                  fake_ds: datasets.Dataset, tiny: nn.Module) -> None:
    out = tmp_path / "torn" / "rows.csv"
    state = FakeState()
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, limit=2) == 0
    full = read_rows(out)
    assert len(full) == 8 and full["condition"].iloc[-1] == "knockout_L02"
    out.write_bytes(out.read_bytes()[:-10])  # a crash in the middle of the last row
    n_forwards = state.forwards
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, limit=2) == 0
    # one probe forward + the one missing knockout; the stored rq2_unmasked row is the delta reference
    assert state.forwards - n_forwards == 2
    assert read_meta(out.with_name("rows.meta.json"))["counts"]["n_rows_written_this_run"] == 1
    assert no_runtime(read_rows(out)).equals(no_runtime(full))


def test_nonfinite_question_falls_back_for_that_question_only(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                                              analysis: pd.DataFrame, fake_ds: datasets.Dataset,
                                                              tiny: nn.Module, fake_cuda: list[int]) -> None:
    limit = 6
    head = analysis.head(limit)
    counts = head["question"].value_counts()
    pos = next(p for p in range(rq2.rp.N_PROBE, limit) if counts[head["question"].iloc[p]] == 1)
    bad = head.iloc[pos]
    state = FakeState(nan_fp16_questions={str(bad["question"])})
    out = tmp_path / "fb" / "rows.csv"
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, limit=limit, device="cuda") == 0
    assert [d for _, _, d in state.loads] == ["float16", "float32", "float16"]  # back to fp16 afterwards
    rows = read_rows(out)
    assert len(rows) == limit * (1 + N_LAYERS) and all(math.isfinite(float(v)) for v in rows["p_yes"])
    is_bad = (rows["split"] == bad["split"]) & (rows["question_id"] == bad["question_id"])
    assert is_bad.sum() == 1 + N_LAYERS
    assert set(rows.loc[is_bad, "dtype"]) == {"float32"} and set(rows.loc[~is_bad, "dtype"]) == {"float16"}
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["fallbacks"] == [{"split": bad["split"], "question_id": bad["question_id"], "from": "float16",
                                  "to": "float32", "conditions": ["rq2_unmasked"], "scope": "question"}]
    assert meta["dtype"] == "float16" and meta["dtypes_in_rows"] == ["float16", "float32"]
    # every other question is scored exactly as in a run without the NaN question
    clean = tmp_path / "clean" / "rows.csv"
    assert run_cli(rq2, manifest_file, clean, FakeState(), fake_ds, tiny, limit=limit, device="cuda") == 0
    c = read_rows(clean)
    assert no_runtime(rows.loc[~is_bad]).equals(no_runtime(c.loc[~is_bad]))
    with pytest.raises(RuntimeError, match="non-finite logits or attention in float16"):
        run_cli(rq2, manifest_file, tmp_path / "same" / "rows.csv",
                FakeState(nan_fp16_questions={str(bad["question"])}), fake_ds, tiny, "--fallback-dtype", "float16",
                limit=limit, device="cuda")


def test_fp16_probe_falls_back_for_the_run(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                           analysis: pd.DataFrame, fake_ds: datasets.Dataset, tiny: nn.Module,
                                           fake_cuda: list[int]) -> None:
    state = FakeState(nan_fp16_questions=set(analysis["question"]))
    out = tmp_path / "probe" / "rows.csv"
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, limit=2, device="cuda") == 0
    assert [d for _, _, d in state.loads] == ["float16", "float32"]
    assert set(read_rows(out)["dtype"]) == {"float32"} and len(read_rows(out)) == 2 * (1 + N_LAYERS)
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["dtype"] == "float32" and meta["dtype_probe"]["dtypes_tried"] == ["float16", "float32"]


def test_layer_count_and_model_guards(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                      fake_ds: datasets.Dataset, tiny: nn.Module) -> None:
    out = tmp_path / "layers" / "rows.csv"
    with pytest.raises(RuntimeError, match="LLM layers"):  # the config and the loaded model disagree
        run_cli(rq2, manifest_file, out, FakeState(), fake_ds, tiny, limit=1, n_layers=N_LAYERS + 1)
    assert run_cli(rq2, manifest_file, out, FakeState(), fake_ds, tiny, limit=1) == 0
    with pytest.raises(ValueError, match="layers"):  # one file per (model, experiment): the meta's n_layers
        run_cli(rq2, manifest_file, out, FakeState(), fake_ds, tiny, limit=2, n_layers=N_LAYERS + 1)
    out.write_text(out.read_text(encoding="utf-8").replace(MODEL_ID, "other/model"), encoding="utf-8")
    with pytest.raises(ValueError, match="other/model"):
        run_cli(rq2, manifest_file, out, FakeState(), fake_ds, tiny, limit=2)


class FakeMemory:
    """A fake cuda_memory(): one snapshot per call from the `free` list (the last value repeats)."""

    def __init__(self, free: list[float]) -> None:
        self.free = list(free)
        self.calls = 0

    def __call__(self, index: int = 0) -> dict[str, float]:
        self.calls += 1
        free = self.free.pop(0) if len(self.free) > 1 else self.free[0]
        return {"allocated_gib": 7.0, "reserved_gib": 7.1, "max_allocated_gib": 7.05, "free_gib": free,
                "total_gib": 11.94}


@pytest.fixture()
def fake_cuda(rq2: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Pretend to be on CUDA without touching a GPU; returns the GPU indices the VRAM guard checked."""
    checked: list[int] = []
    monkeypatch.setattr(rq2, "resolve_device", lambda name: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(rq2, "check_free_vram", lambda min_gb, device_index=0: checked.append(device_index) or 14.5)
    return checked


def test_memory_guard_stops_cleanly_and_the_run_resumes(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                                        fake_ds: datasets.Dataset, tiny: nn.Module,
                                                        fake_cuda: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "guard" / "rows.csv"
    fake = FakeMemory(free=[3.6, 3.6, 3.6, 0.3])  # baseline after warm-up, then one reading per question
    monkeypatch.setattr(rq2, "cuda_memory", fake)
    argv = argv_for(manifest_file, out, limit=4, device="cuda")
    assert rq2.main(argv, loader=make_loader(FakeState(), tiny), dataset=fake_ds, n_layers_of=lambda n: N_LAYERS) == \
        rq2.EXIT_VRAM_ABORT == 3
    assert fake.calls == 4 and fake_cuda == [0]
    rows = read_rows(out)
    assert len(rows) == 3 * (1 + N_LAYERS)  # only whole questions
    meta = read_meta(out.with_name("rows.meta.json"))
    assert "only 0.30 GiB VRAM free on GPU 0 after" in meta["aborted"] and meta["counts"]["complete"] is False
    assert meta["memory_guard_this_run"]["n_checks"] == 3 and meta["gpu"]["min_free_gb_required"] == 9.0
    monkeypatch.setattr(rq2, "cuda_memory", FakeMemory(free=[3.6]))
    assert rq2.main(argv, loader=make_loader(FakeState(), tiny), dataset=fake_ds, n_layers_of=lambda n: N_LAYERS) == 0
    resumed = read_rows(out)
    assert len(resumed) == 4 * (1 + N_LAYERS) and resumed.iloc[: len(rows)].equals(rows)
    meta2 = read_meta(out.with_name("rows.meta.json"))
    assert meta2["aborted"] is None and meta2["counts"]["complete"] is True
    assert [r["aborted"] for r in meta2["runs"]] == [meta["aborted"], None]


def test_device_map_auto_is_passed_to_the_loader_and_recorded(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                                              fake_ds: datasets.Dataset, tiny: nn.Module,
                                                              fake_cuda: list[int],
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    state = FakeState()
    out = tmp_path / "auto" / "rows.csv"
    argv = argv_for(manifest_file, out, "--device-map", "auto", limit=2, device="cuda")
    assert rq2.main(argv, loader=make_loader(state, tiny), dataset=fake_ds, n_layers_of=lambda n: N_LAYERS) == 0
    assert state.device_maps == ["auto"] and state.loads == [(MODEL, "cuda", "float16")] and fake_cuda == [0, 1]
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["device_map"] == "auto" and meta["runs"][-1]["device_map"] == "auto"
    assert meta["gpu"]["min_free_gb_checked_on"] == [0, 1] and len(read_rows(out)) == 2 * (1 + N_LAYERS)


def test_device_map_auto_needs_cuda(rq2: ModuleType, tmp_path: Path, manifest_file: Path,
                                    fake_ds: datasets.Dataset, tiny: nn.Module) -> None:
    state = FakeState()
    out = tmp_path / "cpu_auto" / "rows.csv"
    assert run_cli(rq2, manifest_file, out, state, fake_ds, tiny, "--device-map", "auto", limit=1) == 1
    assert state.loads == [] and not out.exists()
