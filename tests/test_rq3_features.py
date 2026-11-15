"""P4-2 offline: one-pass RQ3 features (vlmhall.rq3_features, vlmhall.features) and scripts/run_rq3_features.py.

Fixtures (tests/fixtures/rq3_features/, synthetic, hand-made numbers): rows_3layer.csv holds four rows in the runner's
format for a 3-layer model; its last row's last-layer lens answer disagrees with the final answer on purpose (to test
lens_commit = 1.0; real rows cannot do that). amber_disc_tiny.csv holds four amber_disc-format rows; the tests write
solid-colour AMBER_<n>.jpg images into a temporary folder.

Model-level tests use a tiny random Qwen2 text backbone (3 decoder layers, float32, CPU, fixed seed; no download), as
tests/test_run_rq2.py: its "image tokens" are designated positions whose ids come from a CRC of the canvas pixels.
"""

from __future__ import annotations

import importlib.util
import json
import math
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
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from tests.fixtures.fake_pope import make_fake_pope
from vlmhall import attention as att
from vlmhall import features as FT
from vlmhall import manifests as M
from vlmhall import models
from vlmhall import rq3_features as F
from vlmhall.io import sha256_file
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_rq3_features.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "rq3_features"
SEED = 20261115
N_LAYERS = 3
VOCAB = 64
N_IMG = 6  # designated image-token positions 1..6
N_QUESTION_TOKENS = 5
ANSWER_TOKEN = 5
YES_IDS, NO_IDS = [1, 2], [3]
MODEL = "qwen"
MODEL_ID = models.MODEL_IDS[MODEL]


# --------------------------------------------------------------------------- binning (features.py)

def test_layer_bin_weights_divisible_is_the_plain_mean() -> None:
    w = FT.layer_bin_weights(32, 8)
    assert w.shape == (8, 32)
    for b in range(8):
        expect = np.zeros(32)
        expect[4 * b:4 * b + 4] = 0.25
        assert np.array_equal(w[b], expect)
    v = np.arange(32.0)
    assert np.allclose(FT.bin_layer_values(v), [v[4 * b:4 * b + 4].mean() for b in range(8)], atol=1e-12)


@pytest.mark.parametrize("n_layers", [1, 3, 7, 28, 32, 36])
def test_layer_bin_weights_rows_and_columns(n_layers: int) -> None:
    w = FT.layer_bin_weights(n_layers, 8)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-12)  # each bin is an average
    assert np.allclose(w.sum(axis=0), 8 / n_layers, atol=1e-12)  # each layer covers 1/L of the depth
    assert (w >= 0).all()


def test_layer_bin_weights_fractional_edges() -> None:
    w36 = FT.layer_bin_weights(36, 8)  # 4.5 layers per bin
    assert np.allclose(w36[0, :5], [8 / 36] * 4 + [4 / 36], atol=1e-12) and not w36[0, 5:].any()
    assert np.allclose(w36[1, 4:9], [4 / 36] + [8 / 36] * 4, atol=1e-12)
    w28 = FT.layer_bin_weights(28, 8)  # 3.5 layers per bin
    assert np.allclose(w28[0, :4], [8 / 28] * 3 + [4 / 28], atol=1e-12)
    w3 = FT.layer_bin_weights(3, 8)  # fewer layers than bins: bins inside one layer or split over two
    assert np.allclose(w3, [[1, 0, 0], [1, 0, 0], [2 / 3, 1 / 3, 0], [0, 1, 0], [0, 1, 0], [0, 1 / 3, 2 / 3],
                            [0, 0, 1], [0, 0, 1]], atol=1e-12)


def test_bin_layer_values_shapes_and_errors() -> None:
    const = np.full((5, 36), 0.25)
    assert np.allclose(FT.bin_layer_values(const), 0.25, atol=1e-12)
    assert FT.bin_layer_values(np.ones(28)).shape == (8,)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            FT.layer_bin_weights(bad, 8)
        with pytest.raises(ValueError):
            FT.layer_bin_weights(8, bad)
    with pytest.raises(ValueError):
        FT.bin_layer_values(np.ones((2, 3, 4)))


# --------------------------------------------------------------------------- lens_commit (features.py)

def test_lens_commit_cases() -> None:
    gaps = np.array([[0.5, 1.0, 2.0, 3.0],  # yes everywhere, final yes -> committed from layer 0
                     [-1.0, 0.5, -0.2, 1.0],  # final yes; only the last layer agrees -> 3/4
                     [1.0, -1.0, -1.0, -1.0],  # final no; agrees from layer 1 -> 1/4
                     [-1.0, 0.0, 0.0, -1e-9],  # final no; a gap of exactly 0 is "no" (as predict) -> 0
                     [1.0, 1.0, 1.0, 1.0]])  # final no but every lens says yes -> never committed: 1.0
    final = np.array([True, True, False, False, False])
    assert np.allclose(FT.lens_commit(gaps, final), [0.0, 0.75, 0.25, 0.0, 1.0], atol=0)
    assert FT.lens_commit(np.array([2.0, -1.0, 3.0]), np.array([True])).tolist() == [2 / 3]
    with pytest.raises(ValueError):
        FT.lens_commit(gaps, final[:3])
    with pytest.raises(ValueError):
        FT.lens_commit(np.ones((2, 2, 2)), np.ones(2, bool))


# --------------------------------------------------------------------------- feature sets (features.py)

def test_v1_feature_sets_unchanged_and_v2_sets() -> None:
    assert list(FT.FEATURE_SETS) == ["confidence", "cheap", "cheap_text", "full"]
    assert [len(v) for v in FT.FEATURE_SETS.values()] == [1, 7, 11, 31]
    assert FT.FEATURE_SETS["full"] == FT.ALL_FEATURES and len(FT.ALL_FEATURES) == 31
    assert FT.ONEPASS_FEATURES == (*(f"attn_bin{b}" for b in range(1, 9)), *(f"lens_bin{b}" for b in range(1, 9)),
                                   "lens_commit")
    assert len(FT.ONEPASS_FEATURES) == 17 and not set(FT.ONEPASS_FEATURES) & set(FT.ALL_FEATURES)
    onepass, full_v2 = FT.FEATURE_SETS_V2["onepass"], FT.FEATURE_SETS_V2["full_v2"]
    assert onepass == (*FT.FEATURE_SETS["cheap"], *FT.ONEPASS_FEATURES) and len(onepass) == 24
    assert full_v2 == (*FT.FEATURE_SETS["full"], *FT.ONEPASS_FEATURES) and len(full_v2) == 48
    assert len(set(full_v2)) == 48
    assert list(FT.FEATURE_SETS_V2) == ["confidence", "cheap", "cheap_text", "full", "onepass", "full_v2"]
    assert all(FT.FEATURE_SETS_V2[k] == v for k, v in FT.FEATURE_SETS.items())
    assert FT.extra_passes(onepass) == 0 and FT.extra_passes(full_v2) == len(FT.COUNTERFACTUALS)
    assert set(FT.feature_costs(FT.ONEPASS_FEATURES).values()) == {0}
    assert FT.feature_costs() == {f: FT.extra_passes([f]) for f in FT.ALL_FEATURES}  # v1 default unchanged


# --------------------------------------------------------------------------- onepass_features (features.py)

def fixture_rows() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "rows_3layer.csv", dtype=str, keep_default_na=False)


def test_onepass_features_on_the_fixture() -> None:
    f = FT.onepass_features(fixture_rows())
    assert list(f[["split", "question_id"]].itertuples(index=False, name=None)) == [
        ("random", "1"), ("random", "2"), ("popular", "1"), ("adversarial", "7")]
    assert f["outcome"].tolist() == ["TP", "FP", "TN", "FN"]
    assert f["fp"].tolist() == [0, 1, 0, 0] and f["error"].tolist() == [0, 1, 0, 1]
    assert f["gap"].tolist() == [2.0, 0.5, -2.0, -0.25]
    assert np.allclose(f["p_yes"], 1 / (1 + np.exp(-np.array([2.0, 0.5, -2.0, -0.25]))), atol=1e-15)
    assert f["yes_no_mass"].tolist() == [0.9, 0.8, 0.7, 0.6]
    # 3 layers in 8 bins (weights in test_layer_bin_weights_fractional_edges)
    row0 = f.iloc[0]
    assert np.allclose([row0[c] for c in FT.ATTN_BIN_FEATURES],
                       [0.1, 0.1, 2 / 3 * 0.1 + 1 / 3 * 0.2, 0.2, 0.2, 1 / 3 * 0.2 + 2 / 3 * 0.3, 0.3, 0.3], atol=1e-12)
    assert np.allclose([row0[c] for c in FT.LENS_BIN_FEATURES],
                       [-1.0, -1.0, 2 / 3 * -1.0 + 1 / 3 * 0.5, 0.5, 0.5, 1 / 3 * 0.5 + 2 / 3 * 2.0, 2.0, 2.0],
                       atol=1e-12)
    assert np.allclose(f.iloc[2][list(FT.ATTN_BIN_FEATURES)].to_numpy(float), 0.3, atol=1e-12)
    # lens answers: [no, yes, yes] final yes -> 1/3; all yes, final yes -> 0; [yes, no (gap 0), no] final no -> 1/3;
    # [no, no, yes] final no -> the last layer disagrees -> 1.0
    assert f["lens_commit"].tolist() == [1 / 3, 0.0, 1 / 3, 1.0]
    assert set(FT.FEATURE_SETS_V2["onepass"]) <= set(f.columns)


def test_onepass_features_rejects_bad_rows() -> None:
    rows = fixture_rows()
    with pytest.raises(ValueError, match="repeat"):
        FT.onepass_features(pd.concat([rows, rows.head(1)], ignore_index=True))
    with pytest.raises(ValueError, match="lens_gap_L"):
        FT.onepass_features(rows.drop(columns=["lens_gap_L1"]))
    with pytest.raises(ValueError, match="columns"):
        FT.onepass_features(rows.drop(columns=["attn_img_L2", "lens_gap_L2"]).assign(attn_img_L3="0.1"))
    bad = rows.copy()
    bad.loc[1, "attn_img_L0"] = "nan"
    with pytest.raises(ValueError, match="non-finite"):
        FT.onepass_features(bad)
    with pytest.raises(ValueError, match="non-finite"):
        FT.onepass_features(rows.assign(yes_no_mass=""))


def test_add_onepass_features_merges_on_split_and_question_id() -> None:
    one = FT.onepass_features(fixture_rows())
    base = pd.DataFrame({"split": ["popular", "random", "random"], "question_id": ["1", "2", "1"],
                         "image_id": ["IMG_B", "IMG_A", "IMG_A"], "top1": [0.6, 0.7, 0.8]})
    out = FT.add_onepass_features(base, one)
    assert list(out.columns) == [*base.columns, *FT.ONEPASS_FEATURES]
    assert out["top1"].tolist() == [0.6, 0.7, 0.8]  # the base table's rows, order and values are kept
    assert out["lens_commit"].tolist() == [1 / 3, 0.0, 1 / 3]
    assert np.allclose(out.loc[0, list(FT.ATTN_BIN_FEATURES)].to_numpy(float), 0.3, atol=1e-12)
    with pytest.raises(ValueError, match="no one-pass row"):
        FT.add_onepass_features(base.assign(question_id=["1", "2", "99"]), one)
    with pytest.raises(ValueError, match="image_id"):
        FT.add_onepass_features(base.assign(image_id=["IMG_A", "IMG_A", "IMG_A"]), one)
    with pytest.raises(ValueError, match="already"):
        FT.add_onepass_features(out, one)
    with pytest.raises(ValueError, match="repeat"):
        FT.add_onepass_features(base, pd.concat([one, one.head(1).assign(benchmark="other")], ignore_index=True))


# --------------------------------------------------------------------------- rq3_features pure helpers

def test_row_format() -> None:
    assert F.layer_columns(F.ATTN_PREFIX, 3) == ["attn_img_L0", "attn_img_L1", "attn_img_L2"]
    cols = F.row_columns(36)
    assert cols[:len(F.BASE_COLUMNS)] == F.BASE_COLUMNS and len(cols) == len(F.BASE_COLUMNS) + 72
    assert cols[-1] == "lens_gap_L35" and len(set(cols)) == len(cols)
    assert set(F.KEY_COLS) <= set(cols)
    assert F.n_layers_from_columns(cols) == 36
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError):
            F.layer_columns(F.LENS_PREFIX, bad)
    with pytest.raises(ValueError, match="without gaps"):
        F.n_layers_from_columns([c for c in cols if c != "attn_img_L7"])
    with pytest.raises(ValueError):
        F.n_layers_from_columns([*F.row_columns(3), "lens_gap_L3"])
    ok = F.row_check(2)
    good = {"p_yes": "0.5", "attn_img_L0": "0.1", "attn_img_L1": "0.2", "lens_gap_L0": "-1", "lens_gap_L1": "2"}
    assert ok(good)
    for col, val in (("p_yes", "nan"), ("attn_img_L1", ""), ("lens_gap_L0", "inf"), ("lens_gap_L1", "x")):
        assert not ok({**good, col: val})
    assert not ok({k: v for k, v in good.items() if k != "lens_gap_L1"})


def test_features_dtype_rule() -> None:
    assert F.features_dtype("auto", "cuda") == "float16" and F.features_dtype("auto", "cpu") == "float32"
    assert F.features_dtype("float32", "cuda:0") == "float32" and F.features_dtype("auto", "mps") == "float16"
    for name, dev in (("bfloat16", "cuda"), ("bfloat16", "cpu"), ("float16", "cpu")):
        with pytest.raises(ValueError):
            F.features_dtype(name, dev)
    with pytest.raises(ValueError):
        F.features_dtype("auto", "tpu")


def test_reference_rows_and_comparison() -> None:
    ref_rows = pd.DataFrame({"benchmark": ["pope"] * 4, "split": ["random", "random", "popular", "random"],
                             "question_id": ["1", "2", "1", "1"],
                             "condition": ["original", "original", "original", "no_image"],
                             "model": [MODEL_ID, MODEL_ID, "other/model", MODEL_ID],
                             "p_yes": ["0.25", "0.5", "0.9", "0.1"], "dtype": ["float16"] * 4})
    ref = F.reference_p_yes(ref_rows, MODEL_ID, "condition", "original")
    assert ref == {("pope", "random", "1"): {"p_yes": 0.25, "dtype": "float16"},
                   ("pope", "random", "2"): {"p_yes": 0.5, "dtype": "float16"}}
    assert F.reference_p_yes(ref_rows.head(0), MODEL_ID, "condition", "original") == {}
    with pytest.raises(ValueError, match="method"):
        F.reference_p_yes(ref_rows, MODEL_ID, "method", "greedy")
    rows = pd.DataFrame({"benchmark": ["pope"] * 3, "split": ["random", "random", "adversarial"],
                         "question_id": ["1", "2", "1"], "p_yes": ["0.26", "0.53", "0.3"], "dtype": ["float16"] * 3})
    c = F.reference_comparison(rows, ref)
    assert (c["n_rows"], c["n_matched"], c["n_over_tolerance"], c["within_tolerance"]) == (3, 2, 1, False)
    assert c["max_abs_diff"] == pytest.approx(0.03) and c["mean_abs_diff"] == pytest.approx(0.02)
    assert c["tolerance"] == 2e-2 and c["reference_dtypes"] == ["float16"]
    assert F.reference_comparison(rows.head(1), ref)["within_tolerance"] is True
    none = F.reference_comparison(rows, {})
    assert (none["n_matched"], none["max_abs_diff"], none["within_tolerance"]) == (0, None, None)


def test_meta_checks() -> None:
    rows = pd.DataFrame({"yes_logit": ["2.0", "0.0"], "no_logit": ["1.0", "0.5"], "attn_img_L0": ["0.0", "0.4"],
                         "attn_img_L1": ["1.0", "0.2"], "lens_gap_L0": ["3", "-1"], "lens_gap_L1": ["1.0004", "-0.5"],
                         "attn_mass_sum_err": ["1e-4", "2e-3"], "runtime_s": ["0.5", "0.25"],
                         "lens_s": ["0.01", "0.03"]})
    a = F.attention_range(rows, 2)
    assert (a["n_values"], a["min"], a["max"], a["n_outside_0_1"], a["within_0_1"]) == (4, 0.0, 1.0, 0, True)
    assert F.attention_range(rows.assign(attn_img_L1=["1.01", "0.2"]), 2)["n_outside_0_1"] == 1
    assert F.attention_range(rows.assign(attn_img_L0=["-0.001", "0.2"]), 2)["within_0_1"] is False
    lc = F.lens_final_check(rows, 2)
    assert lc["max_abs_diff"] == pytest.approx(4e-4) and lc["within_tolerance"] is True and lc["n"] == 2
    assert F.lens_final_check(rows.assign(lens_gap_L1=["1.01", "-0.5"]), 2)["n_over_tolerance"] == 1
    s = F.attention_sum_check(rows)
    assert s["max_abs_err"] == pytest.approx(2e-3) and s["within_tolerance"] is True
    t = F.timing_summary(rows)
    assert t["runtime_s"]["mean_s"] == pytest.approx(0.375) and t["lens_s"]["max_s"] == pytest.approx(0.03)
    empty = rows.head(0)
    assert F.attention_range(empty, 2)["within_0_1"] is None and F.lens_final_check(empty, 2)["n"] == 0


# --------------------------------------------------------------------------- capture and lens on a real decoder

@pytest.fixture(scope="module")
def tiny() -> nn.Module:
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      initializer_range=0.2, bos_token_id=0, eos_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return Qwen2ForCausalLM(cfg).eval()


def _ids(n: int = 13, seed: int = 3) -> torch.Tensor:
    return torch.randint(6, VOCAB, (1, n), generator=torch.Generator().manual_seed(seed))


def hook_counts(model: nn.Module) -> list[tuple[int, int]]:
    return [(len(layer._forward_hooks), len(layer.self_attn._forward_hooks)) for layer in att.decoder_layers(model)]


def test_capture_hidden_matches_hidden_states_and_lens_repeats_the_final_logits(tiny: nn.Module) -> None:
    ids = _ids()
    with torch.inference_mode():
        ref = tiny(input_ids=ids, use_cache=False, output_hidden_states=True)
    before = hook_counts(tiny)  # after the reference forward: transformers keeps its own output-recording hooks
    with torch.inference_mode(), att.capture_attention(tiny, [1, 2, 3, 4]) as cap:
        with F.capture_hidden(tiny) as hid, F.capture_hidden(tiny, final_norm=False) as raw:
            logits = tiny(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    assert hook_counts(tiny) == before  # every hook removed
    states, raws = hid.states, raw.states
    assert len(states) == N_LAYERS and all(s.shape == (32,) for s in states + raws)
    for layer in range(N_LAYERS - 1):  # hidden_states[l + 1] is layer l's output (the last entry may be normed);
        # ref ran under sdpa, the capture under eager: equal up to float32 rounding
        assert torch.allclose(raws[layer], ref.hidden_states[layer + 1][0, -1], atol=1e-4, rtol=1e-4)
    norm, head = F.lens_modules(tiny)
    assert norm is tiny.model.norm and head is tiny.lm_head
    with torch.inference_mode():
        for layer in range(N_LAYERS):  # the normed state is the final norm of the raw layer output
            assert torch.allclose(states[layer], norm(raws[layer].reshape(1, 1, -1))[0, 0], atol=1e-6)
        lens_last = head(states[-1].reshape(1, 1, -1))[0, -1].float()
    assert torch.equal(lens_last, logits)  # the last layer repeats the model's own norm and lm_head calls exactly
    pairs = F.lens_yes_no(tiny, states, YES_IDS, NO_IDS)
    final = (torch.logsumexp(logits[YES_IDS], 0).item(), logits[NO_IDS[0]].item())
    assert abs(F.lens_gaps(pairs)[-1] - (final[0] - final[1])) < 1e-5
    assert all(math.isfinite(g) for g in F.lens_gaps(pairs))
    image, text = cap.image_mass, cap.text_mass
    assert all(0.0 <= v <= 1.0 for v in image) and all(abs(i + t - 1) < 1e-5 for i, t in zip(image, text, strict=True))
    assert cap.attn_implementation == "eager" and att.llm_attn_implementation(tiny) == "sdpa"


def test_capture_hidden_guards(tiny: nn.Module) -> None:
    ids = _ids()
    with F.capture_hidden(tiny) as hid:
        assert not hid.complete
        with pytest.raises(RuntimeError, match="no hidden state"):
            _ = hid.states
        with torch.inference_mode():
            tiny(input_ids=ids, use_cache=False, logits_to_keep=1)
        assert hid.complete
        with pytest.raises(RuntimeError, match="captured twice"), torch.inference_mode():
            tiny(input_ids=ids, use_cache=False, logits_to_keep=1)
        hid.clear()
        with torch.inference_mode():
            tiny(input_ids=ids, use_cache=False, logits_to_keep=1)
        assert hid.complete
    with pytest.raises(RuntimeError, match="n_layers"):
        with F.capture_hidden(tiny, n_layers=N_LAYERS + 1):
            pass
    with F.capture_hidden(tiny, query_index=-2, final_norm=False) as second_last, torch.inference_mode():
        out = tiny(input_ids=ids, use_cache=False, output_hidden_states=True)
    assert torch.allclose(second_last.states[0], out.hidden_states[1][0, -2], atol=1e-6)


# --------------------------------------------------------------------------- the runner on a fake bundle

@pytest.fixture(scope="module")
def r3() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_rq3_features", SCRIPT)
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
    return make_fake_pope(4)


@pytest.fixture()
def pope_manifest(tmp_path: Path, fake_ds: datasets.Dataset) -> Path:
    analysis = M.build_analysis(M.source_table(fake_ds), n=36, seed=0)
    path = tmp_path / "manifests" / "pope_fixture.csv"
    M.write_bytes_atomic(path, M.manifest_csv_bytes(analysis, M.MANIFEST_COLUMNS))
    return path


@pytest.fixture()
def amber_images(tmp_path: Path) -> Path:
    d = tmp_path / "amber_images"
    d.mkdir()
    for i, color in ((1, (200, 30, 30)), (2, (20, 120, 220))):
        Image.new("RGB", (40, 30), color).save(d / f"AMBER_{i}.jpg")
    return d


@dataclass
class FakeState:
    nan_fp16_questions: set[str] = field(default_factory=set)  # every float16 forward of these questions is NaN
    flip_greedy: bool = False
    loads: list[tuple[str, str, str]] = field(default_factory=list)
    forwards: int = 0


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
        with torch.inference_mode():
            logits = self.model(**inputs.tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        if self.dtype == "float16" and inputs.prompt in self.state.nan_fp16_questions:
            return torch.full((VOCAB,), float("nan"))
        return logits

    def greedy_generate(self, inputs: ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
        assert att.llm_attn_implementation(self.model) == "eager"  # the check runs under eager
        with torch.inference_mode():
            logits = self.model(**inputs.tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        yes = bool(torch.logsumexp(logits[YES_IDS], 0) > logits[NO_IDS[0]]) != self.state.flip_greedy
        return ([1], "Yes") if yes else ([3], "No")

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "n_layers": self.n_layers,
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "image_mode": self.image_mode,
                "token_ids": self.token_report}

    def unload(self) -> None:
        pass


def make_loader(state: FakeState, model: nn.Module) -> Any:
    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox",
               device_map: str | None = None) -> FakeBundle:
        assert image_mode == "letterbox" and device_map is None
        state.loads.append((name, device, dtype))
        return FakeBundle(dtype, state, model)

    return loader


def run_cli(r3: ModuleType, manifest: Path, out: Path, state: FakeState, model: nn.Module, ds: Any, *extra: str,
            limit: int | None = 4, ref_rows: str | Path = "none", device: str = "cpu",
            n_layers: int = N_LAYERS) -> int:
    argv = ["--model", MODEL, "--manifest", str(manifest), "--out", str(out), "--device", device, "--ref-rows",
            str(ref_rows), *extra, *(["--limit", str(limit)] if limit is not None else [])]
    return r3.main(argv, loader=make_loader(state, model), dataset=ds, n_layers_of=lambda name: n_layers)


def read_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def read_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_manifest_benchmark_and_reference_spec(r3: ModuleType, tmp_path: Path) -> None:
    pope_man = M.load_manifest(PROJECT_ROOT / "manifests" / "pope_analysis_1500.csv")
    assert r3.manifest_benchmark(pope_man) == "pope"
    assert r3.manifest_benchmark(M.load_manifest(FIXTURES / "amber_disc_tiny.csv")) == "amber"
    with pytest.raises(ValueError, match="benchmark"):
        r3.manifest_benchmark(pope_man.head(2).assign(benchmark=["pope", "amber"]))
    with pytest.raises(ValueError, match="yes/no"):
        r3.manifest_benchmark(pope_man.head(2).assign(answer=["yes", ""]))
    with pytest.raises(ValueError, match="splits"):
        r3.manifest_benchmark(M.load_manifest(FIXTURES / "amber_disc_tiny.csv").assign(split="generative"))
    root = tmp_path
    assert r3.reference_spec(None, "qwen", "pope", root) == (root / "results/qwen/rq1/rows.csv", "condition",
                                                              "original")
    assert r3.reference_spec(None, "internvl", "amber", root) == (
        root / "results/internvl/bench/amber_disc/rows.csv", "method", "greedy")
    assert r3.reference_spec("none", "qwen", "pope", root)[0] is None
    assert r3.reference_spec("x/ref.csv", "qwen", "amber", root)[0] == root / "x/ref.csv"
    paths = r3.rp.output_paths(None, "qwen", f"{r3.EXPERIMENT}/amber_disc")
    assert paths.rows == PROJECT_ROOT / "results/qwen/rq3_features/amber_disc/rows.csv"


def test_pope_run_rows_meta_and_resume(r3: ModuleType, tmp_path: Path, pope_manifest: Path, tiny: nn.Module,
                                       fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "pope" / "rows.csv"
    state = FakeState()
    assert run_cli(r3, pope_manifest, out, state, tiny, fake_ds) == 0
    rows = read_rows(out)
    man = M.load_manifest(pope_manifest).head(4)
    assert list(rows.columns) == list(F.row_columns(N_LAYERS)) and len(rows) == 4
    assert rows[["split", "question_id"]].values.tolist() == man[["split", "question_id"]].values.tolist()
    assert set(rows["condition"]) == {"original"} and set(rows["dtype"]) == {"float32"}
    assert rows["item_key"].tolist() == man["item_key"].tolist()
    attn = rows[F.layer_columns(F.ATTN_PREFIX, N_LAYERS)].astype(float).to_numpy()
    assert ((attn >= 0) & (attn <= 1)).all() and (attn > 0).any()  # acceptance 1
    gap = rows["yes_logit"].astype(float) - rows["no_logit"].astype(float)
    assert (abs(rows[f"lens_gap_L{N_LAYERS - 1}"].astype(float) - gap) < 1e-3).all()  # acceptance 2
    assert (rows["greedy_text"] != "").all()  # the first 10 selected questions get the H5 check
    assert (rows["attn_mass_sum_err"].astype(float) < 1e-5).all()
    assert state.forwards == 4 + r3.rp.N_PROBE and [d for _, _, d in state.loads] == ["float32"]
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["benchmark"] == "pope" and meta["n_layers"] == N_LAYERS and meta["experiment"] == "rq3_features"
    assert meta["manifest"]["sha256"] == sha256_file(pope_manifest)
    assert meta["greedy_check"]["passed"] and meta["greedy_check"]["n"] == 4
    assert meta["attention_range_check"]["within_0_1"] is True
    assert meta["lens_final_check"]["within_tolerance"] is True
    assert meta["attention_sum_check"]["within_tolerance"] is True
    assert meta["attention"]["attn_implementation"] == "eager" and meta["dtype"] == "float32"
    assert meta["counts"]["complete"] and meta["counts"]["n_rows_written_this_run"] == 4
    assert meta["s_per_forward"]["forward"] is not None and meta["reference"]["path"] is None
    assert "command" in meta and "git_commit" in meta and len(meta["runs"]) == 1

    # resume: nothing left to score -> no model load, the rows stay as they are
    n_fwd = state.forwards
    assert run_cli(r3, pope_manifest, out, state, tiny, fake_ds) == 0
    assert state.forwards == n_fwd and len(state.loads) == 1
    assert read_rows(out).equals(rows)
    meta2 = read_meta(out.with_name("rows.meta.json"))
    assert meta2["counts"]["n_rows_written_this_run"] == 0 and len(meta2["runs"]) == 2
    assert meta2["greedy_check"]["passed"] and meta2["model_info_source"] == "previous meta"

    # a torn last row is dropped and only that question is scored again
    text = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text("".join(text[:-1]) + text[-1][: len(text[-1]) // 2], encoding="utf-8")
    assert run_cli(r3, pope_manifest, out, state, tiny, fake_ds) == 0
    again = read_rows(out)
    assert len(again) == 4 and read_meta(out.with_name("rows.meta.json"))["counts"]["n_rows_written_this_run"] == 1
    drop = ["runtime_s", "lens_s"]
    assert again.drop(columns=drop).equals(rows.drop(columns=drop))

    # a longer selection scores only the new questions
    assert run_cli(r3, pope_manifest, out, state, tiny, fake_ds, limit=6) == 0
    six = read_rows(out)
    assert len(six) == 6 and six.head(4).drop(columns=drop).equals(rows.drop(columns=drop))
    assert (six["greedy_text"] != "").all()


def test_reference_comparison_in_the_run(r3: ModuleType, tmp_path: Path, pope_manifest: Path, tiny: nn.Module,
                                         fake_ds: datasets.Dataset) -> None:
    first = tmp_path / "a" / "rows.csv"
    assert run_cli(r3, pope_manifest, first, FakeState(), tiny, fake_ds, limit=3) == 0
    a = read_rows(first)
    ref = a[["benchmark", "split", "question_id"]].assign(condition="original", model=MODEL_ID,
                                                          p_yes=a["p_yes"].astype(float), dtype="float16")
    ref.loc[1, "p_yes"] = ref.loc[1, "p_yes"] + 0.05  # one reference row 0.05 away
    noise = ref.head(1).assign(condition="no_image", p_yes=0.0)  # another condition: ignored
    ref_path = tmp_path / "ref" / "rows.csv"
    ref_path.parent.mkdir()
    pd.concat([ref, noise], ignore_index=True).to_csv(ref_path, index=False, lineterminator="\n")
    out = tmp_path / "b" / "rows.csv"
    assert run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, limit=3, ref_rows=ref_path) == 0
    b = read_rows(out)
    assert b["ref_abs_diff_p_yes"].astype(float).round(12).tolist() == [0.0, 0.05, 0.0]
    c = read_meta(out.with_name("rows.meta.json"))
    assert (c["reference_comparison"]["n_matched"], c["reference_comparison"]["n_over_tolerance"]) == (3, 1)
    assert c["reference"]["n_reference_rows"] == 3 and c["reference"]["sha256"] == sha256_file(ref_path)


def test_amber_run(r3: ModuleType, tmp_path: Path, tiny: nn.Module, amber_images: Path) -> None:
    out = tmp_path / "amber"
    ref = pd.DataFrame({"benchmark": "amber", "split": ["attribute", "existence"], "question_id": ["1005", "1006"],
                        "method": ["greedy", "vcd"], "model": MODEL_ID, "p_yes": [0.5, 0.5], "dtype": "float16"})
    ref_path = tmp_path / "bench_ref.csv"
    ref.to_csv(ref_path, index=False, lineterminator="\n")
    assert run_cli(r3, FIXTURES / "amber_disc_tiny.csv", out, FakeState(), tiny, None, "--amber-images",
                   str(amber_images), limit=None, ref_rows=ref_path) == 0
    rows = read_rows(out / "rows.csv")
    assert rows["question_id"].tolist() == ["1005", "1006", "1007", "1008"]
    assert set(rows["benchmark"]) == {"amber"} and set(rows["item_key"]) == {""}
    assert rows["split"].tolist() == ["attribute", "existence", "relation", "existence"]
    assert rows["gt_answer"].tolist() == ["yes", "no", "yes", "no"]
    meta = read_meta(out / "rows.meta.json")
    assert meta["benchmark"] == "amber" and meta["dataset"]["image_status"]["n_missing"] == 0
    assert meta["reference"]["filter"] == {"method": "greedy"} and meta["reference_comparison"]["n_matched"] == 1
    assert meta["lens_final_check"]["within_tolerance"] and meta["attention_range_check"]["within_0_1"]
    one = FT.onepass_features(rows)  # the runner's rows feed the feature builder directly
    assert len(one) == 4 and set(FT.FEATURE_SETS_V2["onepass"]) <= set(one.columns)


def test_greedy_disagreement_exits_2(r3: ModuleType, tmp_path: Path, pope_manifest: Path, tiny: nn.Module,
                                     fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "greedy" / "rows.csv"
    assert run_cli(r3, pope_manifest, out, FakeState(flip_greedy=True), tiny, fake_ds, limit=2) == 2
    meta = read_meta(out.with_name("rows.meta.json"))
    assert not meta["greedy_check"]["passed"] and meta["greedy_check"]["agree"] == 0
    assert len(read_rows(out)) == 2  # the rows are kept


def test_cli_guards(r3: ModuleType, tmp_path: Path, pope_manifest: Path, tiny: nn.Module,
                    fake_ds: datasets.Dataset) -> None:
    for flag in ("--dtype", "--fallback-dtype"):
        with pytest.raises(SystemExit):
            r3.parse_args(["--model", MODEL, "--manifest", "x", flag, "bfloat16"])
    with pytest.raises(SystemExit):
        r3.parse_args(["--model", MODEL, "--manifest", "x", "--limit", "0"])
    out = tmp_path / "g" / "rows.csv"
    assert run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, "--dtype", "float16", limit=1) == 1  # fp16 cpu
    assert not out.exists()
    assert run_cli(r3, tmp_path / "missing.csv", out, FakeState(), tiny, fake_ds) == 1
    with pytest.raises(RuntimeError, match="LLM layers"):  # the config and the loaded model disagree
        run_cli(r3, pope_manifest, tmp_path / "h" / "rows.csv", FakeState(), tiny, fake_ds, limit=1,
                n_layers=N_LAYERS + 1)
    assert run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, limit=1) == 0
    with pytest.raises(ValueError, match="layers"):  # one file per (model, manifest): a different layer count
        run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, limit=2, n_layers=N_LAYERS + 1)
    out.with_name("rows.meta.json").unlink()  # without the meta, the CSV header still refuses other columns
    with pytest.raises(ValueError, match="columns"):
        run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, limit=2, n_layers=N_LAYERS + 1)
    out.write_text(out.read_text(encoding="utf-8").replace(MODEL_ID, "other/model"), encoding="utf-8")
    with pytest.raises(ValueError, match="other/model"):
        run_cli(r3, pope_manifest, out, FakeState(), tiny, fake_ds, limit=2)


@pytest.fixture()
def fake_cuda(r3: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend to be on CUDA without touching a GPU."""
    monkeypatch.setattr(r3, "resolve_device", lambda name: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(r3, "check_free_vram", lambda min_gb, device_index=0: 14.5)


def test_nonfinite_question_falls_back_for_that_question_only(r3: ModuleType, tmp_path: Path, pope_manifest: Path,
                                                              tiny: nn.Module, fake_ds: datasets.Dataset,
                                                              fake_cuda: None) -> None:
    head = M.load_manifest(pope_manifest).head(5)
    counts = head["question"].value_counts()
    pos = next(p for p in range(r3.rp.N_PROBE, 5) if counts[head["question"].iloc[p]] == 1)
    bad = head.iloc[pos]
    state = FakeState(nan_fp16_questions={str(bad["question"])})
    out = tmp_path / "fb" / "rows.csv"
    assert run_cli(r3, pope_manifest, out, state, tiny, fake_ds, limit=5, device="cuda") == 0
    assert [d for _, _, d in state.loads] == ["float16", "float32", "float16"]
    rows = read_rows(out)
    is_bad = (rows["split"] == bad["split"]) & (rows["question_id"] == bad["question_id"])
    assert is_bad.sum() == 1 and set(rows.loc[is_bad, "dtype"]) == {"float32"}
    assert set(rows.loc[~is_bad, "dtype"]) == {"float16"}
    meta = read_meta(out.with_name("rows.meta.json"))
    assert meta["fallbacks"] == [{"split": bad["split"], "question_id": bad["question_id"], "from": "float16",
                                  "to": "float32", "scope": "question"}]
    assert meta["dtype"] == "float16" and meta["dtypes_in_rows"] == ["float16", "float32"]
    with pytest.raises(RuntimeError, match="non-finite"):
        run_cli(r3, pope_manifest, tmp_path / "same" / "rows.csv", FakeState(nan_fp16_questions={str(bad["question"])}),
                tiny, fake_ds, "--fallback-dtype", "float16", limit=5, device="cuda")
