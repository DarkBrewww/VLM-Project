"""vlmhall.decoding (VCD, PAI) offline: the pure math on synthetic tensors, the PAI attention boost on tiny random
models (tests.test_attention's builders: real Llama / Qwen2.5-VL / LLaVA / InternVL decoders), and run_pope
--method vcd | pai end to end with a tiny-LLaVA bundle on the fake POPE fixture. No downloads, no GPU.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import datasets
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tests.fixtures.fake_pope import make_fake_pope
from tests.test_attention import IMG_ID, N_LAYERS, SEED, _build
from vlmhall import attention as att
from vlmhall import decoding as dec
from vlmhall import manifests as M
from vlmhall import models
from vlmhall.decoding import pai, vcd
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_pope.py"
NEG_INF = float("-inf")


def _gen(seed: int = SEED) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- VCD: contrast and plausibility

def test_vcd_contrast_formula_and_plausibility_mask() -> None:
    g = _gen()
    logits, logits_cd = torch.randn(50, generator=g) * 3, torch.randn(50, generator=g) * 3
    alpha, beta = 1.0, 0.2
    scores = vcd.vcd_logits(logits, logits_cd, alpha, beta)
    keep = logits >= math.log(beta) + logits.max()
    assert keep.any() and not keep.all()
    assert torch.equal(vcd.plausibility_mask(logits, beta), keep)
    assert torch.allclose(scores[keep], (1 + alpha) * logits[keep] - alpha * logits_cd[keep])
    assert torch.isinf(scores[~keep]).all() and (scores[~keep] < 0).all()
    assert torch.allclose(vcd.contrastive_logits(logits, logits_cd, 0.5), 1.5 * logits - 0.5 * logits_cd)
    # the cutoff is p(token | v) >= beta * max p (away from the boundary)
    probs = torch.softmax(logits, 0)
    ratio = probs / probs.max()
    clear = (ratio - beta).abs() > 1e-4
    assert torch.equal(keep[clear], (ratio >= beta)[clear])
    assert bool(keep[logits.argmax()])  # the original argmax is always plausible
    # beta 1 keeps only the max; a tiny beta keeps everything
    assert int(vcd.plausibility_mask(logits, 1.0).sum()) == 1
    assert bool(vcd.plausibility_mask(logits, 1e-30).all())
    # alpha 0: the original logits inside the set
    assert torch.allclose(vcd.vcd_logits(logits, logits_cd, 0.0, beta)[keep], logits[keep])
    for bad in ({"beta": 0.0}, {"beta": 1.5}, {"alpha": -1.0}, {"noise_step": 1000}, {"max_new_tokens": 0}):
        with pytest.raises(ValueError):
            vcd.VCDParams(**bad)


def test_vcd_published_defaults_and_citations() -> None:
    p = vcd.POPE
    assert (p.alpha, p.beta, p.noise_step, p.max_new_tokens) == (1.0, 0.2, 500, 1024)
    assert vcd.COMMIT == "d6568ff81b8fd306a49e630df44f2db5c2300191" and vcd.REPO.endswith("DAMO-NLP-SG/VCD")
    assert "llava1.5_pope.bash:5" in vcd.SOURCES["alpha"] and "llava1.5_pope.bash:6" in vcd.SOURCES["beta"]
    assert "llava1.5_pope.bash:7" in vcd.SOURCES["noise_step"] and "vcd_sample.py:150" in vcd.SOURCES["contrast"]
    d = vcd.describe(p)
    assert d["matches_published"] is True and d["settings"]["beta"] == 0.2
    assert not vcd.describe(vcd.VCDParams(beta=0.1))["matches_published"]


# --------------------------------------------------------------------------- VCD: diffusion noise

def _vcd_schedule_float64(t: int, n: int = 1000) -> tuple[float, float]:
    """The VCD schedule written out independently in float64."""
    abar = 1.0
    for i in range(t + 1):
        x = -6.0 + 12.0 * i / (n - 1)
        beta = 1.0 / (1.0 + math.exp(-x)) * (0.5e-2 - 1e-5) + 1e-5
        abar *= 1.0 - beta
    return math.sqrt(abar), math.sqrt(1.0 - abar)


def test_diffusion_schedule_matches_the_vcd_formula() -> None:
    for t in (0, 1, 250, 500, 999):
        a, b = vcd.noise_coefficients(t)
        ra, rb = _vcd_schedule_float64(t)
        # float32 as in VCD: sqrt(1 - abar) loses relative precision near t = 0 (cancellation), so absolute tolerance
        assert a == pytest.approx(ra, rel=1e-5) and b == pytest.approx(rb, abs=1e-5)
        assert a * a + b * b == pytest.approx(1.0, abs=1e-5)
    a_all, b_all = vcd.diffusion_schedule()
    assert a_all.shape == b_all.shape == (1000,) and a_all.dtype == torch.float32
    assert bool((a_all[1:] < a_all[:-1]).all())  # more noise with every step
    for bad in (-1, 1000):
        with pytest.raises(ValueError):
            vcd.noise_coefficients(bad)


def test_add_diffusion_noise_is_seeded_and_has_the_right_moments() -> None:
    x = torch.full((1, 3, 64, 64), 0.7)
    a, b = vcd.noise_coefficients(500)
    y1 = vcd.add_diffusion_noise(x, 500, _gen(1))
    y2 = vcd.add_diffusion_noise(x, 500, _gen(1))
    y3 = vcd.add_diffusion_noise(x, 500, _gen(2))
    assert torch.equal(y1, y2) and not torch.equal(y1, y3)
    assert float(y1.mean()) == pytest.approx(a * 0.7, abs=0.02)
    assert float(y1.std()) == pytest.approx(b, rel=0.03)
    half = vcd.add_diffusion_noise(x.half(), 500, _gen(1))
    assert half.dtype == torch.float16 and torch.allclose(half.float(), y1, atol=2e-3)
    # step 0 is almost the image itself
    assert float((vcd.add_diffusion_noise(x, 0, _gen(1)) - x).abs().max()) < 0.05


def test_flat_patch_noise_is_shared_over_temporal_copies() -> None:
    proc = SimpleNamespace(patch_size=14, temporal_patch_size=2)
    pv = torch.zeros(8, 3 * 2 * 14 * 14)
    layout = vcd.flat_patch_layout(pv, proc)
    assert layout == (3, 2, 14)
    eps = vcd.gaussian_noise(tuple(pv.shape), _gen(), layout).reshape(8, 3, 2, 196)
    assert torch.equal(eps[:, :, 0], eps[:, :, 1])  # the two frames of one image get the same noise
    assert not torch.equal(eps[:, 0, 0], eps[:, 1, 0]) and not torch.equal(eps[0], eps[1])
    assert vcd.flat_patch_layout(torch.zeros(1, 3, 28, 28), None) is None  # image-shaped: iid per element
    with pytest.raises(ValueError, match="channels"):
        vcd.flat_patch_layout(torch.zeros(4, 1000), proc)
    with pytest.raises(ValueError, match="image processor"):
        vcd.flat_patch_layout(pv, None)


def test_noised_inputs_change_only_pixel_values() -> None:
    tensors = {"input_ids": torch.tensor([[1, 2, IMG_ID, 3]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
               "pixel_values": torch.randn(1, 3, 28, 28, generator=_gen())}
    inputs = ModelInputs(tensors=tensors, prompt="p", n_visual_tokens=1, image_token_positions=[2])
    noised = vcd.noised_inputs(inputs, 500, _gen(5))
    assert noised.tensors["input_ids"] is tensors["input_ids"]
    assert noised.tensors["attention_mask"] is tensors["attention_mask"]
    assert not torch.equal(noised.tensors["pixel_values"], tensors["pixel_values"])
    assert (noised.prompt, noised.n_visual_tokens, noised.image_token_positions) == ("p", 1, [2])
    assert torch.equal(inputs.tensors["pixel_values"], tensors["pixel_values"])  # the original is untouched
    with pytest.raises(ValueError, match="needs an image"):
        vcd.noised_inputs(ModelInputs(tensors={"input_ids": tensors["input_ids"]}, prompt="", n_visual_tokens=0),
                          500, _gen())


def test_official_pope_parsers() -> None:
    # VCD eval_pope.py: label-dependent substring rules
    assert vcd.pope_answer("Yes", "yes") == "yes" and vcd.pope_answer("No", "yes") == "no"
    assert vcd.pope_answer("No.", "no") == "no" and vcd.pope_answer("Yes, there is.", "no") == "yes"
    assert vcd.pope_answer("Yes, but not clearly", "no") == "no"  # 'no' is a substring of 'not'
    assert vcd.pope_answer(" YES ", "yes") == "yes"
    with pytest.raises(ValueError):
        vcd.pope_answer("Yes", "maybe")
    # PAI pope_ans.py: negation words after dropping '.' and ','
    assert pai.pope_answer("Yes, there is a dog in the image.") == "yes"
    assert pai.pope_answer("No, there is no cat.") == "no" and pai.pope_answer("no.") == "no"
    assert pai.pope_answer("There isn't a car") == "no" and pai.pope_answer("NO") == "no"
    assert pai.pope_answer("There is not a car") == "no"
    assert pai.pope_answer("Nope") == "yes"  # not one of the listed words


# --------------------------------------------------------------------------- PAI: CFG, schedule, layers

def test_pai_cfg_logits() -> None:
    g = _gen()
    cond, uncond = torch.randn(40, generator=g) * 2, torch.randn(40, generator=g) * 2
    c, u = torch.log_softmax(cond, 0), torch.log_softmax(uncond, 0)
    assert torch.allclose(pai.cfg_logits(cond, None, 1.0), c)  # gamma 1: log-probs, no mask
    gamma = 1.1
    out = pai.cfg_logits(cond, uncond, gamma)
    keep = c >= math.log(0.1) + c.max()
    assert keep.any() and not keep.all()
    assert torch.allclose(out[keep], gamma * (c[keep] - u[keep]) + u[keep], atol=1e-6)
    assert torch.isinf(out[~keep]).all()
    assert torch.allclose(pai.cfg_unmasked(cond, uncond, gamma), gamma * (c - u) + u, atol=1e-6)
    with pytest.raises(ValueError, match="text-only"):
        pai.cfg_logits(cond, None, gamma)


def test_pai_first_boosted_step_rows_and_layers() -> None:
    assert pai.first_boosted_step(1.1, "official") == 1  # CFG on: no boost at the first answer token
    assert pai.first_boosted_step(1.0, "official") == 0  # no CFG: boost from the start
    assert pai.first_boosted_step(1.1, "always") == 0
    with pytest.raises(ValueError):
        pai.first_boosted_step(1.1, "sometimes")
    assert pai.boost_rows_from(10, 1) == 10 and pai.boost_rows_from(10, 0) == 9
    assert att.knockout_rows(10, 10, pai.boost_rows_from(10, 1)) == range(10, 10)  # step 0: nothing boosted
    assert att.knockout_rows(11, 11, pai.boost_rows_from(10, 1)) == range(10, 11)  # step 1: the new token
    p = pai.POPE
    assert (p.alpha, p.gamma, p.start_layer, p.end_layer, p.first_token) == (0.2, 1.1, 2, None, "official")
    assert p.layers(32) == list(range(2, 32)) and p.layers(36) == list(range(2, 36))
    assert pai.PAIParams(end_layer=32).layers(36) == list(range(2, 32))
    with pytest.raises(ValueError):
        pai.PAIParams(end_layer=40).layers(36)
    for bad in ({"end_layer": 2}, {"gamma": 0.0}, {"alpha": -0.1}, {"first_token": "x"}, {"start_layer": -1}):
        with pytest.raises(ValueError):
            pai.PAIParams(**bad)
    d = pai.describe(p, 32)
    assert d["boosted_layers"] == [2, 32] and d["matches_published"] is True and d["first_boosted_step"] == 1
    assert pai.describe(p, 36)["matches_published"] is False
    assert pai.COMMIT == "9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58" and "README.md:65" in pai.SOURCES["alpha"]


def _reference_pai_probs(q: torch.Tensor, k: torch.Tensor, mask: torch.Tensor, cols: list[int], alpha: float,
                         scaling: float) -> torch.Tensor:
    """PAI's attention.py:57-99 on the full score matrix (last row, image columns), independent of boost_mask."""
    kk = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    w = torch.matmul(q, kk.transpose(2, 3)) * scaling + mask
    w = torch.max(w, torch.tensor(torch.finfo(w.dtype).min))
    w[:, :, -1, cols[0]:cols[-1] + 1] = w[:, :, -1, cols[0]:cols[-1] + 1].abs() * alpha + w[:, :, -1,
                                                                                              cols[0]:cols[-1] + 1]
    return torch.softmax(w, dim=-1)


def test_boost_mask_matches_the_official_formula() -> None:
    g = _gen()
    q, k = torch.randn(1, 4, 6, 8, generator=g), torch.randn(1, 2, 6, 8, generator=g)  # GQA: 4 query, 2 key heads
    scaling, alpha, cols = 8 ** -0.5, 0.5, [1, 2, 3]
    base = att.additive_mask(None, 6, 6, torch.float32, "cpu")
    new = pai.boost_mask(base, q, k, cols, alpha, scaling)
    assert new is not None and new.shape == (1, 4, 6, 6)
    kk = k.repeat_interleave(2, dim=1)
    ours = torch.softmax(torch.matmul(q, kk.transpose(2, 3)) * scaling + new, dim=-1)
    assert torch.allclose(ours, _reference_pai_probs(q, k, base, cols, alpha, scaling), atol=1e-6)
    changed = (new != base.expand(1, 4, 6, 6)).any(dim=1)[0]  # [Q, K]
    want = torch.zeros(6, 6, dtype=torch.bool)
    want[5, cols] = True
    assert torch.equal(changed, want)  # only the last row's image keys
    s = torch.matmul(q[:, :, -1:], kk[:, :, cols].transpose(2, 3)) * scaling
    assert torch.allclose(new[:, :, -1:, cols], alpha * s.abs())
    assert torch.allclose(pai.boost_scores(s, alpha), s + alpha * s.abs())
    # rows from a position on; nothing to do -> None
    rows = pai.boost_mask(base, q, k, cols, alpha, scaling, rows_from=4)
    assert rows is not None and (rows != base.expand(1, 4, 6, 6)).any(dim=1)[0, :4].sum() == 0
    assert (rows != base.expand(1, 4, 6, 6)).any(dim=1)[0, 4:, cols].all()
    assert pai.boost_mask(base, q, k, [], alpha, scaling) is None
    assert pai.boost_mask(base, q, k, cols, 0.0, scaling) is None
    assert pai.boost_mask(base, q, k, cols, alpha, scaling, rows_from=6) is None
    assert torch.equal(base, att.additive_mask(None, 6, 6, torch.float32, "cpu"))  # the input mask is untouched
    # one decode step after 5 cached keys: the single row is position 5
    one = pai.boost_mask(torch.zeros(1, 1, 1, 6), q[:, :, -1:], k, cols, alpha, scaling)
    assert one is not None and torch.allclose(one[:, :, 0, cols], new[:, :, -1, cols])


# --------------------------------------------------------------------------- shared decoding pieces

def test_extend_tensors_and_inputs() -> None:
    tensors = {"input_ids": torch.tensor([[1, 5, 6, 3]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
               "mm_token_type_ids": torch.tensor([[0, 1, 0, 0]]), "pixel_values": torch.zeros(4, 12),
               "image_grid_thw": torch.tensor([[1, 2, 2]])}
    out = dec.extend_tensors(tensors, [7, 8])
    assert out["input_ids"].tolist() == [[1, 5, 6, 3, 7, 8]] and out["attention_mask"].tolist() == [[1] * 6]
    assert out["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0, 0]]
    assert out["pixel_values"] is tensors["pixel_values"] and out["image_grid_thw"] is tensors["image_grid_thw"]
    assert dec.extend_tensors(tensors, [])["input_ids"] is tensors["input_ids"]
    with pytest.raises(ValueError, match="unknown per-token"):
        dec.extend_tensors({**tensors, "position_ids": torch.zeros(1, 4, dtype=torch.long)}, [7])
    inputs = ModelInputs(tensors=tensors, prompt="p", n_visual_tokens=4, image_token_positions=[1])
    ext = dec.extend_inputs(inputs, [9])
    assert dec.prompt_length(ext) == 5 and ext.image_token_positions == [1] and dec.prompt_length(inputs) == 4


def test_decode_loop_seeds_and_sampling() -> None:
    def one_hot(i: int) -> torch.Tensor:
        s = torch.full((10,), NEG_INF)
        s[i] = 0.0
        return s

    seq = [4, 5, 2, 6]
    res = dec.decode(one_hot(3), lambda toks: one_hot(seq[len(toks) - 1]), dec.argmax_token, 10, [2])
    assert res.tokens == [3, 4, 5, 2] and res.stopped_on_eos and res.n_new_tokens == 4
    capped = dec.decode(one_hot(3), lambda toks: one_hot(7), dec.argmax_token, 3, [2])
    assert capped.tokens == [3, 7, 7] and not capped.stopped_on_eos
    with pytest.raises(ValueError):
        dec.decode(one_hot(3), lambda toks: one_hot(7), dec.argmax_token, 0, [2])
    scores = torch.tensor([0.0, NEG_INF, 0.5, NEG_INF, 1.0])
    draws = [dec.sample_token(scores, _gen(3)) for _ in range(3)]
    assert len(set(draws)) == 1  # the same seed, the same draw
    many = [dec.sample_token(scores, g) for g in [_gen(11)] for _ in range(300)]
    assert set(many) <= {0, 2, 4} and set(many) == {0, 2, 4}  # never an -inf token
    with pytest.raises(ValueError):
        dec.sample_token(torch.full((3,), NEG_INF), _gen())
    rec = {"benchmark": "pope", "split": "random", "question_id": "7"}
    s = dec.item_seed(0, "pope", "random", "7", "vcd", "noise")
    assert s == dec.item_seed(0, "pope", "random", "7", "vcd", "noise") and 0 <= s < 2**63
    assert s != dec.item_seed(0, "pope", "random", "7", "vcd", "sample") != dec.item_seed(1, "pope", "random", "7",
                                                                                           "vcd", "sample")
    assert torch.equal(torch.randn(3, generator=dec.item_generator(0, rec, "vcd", "noise")),
                       torch.randn(3, generator=dec.item_generator(0, rec, "vcd", "noise")))
    with pytest.raises(ValueError):
        dec.item_seed(-1, "pope", "random", "7", "vcd", "noise")


def test_masked_yes_no() -> None:
    scores = torch.tensor([NEG_INF, 2.0, 1.0, NEG_INF, 0.5])
    unmasked = torch.tensor([0.0, 2.0, 1.0, 3.0, 0.5])
    yn = dec.masked_yes_no(scores, unmasked, [1, 2], [3])  # no is outside the plausibility set
    assert yn.no_logit == NEG_INF and yn.yes_plausible and not yn.no_plausible and not yn.fallback
    assert yn.yes_logit == pytest.approx(math.log(math.exp(2.0) + math.exp(1.0)))
    yn = dec.masked_yes_no(scores, unmasked, [0], [3])  # neither: fall back to the unmasked scores
    assert yn.fallback and (yn.yes_logit, yn.no_logit) == (0.0, 3.0)
    yn = dec.masked_yes_no(unmasked, unmasked, [1], [3])
    assert (yn.yes_logit, yn.no_logit, yn.fallback) == (2.0, 3.0, False)


# --------------------------------------------------------------------------- PAI boost on tiny models

BOOST_FAMILIES = ("llama", "qwen2_5_vl", "llava", "internvl")


@pytest.fixture(scope="module", params=BOOST_FAMILIES)
def case(request: pytest.FixtureRequest) -> Any:
    return _build(request.param)


def _logits(model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.inference_mode():
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().clone()


def _record(model: nn.Module, inputs: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Each decoder layer's output hidden states and its self_attn weights in one forward."""
    outs: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    hooks = []
    for layer in att.decoder_layers(model):
        hooks.append(layer.register_forward_hook(lambda _m, _a, o: outs.append(
            (o[0] if isinstance(o, tuple) else o).clone())))
        hooks.append(layer.self_attn.register_forward_hook(lambda _m, _a, o: weights.append(o[1].clone())))
    try:
        with torch.inference_mode():
            model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return outs, weights


def test_boost_without_image_keys_or_alpha_is_plain_eager(case: Any) -> None:
    with att.eager_attention(case.model):
        base = _logits(case.model, case.inputs)
    for positions, alpha in (([], 0.5), (case.image_positions, 0.0)):
        with pai.attention_boost(case.model, range(N_LAYERS), positions, alpha) as st:
            assert att.llm_attn_implementation(case.model) == pai.ATTN_IMPLEMENTATION
            out = _logits(case.model, case.inputs)
        assert torch.equal(out, base) and st.n_boosted == 0 and st.n_calls == N_LAYERS
    assert att.llm_attn_implementation(case.model) == "sdpa"


@pytest.mark.parametrize("layers", [[1, 2], [2], [0]])
def test_boost_changes_only_the_chosen_layers_and_rows(case: Any, layers: list[int]) -> None:
    with att.eager_attention(case.model):
        base, base_w = _record(case.model, case.inputs)
    n = int(case.inputs["input_ids"].shape[1])
    with pai.attention_boost(case.model, layers, case.image_positions, 0.5) as st:
        out, w = _record(case.model, case.inputs)
    assert (st.n_calls, st.n_boosted) == (len(layers), len(layers))
    first = layers[0]
    for j in range(first):
        assert torch.equal(out[j], base[j]) and torch.equal(w[j], base_w[j])  # layers before: unchanged
    assert torch.equal(out[first][0, :-1], base[first][0, :-1])  # earlier rows of the first boosted layer: unchanged
    assert not torch.equal(out[first][0, -1], base[first][0, -1])
    # at the first boosted layer, the last row's probabilities change by one common factor on the non-image keys
    # (the softmax normaliser) and by more on the image keys (exp(alpha * |s|) > 1)
    ratio = (w[first][0, :, -1] / base_w[first][0, :, -1]).double()  # [H, K]
    is_img = att.image_key_mask(n, case.image_positions)
    text = ratio[:, ~is_img]
    assert torch.allclose(text, text[:, :1].expand_as(text), rtol=1e-4)
    assert bool((ratio[:, is_img] >= text[:, :1] * (1 - 1e-5)).all()) and bool((ratio[:, is_img] > text[:, :1]).any())
    assert torch.allclose(w[first][0, :, :-1], base_w[first][0, :, :-1])  # rows before the last: unchanged
    # rows from a position on: the second-to-last row is boosted too
    with pai.attention_boost(case.model, layers, case.image_positions, 0.5, rows_from=n - 2):
        out2, _ = _record(case.model, case.inputs)
    assert torch.equal(out2[first][0, : n - 2], base[first][0, : n - 2])
    assert not torch.equal(out2[first][0, n - 2], base[first][0, n - 2])


def test_boost_context_restores_and_rejects_bad_layers(case: Any) -> None:
    vision_cfg = getattr(case.model.config, "vision_config", None)
    with pytest.raises(RuntimeError, match="boom"):
        with pai.attention_boost(case.model, [1], case.image_positions, 0.2):
            if vision_cfg is not None:
                assert vision_cfg._attn_implementation == "sdpa"  # the vision tower is not switched
            raise RuntimeError("boom")
    assert att.llm_attn_implementation(case.model) == "sdpa" and pai._BOOSTS == {}
    with pai.attention_boost(case.model, [1], case.image_positions, 0.2):
        with pytest.raises(RuntimeError, match="already inside"):
            with pai.attention_boost(case.model, [0, 1], case.image_positions, 0.2):
                pass
        assert len(pai._BOOSTS) == 1  # the failed inner context released nothing of the outer one
    assert pai._BOOSTS == {}
    for bad in ([N_LAYERS], [-1], []):
        with pytest.raises(IndexError):
            with pai.attention_boost(case.model, bad, case.image_positions, 0.2):
                pass


@pytest.mark.parametrize("family", ["llama", "llava"])
@pytest.mark.parametrize("first_step", [0, 1])
def test_cache_free_rows_match_cached_decoding(family: str, first_step: int) -> None:
    """The cache-free forward with rows_from = P - 1 + first_step equals PAI's cached decoding, where each step
    boosts only its newest row (and steps before first_step are not boosted)."""
    c = _build(family)
    model, layers, alpha = c.model, [1, 2], 0.5
    n_prompt = int(c.inputs["input_ids"].shape[1])
    forced = [11, 23, 37]
    cached: list[torch.Tensor] = []
    with torch.inference_mode():
        with pai.attention_boost(model, layers, c.image_positions if first_step == 0 else [], alpha):
            out = model(**c.inputs, use_cache=True)
        cached.append(out.logits[0, -1].float().clone())
        past = out.past_key_values
        for k, tok in enumerate(forced, 1):
            with pai.attention_boost(model, layers, c.image_positions if k >= first_step else [], alpha):
                out = model(input_ids=torch.tensor([[tok]]), past_key_values=past, use_cache=True)
            cached.append(out.logits[0, -1].float().clone())
            past = out.past_key_values
    rows_from = pai.boost_rows_from(n_prompt, first_step)
    for k in range(len(forced) + 1):
        ext = dec.extend_tensors(c.inputs, forced[:k])
        with pai.attention_boost(model, layers, c.image_positions, alpha, rows_from=rows_from):
            free = _logits(model, ext)
        assert torch.allclose(free, cached[k], atol=1e-4), f"step {k}"


# --------------------------------------------------------------------------- a tiny-LLaVA bundle

YES_ID, NO_ID, BIAS = 5, 7, 20.0
WORDS = {YES_ID: "Yes", NO_ID: "No"}


class TinyTokenizer:
    eos_token_id = 2

    def convert_ids_to_tokens(self, i: int) -> str:
        return WORDS.get(int(i), f"w{int(i)}")

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(WORDS.get(int(i), f"w{int(i)}") for i in ids if not (skip_special_tokens and int(i) in (1, 2)))


class TinyBundle:
    """ModelBundle stand-in around a tiny random LLaVA (3 layers, 4 image tokens from a 28 px image). The yes / no
    logits get +BIAS after the forward, so they lead as in a real POPE prompt."""

    def __init__(self, model: nn.Module, dtype: str, loads: list[str]) -> None:
        self.name, self.model_id, self.dtype = "llava", models.MODEL_IDS["llava"], dtype
        self.model, self.processor, self.tokenizer = model, None, TinyTokenizer()
        self.device = torch.device("cpu")
        self.image_side, self.pad_fill, self.n_layers = 336, (122, 116, 104), N_LAYERS
        self.yes_ids, self.no_ids = [YES_ID], [NO_ID]
        self.token_report = {"yes_ids_used": [YES_ID], "no_ids_used": [NO_ID]}
        self.image_token_id = IMG_ID
        self.loads = loads

    def build_inputs(self, question: str, image: Any) -> ModelInputs:
        h = zlib.crc32(question.encode("utf-8"))
        words = [10 + (h >> (5 * i)) % 40 for i in range(4)]
        ids = [1, *words[:2], *([IMG_ID] * 4 if image is not None else []), *words[2:]]
        tensors: dict[str, Any] = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids),
                                                                                                    dtype=torch.long)}
        if image is not None:
            arr = np.asarray(image.convert("RGB").resize((28, 28)), dtype=np.float32) / 255.0
            tensors["pixel_values"] = (torch.from_numpy(arr).permute(2, 0, 1)[None] - 0.5) / 0.5
        positions = [i for i, t in enumerate(ids) if t == IMG_ID]
        return ModelInputs(tensors=tensors, prompt=("<image>" if image is not None else "") + question,
                           n_visual_tokens=len(positions), image_token_positions=positions)

    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        with torch.inference_mode():  # an inference tensor, as ModelBundle.next_token_logits returns
            out = self.model(**inputs.tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float().clone()
            out[YES_ID] += BIAS
            out[NO_ID] += BIAS
        return out

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "n_layers": self.n_layers,
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "image_mode": "letterbox",
                "token_ids": self.token_report}

    def unload(self) -> None:
        pass


@pytest.fixture(scope="module")
def tiny_llava() -> nn.Module:
    return _build("llava").model


def _tiny_inputs(bundle: TinyBundle, question: str = "Is there a dog in the image?") -> ModelInputs:
    from PIL import Image

    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (336, 336, 3), dtype=np.uint8), "RGB")
    return bundle.build_inputs(question, img)


def test_vcd_first_token_and_generation_on_a_tiny_model(tiny_llava: nn.Module) -> None:
    bundle = TinyBundle(tiny_llava, "float32", [])
    inputs = _tiny_inputs(bundle)
    fwd = dec.Forwarder(bundle)
    step = vcd.first_token(bundle, inputs, vcd.POPE, _gen(4), fwd)
    assert fwd.n == 2 and not fwd.nonfinite
    assert not torch.equal(step.inputs_cd.tensors["pixel_values"], inputs.tensors["pixel_values"])
    assert torch.equal(step.inputs_cd.tensors["input_ids"], inputs.tensors["input_ids"])
    assert not torch.equal(step.logits, step.logits_cd)  # the noised image changes the logits
    assert torch.allclose(step.scores, vcd.vcd_logits(step.logits, step.logits_cd, 1.0, 0.2))
    again = vcd.first_token(bundle, inputs, vcd.POPE, _gen(4), dec.Forwarder(bundle))
    assert torch.equal(again.scores, step.scores)  # seeded noise
    g = dec.Forwarder(bundle)
    res = vcd.generate(bundle, step, vcd.POPE, dec.argmax_token, 3, g)
    assert res.tokens[0] == dec.argmax_token(step.scores) and len(res.tokens) == 3 and g.n == 4  # 2 per later step
    draws = []
    for _ in range(2):
        gen = _gen(9)
        draws.append(vcd.generate(bundle, step, vcd.POPE, lambda s, g=gen: dec.sample_token(s, g), 3,
                                  dec.Forwarder(bundle)).tokens)
    assert draws[0] == draws[1] and set(draws[0]) <= {YES_ID, NO_ID}  # only plausible tokens are sampled


def test_pai_first_token_official_and_always_on_a_tiny_model(tiny_llava: nn.Module) -> None:
    bundle = TinyBundle(tiny_llava, "float32", [])
    cond_inputs = _tiny_inputs(bundle)
    uncond_inputs = bundle.build_inputs("Is there a dog in the image?", None)
    with att.eager_attention(tiny_llava):
        plain_cond = bundle.next_token_logits(cond_inputs)
        plain_uncond = bundle.next_token_logits(uncond_inputs)
    official = pai.first_token(bundle, cond_inputs, uncond_inputs, pai.POPE, dec.Forwarder(bundle))
    assert official.layers == [2] and official.n_boosted_calls == 0  # no boost at the first answer token
    assert torch.equal(official.cond_logits, plain_cond) and torch.equal(official.uncond_logits, plain_uncond)
    assert torch.allclose(official.scores, pai.cfg_logits(plain_cond, plain_uncond, 1.1))
    always = pai.first_token(bundle, cond_inputs, uncond_inputs, pai.PAIParams(first_token="always"),
                             dec.Forwarder(bundle))
    assert always.n_boosted_calls == 1 and not torch.equal(always.cond_logits, plain_cond)
    no_cfg = pai.first_token(bundle, cond_inputs, None, pai.PAIParams(gamma=1.0), dec.Forwarder(bundle))
    assert no_cfg.uncond_logits is None and no_cfg.n_boosted_calls == 1  # without CFG the official code boosts
    assert torch.allclose(no_cfg.scores, torch.log_softmax(no_cfg.cond_logits, 0))
    fwd = dec.Forwarder(bundle)
    res = pai.generate(bundle, official, pai.POPE, dec.argmax_token, 3, fwd)
    assert len(res.tokens) == 3 and fwd.n == 4  # two later steps, two streams each
    with pytest.raises(ValueError, match="text-only"):
        pai.first_token(bundle, cond_inputs, cond_inputs, pai.POPE, dec.Forwarder(bundle))
    with pytest.raises(ValueError, match="needs an image"):
        pai.first_token(bundle, uncond_inputs, uncond_inputs, pai.POPE, dec.Forwarder(bundle))


# --------------------------------------------------------------------------- run_pope --method end to end

@pytest.fixture(scope="module")
def rp() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_pope_decoding", SCRIPT)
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
    return make_fake_pope(4)


@pytest.fixture()
def manifest_file(tmp_path: Path, fake_ds: datasets.Dataset) -> Path:
    path = tmp_path / "manifests" / "pope_analysis_fixture.csv"
    analysis = M.build_analysis(M.source_table(fake_ds), n=36, seed=0)
    M.write_bytes_atomic(path, M.manifest_csv_bytes(analysis, M.MANIFEST_COLUMNS))
    return path


def _run(rp: ModuleType, tiny: nn.Module, manifest: Path, out: Path, ds: datasets.Dataset, *extra: str,
         loads: list[str] | None = None, script: str | None = None) -> int:
    loads = [] if loads is None else loads

    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> TinyBundle:
        loads.append(dtype)
        return TinyBundle(tiny, dtype, loads)

    argv = ["--model", "llava", "--manifest", str(manifest), "--out", str(out), "--device", "cpu", "--dtype",
            "float32", "--fallback-dtype", "float32", *extra]
    kw = {} if script is None else {"script": script}
    return rp.main(argv, loader=loader, dataset=ds, **kw)


def _rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def _meta(path: Path) -> dict[str, Any]:
    return json.loads(path.with_name("rows.meta.json").read_text(encoding="utf-8"))


def test_run_pope_vcd_rows_meta_resume_and_determinism(rp: ModuleType, tiny_llava: nn.Module, tmp_path: Path,
                                                       manifest_file: Path, fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "vcd" / "rows.csv"
    loads: list[str] = []
    argv = ("--method", "vcd", "--limit", "4", "--vcd-max-new-tokens", "3")
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, *argv, loads=loads) == 0
    rows = _rows(out)
    assert list(rows.columns) == list(rp.METHOD_ROW_COLUMNS) and len(rows) == 8
    assert rows["condition"].tolist() == ["vcd", "vcd_sample"] * 4 and set(rows["method"]) == {"vcd"}
    first, sample = rows[rows["condition"] == "vcd"], rows[rows["condition"] == "vcd_sample"]
    assert (first["n_forwards"] == "2").all() and (first["generated_text"] == "").all()
    assert (first["greedy_text"] != "").all() and (sample["greedy_text"] == "").all()
    assert (sample["n_new_tokens"] == "3").all() and (sample["n_forwards"] == "6").all()  # 3 steps x 2 streams
    assert first["p_yes"].tolist() == sample["p_yes"].tolist()  # shared first step
    for r in rows.itertuples(index=False):
        assert math.isfinite(float(r.p_yes)) and int(r.correct) == int(r.pred_answer == r.gt_answer)
        assert r.n_visual_tokens == "4" and r.two_way_fallback == "0"
    for r in sample.itertuples(index=False):
        text = ast.literal_eval(r.generated_text)
        assert r.pred_answer == vcd.pope_answer(text, r.gt_answer)
    meta = _meta(out)
    assert meta["method"] == "vcd" and meta["conditions"] == ["vcd", "vcd_sample"]
    assert meta["image_conditions"] == ["original"] and meta["experiment"] == "vcd"
    mp = meta["method_params"]
    assert mp["commit"] == vcd.COMMIT and "llava1.5_pope.bash:6" in mp["sources"]["beta"]
    assert mp["settings"]["max_new_tokens"] == 3 and mp["matches_published"] is False
    assert meta["method_settings"]["seed"] == 0 and meta["method_seed_rule"] == dec.METHOD_SEED_RULE
    assert meta["counts"]["complete"] is True and meta["counts"]["n_expected_rows"] == 8
    assert (meta["greedy_check"]["n"], meta["greedy_check"]["passed"]) == (4, True)
    summ = meta["method_summary"]
    assert summ["vcd_sample"]["mean_new_tokens"] == 3.0 and summ["vcd"]["mean_forwards"] == 2.0
    assert meta["method_stats_this_run"]["first_token_forwards"] == 8 and loads == ["float32"]
    # resume: nothing to do, nothing rewritten
    before = out.read_bytes()
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, *argv, loads=loads) == 0
    assert out.read_bytes() == before and loads == ["float32"]
    # a fresh run gives the same rows (seeded noise and samples)
    out2 = tmp_path / "vcd2" / "rows.csv"
    assert _run(rp, tiny_llava, manifest_file, out2, fake_ds, *argv) == 0
    cols = [c for c in rp.METHOD_ROW_COLUMNS if c != "runtime_s"]
    assert _rows(out2)[cols].equals(rows[cols])
    # other settings into the same file are refused
    with pytest.raises(ValueError, match="settings"):
        _run(rp, tiny_llava, manifest_file, out, fake_ds, "--method", "vcd", "--limit", "4", "--vcd-beta", "0.1",
             "--vcd-max-new-tokens", "3")


def test_run_pope_pai_rows_and_first_token_policy(rp: ModuleType, tiny_llava: nn.Module, tmp_path: Path,
                                                  manifest_file: Path, fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "pai" / "rows.csv"
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, "--method", "pai", "--limit", "3") == 0
    rows = _rows(out)
    assert len(rows) == 3 and set(rows["condition"]) == {"pai"} and (rows["n_forwards"] == "2").all()
    meta = _meta(out)
    mp = meta["method_params"]
    assert mp["boosted_layers"] == [2, 3] and mp["first_boosted_step"] == 1 and mp["commit"] == pai.COMMIT
    assert meta["method_stats_this_run"]["first_token_boosted_layer_calls"] == 0
    assert meta["greedy_check"]["passed"] is True
    out2 = tmp_path / "pai_always" / "rows.csv"
    assert _run(rp, tiny_llava, manifest_file, out2, fake_ds, "--method", "pai", "--limit", "3",
                "--pai-first-token", "always") == 0
    meta2 = _meta(out2)
    assert meta2["method_stats_this_run"]["first_token_boosted_layer_calls"] == 3  # one boosted layer x 3 questions
    assert _rows(out2)["p_yes"].tolist() != rows["p_yes"].tolist()


def test_run_pope_method_guards(rp: ModuleType, tiny_llava: nn.Module, tmp_path: Path, manifest_file: Path,
                                fake_ds: datasets.Dataset) -> None:
    out = tmp_path / "g" / "rows.csv"
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, "--method", "vcd", "--conditions", "no_image") == 1
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, "--method", "vcd", "--image-mode", "native") == 1
    assert _run(rp, tiny_llava, manifest_file, out, fake_ds, "--method", "vcd", script="scripts/run_rq1.py") == 1
    for bad in (["--method", "vcd", "--vcd-beta", "0"], ["--method", "vcd", "--vcd-noise-step", "1000"],
                ["--method", "pai", "--pai-end-layer", "1"], ["--method", "pai", "--pai-gamma", "0"],
                ["--method", "dola"]):
        with pytest.raises(SystemExit):
            rp.parse_args(["--model", "llava", "--manifest", "m", *bad])
    a = rp.parse_args(["--model", "llava", "--manifest", "m"])
    assert a.method == "greedy" and rp.method_params(a) is None
    assert rp.default_experiment("pope_analysis_1500", "letterbox", "vcd") == "pope_analysis_1500_vcd"
    assert rp.default_experiment("pope_analysis_1500", "letterbox") == "pope_analysis_1500"
    # PAI never runs in bfloat16 (eager attention is modified)
    assert _run(rp, tiny_llava, manifest_file, tmp_path / "bf" / "rows.csv", fake_ds, "--method", "pai",
                "--dtype", "bfloat16", "--limit", "1") == 1
    # one file per method: a plain run's file is refused
    plain = tmp_path / "plain" / "rows.csv"
    plain.parent.mkdir(parents=True)
    plain.write_text(",".join(rp.ROW_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        _run(rp, tiny_llava, manifest_file, plain, fake_ds, "--method", "pai", "--limit", "1")
