"""vlmhall.attention: attention capture and image-key knockout on tiny random models (no downloads, CPU).

Five families: the bare Qwen2 and Llama text backbones (*ForCausalLM; "image" positions are designated token
positions) and tiny full Qwen2.5-VL / InternVL / LLaVA models (real vision towers and image tokens). Models are
built from small configs under a fixed torch seed, in float32 with sdpa (as the loader loads them).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from transformers import (
    CLIPVisionConfig,
    InternVLConfig,
    InternVLForConditionalGeneration,
    LlamaConfig,
    LlamaForCausalLM,
    LlavaConfig,
    LlavaForConditionalGeneration,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from vlmhall import attention as att

SEED = 20261018
N_LAYERS = 3
VOCAB = 64
IMG_ID, VIDEO_ID, VSTART_ID, VEND_ID = 60, 61, 62, 63  # special ids at the top of the tiny vocab
TEXT_KW: dict[str, Any] = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=N_LAYERS,
                               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                               initializer_range=0.2, bos_token_id=1, eos_token_id=2)
BACKBONE_IMAGE_POSITIONS = list(range(2, 8))  # designated "image" keys in a 12-token backbone sequence
FAMILIES = ("qwen2", "llama", "qwen2_5_vl", "internvl", "llava")
VLM_FAMILIES = ("qwen2_5_vl", "internvl", "llava")


@dataclass
class Case:
    family: str
    model: nn.Module
    inputs: dict[str, torch.Tensor]  # one image (or designated image positions for a backbone)
    image_positions: list[int]
    text_inputs: dict[str, torch.Tensor]  # a text-only sequence: zero image tokens


def _ids(*parts: list[int]) -> torch.Tensor:
    return torch.tensor([sum(parts, [])], dtype=torch.long)


def _text_tokens(n: int, gen: torch.Generator) -> list[int]:
    return torch.randint(3, IMG_ID, (n,), generator=gen).tolist()


def _seeded(build: Callable[[], nn.Module]) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return build().eval()


def _build(family: str) -> Case:
    gen = torch.Generator().manual_seed(SEED)
    if family in ("qwen2", "llama"):
        cfg_cls, cls = (Qwen2Config, Qwen2ForCausalLM) if family == "qwen2" else (LlamaConfig, LlamaForCausalLM)
        model = _seeded(lambda: cls(cfg_cls(**TEXT_KW)))
        ids = _ids(_text_tokens(12, gen))
        return Case(family, model, {"input_ids": ids}, list(BACKBONE_IMAGE_POSITIONS),
                    {"input_ids": _ids(_text_tokens(9, gen))})
    if family == "qwen2_5_vl":
        text = {**TEXT_KW, "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2],
                                               "rope_theta": 10000.0}}
        vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32, patch_size=14,
                      spatial_merge_size=2, temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1])
        cfg = Qwen2_5_VLConfig(text_config=text, vision_config=vision, image_token_id=IMG_ID, video_token_id=VIDEO_ID,
                               vision_start_token_id=VSTART_ID, vision_end_token_id=VEND_ID)
        model = _seeded(lambda: Qwen2_5_VLForConditionalGeneration(cfg))
        # one 56 x 56 image: a 4 x 4 grid of 14 px patches, merged 2 x 2 -> 4 image tokens
        ids = _ids(_text_tokens(2, gen), [VSTART_ID], [IMG_ID] * 4, [VEND_ID], _text_tokens(4, gen))
        inputs = {"input_ids": ids, "pixel_values": torch.randn(16, 3 * 2 * 14 * 14, generator=gen),
                  "image_grid_thw": torch.tensor([[1, 4, 4]])}
    elif family == "internvl":
        cfg = InternVLConfig(vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                num_attention_heads=4, image_size=[56, 56], patch_size=[14, 14]),
                             text_config={"model_type": "qwen2", **TEXT_KW}, image_token_id=IMG_ID,
                             downsample_ratio=0.5, vision_feature_layer=-1, projector_hidden_act="gelu")
        model = _seeded(lambda: InternVLForConditionalGeneration(cfg))
        # one 56 x 56 tile: 4 x 4 patches pixel-shuffled by 0.5 -> 4 image tokens
        ids = _ids(_text_tokens(2, gen), [IMG_ID] * 4, _text_tokens(4, gen))
        inputs = {"input_ids": ids, "pixel_values": torch.randn(1, 3, 56, 56, generator=gen)}
    elif family == "llava":
        cfg = LlavaConfig(vision_config=CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                         num_attention_heads=4, image_size=28, patch_size=14,
                                                         projection_dim=32).to_dict(),
                          text_config=LlamaConfig(**TEXT_KW).to_dict(), image_token_id=IMG_ID, vision_feature_layer=-1)
        model = _seeded(lambda: LlavaForConditionalGeneration(cfg))
        # one 28 x 28 image: 2 x 2 patches, CLS dropped ("default") -> 4 image tokens
        ids = _ids(_text_tokens(2, gen), [IMG_ID] * 4, _text_tokens(4, gen))
        inputs = {"input_ids": ids, "pixel_values": torch.randn(1, 3, 28, 28, generator=gen)}
    else:
        raise ValueError(family)
    positions = torch.nonzero(inputs["input_ids"][0] == IMG_ID).flatten().tolist()
    return Case(family, model, inputs, positions, {"input_ids": _ids(_text_tokens(9, gen))})


@pytest.fixture(scope="module", params=FAMILIES)
def case(request: pytest.FixtureRequest) -> Case:
    return _build(request.param)


def _logits(model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.inference_mode():
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().clone()


def _layer_outputs(model: nn.Module, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Each LLM decoder layer's output hidden states, recorded by test-local forward hooks."""
    outs: list[torch.Tensor] = []
    hooks = [layer.register_forward_hook(lambda _m, _a, o: outs.append((o[0] if isinstance(o, tuple) else o).clone()))
             for layer in att.decoder_layers(model)]
    try:
        with torch.inference_mode():
            model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return outs


def _hooks(model: nn.Module) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Ids of the forward / forward-pre hooks on each LLM attention module (transformers itself installs
    persistent output-capturing hooks the first time output_attentions is used, so compare snapshots)."""
    return [(tuple(layer.self_attn._forward_hooks), tuple(layer.self_attn._forward_pre_hooks))
            for layer in att.decoder_layers(model)]


# --------------------------------------------------------------------------- the five acceptance checks

def test_decoder_layers_found(case: Case) -> None:
    layers = att.decoder_layers(case.model, N_LAYERS)
    assert len(layers) == N_LAYERS
    assert att.llm_attn_implementation(case.model) == "sdpa"
    if case.family in VLM_FAMILIES:
        assert len(case.image_positions) == 4


def test_1_knockout_changes_logits_when_image_keys_exist(case: Case) -> None:
    with att.eager_attention(case.model):
        base = _logits(case.model, case.inputs)
    for layer in range(N_LAYERS):
        with att.knockout(case.model, layer, case.image_positions) as ko:
            assert ko.attn_implementation == "eager" and ko.previous_attn_implementation == "sdpa"
            masked = _logits(case.model, case.inputs)
        assert (ko.n_calls, ko.n_masked) == (1, 1)
        assert torch.isfinite(masked).all()
        assert not torch.equal(masked, base), f"knockout at layer {layer} left the logits unchanged"
        assert (masked - base).abs().max().item() > 1e-6


def test_2_knockout_with_zero_image_tokens_is_a_noop(case: Case) -> None:
    ids = case.text_inputs["input_ids"]
    positions = torch.nonzero(ids[0] == IMG_ID).flatten().tolist()
    assert positions == []
    for inputs, pos in ((case.text_inputs, positions), (case.inputs, [])):
        with att.eager_attention(case.model):
            base = _logits(case.model, inputs)
        for layer in range(N_LAYERS):
            with att.knockout(case.model, layer, pos) as ko:
                masked = _logits(case.model, inputs)
            assert (ko.n_calls, ko.n_masked) == (1, 0)
            assert torch.equal(masked, base), f"empty knockout at layer {layer} changed the logits"


def test_3_hooks_removed_after_context(case: Case) -> None:
    hooks = _hooks(case.model)
    base = _logits(case.model, case.inputs)  # unhooked, sdpa (as loaded)
    vision_cfg = getattr(case.model.config, "vision_config", None)
    with att.capture_attention(case.model, case.image_positions) as cap:
        if vision_cfg is not None:
            assert vision_cfg._attn_implementation == "sdpa"  # the vision tower is not switched
        assert att.llm_attn_implementation(case.model) == "eager"
        assert _hooks(case.model) != hooks
        _logits(case.model, case.inputs)
    assert cap.complete
    with att.knockout(case.model, 1, case.image_positions):
        assert _hooks(case.model) != hooks
        _logits(case.model, case.inputs)
    with pytest.raises(RuntimeError, match="boom"):  # an error inside the block still cleans up
        with att.knockout(case.model, 0, case.image_positions):
            raise RuntimeError("boom")
    assert _hooks(case.model) == hooks
    assert att.llm_attn_implementation(case.model) == "sdpa"
    assert torch.equal(_logits(case.model, case.inputs), base)


def test_4_image_and_text_mass_sum_to_one_under_eager(case: Case) -> None:
    with att.capture_attention(case.model, case.image_positions) as cap:
        with torch.inference_mode():
            out = case.model(**case.inputs, use_cache=False, logits_to_keep=1, output_attentions=True)
    assert cap.attn_implementation == "eager" and cap.previous_attn_implementation == "sdpa"
    image, text = cap.image_mass, cap.text_mass
    assert len(image) == len(text) == N_LAYERS
    for i in range(N_LAYERS):
        assert abs(image[i] + text[i] - 1.0) <= 1e-4
        assert 0.0 < image[i] < 1.0
    # cross-check against transformers' own output_attentions (eager): last row, mean over heads
    ref = [float(a[0, :, -1, case.image_positions].float().mean(0).sum()) for a in out.attentions[-N_LAYERS:]]
    assert image == pytest.approx(ref, abs=1e-6)


def test_5_knockout_leaves_earlier_layers_unchanged(case: Case) -> None:
    with att.eager_attention(case.model):
        base = _layer_outputs(case.model, case.inputs)
    for layer in range(N_LAYERS):
        with att.knockout(case.model, layer, case.image_positions):
            masked = _layer_outputs(case.model, case.inputs)
        assert len(masked) == len(base) == N_LAYERS
        for j in range(layer):
            assert torch.equal(masked[j], base[j]), f"knockout at {layer} changed layer {j}"
        assert not torch.equal(masked[layer][0, -1], base[layer][0, -1])
        # only the answer row is knocked out: earlier positions of layer `layer` are unchanged
        assert torch.equal(masked[layer][0, :-1], base[layer][0, :-1])


# --------------------------------------------------------------------------- more behaviour

def test_capture_under_knockout_sees_zero_image_mass(case: Case) -> None:
    hooks = _hooks(case.model)
    with att.capture_attention(case.model, case.image_positions) as cap:
        _logits(case.model, case.inputs)
    base = cap.image_mass
    for layer in range(N_LAYERS):
        with att.knockout(case.model, layer, case.image_positions):
            with att.capture_attention(case.model, case.image_positions) as cap:
                _logits(case.model, case.inputs)
        assert cap.image_mass[layer] == 0.0
        assert cap.text_mass[layer] == pytest.approx(1.0, abs=1e-4)
        assert cap.image_mass[:layer] == base[:layer]
    assert att.llm_attn_implementation(case.model) == "sdpa" and _hooks(case.model) == hooks


def test_knockout_under_sdpa_matches_eager(case: Case) -> None:
    """With attn_implementation=None the hook rebuilds sdpa's implicit causal mask; same result as eager."""
    for layer in range(N_LAYERS):
        with att.knockout(case.model, layer, case.image_positions, attn_implementation=None) as ko:
            assert ko.attn_implementation == "sdpa"
            sdpa = _logits(case.model, case.inputs)
        with att.knockout(case.model, layer, case.image_positions) as ko:
            eager = _logits(case.model, case.inputs)
        assert torch.allclose(sdpa, eager, atol=1e-5)


def test_knockout_from_answer_position_masks_later_rows(case: Case) -> None:
    n = case.inputs["input_ids"].shape[1]
    with att.eager_attention(case.model):
        base = _layer_outputs(case.model, case.inputs)
    with att.knockout(case.model, 0, case.image_positions, answer_position=n - 2):
        masked = _layer_outputs(case.model, case.inputs)
    assert torch.equal(masked[0][0, : n - 2], base[0][0, : n - 2])
    assert not torch.equal(masked[0][0, n - 2], base[0][0, n - 2])
    assert not torch.equal(masked[0][0, n - 1], base[0][0, n - 1])


def test_bfloat16_knockout_and_capture() -> None:
    """The CPU check dtype (bf16): the knockout mask keeps the model dtype and the mass still sums to ~1."""
    case = _build("llama")
    model = case.model.to(torch.bfloat16)
    with att.eager_attention(model):
        base = _logits(model, case.inputs)
    with att.knockout(model, 1, case.image_positions) as ko:
        masked = _logits(model, case.inputs)
    assert ko.n_masked == 1 and torch.isfinite(masked).all() and not torch.equal(masked, base)
    with att.capture_attention(model, case.image_positions) as cap:
        _logits(model, case.inputs)
    assert all(abs(i + t - 1.0) <= 2e-2 for i, t in zip(cap.image_mass, cap.text_mass, strict=True))


def test_capture_values_bit_identical_on_one_device(case: Case) -> None:
    """layer_values (each value to CPU float32, then stack) equals stacking in place on a single device."""
    with att.capture_attention(case.model, case.image_positions) as cap:
        _logits(case.model, case.inputs)
    assert cap.image_mass == torch.stack(cap._image).cpu().tolist()
    assert cap.text_mass == torch.stack(cap._text).cpu().tolist()


class FakeDeviceTensor(torch.Tensor):
    """A CPU tensor tagged with a pretend device (e.g. "cuda:1"), to emulate LLM layers spread over GPUs by
    device_map="auto" on a machine without GPUs.

    torch.stack / torch.cat over tensors with different tags raise like real cross-device ops; the results of other
    ops keep their input's tag; .cpu() and .to(device="cpu" ...) return a plain CPU tensor. The real .device is
    always cpu, so this emulates only what the capture code does with per-layer values (compute, move, stack); it
    is not a GPU test (that needs --run-gpu hardware with two GPUs).
    """

    fake_device: str = "cpu"

    @classmethod
    def tag(cls, t: torch.Tensor, device: str) -> FakeDeviceTensor:
        with torch._C.DisableTorchFunctionSubclass():
            out = t.as_subclass(cls)
        out.fake_device = device
        return out

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: tuple[Any, ...] = (),
                           kwargs: dict[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        flat = [x for a in (*args, *kwargs.values()) for x in (a if isinstance(a, list | tuple) else (a,))]
        tags = sorted({x.fake_device for x in flat if isinstance(x, FakeDeviceTensor)})
        if func in (torch.stack, torch.cat) and len(tags) > 1:
            raise RuntimeError(f"Expected all tensors to be on the same device, but found at least two devices, {tags}")
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **kwargs)
        to_cpu = func is torch.Tensor.cpu or (func is torch.Tensor.to and cls._cpu_target(args[1:], kwargs))
        return cls._retag(out, None if to_cpu or not tags else tags[0])

    @staticmethod
    def _cpu_target(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        dev = kwargs.get("device", next((a for a in args if isinstance(a, str | torch.device)), None))
        return dev is not None and torch.device(dev).type == "cpu"

    @classmethod
    def _retag(cls, out: Any, device: str | None) -> Any:
        if isinstance(out, list | tuple):
            return type(out)(cls._retag(o, device) for o in out)
        if not isinstance(out, torch.Tensor):
            return out
        if device is None:
            with torch._C.DisableTorchFunctionSubclass():
                return out.as_subclass(torch.Tensor)
        return cls.tag(out, device)


def test_fake_device_tensor_emulates_cross_device_stack() -> None:
    a = FakeDeviceTensor.tag(torch.tensor(0.25), "cuda:0")
    b = FakeDeviceTensor.tag(torch.tensor(0.5), "cuda:1")
    with pytest.raises(RuntimeError, match="same device"):
        torch.stack([a, b])  # what AttentionCapture did before: stack the per-layer values where they are
    assert isinstance(a * 2, FakeDeviceTensor) and (a * 2).fake_device == "cuda:0"
    moved = [a.to(device="cpu", dtype=torch.float32), b.cpu()]
    assert all(type(m) is torch.Tensor for m in moved)
    assert torch.stack(moved).tolist() == [0.25, 0.5]


def test_capture_with_layers_on_different_devices() -> None:
    """The capture hooks receive each layer's weights on that layer's (pretend) GPU, as under device_map="auto";
    image_mass / text_mass still stack them, with the same values as on one device."""
    gen = torch.Generator().manual_seed(SEED)
    devices = ["cuda:0", "cuda:0", "cuda:1"]
    weights = [torch.softmax(torch.randn(1, 4, 3, 6, generator=gen), dim=-1) for _ in devices]
    positions = [1, 2, 4]
    on_one = att.AttentionCapture(positions, -1, len(devices), "eager", "sdpa")
    spread = att.AttentionCapture(positions, -1, len(devices), "eager", "sdpa")
    module = SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"))
    for i, (w, dev) in enumerate(zip(weights, devices, strict=True)):
        on_one._hook(i)(module, (), (torch.zeros(1), w))
        spread._hook(i)(module, (), (torch.zeros(1), FakeDeviceTensor.tag(w, dev)))
    assert {v.fake_device for v in spread._image} == {"cuda:0", "cuda:1"}
    with pytest.raises(RuntimeError, match="same device"):
        torch.stack(spread._image)
    assert spread.image_mass == on_one.image_mass and spread.text_mass == on_one.text_mass
    want = [float(w[0, :, -1, positions].float().mean(0).sum()) for w in weights]
    assert spread.image_mass == pytest.approx(want, abs=1e-6)
    assert all(abs(i + t - 1.0) <= 1e-5 for i, t in zip(spread.image_mass, spread.text_mass, strict=True))


def test_capture_needs_one_forward() -> None:
    model = _build("llama").model
    ids = {"input_ids": _ids(_text_tokens(6, torch.Generator().manual_seed(SEED)))}
    hooks = _hooks(model)
    with att.capture_attention(model, [1, 2]) as cap:
        with pytest.raises(RuntimeError, match="no attention captured"):
            _ = cap.image_mass
        _logits(model, ids)
        with pytest.raises(RuntimeError, match="captured twice"):
            _logits(model, ids)
        cap.clear()
        _logits(model, ids)
        assert cap.complete
    assert _hooks(model) == hooks


def test_bundle_target_and_layer_checks() -> None:
    model = _build("qwen2").model
    hooks = _hooks(model)
    bundle = SimpleNamespace(name="tiny", model=model, n_layers=N_LAYERS)
    assert len(att.decoder_layers(bundle)) == N_LAYERS
    with pytest.raises(RuntimeError, match="expected n_layers"):
        att.decoder_layers(SimpleNamespace(name="tiny", model=model, n_layers=N_LAYERS + 1))
    with pytest.raises(RuntimeError, match="unloaded"):
        att.decoder_layers(SimpleNamespace(name="tiny", model=None, n_layers=N_LAYERS))
    with pytest.raises(IndexError):
        with att.knockout(bundle, N_LAYERS, [0]):
            pass
    with pytest.raises(ValueError, match="unknown attention implementation"):
        with att.eager_attention(bundle, "flash_attention_2"):
            pass
    with pytest.raises(ValueError, match="boom"):
        with att.eager_attention(bundle):
            raise ValueError("boom")
    assert att.llm_attn_implementation(bundle) == "sdpa"
    assert _hooks(model) == hooks


# --------------------------------------------------------------------------- pure functions

def test_check_positions() -> None:
    assert att.check_positions([5, 2, 2, 3]) == [2, 3, 5]
    assert att.check_positions([]) == []
    with pytest.raises(ValueError):
        att.check_positions([-1])
    with pytest.raises(ValueError):
        att.check_positions([4], length=4)


def test_answer_attention_mass() -> None:
    w = torch.zeros(1, 2, 3, 4)
    w[0, 0, -1] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    w[0, 1, -1] = torch.tensor([0.3, 0.3, 0.2, 0.2])  # head mean [0.2, 0.25, 0.25, 0.3]
    image, text = att.answer_attention_mass(w, [3])
    assert float(image) == pytest.approx(0.3) and float(text) == pytest.approx(0.7)
    image, text = att.answer_attention_mass(w, [])
    assert float(image) == 0.0 and float(text) == pytest.approx(1.0)
    image, _ = att.answer_attention_mass(w, [0, 1], query_index=0)  # row 0 is all zeros here
    assert float(image) == 0.0
    with pytest.raises(ValueError):
        att.answer_attention_mass(torch.zeros(2, 2, 3, 4), [0])
    with pytest.raises(IndexError):
        att.answer_attention_mass(w, [0], query_index=3)


def test_knockout_rows() -> None:
    assert att.knockout_rows(5, 5) == range(4, 5)
    assert att.knockout_rows(5, 5, answer_position=2) == range(2, 5)
    assert att.knockout_rows(1, 6, answer_position=5) == range(0, 1)  # one decode step after 5 cached tokens
    assert len(att.knockout_rows(1, 6, answer_position=7)) == 0
    with pytest.raises(ValueError):
        att.knockout_rows(3, 2)


def test_additive_mask_forms() -> None:
    lo = torch.finfo(torch.float32).min
    causal = att.additive_mask(None, 3, 3, torch.float32, "cpu")
    assert causal.shape == (1, 1, 3, 3)
    assert causal[0, 0].tolist() == [[0.0, lo, lo], [0.0, 0.0, lo], [0.0, 0.0, 0.0]]
    allowed = torch.tensor([[True, False], [True, True]])
    assert att.additive_mask(allowed, 2, 2, torch.float32, "cpu")[0, 0].tolist() == [[0.0, lo], [0.0, 0.0]]
    f = torch.zeros(1, 1, 2, 2)
    assert att.additive_mask(f, 2, 2, torch.float32, "cpu") is f
    offset = att.additive_mask(None, 1, 4, torch.float32, "cpu")  # one query after 3 cached keys sees all 4
    assert offset[0, 0].tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_knockout_mask_entries() -> None:
    lo, inf = torch.finfo(torch.float32).min, float("-inf")
    out = att.knockout_mask(None, [0, 1], 4, 4, torch.float32, "cpu")
    assert out is not None
    expected = att.additive_mask(None, 4, 4, torch.float32, "cpu").clone()
    expected[0, 0, 3, [0, 1]] = inf
    assert torch.equal(out, expected)
    out = att.knockout_mask(None, [1], 4, 4, torch.float32, "cpu", answer_position=2)
    assert out[0, 0, 2].tolist() == [0.0, inf, 0.0, lo]
    assert out[0, 0, 3].tolist() == [0.0, inf, 0.0, 0.0]
    assert out[0, 0, 1].tolist() == [0.0, 0.0, lo, lo]  # rows before the answer are unchanged
    base = torch.zeros(2, 1, 3, 3, dtype=torch.float16)  # a batch of float masks keeps its shape and dtype
    out = att.knockout_mask(base, [0], 3, 3, torch.float16, "cpu")
    assert out.shape == (2, 1, 3, 3) and out.dtype == torch.float16
    assert torch.isinf(out[:, 0, 2, 0]).all() and not torch.isinf(out[:, 0, :2]).any()
    assert att.knockout_mask(None, [], 4, 4, torch.float32, "cpu") is None
    assert att.knockout_mask(None, [0], 4, 4, torch.float32, "cpu", answer_position=9) is None
    with pytest.raises(ValueError, match="out of range"):
        att.knockout_mask(None, [4], 4, 4, torch.float32, "cpu")
    with pytest.raises(ValueError, match="no visible key"):
        att.knockout_mask(None, [0, 1], 2, 2, torch.float32, "cpu")
    with pytest.raises(ValueError, match="does not end in"):
        att.knockout_mask(torch.zeros(1, 1, 3, 3), [0], 4, 4, torch.float32, "cpu")
