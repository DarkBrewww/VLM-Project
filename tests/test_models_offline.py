"""vlmhall.models offline: registry, pure helpers, build_inputs and the qwen / internvl loaders with fake HF
classes.

No download, no GPU: transformers is replaced in sys.modules by a stub module for the loader tests.
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from vlmhall import models
from vlmhall.conditions import (
    IMAGE_CONDITIONS,
    TEXT_CONDITIONS,
    ConditionContext,
    RandomImagePool,
    get_condition,
    letterbox,
    parse_conditions,
)
from vlmhall.models import ModelBundle, ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMG = 151655  # Qwen2.5-VL image_token_id (config default)
QWEN_MEAN = (0.48145466, 0.4578275, 0.40821073)
IVL_IMG = 151667  # InternVL3-2B-hf <IMG_CONTEXT> id (config.image_token_id)
IVL_START, IVL_END = 151665, 151666  # <img>, </img> (only their presence matters here)
IMAGENET_MEAN = (0.485, 0.456, 0.406)


# --------------------------------------------------------------------------- fakes

class FakeTokenizer:
    VOCAB = {"Yes": [1], "yes": [2], " Yes": [3, 4], "No": [5], "no": [6], " No": [7]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return list(self.VOCAB[text])

    def convert_ids_to_tokens(self, i: int) -> str:
        return f"<{i}>"

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{i}" for i in ids)


class FakeProcessor:
    """Renders the chat as text and returns n_image_tokens image placeholders when an image is passed."""

    def __init__(self, n_image_tokens: int = 256) -> None:
        self.tokenizer = FakeTokenizer()
        self.image_processor = SimpleNamespace(image_mean=list(QWEN_MEAN))
        self.n_image_tokens = n_image_tokens
        self.messages: list[Any] = []
        self.images: list[Any] = []

    def apply_chat_template(self, messages: list[dict], tokenize: bool, add_generation_prompt: bool) -> str:
        assert tokenize is False and add_generation_prompt is True
        self.messages.append(messages)
        parts = ["<|image_pad|>" if c["type"] == "image" else c["text"] for c in messages[0]["content"]]
        return "<user>" + "".join(parts) + "<assistant>"

    def __call__(self, text: list[str], images: list[Image.Image] | None, return_tensors: str) -> dict:
        assert return_tensors == "pt" and len(text) == 1
        self.images.append(images)
        ids = [11, 12] + ([IMG] * self.n_image_tokens if images else []) + [13, 14, 15]
        enc: dict[str, Any] = {"input_ids": torch.tensor([ids]),
                               "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            enc["pixel_values"] = torch.zeros(4, 3, dtype=torch.float32)
            enc["image_grid_thw"] = torch.tensor([[1, 32, 32]])
        return enc


class FakeModel(torch.nn.Module):
    def __init__(self, vocab: int = 8) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.vocab = vocab
        self.calls: list[dict] = []
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=36), num_hidden_layers=99,
                                      image_token_id=IMG, _attn_implementation="sdpa")

    def forward(self, **kw: Any) -> SimpleNamespace:
        self.calls.append(kw)
        n = kw["input_ids"].shape[1]
        logits = torch.arange(n * self.vocab, dtype=torch.float16).reshape(1, n, self.vocab)
        return SimpleNamespace(logits=logits[:, -kw["logits_to_keep"]:])

    def generate(self, **kw: Any) -> torch.Tensor:
        self.calls.append(kw)
        new = torch.tensor([[5, 7, 2]])[:, : kw["max_new_tokens"]]
        return torch.cat([kw["input_ids"], new], dim=1)


class NativeFakeProcessor(FakeProcessor):
    """Like Qwen's processor at native resolution: grid (1, 2*ceil(h/28), 2*ceil(w/28)), one token per 2x2 merge."""

    def __init__(self, extra_tokens: int = 0) -> None:
        super().__init__()
        self.image_processor = SimpleNamespace(image_mean=list(QWEN_MEAN), merge_size=2)
        self.extra_tokens = extra_tokens

    def __call__(self, text: list[str], images: list[Image.Image] | None, return_tensors: str) -> dict:
        if images:
            w, h = images[0].size
            grid = [1, 2 * -(-h // 28), 2 * -(-w // 28)]
            self.n_image_tokens = grid[0] * grid[1] * grid[2] // 4 + self.extra_tokens
        enc = super().__call__(text, images, return_tensors)
        if images:
            enc["image_grid_thw"] = torch.tensor([grid])
        return enc


class InternVLFakeProcessor:
    """Like InternVLProcessor: <IMG_CONTEXT> placeholder -> <img> + 256 x <IMG_CONTEXT> per tile + </img>.

    Without crop_to_patches=False it tiles like the real processor's default (2 tiles + a thumbnail here), so
    a bundle that forgets the kwarg gets 768 image tokens instead of 256.
    """

    def __init__(self, seq_len: int = 256, size: int = 448) -> None:
        self.tokenizer = FakeTokenizer()
        self.image_processor = SimpleNamespace(image_mean=list(IMAGENET_MEAN), size={"height": size, "width": size})
        self.image_seq_length = seq_len
        self.image_token_id = IVL_IMG
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: list[dict], tokenize: bool, add_generation_prompt: bool) -> str:
        assert tokenize is False and add_generation_prompt is True
        parts = ["<IMG_CONTEXT>\n" if c["type"] == "image" else c["text"] for c in messages[0]["content"]]
        return "<|im_start|>user\n" + "".join(parts) + "<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text: list[str], images: list[Image.Image] | None, return_tensors: str, **kw: Any) -> dict:
        assert return_tensors == "pt" and len(text) == 1
        self.calls.append({"images": images, "kw": kw})
        tiles = 0 if not images else (1 if kw.get("crop_to_patches", True) is False else 3)
        img = [IVL_START] + [IVL_IMG] * (self.image_seq_length * tiles) + [IVL_END] if tiles else []
        ids = [21, 22] + img + [23, 24]
        enc: dict[str, Any] = {"input_ids": torch.tensor([ids]),
                               "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            enc["pixel_values"] = torch.zeros(tiles, 3, 448, 448, dtype=torch.float32)
        return enc


class InternVLFakeModel(FakeModel):
    def __init__(self, tile: int = 448, ratio: float = 0.5) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=28),
            vision_config=SimpleNamespace(image_size=[tile, tile], patch_size=[14, 14], num_hidden_layers=24,
                                          _attn_implementation="sdpa"),
            downsample_ratio=ratio, image_token_id=IVL_IMG, _attn_implementation="sdpa")


def make_internvl_bundle(processor: InternVLFakeProcessor | None = None,
                         model: torch.nn.Module | None = None) -> ModelBundle:
    return ModelBundle(name="internvl", model_id=models.MODEL_IDS["internvl"], model=model,
                       processor=processor or InternVLFakeProcessor(), device=torch.device("cpu"), dtype="float16",
                       image_side=448, pad_fill=models.pad_fill_from_mean(IMAGENET_MEAN), n_layers=28,
                       yes_ids=[1, 2], no_ids=[5, 6], token_report={}, image_token_id=IVL_IMG,
                       image_kwargs=dict(models.INTERNVL_IMAGE_KWARGS))


def make_bundle(processor: FakeProcessor | None = None, model: torch.nn.Module | None = None,
                image_mode: str = "letterbox") -> ModelBundle:
    return ModelBundle(name="qwen", model_id=models.MODEL_IDS["qwen"], model=model,
                       processor=processor or FakeProcessor(), device=torch.device("cpu"), dtype="float16",
                       image_side=448, pad_fill=models.pad_fill_from_mean(QWEN_MEAN), n_layers=36, yes_ids=[1, 2],
                       no_ids=[5, 6], token_report={"yes_ids_used": [1, 2], "no_ids_used": [5, 6]},
                       image_token_id=IMG, image_mode=image_mode)


def random_canvas(side: int = 448, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (side, side, 3), dtype=np.uint8), "RGB")


# --------------------------------------------------------------------------- registry and pure helpers

def test_registry_knows_qwen_and_internvl_and_defers_llava() -> None:
    assert models.model_id("qwen") == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert models.model_id("internvl") == "OpenGVLab/InternVL3-2B-hf"
    assert models.KNOWN_MODELS == ("qwen", "internvl", "llava")
    with pytest.raises(NotImplementedError, match="Phase 1"):
        models.model_id("llava")
    with pytest.raises(NotImplementedError, match="Phase 1"):
        models.load_model("llava", "cpu", "float16")
    with pytest.raises(NotImplementedError, match="unknown model"):
        models.load_model("gpt-4v", "cpu")
    with pytest.raises(ValueError, match="multiple of 28"):
        models.load_model("qwen", "cpu", image_side=450)  # checked before any download
    with pytest.raises(ValueError, match="fixed 448"):
        models.load_model("internvl", "cpu", image_side=336)  # checked before any download
    with pytest.raises(ValueError, match="qwen"):
        models.load_model("internvl", "cpu", image_mode="native")


@pytest.mark.parametrize(("ids", "want"), [
    ([[11, IMG, IMG, IMG, 12]], [1, 2, 3]),
    ([11, 12, 13], []),
    (np.array([IMG, 5, IMG]), [0, 2]),
    (torch.tensor([[1, 2, IMG, IMG]]), [2, 3]),
])
def test_image_token_positions(ids: Any, want: list[int]) -> None:
    assert models.image_token_positions(ids, IMG) == want


def test_image_token_positions_rejects_batches_and_3d() -> None:
    with pytest.raises(ValueError, match="batch of 1"):
        models.image_token_positions(torch.zeros(2, 4, dtype=torch.long), IMG)
    with pytest.raises(ValueError, match="1-D"):
        models.image_token_positions(torch.zeros(1, 2, 3, dtype=torch.long), IMG)


def test_n_llm_layers_prefers_the_text_config() -> None:
    assert models.n_llm_layers(SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=36),
                                               num_hidden_layers=99)) == 36
    assert models.n_llm_layers(SimpleNamespace(num_hidden_layers=28)) == 28
    assert models.n_llm_layers(SimpleNamespace(text_config=None, num_hidden_layers=24)) == 24
    with pytest.raises(ValueError):
        models.n_llm_layers(SimpleNamespace())


def test_visual_tokens_pad_fill_and_prompt() -> None:
    assert models.qwen_visual_tokens(448) == 256
    assert models.qwen_visual_tokens(28) == 1
    with pytest.raises(ValueError):
        models.qwen_visual_tokens(450)
    assert models.pad_fill_from_mean(QWEN_MEAN) == (123, 117, 104)
    with pytest.raises(ValueError):
        models.pad_fill_from_mean([0.5, 0.5])
    q = "  Is there a cat in the image? "
    assert models.prompt_text(q) == "Is there a cat in the image?\nAnswer the question using a single word."
    with_img = models.chat_messages(q, True)
    text_entry = {"type": "text", "text": models.prompt_text(q)}
    assert with_img == [{"role": "user", "content": [{"type": "image"}, text_entry]}]
    assert models.chat_messages(q, False)[0]["content"] == [{"type": "text", "text": models.prompt_text(q)}]


# --------------------------------------------------------------------------- bundle

def test_build_inputs_with_image_finds_the_image_tokens() -> None:
    proc = FakeProcessor()
    bundle = make_bundle(proc)
    canvas = random_canvas()
    inputs = bundle.build_inputs("Is there a cat in the image?", canvas)
    assert isinstance(inputs, ModelInputs) and inputs.has_image
    assert inputs.n_visual_tokens == 256
    assert inputs.image_token_positions == list(range(2, 258))
    assert inputs.tensors["pixel_values"].dtype == torch.float16
    assert inputs.prompt == ("<user><|image_pad|>Is there a cat in the image?\n"
                             "Answer the question using a single word.<assistant>")
    shown = proc.images[-1][0]
    assert np.array_equal(np.asarray(shown), np.asarray(canvas))  # a 448 canvas passes through unchanged


def test_build_inputs_letterboxes_other_sizes_and_text_only_has_no_image() -> None:
    proc = FakeProcessor()
    bundle = make_bundle(proc)
    bundle.build_inputs("Is there a dog?", Image.new("RGB", (8, 4), (255, 0, 0)))
    shown = proc.images[-1][0]
    assert shown.size == (448, 448)
    assert shown.getpixel((0, 0)) == bundle.pad_fill and shown.getpixel((224, 224)) == (255, 0, 0)
    text = bundle.build_inputs("Is there a dog?", None)
    assert proc.images[-1] is None
    assert text.n_visual_tokens == 0 and text.image_token_positions == [] and not text.has_image
    assert "pixel_values" not in text.tensors
    assert proc.messages[-1][0]["content"] == [{"type": "text", "text": models.prompt_text("Is there a dog?")}]


def test_build_inputs_rejects_a_wrong_visual_token_count() -> None:
    bundle = make_bundle(FakeProcessor(n_image_tokens=100))
    with pytest.raises(RuntimeError, match="expected 256"):
        bundle.build_inputs("Is there a cat?", random_canvas())


def test_grid_tokens_and_image_mode_checks() -> None:
    assert models.qwen_grid_visual_tokens([1, 32, 32]) == 256
    assert models.qwen_grid_visual_tokens(torch.tensor([1, 34, 46])) == 391  # 640x480 COCO -> 644x476 px
    with pytest.raises(ValueError):
        models.qwen_grid_visual_tokens([1, 3, 5])
    assert models.IMAGE_MODES == ("letterbox", "native")
    assert models.check_image_mode("qwen", "native") == "native"
    assert models.check_image_mode("llava", "letterbox") == "letterbox"
    with pytest.raises(ValueError, match="qwen"):
        models.check_image_mode("internvl", "native")
    with pytest.raises(ValueError, match="unknown image_mode"):
        models.check_image_mode("qwen", "crop")


def test_build_inputs_native_keeps_the_image_and_counts_grid_tokens() -> None:
    proc = NativeFakeProcessor()
    bundle = make_bundle(proc, image_mode="native")
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (480, 640), dtype=np.uint8), "L")
    inputs = bundle.build_inputs("Is there a cat in the image?", img)
    shown = proc.images[-1][0]
    assert shown.size == (640, 480) and shown.mode == "RGB"  # no letterbox, no resize by the bundle
    np.testing.assert_array_equal(np.asarray(shown), np.asarray(img.convert("RGB")))
    assert inputs.n_visual_tokens == 23 * 18 != 256 and len(inputs.image_token_positions) == inputs.n_visual_tokens
    assert bundle.expected_visual_tokens is None and bundle.info()["image_mode"] == "native"
    assert bundle.build_inputs("Is there a dog?", None).n_visual_tokens == 0
    with pytest.raises(RuntimeError, match="image_grid_thw"):
        make_bundle(NativeFakeProcessor(extra_tokens=1), image_mode="native").build_inputs("Is there a cat?", img)
    assert make_bundle().info()["image_mode"] == "letterbox"


def test_forward_greedy_and_unload() -> None:
    model = FakeModel()
    bundle = make_bundle(model=model)
    inputs = bundle.build_inputs("Is there a cat?", None)
    logits = bundle.next_token_logits(inputs)
    assert logits.dtype == torch.float32 and logits.device.type == "cpu" and logits.shape == (8,)
    n = inputs.tensors["input_ids"].shape[1]
    assert torch.equal(logits, torch.arange((n - 1) * 8, n * 8, dtype=torch.float32))  # last prompt position
    assert model.calls[-1]["use_cache"] is False and model.calls[-1]["logits_to_keep"] == 1
    new_ids, text = bundle.greedy_generate(inputs)
    assert new_ids == [5, 7, 2] and text == "w5 w7 w2"
    kw = model.calls[-1]
    assert (kw["do_sample"], kw["num_beams"], kw["repetition_penalty"], kw["max_new_tokens"]) == (False, 1, 1.0, 3)
    info = bundle.info()
    assert info["n_layers"] == 36 and info["dtype"] == "float16" and info["expected_visual_tokens"] == 256
    bundle.unload()
    assert bundle.model is None
    with pytest.raises(RuntimeError, match="unloaded"):
        bundle.next_token_logits(inputs)


# --------------------------------------------------------------------------- internvl helpers and bundle

def test_internvl_visual_tokens_and_canvas_rules() -> None:
    assert models.internvl_visual_tokens() == 256
    assert models.internvl_visual_tokens(448, 14, 0.5) == 256
    assert models.internvl_visual_tokens(224, 14, 0.5) == 64
    with pytest.raises(ValueError, match="multiple"):
        models.internvl_visual_tokens(450, 14, 0.5)
    with pytest.raises(ValueError, match="whole number"):
        models.internvl_visual_tokens(448, 14, 0.3)
    assert models.check_model_image_side("internvl", 448) == 448
    with pytest.raises(ValueError, match="fixed 448"):
        models.check_model_image_side("internvl", 476)  # a multiple of 28 is not enough for internvl
    assert models.check_model_image_side("qwen", 476) == 476
    assert models.canvas_visual_tokens("internvl", 448) == models.canvas_visual_tokens("qwen", 448) == 256
    with pytest.raises(ValueError, match="llava"):
        models.canvas_visual_tokens("llava", 336)
    assert models.pad_fill_from_mean(IMAGENET_MEAN) == (124, 116, 104)


def ivl_layout_inputs(tile: int = 448, ratio: float = 0.5, seq_len: int = 256, size: int = 448,
                      proc_token: int = IVL_IMG) -> tuple[SimpleNamespace, InternVLFakeProcessor]:
    proc = InternVLFakeProcessor(seq_len=seq_len, size=size)
    proc.image_token_id = proc_token
    return InternVLFakeModel(tile=tile, ratio=ratio).config, proc


def test_internvl_layout_checks_tile_resize_tokens_and_ids() -> None:
    cfg, proc = ivl_layout_inputs()
    assert models.internvl_layout(cfg, proc, 448) == {"tile_px": 448, "patch_px": 14, "downsample_ratio": 0.5,
                                                      "visual_tokens": 256, "image_token_id": IVL_IMG}
    proc.image_processor.size = SimpleNamespace(height=448, width=448)  # SizeDict-like attributes
    assert models.internvl_layout(cfg, proc, 448)["visual_tokens"] == 256
    for kw, msg in [({"tile": 336}, "vision tower tile 336"), ({"size": 336}, "resizes to"),
                    ({"seq_len": 64}, "image_seq_length is 64"), ({"proc_token": 7}, "image_token_id 7")]:
        cfg, proc = ivl_layout_inputs(**kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=msg):
            models.internvl_layout(cfg, proc, 448)
    cfg, proc = ivl_layout_inputs()
    cfg.vision_config.image_size = [448, 336]
    with pytest.raises(ValueError, match="square"):
        models.internvl_layout(cfg, proc, 448)


def test_internvl_build_inputs_one_tile_of_256_tokens() -> None:
    proc = InternVLFakeProcessor()
    bundle = make_internvl_bundle(proc)
    assert bundle.expected_visual_tokens == 256 and bundle.pad_fill == (124, 116, 104)
    inputs = bundle.build_inputs("Is there a cat in the image?", random_canvas())
    assert inputs.n_visual_tokens == 256 and inputs.image_token_positions == list(range(3, 259))
    assert proc.calls[-1]["kw"] == {"crop_to_patches": False}
    assert inputs.tensors["pixel_values"].dtype == torch.float16 and inputs.tensors["pixel_values"].shape[0] == 1
    assert inputs.prompt == ("<|im_start|>user\n<IMG_CONTEXT>\nIs there a cat in the image?\n"
                             "Answer the question using a single word.<|im_end|>\n<|im_start|>assistant\n")
    wide = bundle.build_inputs("Is there a cat?", Image.new("RGB", (640, 480), (255, 0, 0)))
    shown = proc.calls[-1]["images"][0]
    assert wide.n_visual_tokens == 256 and shown.size == (448, 448) and shown.getpixel((0, 0)) == (124, 116, 104)
    text = bundle.build_inputs("Is there a cat in the image?", None)
    assert proc.calls[-1] == {"images": None, "kw": {}}  # no image kwargs on a text-only chat
    assert text.n_visual_tokens == 0 and text.image_token_positions == [] and "pixel_values" not in text.tensors
    info = bundle.info()
    assert info["image_kwargs"] == {"crop_to_patches": False} and info["expected_visual_tokens"] == 256


def test_internvl_build_inputs_rejects_dynamic_tiling() -> None:
    bundle = make_internvl_bundle()
    bundle.image_kwargs = {}  # the processor's default crop_to_patches=True: 3 tiles -> 768 tokens
    with pytest.raises(RuntimeError, match="768 image tokens in input_ids, expected 256"):
        bundle.build_inputs("Is there a cat?", random_canvas())


def test_internvl_all_rq1_conditions_use_the_bundle_side_and_fill() -> None:
    proc = InternVLFakeProcessor()
    bundle = make_internvl_bundle(proc, model=InternVLFakeModel())
    pool_df = pd.DataFrame({"image_id": ["a", "b", "c"], "answer": ["yes", "no", "yes"],
                            "question": ["Is there a cat in the image?", "Is there a dog in the image?",
                                         "Is there a car in the image?"]})
    images = {k: random_canvas(320, seed=i) for i, k in enumerate(("a", "b", "c"))}
    ctx = ConditionContext(side=bundle.image_side, fill=bundle.pad_fill, seed=0,
                           image_provider=images.__getitem__, pool=RandomImagePool.from_manifest(pool_df))
    record = {"split": "adversarial", "question_id": "7", "image_id": "a", "question": "Is there a cat in the image?",
              "image": Image.new("RGB", (640, 480), (10, 200, 30))}
    conds = parse_conditions("rq1")
    assert conds == [*IMAGE_CONDITIONS, *TEXT_CONDITIONS] and len(conds) == 7
    for cond in conds:
        shown = get_condition(cond)(letterbox(record["image"], ctx.side, ctx.fill), record, ctx)
        inputs = bundle.build_inputs(record["question"], shown)
        want = 0 if cond in TEXT_CONDITIONS else 256
        assert inputs.n_visual_tokens == want == len(inputs.image_token_positions), cond
        if shown is not None:
            assert shown.size == (448, 448), cond
        assert torch.isfinite(bundle.next_token_logits(inputs)).all(), cond
    gray = get_condition("gray")(letterbox(record["image"], 448, ctx.fill), record, ctx)
    assert gray.getpixel((100, 300)) == (124, 116, 104)  # gray = the InternVL normalization mean


# --------------------------------------------------------------------------- loader with stub transformers

def test_load_model_qwen_uses_the_smoke_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class StubAutoProcessor:
        @staticmethod
        def from_pretrained(mid: str, **kw: Any) -> FakeProcessor:
            calls["processor"] = (mid, kw)
            return FakeProcessor()

    class StubQwen:
        @staticmethod
        def from_pretrained(mid: str, **kw: Any) -> FakeModel:
            calls["model"] = (mid, kw)
            return FakeModel()

    stub = types.ModuleType("transformers")
    stub.AutoProcessor = StubAutoProcessor  # type: ignore[attr-defined]
    stub.Qwen2_5_VLForConditionalGeneration = StubQwen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", stub)

    bundle = models.load_model("qwen", "cpu")
    mid = "Qwen/Qwen2.5-VL-3B-Instruct"
    assert calls["processor"] == (mid, {"min_pixels": 448 * 448, "max_pixels": 448 * 448})
    assert calls["model"] == (mid, {"dtype": torch.float16, "attn_implementation": "sdpa", "device_map": "cpu"})
    assert (bundle.name, bundle.model_id, bundle.dtype, bundle.image_side) == ("qwen", mid, "float16", 448)
    assert bundle.device == torch.device("cpu")
    assert bundle.n_layers == 36 and bundle.image_token_id == IMG
    assert bundle.yes_ids == [1, 2] and bundle.no_ids == [5, 6, 7]  # " Yes" is two tokens and is dropped
    assert bundle.token_report["yes"][" Yes"] == [3, 4]
    assert bundle.pad_fill == (123, 117, 104)
    assert bundle.tokenizer is bundle.processor.tokenizer
    assert models.load_model("qwen", "cpu", "bfloat16").dtype == "bfloat16"
    assert calls["model"][1]["dtype"] == torch.bfloat16
    assert bundle.image_mode == "letterbox"

    native = models.load_model("qwen", "cpu", image_mode="native")
    assert calls["processor"] == (mid, {})  # the processor's own min/max pixels (R1.5)
    assert native.image_mode == "native" and native.expected_visual_tokens is None
    with pytest.raises(ValueError, match="unknown image_mode"):
        models.load_model("qwen", "cpu", image_mode="crop")


def test_load_model_internvl_uses_the_native_hf_class(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class StubAutoProcessor:
        @staticmethod
        def from_pretrained(mid: str, **kw: Any) -> InternVLFakeProcessor:
            calls["processor"] = (mid, kw)
            return InternVLFakeProcessor()

    class StubInternVL:
        @staticmethod
        def from_pretrained(mid: str, **kw: Any) -> InternVLFakeModel:
            calls["model"] = (mid, kw)
            return InternVLFakeModel()

    stub = types.ModuleType("transformers")
    stub.AutoProcessor = StubAutoProcessor  # type: ignore[attr-defined]
    stub.InternVLForConditionalGeneration = StubInternVL  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", stub)

    bundle = models.load_model("internvl", "cpu")
    mid = "OpenGVLab/InternVL3-2B-hf"
    assert calls["processor"] == (mid, {})  # no trust_remote_code: the transformers-native class
    assert calls["model"] == (mid, {"dtype": torch.float16, "attn_implementation": "sdpa", "device_map": "cpu"})
    assert (bundle.name, bundle.model_id, bundle.dtype, bundle.image_side) == ("internvl", mid, "float16", 448)
    assert bundle.n_layers == 28 and bundle.image_token_id == IVL_IMG  # LLM layers, not the 24 vision layers
    assert bundle.yes_ids == [1, 2] and bundle.no_ids == [5, 6, 7]
    assert bundle.pad_fill == (124, 116, 104) and bundle.image_kwargs == {"crop_to_patches": False}
    assert bundle.image_mode == "letterbox" and bundle.expected_visual_tokens == 256
    assert bundle.build_inputs("Is there a cat?", random_canvas()).n_visual_tokens == 256
    assert models.load_model("internvl", "cpu", "bfloat16").dtype == "bfloat16"
    assert calls["model"][1]["dtype"] == torch.bfloat16

    class StubBadInternVL:
        @staticmethod
        def from_pretrained(mid: str, **kw: Any) -> InternVLFakeModel:
            return InternVLFakeModel(ratio=0.25)  # 8 x 8 = 64 tokens per tile != processor's 256

    stub.InternVLForConditionalGeneration = StubBadInternVL  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="layout mismatch"):
        models.load_model("internvl", "cpu")


def test_no_quantization_code_path() -> None:
    banned = re.compile(r"bitsandbytes|BitsAndBytes|load_in_4bit|load_in_8bit|quantization_config|gptq|awq|quanto",
                        re.IGNORECASE)
    for rel in ("vlmhall/models.py", "scripts/run_pope.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert not banned.search(src), f"{rel} has a quantization code path"
