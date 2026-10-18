"""vlmhall.conditions: letterbox parity with the smoke test, registry, parse_conditions (SPEC R1.1, S4)."""

import ast
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vlmhall.conditions import (
    CONDITIONS,
    IMAGE_CONDITIONS,
    IMAGE_SIDE,
    TEXT_CONDITIONS,
    get_condition,
    letterbox,
    parse_conditions,
)

QWEN_PAD_FILL = (123, 117, 104)  # round(255 * Qwen image_mean), as the smoke test computes it
R1_1_NAMES = ["original", "gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image"]
STUBS = ["gray", "blur_low", "blur_high", "shuffle4", "random_image"]


@pytest.fixture(scope="module")
def smoke_letterbox(project_root: Path) -> Callable[..., Image.Image]:
    """smoke_test.letterbox compiled from its source, without importing torch/transformers/datasets."""
    src = (project_root / "smoke_test" / "smoke_test.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "letterbox")
    ns: dict = {"Image": Image}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "smoke_test.py", "exec"), ns)
    return ns["letterbox"]


def _synthetic(w: int, h: int, mode: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    shape = (h, w, 3) if mode == "RGB" else (h, w)
    return Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8), mode=mode)


def _record() -> dict:
    return {"benchmark": "pope", "split": "adversarial", "question_id": "1", "image_id": "img",
            "image": None, "question": "Is there a dog in the image?", "answer": "yes", "meta": {}}


@pytest.mark.parametrize("w,h,mode,seed", [(61, 37, "RGB", 0), (20, 90, "L", 1), (640, 427, "RGB", 2)])
def test_letterbox_pixel_identical_to_smoke(smoke_letterbox, w: int, h: int, mode: str, seed: int) -> None:
    img = _synthetic(w, h, mode, seed)
    ours = letterbox(img, IMAGE_SIDE, QWEN_PAD_FILL)
    ref = smoke_letterbox(img, IMAGE_SIDE, QWEN_PAD_FILL)
    assert ours.size == ref.size == (IMAGE_SIDE, IMAGE_SIDE)
    assert ours.mode == ref.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(ref))


def test_letterbox_pads_with_fill_and_centres() -> None:
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    out = np.asarray(letterbox(img, IMAGE_SIDE, QWEN_PAD_FILL))
    # 200x100 -> 448x224, pasted at y = (448 - 224) // 2 = 112.
    assert tuple(out[0, 0]) == QWEN_PAD_FILL and tuple(out[111, 300]) == QWEN_PAD_FILL
    assert tuple(out[336, 10]) == QWEN_PAD_FILL
    assert tuple(out[112, 0]) == (255, 255, 255) and tuple(out[335, 447]) == (255, 255, 255)


def test_registry_names_and_partition() -> None:
    assert list(CONDITIONS) == R1_1_NAMES
    assert set(IMAGE_CONDITIONS) | set(TEXT_CONDITIONS) == set(CONDITIONS)
    assert not set(IMAGE_CONDITIONS) & set(TEXT_CONDITIONS)
    assert TEXT_CONDITIONS == ("no_image",)


def test_original_and_no_image() -> None:
    canvas = letterbox(_synthetic(50, 30, "RGB", 3), IMAGE_SIDE, QWEN_PAD_FILL)
    before = np.asarray(canvas).copy()
    shown = CONDITIONS["original"](canvas, _record(), 0)
    np.testing.assert_array_equal(np.asarray(shown), before)
    assert CONDITIONS["no_image"](canvas, _record(), 0) is None


@pytest.mark.parametrize("name", STUBS)
def test_stub_conditions_raise(name: str) -> None:
    canvas = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), QWEN_PAD_FILL)
    with pytest.raises(NotImplementedError, match="Phase 1"):
        CONDITIONS[name](canvas, _record(), 0)


def test_parse_conditions_valid_and_alias() -> None:
    assert parse_conditions("original,no_image") == ["original", "no_image"]
    assert parse_conditions("with_image,no_image") == ["original", "no_image"]
    assert parse_conditions(" no_image , original ") == ["no_image", "original"]
    assert parse_conditions(["with_image", "gray"]) == ["original", "gray"]
    assert parse_conditions(",".join(R1_1_NAMES)) == R1_1_NAMES


@pytest.mark.parametrize("spec", ["original,bogus", "blur", "", "original,,no_image", "original,with_image", []])
def test_parse_conditions_rejects(spec) -> None:
    with pytest.raises(ValueError):
        parse_conditions(spec)


def test_get_condition() -> None:
    assert get_condition("with_image") is CONDITIONS["original"]
    assert get_condition("no_image") is CONDITIONS["no_image"]
    with pytest.raises(ValueError, match="unknown condition"):
        get_condition("patch_shuffle")
