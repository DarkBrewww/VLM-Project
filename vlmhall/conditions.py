"""R1.1 conditions: the 448 letterbox canvas and the registry of what the model is shown.

Every condition is a function ``(canvas, record, seed) -> PIL image | None``:
- ``canvas`` is the letterboxed image (``letterbox(record["image"], IMAGE_SIDE, pad_fill)``);
- ``record`` is the H2 record (benchmark, split, question_id, image_id, image, question, answer, meta);
- ``seed`` is the integer seed for stochastic conditions, which must draw from
  ``numpy.random.default_rng(seed)`` only.
``None`` means a text-only chat: no image entry in the message, so no image placeholder tokens at all.

Phase 0 implements ``original`` and ``no_image``; ``gray``, ``blur_low``, ``blur_high``, ``shuffle4`` and
``random_image`` are registered stubs that raise ``NotImplementedError("Phase 1")``.

Ported from smoke_test/smoke_test.py (letterbox, _original, CONDITIONS). Changes:
- The smoke test's ``with_image`` is named ``original`` (SPEC R1.1); ``with_image`` is accepted as an alias.
- ``no_image`` is a function returning None (the smoke test stored None in the registry).
- Conditions take ``(canvas, record, seed)`` instead of ``(canvas, key)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from PIL import Image

# Qwen2.5-VL: 14 px patches merged 2x2, so one visual token per 28x28 px; 448x448 = 256 visual tokens (S4).
IMAGE_SIDE = 448

ConditionFn = Callable[[Image.Image, Mapping[str, Any], int], Image.Image | None]


def letterbox(image: Image.Image, side: int, fill: tuple[int, int, int]) -> Image.Image:
    """Fit the whole image into a side x side canvas, keeping its aspect ratio, and pad the rest.

    Nothing is cropped, so the queried object can't be cut out (which would change the
    ground truth), and shapes aren't stretched.
    """
    image = image.convert("RGB")  # COCO has some grayscale images
    w, h = image.size
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image.resize((nw, nh), Image.Resampling.BICUBIC), ((side - nw) // 2, (side - nh) // 2))
    return canvas


def _original(canvas: Image.Image, record: Mapping[str, Any], seed: int) -> Image.Image:
    return canvas


def _no_image(canvas: Image.Image, record: Mapping[str, Any], seed: int) -> None:
    return None


def _phase1_stub(name: str) -> ConditionFn:
    def stub(canvas: Image.Image, record: Mapping[str, Any], seed: int) -> Image.Image:
        raise NotImplementedError("Phase 1")

    stub.__name__ = stub.__qualname__ = f"_{name}"
    return stub


# SPEC R1.1 order. IMAGE_CONDITIONS show an image; TEXT_CONDITIONS are text-only chats.
IMAGE_CONDITIONS = ("original", "gray", "blur_low", "blur_high", "shuffle4", "random_image")
TEXT_CONDITIONS = ("no_image",)
ALIASES = {"with_image": "original"}

CONDITIONS: dict[str, ConditionFn] = {
    "original": _original,
    "gray": _phase1_stub("gray"),
    "blur_low": _phase1_stub("blur_low"),
    "blur_high": _phase1_stub("blur_high"),
    "shuffle4": _phase1_stub("shuffle4"),
    "random_image": _phase1_stub("random_image"),
    "no_image": _no_image,
}


def _canonical(name: str) -> str:
    key = ALIASES.get(name, name)
    if key not in CONDITIONS:
        raise ValueError(f"unknown condition {name!r}; known: {', '.join(CONDITIONS)} (alias: with_image)")
    return key


def get_condition(name: str) -> ConditionFn:
    """The condition function for ``name`` (``with_image`` resolves to ``original``)."""
    return CONDITIONS[_canonical(name)]


def parse_conditions(spec: str | Iterable[str]) -> list[str]:
    """Validate a comma-separated list (or an iterable) of condition names; return canonical names in order.

    Unknown, empty and duplicate names (after alias mapping) raise ValueError.
    """
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    if not names or any(not s for s in names):
        raise ValueError(f"empty condition name in {spec!r}")
    out = [_canonical(s) for s in names]
    dupes = sorted({c for c in out if out.count(c) > 1})
    if dupes:
        raise ValueError(f"duplicate conditions in {spec!r}: {dupes}")
    return out
