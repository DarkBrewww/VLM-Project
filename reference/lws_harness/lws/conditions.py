"""The seven image conditions of RQ1.

Each condition is a function (canvas, ctx) -> PIL image, or None for a text-only chat
(no image entry in the message, so no placeholder tokens at all). `canvas` is the
letterboxed original. Stochastic conditions are seeded from the question key, so every
model sees exactly the same shuffled or swapped image for a given question.

Blur strengths are fractions of the canvas side, so 448 px (Qwen, InternVL) and 336 px
(LLaVA) canvases get the same relative blur.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

BLUR_MILD = 1 / 112     # sigma 4 px on a 448 canvas, 3 px on 336: shapes stay, fine detail goes
BLUR_STRONG = 1 / 28    # sigma 16 px on 448, 12 px on 336: one merged-token width; only colour blobs remain
SHUFFLE_GRID = 4        # 4x4 tiles: 112 px on 448 (4x4 Qwen merged tokens), 84 px on 336


@dataclass
class ConditionContext:
    key: str                                   # "split:question_id"; seeds the stochastic conditions
    side: int
    fill: tuple[int, int, int]                 # normalization mean, as RGB
    swap: Callable[[], Image.Image] | None = None  # returns the random replacement image (not letterboxed)
    seed: int = 0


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


def key_rng(seed: int, key: str, salt: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(f"{salt}|{key}".encode())])


def _original(canvas: Image.Image, ctx: ConditionContext) -> Image.Image:
    return canvas


def _gray(canvas: Image.Image, ctx: ConditionContext) -> Image.Image:
    return Image.new("RGB", canvas.size, ctx.fill)


def _blur(frac: float) -> Callable[[Image.Image, ConditionContext], Image.Image]:
    def fn(canvas: Image.Image, ctx: ConditionContext) -> Image.Image:
        return canvas.filter(ImageFilter.GaussianBlur(radius=canvas.size[0] * frac))  # PIL's radius is sigma
    return fn


def _patch_shuffle(canvas: Image.Image, ctx: ConditionContext) -> Image.Image:
    side = canvas.size[0]
    t = side // SHUFFLE_GRID
    n = SHUFFLE_GRID * SHUFFLE_GRID
    rng = key_rng(ctx.seed, ctx.key, "shuffle")
    perm = rng.permutation(n)
    while np.array_equal(perm, np.arange(n)):  # never return the unshuffled image
        perm = rng.permutation(n)
    tiles = [canvas.crop(((i % SHUFFLE_GRID) * t, (i // SHUFFLE_GRID) * t,
                          (i % SHUFFLE_GRID + 1) * t, (i // SHUFFLE_GRID + 1) * t)) for i in range(n)]
    out = canvas.copy()
    for dst, src in enumerate(perm):
        out.paste(tiles[src], ((dst % SHUFFLE_GRID) * t, (dst // SHUFFLE_GRID) * t))
    return out


def _random_image(canvas: Image.Image, ctx: ConditionContext) -> Image.Image:
    if ctx.swap is None:
        raise RuntimeError("random_image needs ctx.swap (a replacement image)")
    return letterbox(ctx.swap(), ctx.side, ctx.fill)


CONDITIONS: dict[str, Callable[[Image.Image, ConditionContext], Image.Image] | None] = {
    "with_image": _original,
    "gray": _gray,
    "blur_mild": _blur(BLUR_MILD),
    "blur_strong": _blur(BLUR_STRONG),
    "patch_shuffle": _patch_shuffle,
    "random_image": _random_image,
    "no_image": None,
}
REFERENCE = "with_image"
COUNTERFACTUALS = [c for c in CONDITIONS if c != REFERENCE]
PRESETS = {"baseline": [REFERENCE], "smoke": [REFERENCE, "no_image"], "rq1": list(CONDITIONS)}


def parse_conditions(spec: str) -> list[str]:
    out: list[str] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        for c in PRESETS.get(part, [part]):
            if c not in CONDITIONS:
                raise SystemExit(f"unknown condition {c!r}; known: {list(CONDITIONS)} or presets {list(PRESETS)}")
            if c not in out:
                out.append(c)
    return out
