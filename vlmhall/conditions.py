"""R1.1 conditions: the letterbox canvas and the registry of what the model is shown.

Every condition is a function ``(canvas, record, ctx) -> PIL image | None``:
- ``canvas`` is the letterboxed image (``letterbox(record["image"], ctx.side, ctx.fill)``);
- ``record`` is the H2 record (benchmark, split, question_id, image_id, image, question, answer, meta);
- ``ctx`` is a ConditionContext: the bundle's canvas side and fill (the normalization mean, = the letterbox
  pad), the run's base seed, an image provider (image_id -> PIL image) and the random_image pool.
``None`` means a text-only chat: no image entry in the message, so no image placeholder tokens at all.

The seven SPEC R1.1 conditions (in this order; the ``rq1`` preset is all seven):
- ``original``: the canvas.
- ``gray``: a flat side x side canvas in ctx.fill.
- ``blur_low`` / ``blur_high``: PIL GaussianBlur of the canvas, radius (PIL's radius is the Gaussian sigma)
  side / 112 and side / 28: 4 and 16 px at 448, 3 and 12 px at 336.
- ``shuffle4``: the canvas cut into a 4 x 4 grid (side / 4 px tiles: 112 px at 448 = 4 x 4 Qwen 28-px tokens)
  and the tiles permuted; never the identity permutation.
- ``random_image``: a different POPE image from the pope_full_9000 pool (RandomImagePool), letterboxed like
  original. Never the record's own image and, best-effort, never an image with a POPE "yes" question for the
  queried object.
- ``no_image``: None.

Stochastic conditions draw only from ``condition_rng(record, name, ctx.seed)``, a numpy Generator seeded by a
stable hash of (split, question_id, condition name) and the run's base seed. A condition's output for a
(split, question_id) therefore does not depend on the manifest being run, on processing order or on the model
(shuffle4 applies the same permutation on a 448 and a 336 canvas; random_image picks the same image).

Ported from smoke_test/smoke_test.py (letterbox, _original, CONDITIONS). Changes:
- The smoke test's ``with_image`` is named ``original`` (SPEC R1.1); ``with_image`` is accepted as an alias.
- ``no_image`` is a function returning None (the smoke test stored None in the registry).
- Conditions take ``(canvas, record, ctx)`` instead of ``(canvas, key)``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageFilter

if TYPE_CHECKING:
    import pandas as pd

# Qwen2.5-VL: 14 px patches merged 2x2, so one visual token per 28x28 px; 448x448 = 256 visual tokens (S4).
IMAGE_SIDE = 448

# Blur radii as fractions of the canvas side (PIL GaussianBlur radius = sigma): 4 / 16 px at 448, 3 / 12 at 336.
BLUR_DIVISORS: dict[str, int] = {"blur_low": 112, "blur_high": 28}
SHUFFLE_GRID = 4  # shuffle4: 4 x 4 tiles of side / 4 px
RANDOM_IMAGE_POOL_MANIFEST = "pope_full_9000"

SEED_RULE = ("numpy.random.default_rng([seed, int.from_bytes(hashlib.sha256(f'{split}|{question_id}|{condition}'"
             ".encode()).digest()[:8], 'little')]), seed = the run's --seed")
RANDOM_IMAGE_RULE = ("candidates = the pool's image_ids (sorted) minus the record's own image_id and minus every "
                     "image with a POPE 'yes' question for the queried object (object parsed from the question; "
                     "best-effort: if that leaves no candidate, only the own image is excluded); "
                     "pick = candidates[rng.integers(len(candidates))]; then letterboxed like original")
# POPE asks "Is there a/an <object> in the image?" (a few questions say "imange").
_OBJECT_RE = re.compile(r"^\s*is there (?:an?\s+)?(.+?)\s+in the\s+\w+\s*\?\s*$", re.IGNORECASE)

ImageProvider = Callable[[str], Image.Image]


# --------------------------------------------------------------------------- seeding

def stable_hash(*parts: Any) -> int:
    """64-bit integer from the sha256 of the '|'-joined parts (stable across runs, platforms and processes)."""
    text = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


def condition_rng(record: Mapping[str, Any], condition: str, seed: int = 0) -> np.random.Generator:
    """The Generator a stochastic condition draws from: keyed by (split, question_id, condition) + base seed."""
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return np.random.default_rng([seed, stable_hash(record["split"], record["question_id"], condition)])


# --------------------------------------------------------------------------- canvas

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


def blur_radius(name: str, side: int) -> float:
    """GaussianBlur radius (sigma, px) of blur_low / blur_high on a side x side canvas."""
    return side / BLUR_DIVISORS[name]


def shuffle_tile(side: int, grid: int = SHUFFLE_GRID) -> int:
    if side <= 0 or side % grid:
        raise ValueError(f"shuffle4 needs a canvas side divisible by {grid}, got {side}")
    return side // grid


def shuffle_permutation(rng: np.random.Generator, n_tiles: int = SHUFFLE_GRID * SHUFFLE_GRID) -> np.ndarray:
    """perm[dst] = src tile index; redrawn until it is not the identity."""
    identity = np.arange(n_tiles)
    perm = rng.permutation(n_tiles)
    while np.array_equal(perm, identity):
        perm = rng.permutation(n_tiles)
    return np.asarray(perm)


def tile_box(index: int, tile: int, grid: int = SHUFFLE_GRID) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of tile `index` (row-major) in a grid x grid layout of tile-px tiles."""
    col, row = index % grid, index // grid
    return (col * tile, row * tile, (col + 1) * tile, (row + 1) * tile)


def apply_tile_permutation(canvas: Image.Image, perm: np.ndarray, grid: int = SHUFFLE_GRID) -> Image.Image:
    """Output tile `dst` is input tile perm[dst] (row-major, tile = side / grid px)."""
    w, h = canvas.size
    if w != h:
        raise ValueError(f"expected a square canvas, got {canvas.size}")
    tile = shuffle_tile(w, grid)
    if sorted(int(p) for p in perm) != list(range(grid * grid)):
        raise ValueError(f"not a permutation of {grid * grid} tiles: {list(perm)}")
    out = Image.new(canvas.mode, canvas.size)
    for dst, src in enumerate(perm):
        out.paste(canvas.crop(tile_box(int(src), tile, grid)), tile_box(dst, tile, grid)[:2])
    return out


# --------------------------------------------------------------------------- random_image pool

def question_object(question: str) -> str | None:
    """The queried object of a POPE question ("Is there a dining table in the image?" -> "dining table")."""
    m = _OBJECT_RE.match(str(question))
    return m.group(1).strip().lower() if m else None


@dataclass(frozen=True)
class RandomImagePool:
    """random_image candidates: every image of a pool manifest and the objects POPE marks present ("yes")."""

    image_ids: tuple[str, ...]  # sorted, unique
    yes_objects: Mapping[str, frozenset[str]] = field(default_factory=dict)
    source: str | None = None  # manifest name the pool was built from

    @classmethod
    def from_manifest(cls, df: pd.DataFrame, source: str | None = None) -> RandomImagePool:
        """Pool from a manifest (needs image_id, question, answer); independent of row order."""
        missing = [c for c in ("image_id", "question", "answer") if c not in df.columns]
        if missing:
            raise ValueError(f"pool manifest is missing columns {missing}")
        ids = tuple(sorted({str(i) for i in df["image_id"]}))
        if len(ids) < 2:
            raise ValueError(f"random_image needs at least 2 pool images, got {len(ids)}")
        present: dict[str, set[str]] = {}
        for img, q, a in zip(df["image_id"], df["question"], df["answer"], strict=True):
            obj = question_object(q)
            if obj is not None and str(a).strip().lower() == "yes":
                present.setdefault(str(img), set()).add(obj)
        return cls(image_ids=ids, yes_objects={k: frozenset(v) for k, v in present.items()}, source=source)

    @property
    def size(self) -> int:
        return len(self.image_ids)

    def candidates(self, record: Mapping[str, Any]) -> tuple[list[str], bool]:
        """(sorted candidate image_ids, whether the object exclusion was applied) for one record."""
        own = str(record["image_id"])
        others = [i for i in self.image_ids if i != own]
        obj = question_object(record["question"])
        if obj is not None:
            kept = [i for i in others if obj not in self.yes_objects.get(i, frozenset())]
            if kept:
                return kept, True
        return others, False

    def choose(self, record: Mapping[str, Any], seed: int = 0) -> str:
        """The replacement image_id for a record: seeded by (split, question_id, "random_image") + seed."""
        cands, _ = self.candidates(record)
        rng = condition_rng(record, "random_image", seed)
        return cands[int(rng.integers(len(cands)))]

    def exclusion_summary(self, records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
        """How many pool images the exclusion removes per record (own image included), over `records`."""
        removed, fallback = [], 0
        for r in records:
            cands, applied = self.candidates(r)
            removed.append(self.size - len(cands))
            fallback += int(not applied)
        arr = np.asarray(removed, dtype=float)
        return {"n_records": len(removed), "removed_mean": float(arr.mean()) if len(arr) else None,
                "removed_min": int(arr.min()) if len(arr) else None,
                "removed_max": int(arr.max()) if len(arr) else None, "n_object_exclusion_fallback": fallback}

    def describe(self) -> dict[str, Any]:
        return {"pool_manifest": self.source, "pool_size": self.size, "n_images_with_yes_objects":
                len(self.yes_objects), "exclusion_rule": RANDOM_IMAGE_RULE}


# --------------------------------------------------------------------------- context and conditions

@dataclass(frozen=True)
class ConditionContext:
    side: int  # canvas side (448 qwen / internvl, 336 llava)
    fill: tuple[int, int, int]  # the bundle's normalization mean in 0-255 (= the letterbox pad)
    seed: int = 0  # the run's base seed
    image_provider: ImageProvider | None = None  # image_id -> PIL image (not letterboxed)
    pool: RandomImagePool | None = None  # random_image candidates


ConditionFn = Callable[[Image.Image, Mapping[str, Any], ConditionContext], Image.Image | None]


def _original(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> Image.Image:
    return canvas


def _gray(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> Image.Image:
    return Image.new("RGB", (ctx.side, ctx.side), tuple(ctx.fill))


def _blur(name: str) -> ConditionFn:
    def fn(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> Image.Image:
        return canvas.filter(ImageFilter.GaussianBlur(radius=blur_radius(name, canvas.size[0])))

    fn.__name__ = fn.__qualname__ = f"_{name}"
    return fn


def _shuffle4(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> Image.Image:
    perm = shuffle_permutation(condition_rng(record, "shuffle4", ctx.seed))
    return apply_tile_permutation(canvas, perm)


def _random_image(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> Image.Image:
    if ctx.pool is None or ctx.image_provider is None:
        raise RuntimeError("random_image needs ctx.pool (RandomImagePool) and ctx.image_provider")
    image_id = ctx.pool.choose(record, ctx.seed)
    return letterbox(ctx.image_provider(image_id), ctx.side, ctx.fill)


def _no_image(canvas: Image.Image, record: Mapping[str, Any], ctx: ConditionContext) -> None:
    return None


# SPEC R1.1 order. IMAGE_CONDITIONS show an image; TEXT_CONDITIONS are text-only chats.
IMAGE_CONDITIONS = ("original", "gray", "blur_low", "blur_high", "shuffle4", "random_image")
TEXT_CONDITIONS = ("no_image",)
ALIASES = {"with_image": "original"}

CONDITIONS: dict[str, ConditionFn] = {
    "original": _original,
    "gray": _gray,
    "blur_low": _blur("blur_low"),
    "blur_high": _blur("blur_high"),
    "shuffle4": _shuffle4,
    "random_image": _random_image,
    "no_image": _no_image,
}
PRESETS: dict[str, tuple[str, ...]] = {"rq1": tuple(CONDITIONS)}


def _canonical(name: str) -> str:
    key = ALIASES.get(name, name)
    if key not in CONDITIONS:
        raise ValueError(f"unknown condition {name!r}; known: {', '.join(CONDITIONS)} (alias: with_image; "
                         f"presets: {', '.join(PRESETS)})")
    return key


def get_condition(name: str) -> ConditionFn:
    """The condition function for ``name`` (``with_image`` resolves to ``original``)."""
    return CONDITIONS[_canonical(name)]


def parse_conditions(spec: str | Iterable[str]) -> list[str]:
    """Validate a comma-separated list (or an iterable) of condition names; return canonical names in order.

    A preset name (``rq1``) expands to its conditions. Unknown, empty and duplicate names (after alias mapping
    and preset expansion) raise ValueError.
    """
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    if not names or any(not s for s in names):
        raise ValueError(f"empty condition name in {spec!r}")
    out = [c for s in names for c in (PRESETS[s] if s in PRESETS else (_canonical(s),))]
    dupes = sorted({c for c in out if out.count(c) > 1})
    if dupes:
        raise ValueError(f"duplicate conditions in {spec!r}: {dupes}")
    return out


def condition_params(names: Iterable[str], side: int, fill: Iterable[int]) -> dict[str, dict[str, Any]]:
    """The fixed parameters of each condition on a side x side canvas, for a run's meta.json."""
    fill = [int(v) for v in fill]
    params: dict[str, dict[str, Any]] = {}
    for name in names:
        name = _canonical(name)
        if name == "original":
            p: dict[str, Any] = {"canvas": "letterbox", "side": side, "pad_fill": fill}
        elif name == "gray":
            p = {"side": side, "fill": fill, "fill_rule": "the bundle's normalization mean (= the letterbox pad)"}
        elif name in BLUR_DIVISORS:
            p = {"filter": "PIL.ImageFilter.GaussianBlur (radius = sigma) on the letterboxed canvas",
                 "radius_px": blur_radius(name, side), "radius_rule": f"side / {BLUR_DIVISORS[name]}"}
        elif name == "shuffle4":
            p = {"grid": SHUFFLE_GRID, "tile_px": shuffle_tile(side), "never_identity": True,
                 "rng": SEED_RULE.replace("{condition}", "shuffle4")}
        elif name == "random_image":
            p = {"pool_manifest": RANDOM_IMAGE_POOL_MANIFEST, "exclusion_rule": RANDOM_IMAGE_RULE,
                 "rng": SEED_RULE.replace("{condition}", "random_image")}
        else:
            p = {"text_only": True}
        params[name] = p
    return params
