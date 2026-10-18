"""vlmhall.conditions: letterbox parity with the smoke test, the seven R1.1 conditions, registry, parse_conditions.

Conditions run on tiny synthetic canvases and the fake POPE fixture (tests.fixtures.fake_pope); no download.
"""

import ast
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from tests.fixtures.fake_pope import image_color, make_fake_pope
from vlmhall import manifests as M
from vlmhall.conditions import (
    BLUR_DIVISORS,
    CONDITIONS,
    IMAGE_CONDITIONS,
    IMAGE_SIDE,
    PRESETS,
    TEXT_CONDITIONS,
    ConditionContext,
    RandomImagePool,
    apply_tile_permutation,
    blur_radius,
    condition_params,
    condition_rng,
    get_condition,
    letterbox,
    parse_conditions,
    question_object,
    shuffle_permutation,
    shuffle_tile,
    stable_hash,
    tile_box,
)

QWEN_PAD_FILL = (123, 117, 104)  # round(255 * Qwen image_mean), as the smoke test computes it
LLAVA_PAD_FILL = (122, 116, 104)  # an arbitrary second fill for the 336 canvas
R1_1_NAMES = ["original", "gray", "blur_low", "blur_high", "shuffle4", "random_image", "no_image"]
N_FAKE_IMAGES = 8


@pytest.fixture(scope="module")
def smoke_letterbox(project_root: Path) -> Callable[..., Image.Image]:
    """smoke_test.letterbox compiled from its source, without importing torch/transformers/datasets."""
    src = (project_root / "smoke_test" / "smoke_test.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "letterbox")
    ns: dict = {"Image": Image}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "smoke_test.py", "exec"), ns)
    return ns["letterbox"]


@pytest.fixture(scope="module")
def fake_full() -> pd.DataFrame:
    """The fake POPE fixture as a pope_full_9000-style manifest (all rows, canonical order)."""
    return M.build_full(M.source_table(make_fake_pope(N_FAKE_IMAGES, with_images=False)), n=None)


@pytest.fixture(scope="module")
def pool(fake_full: pd.DataFrame) -> RandomImagePool:
    return RandomImagePool.from_manifest(fake_full, source="fake_full")


def _synthetic(w: int, h: int, mode: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    shape = (h, w, 3) if mode == "RGB" else (h, w)
    return Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8), mode=mode)


def _record(split: str = "adversarial", qid: str = "1", image_id: str = "img",
            question: str = "Is there a dog in the image?") -> dict:
    return {"benchmark": "pope", "split": split, "question_id": qid, "image_id": image_id,
            "image": None, "question": question, "answer": "yes", "meta": {}}


def _ctx(side: int = IMAGE_SIDE, fill: tuple[int, int, int] = QWEN_PAD_FILL, **kw) -> ConditionContext:
    return ConditionContext(side=side, fill=fill, **kw)


def _provider(calls: list[str] | None = None) -> Callable[[str], Image.Image]:
    """Fake image provider: image k of the fixture is a solid 12x8 image in image_color(k)."""
    def provide(image_id: str) -> Image.Image:
        if calls is not None:
            calls.append(image_id)
        k = int(image_id.rsplit("_", 1)[1]) - 100000
        return Image.new("RGB", (12, 8), image_color(k))

    return provide


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img)


# --------------------------------------------------------------------------- letterbox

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


# --------------------------------------------------------------------------- registry and parsing

def test_registry_names_and_partition() -> None:
    assert list(CONDITIONS) == R1_1_NAMES
    assert set(IMAGE_CONDITIONS) | set(TEXT_CONDITIONS) == set(CONDITIONS)
    assert not set(IMAGE_CONDITIONS) & set(TEXT_CONDITIONS)
    assert TEXT_CONDITIONS == ("no_image",)
    assert list(PRESETS["rq1"]) == R1_1_NAMES


def test_parse_conditions_valid_alias_and_preset() -> None:
    assert parse_conditions("original,no_image") == ["original", "no_image"]
    assert parse_conditions("with_image,no_image") == ["original", "no_image"]
    assert parse_conditions(" no_image , original ") == ["no_image", "original"]
    assert parse_conditions(["with_image", "gray"]) == ["original", "gray"]
    assert parse_conditions(",".join(R1_1_NAMES)) == R1_1_NAMES
    assert parse_conditions("rq1") == R1_1_NAMES
    assert parse_conditions(" rq1 ") == R1_1_NAMES


@pytest.mark.parametrize("spec", ["original,bogus", "blur", "", "original,,no_image", "original,with_image", [],
                                  "rq1,gray", "rq1,rq1"])
def test_parse_conditions_rejects(spec) -> None:
    with pytest.raises(ValueError):
        parse_conditions(spec)


def test_get_condition() -> None:
    assert get_condition("with_image") is CONDITIONS["original"]
    assert get_condition("no_image") is CONDITIONS["no_image"]
    with pytest.raises(ValueError, match="unknown condition"):
        get_condition("patch_shuffle")


# --------------------------------------------------------------------------- every image condition

@pytest.mark.parametrize("side,fill", [(448, QWEN_PAD_FILL), (336, LLAVA_PAD_FILL)])
@pytest.mark.parametrize("name", IMAGE_CONDITIONS)
def test_image_conditions_size_mode_and_input_untouched(name: str, side: int, fill: tuple[int, int, int],
                                                        pool: RandomImagePool) -> None:
    canvas = letterbox(_synthetic(50, 30, "RGB", 3), side, fill)
    before = _arr(canvas).copy()
    rec = _record(image_id=pool.image_ids[0])
    out = CONDITIONS[name](canvas, rec, _ctx(side, fill, image_provider=_provider(), pool=pool))
    assert isinstance(out, Image.Image) and out.size == (side, side) and out.mode == "RGB"
    np.testing.assert_array_equal(_arr(canvas), before)  # the canvas itself is never modified


def test_original_and_no_image() -> None:
    canvas = letterbox(_synthetic(50, 30, "RGB", 3), IMAGE_SIDE, QWEN_PAD_FILL)
    before = np.asarray(canvas).copy()
    shown = CONDITIONS["original"](canvas, _record(), _ctx())
    np.testing.assert_array_equal(np.asarray(shown), before)
    assert CONDITIONS["no_image"](canvas, _record(), _ctx()) is None


@pytest.mark.parametrize("side,fill", [(448, QWEN_PAD_FILL), (336, LLAVA_PAD_FILL)])
def test_gray_is_the_bundle_fill(side: int, fill: tuple[int, int, int]) -> None:
    canvas = letterbox(_synthetic(40, 70, "RGB", 4), side, fill)
    out = _arr(CONDITIONS["gray"](canvas, _record(), _ctx(side, fill)))
    assert out.shape == (side, side, 3)
    assert (out == np.array(fill, dtype=np.uint8)).all()
    # the same colour as the letterbox pad
    pad = _arr(letterbox(Image.new("RGB", (10, 2), (0, 0, 0)), side, fill))[0, 0]
    assert tuple(pad) == fill


def test_blur_radii_fixed_fractions_of_the_side() -> None:
    assert BLUR_DIVISORS == {"blur_low": 112, "blur_high": 28}
    assert (blur_radius("blur_low", 448), blur_radius("blur_high", 448)) == (4.0, 16.0)
    assert (blur_radius("blur_low", 336), blur_radius("blur_high", 336)) == (3.0, 12.0)


@pytest.mark.parametrize("side,radii", [(448, {"blur_low": 4.0, "blur_high": 16.0}),
                                        (336, {"blur_low": 3.0, "blur_high": 12.0})])
def test_blur_matches_pil_gaussian_blur(side: int, radii: dict[str, float]) -> None:
    canvas = letterbox(_synthetic(64, 48, "RGB", 5), side, QWEN_PAD_FILL)
    sd = {"canvas": float(_arr(canvas).std())}
    for name, radius in radii.items():
        out = CONDITIONS[name](canvas, _record(), _ctx(side))
        np.testing.assert_array_equal(_arr(out), _arr(canvas.filter(ImageFilter.GaussianBlur(radius=radius))))
        sd[name] = float(_arr(out).std())
    assert sd["canvas"] > sd["blur_low"] > sd["blur_high"]


# --------------------------------------------------------------------------- shuffle4

def test_shuffle_tiles_align_with_tokens() -> None:
    assert shuffle_tile(448) == 112 and 112 % 28 == 0  # 4 x 4 Qwen / InternVL merged 28-px tokens per tile
    assert shuffle_tile(336) == 84 and 84 % 14 == 0  # 6 x 6 LLaVA 14-px patches per tile
    assert tile_box(0, 112) == (0, 0, 112, 112) and tile_box(5, 112) == (112, 112, 224, 224)
    assert tile_box(15, 112) == (336, 336, 448, 448)
    with pytest.raises(ValueError):
        shuffle_tile(450)


def _tiles(img: np.ndarray, tile: int) -> list[np.ndarray]:
    return [img[(i // 4) * tile:(i // 4 + 1) * tile, (i % 4) * tile:(i % 4 + 1) * tile] for i in range(16)]


@pytest.mark.parametrize("side", [448, 336])
def test_shuffle4_permutes_aligned_tiles(side: int) -> None:
    canvas = letterbox(_synthetic(97, 61, "RGB", 6), side, QWEN_PAD_FILL)
    rec = _record("popular", "17")
    out = _arr(CONDITIONS["shuffle4"](canvas, rec, _ctx(side)))
    tile = side // 4
    src_tiles, out_tiles = _tiles(_arr(canvas), tile), _tiles(out, tile)
    perm = shuffle_permutation(condition_rng(rec, "shuffle4", 0))
    for dst in range(16):  # every output tile is exactly the permuted input tile
        np.testing.assert_array_equal(out_tiles[dst], src_tiles[int(perm[dst])])
    assert sorted(perm.tolist()) == list(range(16)) and perm.tolist() != list(range(16))
    assert not np.array_equal(out, _arr(canvas))
    assert sorted(map(bytes, out_tiles)) == sorted(map(bytes, src_tiles))  # the same multiset of tiles


def test_shuffle4_deterministic_by_key_and_never_identity() -> None:
    canvas = letterbox(_synthetic(80, 80, "RGB", 7), IMAGE_SIDE, QWEN_PAD_FILL)
    a = _arr(CONDITIONS["shuffle4"](canvas, _record("random", "5", "imgA"), _ctx()))
    b = _arr(CONDITIONS["shuffle4"](canvas, _record("random", "5", "imgB", "Is there a cat in the image?"),
                                    _ctx(fill=(0, 0, 0))))
    np.testing.assert_array_equal(a, b)  # only (split, question_id) and the seed matter
    c = _arr(CONDITIONS["shuffle4"](canvas, _record("popular", "5"), _ctx()))
    assert not np.array_equal(a, c)
    perms = [tuple(shuffle_permutation(condition_rng(_record(s, str(q)), "shuffle4", 0)))
             for s in M.POPE_SPLITS for q in range(1, 1001)]
    assert all(p != tuple(range(16)) for p in perms)
    assert len(set(perms)) == len(perms)  # 3000 keys, all different permutations


def test_shuffle_permutation_redraws_the_identity() -> None:
    class IdentityFirst:
        def __init__(self) -> None:
            self.calls = 0

        def permutation(self, n: int) -> np.ndarray:
            self.calls += 1
            return np.arange(n) if self.calls < 3 else np.arange(n)[::-1].copy()

    rng = IdentityFirst()
    perm = shuffle_permutation(rng)  # type: ignore[arg-type]
    assert rng.calls == 3 and perm.tolist() == list(range(15, -1, -1))
    with pytest.raises(ValueError, match="permutation"):
        apply_tile_permutation(Image.new("RGB", (448, 448)), np.zeros(16, dtype=int))


def test_condition_rng_is_keyed_and_stable() -> None:
    rec = _record("adversarial", "42")
    draw = condition_rng(rec, "shuffle4", 0).integers(0, 2**31, 4).tolist()
    assert draw == condition_rng(dict(rec, image_id="other"), "shuffle4", 0).integers(0, 2**31, 4).tolist()
    for other in (condition_rng(rec, "random_image", 0), condition_rng(rec, "shuffle4", 1),
                  condition_rng(_record("popular", "42"), "shuffle4", 0)):
        assert other.integers(0, 2**31, 4).tolist() != draw
    # sha256-based, so fixed across processes and platforms (Python's hash() is salted per process)
    assert stable_hash("adversarial", "42", "shuffle4") == int.from_bytes(
        hashlib.sha256(b"adversarial|42|shuffle4").digest()[:8], "little")
    with pytest.raises(ValueError):
        condition_rng(rec, "shuffle4", -1)


# --------------------------------------------------------------------------- random_image

def test_question_object() -> None:
    assert question_object("Is there a dining table in the image?") == "dining table"
    assert question_object("Is there an umbrella in the imange?") == "umbrella"  # POPE typo
    assert question_object("  is there a TV in the picture ? ") == "tv"
    assert question_object("What is this?") is None


def test_pool_from_manifest(fake_full: pd.DataFrame, pool: RandomImagePool) -> None:
    assert pool.size == N_FAKE_IMAGES and list(pool.image_ids) == sorted(pool.image_ids)
    assert pool.yes_objects[pool.image_ids[0]] == frozenset({"person", "car", "dog"})  # fixture image 0
    shuffled = fake_full.sample(frac=1.0, random_state=1)
    assert RandomImagePool.from_manifest(shuffled) == RandomImagePool.from_manifest(fake_full)
    with pytest.raises(ValueError, match="at least 2"):
        RandomImagePool.from_manifest(fake_full[fake_full["image_id"] == pool.image_ids[0]])


def test_random_image_never_own_image_nor_known_positive(fake_full: pd.DataFrame, pool: RandomImagePool) -> None:
    for r in fake_full.to_dict("records"):
        chosen = pool.choose(r)
        assert chosen != r["image_id"]
        assert question_object(r["question"]) not in pool.yes_objects.get(chosen, frozenset())
        cands, applied = pool.candidates(r)
        assert applied and chosen in cands and r["image_id"] not in cands
        assert chosen == pool.choose(dict(r))  # deterministic


def test_random_image_independent_of_manifest_and_order(fake_full: pd.DataFrame, pool: RandomImagePool) -> None:
    records = fake_full.to_dict("records")
    forward = [pool.choose(r) for r in records]
    backward = [pool.choose(r) for r in reversed(records)][::-1]
    assert forward == backward
    sub_pool = RandomImagePool.from_manifest(fake_full.sample(frac=1.0, random_state=3))
    assert [sub_pool.choose(r) for r in records] == forward
    assert len(set(forward)) > 1  # the seed spreads the picks over the pool


def test_random_image_falls_back_when_every_image_is_excluded() -> None:
    df = pd.DataFrame({"image_id": ["a", "b", "c"], "question": ["Is there a dog in the image?"] * 3,
                       "answer": ["yes", "yes", "no"]})
    p = RandomImagePool.from_manifest(df)
    rec = _record(image_id="c")
    cands, applied = p.candidates(rec)
    assert (cands, applied) == (["a", "b"], False)  # best-effort: only the own image is excluded
    assert p.choose(rec) in {"a", "b"}
    s = p.exclusion_summary([rec, _record(image_id="a", question="Is there a cat in the image?")])
    assert s == {"n_records": 2, "removed_mean": 1.0, "removed_min": 1, "removed_max": 1,
                 "n_object_exclusion_fallback": 1}


def test_random_image_condition_letterboxes_the_provided_image(pool: RandomImagePool) -> None:
    calls: list[str] = []
    rec = _record("random", "3", pool.image_ids[2], "Is there a bird in the image?")
    canvas = letterbox(_synthetic(30, 30, "RGB", 8), IMAGE_SIDE, QWEN_PAD_FILL)
    out = _arr(CONDITIONS["random_image"](canvas, rec, _ctx(image_provider=_provider(calls), pool=pool)))
    assert calls == [pool.choose(rec)]
    k = int(calls[0].rsplit("_", 1)[1]) - 100000
    assert tuple(out[224, 224]) == image_color(k)  # the replacement image, centred
    assert tuple(out[0, 0]) == QWEN_PAD_FILL  # 12x8 -> 448x299, padded with the fill
    with pytest.raises(RuntimeError, match="pool"):
        CONDITIONS["random_image"](canvas, rec, _ctx())


# --------------------------------------------------------------------------- meta parameters

def test_condition_params() -> None:
    p = condition_params(R1_1_NAMES, 448, QWEN_PAD_FILL)
    assert list(p) == R1_1_NAMES
    assert p["gray"]["fill"] == list(QWEN_PAD_FILL)
    assert (p["blur_low"]["radius_px"], p["blur_high"]["radius_px"]) == (4.0, 16.0)
    assert p["shuffle4"]["tile_px"] == 112 and p["shuffle4"]["grid"] == 4 and "shuffle4" in p["shuffle4"]["rng"]
    assert p["random_image"]["pool_manifest"] == "pope_full_9000" and "own image_id" in p["random_image"][
        "exclusion_rule"]
    q = condition_params(["blur_low", "shuffle4"], 336, LLAVA_PAD_FILL)
    assert q["blur_low"]["radius_px"] == 3.0 and q["shuffle4"]["tile_px"] == 84
