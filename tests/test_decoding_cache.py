"""KV-cached decoding for VCD and PAI (task P4-1): vlmhall.decoding.Stream and first_token(cache=True) / generate
against the cache-free reference, on tiny random models built from configs (tests.test_attention's builders: a
LLaMA decoder, LLaVA, Qwen2.5-VL with mRoPE, InternVL), in float32 on the CPU; plus run_bench --decode-cache.

No downloads, no network, no GPU. Generated tokens are kept below the tiny vocab's special ids (image / video /
vision start / end), which a cache-free forward would read as extra image tokens.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib.util
import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch
from torch import nn

import tests.test_run_bench as TRB
from tests.test_attention import IMG_ID, N_LAYERS, SEED, VEND_ID, VOCAB, VSTART_ID, _build, _ids, _text_tokens
from tests.test_decoding import BIAS, NO_ID, YES_ID
from vlmhall import bench as B
from vlmhall import decoding as dec
from vlmhall import manifests as M
from vlmhall.data import amber, coco, read_json
from vlmhall.decoding import pai, vcd
from vlmhall.models import ModelInputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_bench.py"
N_STEPS = 8  # decoding steps compared per test (>= 8, task P4-1)
ATOL = 1e-4  # float32 tolerance between cached and cache-free scores
UNREACHABLE_EOS = VOCAB + 7  # an eos id the tiny vocab never produces: every decode runs N_STEPS steps
NEG_INF = float("-inf")
ALL_FAMILIES = ("llama", "llava", "qwen2_5_vl", "internvl")
VLM_FAMILIES = ("llava", "qwen2_5_vl", "internvl")


# --------------------------------------------------------------------------- tiny models and inputs

class StubBundle:
    """ModelBundle stand-in: next_token_logits exactly as ModelBundle's (use_cache=False, logits_to_keep=1, float32
    CPU), n_layers, Qwen's flat-patch image processor, and an eos id the model never generates."""

    def __init__(self, model: nn.Module, family: str) -> None:
        self.name, self.model, self.n_layers = family, model, N_LAYERS
        self.processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=14, temporal_patch_size=2))
        self.tokenizer = SimpleNamespace(eos_token_id=UNREACHABLE_EOS)

    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        with torch.inference_mode():
            out = self.model(**inputs.tensors, use_cache=False, logits_to_keep=1)
        return out.logits[0, -1].float().cpu()


@dataclass
class Family:
    name: str
    bundle: StubBundle
    image: ModelInputs  # one image (designated "image" positions for the LLaMA decoder)
    text: ModelInputs  # a text-only prompt


def _inputs(tensors: dict[str, torch.Tensor], positions: list[int], family: str) -> ModelInputs:
    """Processor-like inputs: an all-ones attention mask and, for Qwen2.5-VL, mm_token_type_ids (1 = image token),
    which makes the model compute mRoPE positions and keep rope_deltas, as with the real processor's output."""
    t = dict(tensors)
    ids = t["input_ids"]
    t["attention_mask"] = torch.ones_like(ids)
    if family == "qwen2_5_vl":
        t["mm_token_type_ids"] = (ids == IMG_ID).long()
    return ModelInputs(tensors=t, prompt="", n_visual_tokens=len(positions), image_token_positions=list(positions))


@functools.cache
def family(name: str) -> Family:
    c = _build(name)
    gen_cfg = getattr(c.model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.eos_token_id = None  # eos = the stub tokenizer's unreachable id only
    return Family(name, StubBundle(c.model, name), _inputs(c.inputs, c.image_positions, name),
                  _inputs(c.text_inputs, [], name))


def qwen_wide_image() -> ModelInputs:
    """A second Qwen2.5-VL prompt with another image grid (4 x 8 patches -> 8 image tokens, rope_deltas -4; the
    default 4 x 4 image gives 4 tokens and -2)."""
    gen = torch.Generator().manual_seed(SEED + 1)
    ids = _ids(_text_tokens(2, gen), [VSTART_ID], [IMG_ID] * 8, [VEND_ID], _text_tokens(4, gen))
    tensors = {"input_ids": ids, "pixel_values": torch.randn(32, 3 * 2 * 14 * 14, generator=gen),
               "image_grid_thw": torch.tensor([[1, 4, 8]])}
    positions = torch.nonzero(ids[0] == IMG_ID).flatten().tolist()
    return _inputs(tensors, positions, "qwen2_5_vl")


def forced_tokens(n: int = N_STEPS, seed: int = SEED) -> list[int]:
    return torch.randint(3, IMG_ID, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


# --------------------------------------------------------------------------- picks and comparisons

def text_only(scores: torch.Tensor) -> torch.Tensor:
    s = torch.as_tensor(scores).float().clone()
    s[IMG_ID:] = NEG_INF
    return s


def argmax_text(scores: torch.Tensor) -> int:
    return dec.argmax_token(text_only(scores))


def sample_text(scores: torch.Tensor, generator: torch.Generator) -> int:
    s = text_only(scores)
    return dec.sample_token(s, generator) if bool(torch.isfinite(s).any()) else dec.argmax_token(s)


def recording(store: list[torch.Tensor], pick: Callable[[torch.Tensor], int]) -> Callable[[torch.Tensor], int]:
    def f(scores: torch.Tensor) -> int:
        store.append(torch.as_tensor(scores).detach().float().clone())
        return pick(scores)

    return f


def assert_scores_close(free: list[torch.Tensor], cached: list[torch.Tensor], atol: float = ATOL) -> None:
    assert len(free) == len(cached) >= N_STEPS
    for k, (a, b) in enumerate(zip(free, cached, strict=True)):
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        assert torch.equal(fa, fb), f"step {k}: the plausibility sets differ"
        diff = float((a[fa] - b[fb]).abs().max())
        assert diff <= atol, f"step {k}: max |cached - cache-free| = {diff:.3g}"


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


# --------------------------------------------------------------------------- Stream

def test_rope_state_modules() -> None:
    owners = dec.rope_state_modules(family("qwen2_5_vl").bundle.model)
    assert [type(m).__name__ for m in owners] == ["Qwen2_5_VLModel"]
    for name in ("llama", "llava", "internvl"):
        assert dec.rope_state_modules(family(name).bundle.model) == []


@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_stream_matches_cache_free_logits(name: str) -> None:
    fam = family(name)
    toks = forced_tokens()
    for inputs in (fam.image, fam.text):
        stream = dec.Stream(fam.bundle.model, inputs)
        cached = [stream.prefill()] + [stream.step(toks[:k]) for k in range(1, N_STEPS + 1)]
        assert stream.tokens == toks and int(stream.cache.get_seq_length()) == dec.prompt_length(inputs) + N_STEPS
        for k, logits in enumerate(cached):
            ref = fam.bundle.next_token_logits(dec.extend_inputs(inputs, toks[:k]))
            assert max_diff(logits, ref) <= ATOL, f"{name} step {k}"


def test_qwen_streams_own_their_mrope_state() -> None:
    fam = family("qwen2_5_vl")
    model = fam.bundle.model
    (owner,) = dec.rope_state_modules(model)
    sentinel = torch.tensor([[123]])
    owner.rope_deltas = sentinel
    narrow, wide, text = (dec.Stream(model, x) for x in (fam.image, qwen_wide_image(), fam.text))
    for s in (narrow, wide, text):
        s.prefill()
    assert owner.rope_deltas is sentinel  # the model's own value is back after every stream forward
    assert narrow.rope_state[0].flatten().tolist() == [-2] and wide.rope_state[0].flatten().tolist() == [-4]
    assert text.rope_state == [None]  # a text-only prefill sets no mRoPE offsets
    narrow.step([5])
    assert owner.rope_deltas is sentinel and narrow.rope_state[0].flatten().tolist() == [-2]


def test_interleaved_qwen_streams_with_different_images_match_cache_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two streams with different image grids (different rope_deltas) on one model, stepped alternately; then the
    same with the state swap switched off, which reproduces the reason the cache-free path existed."""
    fam = family("qwen2_5_vl")
    model, prompts = fam.bundle.model, (fam.image, qwen_wide_image())
    toks = (forced_tokens(seed=1), forced_tokens(seed=2))

    def interleaved() -> list[list[torch.Tensor]]:
        streams = [dec.Stream(model, p) for p in prompts]
        out = [[s.prefill()] for s in streams]
        for k in range(1, N_STEPS + 1):
            for i, s in enumerate(streams):
                out[i].append(s.step(toks[i][:k]))
        return out

    refs = [[fam.bundle.next_token_logits(dec.extend_inputs(p, t[:k])) for k in range(N_STEPS + 1)]
            for p, t in zip(prompts, toks, strict=True)]
    for i, logits in enumerate(interleaved()):
        for k in range(N_STEPS + 1):
            assert max_diff(logits[k], refs[i][k]) <= ATOL, f"stream {i} step {k}"
    monkeypatch.setattr(dec, "rope_state_modules", lambda m: [])  # one shared rope_deltas, as before this task
    shared = interleaved()
    assert max(max_diff(shared[0][k], refs[0][k]) for k in range(1, N_STEPS + 1)) > 1e-2  # the other's offsets
    assert max_diff(shared[0][0], refs[0][0]) <= ATOL  # prefills recompute their own positions


def test_stream_guards_and_forwarder_kinds() -> None:
    fam = family("llava")
    model = fam.bundle.model
    s = dec.Stream(model, fam.image)
    with pytest.raises(RuntimeError, match="prefill"):
        s.step([5])
    s.prefill()
    with pytest.raises(RuntimeError, match="already prefilled"):
        s.prefill()
    s.step([5])
    for bad in ([5], [6, 7], [5, 7, 8]):
        with pytest.raises(ValueError, match="one new token"):
            s.step(bad)
    padded = dataclasses.replace(fam.image, tensors={**fam.image.tensors,
                                                    "attention_mask": torch.tensor([[0] + [1] * 9])})
    with pytest.raises(ValueError, match="unpadded"):
        dec.Stream(model, padded)
    with pytest.raises(RuntimeError, match="no model"):
        dec.require_model(SimpleNamespace(name="x", model=None))
    kinds: list[str] = []

    @contextlib.contextmanager
    def timer(kind: str) -> Iterator[None]:
        kinds.append(kind)
        yield

    fwd = dec.Forwarder(fam.bundle, timer)
    params = pai.PAIParams(max_new_tokens=3)
    step = pai.first_token(fam.bundle, fam.image, fam.text, params, fwd, cache=True)
    res = pai.generate(fam.bundle, step, params, argmax_text, 3, fwd)
    assert kinds == ["image", "text"] * 3 and fwd.n == 6 and len(res.tokens) == 3 and not fwd.nonfinite
    with pytest.raises(ValueError, match="decodes once"):  # the streams are spent
        pai.generate(fam.bundle, step, params, argmax_text, 3, fwd)


# --------------------------------------------------------------------------- PAI: cached = cache-free

@pytest.mark.parametrize("policy", pai.FIRST_TOKEN_POLICIES)
@pytest.mark.parametrize("gamma", [1.0, 1.1])
@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_pai_cached_equals_cache_free(name: str, gamma: float, policy: str) -> None:
    fam = family(name)
    params = pai.PAIParams(gamma=gamma, first_token=policy, max_new_tokens=N_STEPS)
    text = fam.text if params.use_cfg else None
    out: dict[bool, Any] = {}
    for cache in (False, True):
        fwd, scores = dec.Forwarder(fam.bundle), []
        step = pai.first_token(fam.bundle, fam.image, text, params, fwd, cache=cache)
        assert (step.streams is not None) == cache
        res = pai.generate(fam.bundle, step, params, recording(scores, argmax_text), N_STEPS, fwd)
        out[cache] = (res, scores, fwd.n, step.n_boosted_calls)
    (free, s_free, n_free, b_free), (cached, s_cached, n_cached, b_cached) = out[False], out[True]
    assert cached.tokens == free.tokens and len(cached.tokens) == N_STEPS and not cached.stopped_on_eos
    assert n_cached == n_free == N_STEPS * (2 if params.use_cfg else 1) and b_cached == b_free
    assert b_cached == (0 if pai.first_boosted_step(gamma, policy) else 1)
    assert_scores_close(s_free, s_cached)
    # the cached steps are boosted: without the boost (alpha 0) the scores change from the first boosted step on
    plain = pai.PAIParams(alpha=0.0, gamma=gamma, first_token=policy, max_new_tokens=N_STEPS)
    s_plain: list[torch.Tensor] = []
    step = pai.first_token(fam.bundle, fam.image, text, plain, dec.Forwarder(fam.bundle), cache=True)
    pai.generate(fam.bundle, step, plain, recording(s_plain, lambda s: cached.tokens[len(s_plain) - 1]), N_STEPS,
                 dec.Forwarder(fam.bundle))
    first = pai.first_boosted_step(gamma, policy)
    fin = torch.isfinite(s_plain[1]) & torch.isfinite(s_cached[1])
    if first == 1:
        assert torch.equal(torch.isfinite(s_plain[0]), torch.isfinite(s_cached[0]))
        assert max_diff(s_plain[0][torch.isfinite(s_plain[0])], s_cached[0][torch.isfinite(s_cached[0])]) <= ATOL
    assert max_diff(s_plain[1][fin], s_cached[1][fin]) > 1e-4


# --------------------------------------------------------------------------- VCD: cached = cache-free

@pytest.mark.parametrize("name", VLM_FAMILIES)
def test_vcd_cached_scores_match_cache_free(name: str) -> None:
    fam = family(name)
    params = vcd.VCDParams(max_new_tokens=N_STEPS)
    out: dict[bool, Any] = {}
    for cache in (False, True):
        fwd, scores = dec.Forwarder(fam.bundle), []
        step = vcd.first_token(fam.bundle, fam.image, params, torch.Generator().manual_seed(SEED), fwd, cache=cache)
        res = vcd.generate(fam.bundle, step, params, recording(scores, argmax_text), N_STEPS, fwd)
        out[cache] = (res, scores, fwd.n, step)
    (free, s_free, n_free, st_free), (cached, s_cached, n_cached, st_cached) = out[False], out[True]
    assert st_cached.streams is not None and st_free.streams is None
    image, noised = st_cached.streams
    assert not torch.equal(image.inputs.tensors["pixel_values"], noised.inputs.tensors["pixel_values"])
    assert torch.equal(noised.inputs.tensors["pixel_values"], st_free.inputs_cd.tensors["pixel_values"])
    assert cached.tokens == free.tokens and len(cached.tokens) == N_STEPS
    assert n_cached == n_free == 2 * N_STEPS
    assert_scores_close(s_free, s_cached)
    # VCD's own decoding: sampling with the same per-item seed draws the same tokens
    drawn = {}
    for cache in (False, True):
        step = vcd.first_token(fam.bundle, fam.image, params, torch.Generator().manual_seed(SEED),
                               dec.Forwarder(fam.bundle), cache=cache)
        sampler = torch.Generator().manual_seed(SEED + 5)
        drawn[cache] = vcd.generate(fam.bundle, step, params, lambda s, g=sampler: sample_text(s, g), N_STEPS,
                                    dec.Forwarder(fam.bundle)).tokens
    assert drawn[True] == drawn[False] and len(drawn[True]) == N_STEPS


# --------------------------------------------------------------------------- vlmhall.bench settings

def test_bench_decode_cache_settings() -> None:
    chair, mme_spec = B.BENCHMARKS["chair_500"], B.BENCHMARKS["mme_perception"]
    assert B.DECODE_CACHE_DEFAULT == "on" and dec.DECODE_CACHE_CHOICES == ("on", "off")
    assert B.decode_cache_used(chair, "vcd", "on") == "on" and B.decode_cache_used(chair, "pai", "off") == "off"
    assert B.decode_cache_used(chair, "greedy", "on") is None and B.decode_cache_used(mme_spec, "pai", "on") is None
    with pytest.raises(ValueError):
        B.decode_cache_used(chair, "vcd", "yes")
    with pytest.raises(ValueError):
        B.ItemScorer("vcd", vcd.POPE, 0, decode_cache="maybe")
    assert B.ItemScorer("pai", pai.POPE, 0).decode_cache == "on"
    s = B.method_params_settings("vcd", vcd.POPE, 3, "off")
    assert s is not None and (s["decode_cache"], s["seed"]) == ("off", 3)
    assert B.method_params_settings("pai", pai.POPE, 0, None)["decode_cache"] is None  # type: ignore[index]
    assert B.method_params_settings("greedy", None, 0, None) is None
    on, off = B.generation_settings(chair, "pai", "on"), B.generation_settings(chair, "pai", "off")
    assert on is not None and off is not None and (on["decode_cache"], off["decode_cache"]) == ("on", "off")
    assert on["pick"].endswith("with a KV cache per stream") and off["pick"].endswith("cache-free")
    greedy = B.generation_settings(chair, "greedy", "on")
    assert greedy is not None and set(greedy) == {"max_new_tokens", "pick", "stop", "repetition_penalty", "text"}
    assert B.generation_settings(mme_spec, "vcd", "on") is None


# --------------------------------------------------------------------------- run_bench --decode-cache

@pytest.fixture(scope="module")
def rb() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_bench_decode_cache", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@dataclass
class CliData:
    manifest_dir: Path
    sources: B.Sources


@pytest.fixture()
def cli_data(tmp_path: Path) -> CliData:
    """The chair_500 and amber_disc fixture manifests (tests/fixtures/bench) and their images."""
    src = amber.read_sources({f: TRB.FIXTURES / "amber" / f for f in amber.SOURCE_FILES})
    images = coco.val2014_images(read_json(TRB.FIXTURES / "coco" / "captions_val2014.json"))
    mans = {"amber_disc": (amber.build_disc(src["annotations"], src["dimensions"]), amber.COLUMNS),
            "chair_500": (coco.build_chair(images, set(), n=3, seed=0), coco.COLUMNS)}
    mdir = tmp_path / "manifests"
    for name, (df, cols) in mans.items():
        M.write_bytes_atomic(mdir / f"{name}.csv", M.manifest_csv_bytes(df, cols))
    cache, amber_images = tmp_path / "data_cache", tmp_path / "amber_images"
    for n in (1, 2):
        TRB.solid_image(amber_images / f"AMBER_{n}.jpg", (10 * n, 20 * n, 30 * n))
    for i, f in enumerate(sorted(set(mans["chair_500"][0]["file_name"]))):
        TRB.solid_image(coco.image_path(f, cache), (i * 9 % 256, 50, 200))
    return CliData(mdir, B.Sources(cache=cache, amber_images=amber_images, download=False))


class CacheBundle(TRB.BenchBundle):
    """The tiny-LLaVA bench bundle with next_token_logits as ModelBundle's (no added bias): any bias lives in the
    model's lm_head, so the cached and cache-free paths see the same logits."""

    def next_token_logits(self, inputs: ModelInputs) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(**inputs.tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()


def cli_model(bias: dict[int, float]) -> nn.Module:
    """A tiny LLaVA whose lm_head adds `bias` and keeps the special ids (image, ...) out of reach."""
    model = _build("llava").model
    old = model.lm_head
    head = nn.Linear(old.in_features, old.out_features, bias=True)
    with torch.no_grad():
        head.weight.copy_(old.weight)
        head.bias.zero_()
        head.bias[IMG_ID:] = -1e4
        for i, v in bias.items():
            head.bias[i] = v
    model.lm_head = head.eval()
    return model


def run_cli(rb: ModuleType, data: CliData, model: nn.Module, out: Path, *extra: str,
            benchmark: str = "chair_500") -> int:
    state = TRB.State()

    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> CacheBundle:
        state.loads.append(dtype)
        return CacheBundle(model, dtype, state)

    argv = ["--model", "llava", "--benchmark", benchmark, "--out", str(out), "--device", "cpu", "--dtype", "float32",
            "--fallback-dtype", "float32", "--no-score", *extra]
    return rb.main(argv, loader=loader, sources=data.sources, manifest_dir=data.manifest_dir)


def read_meta(d: Path) -> dict[str, Any]:
    return json.loads((d / "rows.meta.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("method", ["pai", "vcd"])
def test_run_bench_decode_cache_on_off(rb: ModuleType, cli_data: CliData, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    monkeypatch.setitem(B.BENCHMARKS, "chair_500", dataclasses.replace(B.BENCHMARKS["chair_500"], max_new_tokens=6))
    model = cli_model({})
    rows = {}
    for flag in ("on", "off"):
        d = tmp_path / flag / f"chair_500_{method}"
        assert run_cli(rb, cli_data, model, tmp_path / flag, "--method", method, "--decode-cache", flag) == 0
        rows[flag] = pd.read_csv(d / "rows.csv", dtype=str, keep_default_na=False, encoding="utf-8")
        meta = read_meta(d)
        assert meta["decode_cache"] == flag and meta["decode_cache_flag"] == flag
        assert meta["method_settings"]["decode_cache"] == flag and meta["generation"]["decode_cache"] == flag
        assert meta["runs"][-1]["decode_cache"] == flag
        assert meta["generation"]["pick"].endswith("cache-free" if flag == "off" else "with a KV cache per stream")
    assert len(rows["on"]) == 3
    cols = ["question_id", "pred_answer", "n_new_tokens", "n_forwards", "stopped_on_eos"]
    assert rows["on"][cols].equals(rows["off"][cols])
    n_tok = pd.to_numeric(rows["on"]["n_new_tokens"])
    assert (pd.to_numeric(rows["on"]["n_forwards"]) == 2 * n_tok).all()  # one forward per stream per token
    # the default is on (resumes the "on" folder: nothing to do); the other setting is refused there
    assert run_cli(rb, cli_data, model, tmp_path / "on", "--method", method) == 0
    assert run_cli(rb, cli_data, model, tmp_path / "on", "--method", method, "--decode-cache", "off") == 1


def test_run_bench_decode_cache_does_not_apply_to_yes_no(rb: ModuleType, cli_data: CliData, tmp_path: Path) -> None:
    model = cli_model({YES_ID: BIAS, NO_ID: BIAS})  # yes / no lead, so the H5 greedy check passes
    out = tmp_path / "yn"
    assert run_cli(rb, cli_data, model, out, "--method", "pai", "--limit", "3", benchmark="amber_disc") == 0
    meta = read_meta(out / "amber_disc_pai")
    assert meta["decode_cache"] is None and meta["decode_cache_flag"] == "on"
    assert meta["method_settings"]["decode_cache"] is None and meta["generation"] is None
    assert meta["greedy_check"]["passed"] is True
    # yes/no rows do not depend on the flag: the same folder resumes under either setting
    assert run_cli(rb, cli_data, model, out, "--method", "pai", "--limit", "3", "--decode-cache", "off",
                   benchmark="amber_disc") == 0
    args = rb.parse_args(["--model", "qwen"])
    assert args.decode_cache == "on"
    with pytest.raises(SystemExit):
        rb.parse_args(["--model", "qwen", "--decode-cache", "maybe"])
