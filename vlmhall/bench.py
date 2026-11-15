"""Benchmark runner logic (SPEC H2, H4, H5, H6, R4.5): the six benchmarks, their prompts and decoding caps, per-item
scoring under a decoding method, row format, summaries, and scoring through vlmhall.bench_metrics.

scripts/run_bench.py drives this module; everything here except the model calls is pure and tested offline.

Benchmarks (BENCHMARKS, keyed by the frozen manifest name, which is also the CLI name):
- yes/no, scored from the yes / no logits at the first assistant position (vlmhall.scoring, logsumexp over the
  single-token variants), with the H5 greedy check on the first N_GREEDY_CHECK items of each benchmark:
  mme_perception, hallusionbench (its non_image questions are asked text-only), amber_disc. Prompt: the project's
  own (bundle.build_inputs: "<question>\\nAnswer the question using a single word." in the model's chat template),
  the same as POPE; MME's questions already end in "Please answer yes or no.", and the AMBER / HallusionBench queries
  are sent as they are in the manifest.
- generative, decoded greedily (argmax, no repetition penalty, stop at the model's eos ids) up to max_new_tokens:
  * chair_500: the manifest question (PAI's CHAIR prompt "Please help me describe the image in detail.",
    github.com/LALBJ/PAI chair_eval.py:94 at 9bbd8bd5), sent verbatim; 64 new tokens (PLAN Phase 3, task P3-3).
  * amber_gen: the manifest question (AMBER's query "Describe this image.", data/query/query_generative.json at
    the pinned AMBER commit), sent verbatim. AMBER's README (same commit) gives no prompt template and no token
    cap; the cap is lmms-eval's amber_g task: max_new_tokens 2048, greedy, no stop strings (LMMS_EVAL_SOURCES).
  * vqav2_1000: "<question>\\nAnswer the question using a single word or phrase." (lmms-eval's vqav2 template:
    pre_prompt "", that post_prompt), max_new_tokens 16 (same file). Scored with the official answer processing
    applied to every prediction (bench_metrics.vqa_scores(normalize_unanimous=True), lead decision for P3-3).
  Every generative prompt is one user turn (image, then the text) in the model's chat template, as
  ModelBundle.build_inputs builds it (chat_inputs mirrors that method with the user text given verbatim).
- Images: the letterbox canvas of the model (S4), as POPE.

Methods (vlmhall.decoding.METHODS; --method): greedy (plain logits / greedy decoding), vcd, pai (settings default to
the official POPE settings, vlmhall/decoding/{vcd,pai}.py). yes/no items: the method's scores at the first answer
position (masked_yes_no), as run_pope.py --method; the H5 check decodes greedily under the method, cache-free.
Generative items: VCD samples from its scores with a per-item seeded generator (its published decoding), PAI decodes
greedily from its scores (its published decoding), up to the benchmark's cap; decode_cache "on" (the default) keeps a
KV cache per stream as the official codes do, "off" is the cache-free reference (one full forward per stream per
token); vlmhall.decoding. A question without an image (HallusionBench non_image) has nothing to contrast or boost:
it is scored with plain logits and method_applied = 0.

Rows (ROW_COLUMNS) are keyed by (benchmark, split, question_id, method) (KEY_COLS). runtime_s is the per-sample
latency of the answer (yes/no: the scoring forward(s); generative: the whole generation), n_forwards the model
calls it took (greedy generation: KV-cached decoding steps; vcd / pai generation: one forward per stream per token,
a prefill or cached step with decode_cache on, a full cache-free forward with it off). decode_cache is recorded in
the meta's method_settings and generation settings, so one rows folder holds one decode_cache setting.
"""

from __future__ import annotations

import ast
import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from vlmhall import bench_metrics as BM
from vlmhall import decoding, models
from vlmhall.conditions import letterbox
from vlmhall.data import amber, coco, hallusionbench, mme, vqav2
from vlmhall.decoding import pai, vcd
from vlmhall.device import TimingGate, all_finite, synchronize
from vlmhall.models import ModelInputs
from vlmhall.scoring import (
    GREEDY_MIN_AGREE,
    GREEDY_OF,
    N_GREEDY_CHECK,
    first_word,
    greedy_agreement,
    p_yes,
    predict,
    top_token,
    yes_no_logits,
    yes_no_mass,
)

log = logging.getLogger(__name__)

YESNO, GENERATIVE = "yesno", "generative"
PROMPT_PROJECT, PROMPT_VERBATIM, PROMPT_SUFFIX = "project", "verbatim", "suffix"
GREEDY = "greedy"
KEY_COLS: tuple[str, ...] = ("benchmark", "split", "question_id", "method")
ROW_COLUMNS: tuple[str, ...] = (
    "benchmark", "split", "question_id", "method", "image_id", "kind", "question", "gt_answer", "pred_answer",
    "correct", "yes_logit", "no_logit", "p_yes", "yes_no_mass", "top_token", "greedy_text", "n_new_tokens",
    "stopped_on_eos", "max_new_tokens", "method_applied", "yes_plausible", "no_plausible", "two_way_fallback",
    "n_forwards", "runtime_s", "n_visual_tokens", "model", "dtype", "prompt_template",
)

LMMS_EVAL_COMMIT = "fbeaed58f100104f26efde91f8562b903be0c45b"  # EvolvingLMMs-Lab/lmms-eval main, read 2026-11-13
LMMS_EVAL_SOURCES: dict[str, str] = {
    "amber_gen": f"github.com/EvolvingLMMs-Lab/lmms-eval@{LMMS_EVAL_COMMIT} lmms_eval/tasks/amber_g/amber_g.yaml "
                 "(generation_kwargs: max_new_tokens 2048, temperature 0, num_beams 1, do_sample false, until []; "
                 "sha256 dda9e9c99d359519067b0180d6e8a082b615df8bd216e181fa40150b7fb28b1b)",
    "vqav2_1000": f"github.com/EvolvingLMMs-Lab/lmms-eval@{LMMS_EVAL_COMMIT} lmms_eval/tasks/vqav2/"
                  "_default_template_vqav2_yaml (max_new_tokens 16; pre_prompt '', post_prompt '\\nAnswer the "
                  "question using a single word or phrase.'; sha256 94fc99df6e0eb4ca8af780d607dbea8a319ecb4580dc3b129"
                  "421cff5a2c3973b) and vqav2_val.yaml (the same prompt; sha256 6f6b8bfd9923583b07ecfca3bbc3a60bf1517"
                  "5da0a278c8d9b10fb7c771801e7); utils.py vqav2_doc_to_text = f'{pre_prompt}{question}{post_prompt}'",
}
VQAV2_SUFFIX = "Answer the question using a single word or phrase."


@dataclass(frozen=True)
class BenchSpec:
    """One benchmark: its manifest, row benchmark value, kind, prompt and (generative) decoding cap."""

    name: str  # manifest name and CLI name
    benchmark: str  # the manifest's (and rows') benchmark column
    kind: str  # YESNO | GENERATIVE
    prompt: str  # PROMPT_PROJECT | PROMPT_VERBATIM | PROMPT_SUFFIX
    prompt_source: str
    suffix: str | None = None  # PROMPT_SUFFIX: the line after the question
    max_new_tokens: int | None = None  # GENERATIVE only
    max_new_tokens_source: str | None = None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "benchmark": self.benchmark, "kind": self.kind, "prompt": self.prompt,
                "user_text": user_text_template(self), "prompt_source": self.prompt_source,
                "max_new_tokens": self.max_new_tokens, "max_new_tokens_source": self.max_new_tokens_source,
                "scorer": BM.SCORER_SOURCES[self.scorer]}

    @property
    def scorer(self) -> str:
        return {"mme": "mme", "hallusionbench": "hallusionbench", "amber": "amber", "chair": "chair",
                "vqav2": "vqav2"}[self.benchmark]


_PROJECT_PROMPT = ("the project's prompt, as POPE: vlmhall.models.prompt_text(question) = '<question>\\n"
                   f"{models.PROMPT_SUFFIX}' in the model's chat template (bundle.build_inputs)")
BENCHMARKS: dict[str, BenchSpec] = {
    "mme_perception": BenchSpec("mme_perception", mme.BENCHMARK, YESNO, PROMPT_PROJECT, _PROJECT_PROMPT),
    "hallusionbench": BenchSpec("hallusionbench", hallusionbench.BENCHMARK, YESNO, PROMPT_PROJECT, _PROJECT_PROMPT),
    "amber_disc": BenchSpec("amber_disc", amber.BENCHMARK, YESNO, PROMPT_PROJECT, _PROJECT_PROMPT),
    "amber_gen": BenchSpec(
        "amber_gen", amber.BENCHMARK, GENERATIVE, PROMPT_VERBATIM,
        f"the manifest question verbatim: AMBER's query (github.com/{amber.REPO}@{amber.COMMIT} "
        f"{amber.GENERATIVE_FILE}); the AMBER README at that commit gives no template",
        max_new_tokens=2048, max_new_tokens_source=LMMS_EVAL_SOURCES["amber_gen"] + "; AMBER itself gives no cap"),
    "chair_500": BenchSpec(
        "chair_500", coco.BENCHMARK, GENERATIVE, PROMPT_VERBATIM,
        "the manifest question verbatim: PAI's CHAIR prompt (github.com/LALBJ/PAI@"
        "9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58 chair_eval.py:94)",
        max_new_tokens=64, max_new_tokens_source="PLAN Phase 3 (CHAIR-500, max 64 new tokens; task P3-3)"),
    "vqav2_1000": BenchSpec(
        "vqav2_1000", vqav2.BENCHMARK, GENERATIVE, PROMPT_SUFFIX, LMMS_EVAL_SOURCES["vqav2_1000"],
        suffix=VQAV2_SUFFIX, max_new_tokens=16, max_new_tokens_source=LMMS_EVAL_SOURCES["vqav2_1000"]),
}
ALL = "all"


def parse_benchmarks(spec: str | Sequence[str]) -> list[str]:
    """Benchmark names (comma-separated or a sequence; "all" = every benchmark in BENCHMARKS order), validated."""
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    if names == [ALL]:
        return list(BENCHMARKS)
    if not names or any(not s for s in names):
        raise ValueError(f"empty benchmark name in {spec!r}")
    unknown = [s for s in names if s not in BENCHMARKS]
    if unknown:
        raise ValueError(f"unknown benchmark(s) {unknown}; choose from {[*BENCHMARKS, ALL]}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate benchmarks in {spec!r}")
    return names


def output_dir_name(name: str, method: str = GREEDY) -> str:
    """The rows folder of one benchmark under the bench root: <name>, or <name>_<method> for vcd / pai (one rows file
    per (model, benchmark, method), as run_pope keeps one per method)."""
    return name if method == GREEDY else f"{name}_{method}"


def select_rows(manifest: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """The first `limit` manifest rows (all of them for None), in manifest order."""
    sel = manifest if limit is None else manifest.head(int(limit))
    return sel.reset_index(drop=True)


# --------------------------------------------------------------------------- prompts and inputs

def user_text_template(spec: BenchSpec) -> str:
    if spec.prompt == PROMPT_PROJECT:
        return models.prompt_text("<question>")
    if spec.prompt == PROMPT_VERBATIM:
        return "<question>"
    return models.prompt_text("<question>", str(spec.suffix))


def user_text(spec: BenchSpec, question: str) -> str:
    """The user turn's text for a question (PROMPT_PROJECT: what bundle.build_inputs builds from it)."""
    if spec.prompt == PROMPT_PROJECT:
        return models.prompt_text(question)
    if spec.prompt == PROMPT_VERBATIM:
        return str(question)
    if spec.suffix is None:
        raise ValueError(f"{spec.name}: a suffix prompt needs a suffix")
    return models.prompt_text(question, spec.suffix)


def chat_inputs(bundle: Any, text: str, image: Any) -> ModelInputs:
    """ModelBundle.build_inputs (letterbox mode) with the user text given verbatim instead of question + suffix:
    one user turn (an image entry if `image` is not None, then the text) through the processor's chat template, the
    image on the bundle's letterbox canvas, the visual-token count checked, tensors on the bundle's device and
    pixel_values in its dtype."""
    if getattr(bundle, "image_mode", "letterbox") != "letterbox":
        raise ValueError("benchmarks run on the letterbox canvas only (S4)")
    shown = None if image is None else letterbox(image, int(bundle.image_side), tuple(bundle.pad_fill))
    content: list[dict[str, Any]] = [{"type": "image"}] if shown is not None else []
    content.append({"type": "text", "text": text})
    prompt = bundle.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
    if shown is None:
        enc = bundle.processor(text=[prompt], images=None, return_tensors="pt")
    else:
        enc = bundle.processor(text=[prompt], images=[shown], return_tensors="pt",
                               **dict(getattr(bundle, "image_kwargs", None) or {}))
    positions = models.image_token_positions(enc["input_ids"], bundle.image_token_id)
    expected = 0 if shown is None else int(bundle.expected_visual_tokens)
    if len(positions) != expected:
        raise RuntimeError(f"{len(positions)} image tokens in input_ids, expected {expected} "
                           f"({'a text-only chat' if shown is None else 'the letterbox canvas'})")
    tensors = {k: (v.to(bundle.device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
    if isinstance(tensors.get("pixel_values"), torch.Tensor):
        tensors["pixel_values"] = tensors["pixel_values"].to(bundle.torch_dtype)
    return ModelInputs(tensors=tensors, prompt=prompt, n_visual_tokens=len(positions),
                       image_token_positions=positions)


def bench_inputs(bundle: Any, spec: BenchSpec, question: str, image: Any) -> ModelInputs:
    """The model inputs of one benchmark item (image None: a text-only chat)."""
    if spec.prompt == PROMPT_PROJECT:
        return bundle.build_inputs(question, image)
    return chat_inputs(bundle, user_text(spec, question), image)


# --------------------------------------------------------------------------- greedy generation

class FiniteWatch:
    """A transformers logits processor that only records whether any step's scores were NaN / inf."""

    def __init__(self) -> None:
        self.nonfinite = False
        self.steps = 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        self.steps += 1
        if not self.nonfinite and not bool(torch.isfinite(scores).all()):
            self.nonfinite = True
        return scores


@dataclass(frozen=True)
class Generation:
    tokens: list[int]  # new ids, cut after the first eos (included)
    stopped_on_eos: bool
    nonfinite: bool
    seconds: float
    n_forwards: int


def cut_at_eos(tokens: Sequence[int], eos_ids: Sequence[int]) -> tuple[list[int], bool]:
    """(tokens up to and including the first eos, whether there was one)."""
    eos = {int(e) for e in eos_ids}
    out: list[int] = []
    for t in tokens:
        out.append(int(t))
        if int(t) in eos:
            return out, True
    return out, False


@torch.inference_mode()
def greedy_generation(bundle: Any, inputs: ModelInputs, max_new_tokens: int, device_type: str) -> Generation:
    """Argmax decoding with the model's KV cache (HF generate: do_sample off, one beam, repetition_penalty 1.0 as
    ModelBundle.greedy_generate; eos = vlmhall.decoding.eos_token_ids, the stop set the methods use), with a
    per-step finiteness check. Seconds include the prefill and are measured with the device synchronized."""
    from transformers import LogitsProcessor, LogitsProcessorList

    model = getattr(bundle, "model", None)
    if model is None:
        raise RuntimeError(f"{getattr(bundle, 'name', 'bundle')}: no model loaded")
    eos = decoding.eos_token_ids(bundle)

    class _Watch(FiniteWatch, LogitsProcessor):
        pass

    watch = _Watch()
    synchronize(device_type)
    t0 = time.perf_counter()
    out = model.generate(**inputs.tensors, max_new_tokens=int(max_new_tokens), do_sample=False, num_beams=1,
                         repetition_penalty=1.0, eos_token_id=eos, logits_processor=LogitsProcessorList([watch]))
    synchronize(device_type)
    seconds = time.perf_counter() - t0
    new = out[0, decoding.prompt_length(inputs):].tolist()
    tokens, stopped = cut_at_eos(new, eos)
    return Generation(tokens, stopped, watch.nonfinite, seconds, max(watch.steps, len(tokens)))


# --------------------------------------------------------------------------- item scoring

DECODE_CACHE_DEFAULT = "on"


def check_decode_cache(value: str) -> str:
    if value not in decoding.DECODE_CACHE_CHOICES:
        raise ValueError(f"decode_cache must be one of {decoding.DECODE_CACHE_CHOICES}, got {value!r}")
    return value


def decode_cache_used(spec: BenchSpec, method: str, decode_cache: str) -> str | None:
    """The decode_cache setting that applies to a benchmark's rows: the flag for vcd / pai on a generative
    benchmark; None where it changes nothing (greedy: HF generate, always cached; yes/no: scored at the first answer
    position, the H5 check cache-free)."""
    check_decode_cache(decode_cache)
    return decode_cache if method != GREEDY and spec.kind == GENERATIVE else None


def method_params_settings(method: str, params: Any, seed: int,
                           decode_cache: str | None = None) -> dict[str, Any] | None:
    """What must not change between segments of one rows file of a method run (None for greedy); decode_cache is
    decode_cache_used's value for the benchmark (None: it does not apply)."""
    if params is None:
        return None
    out = {"method": method, **params.settings()}
    if method == "vcd":
        out["seed"] = int(seed)
    out["decode_cache"] = None if decode_cache is None else check_decode_cache(decode_cache)
    return out


def generation_settings(spec: BenchSpec, method: str,
                        decode_cache: str = DECODE_CACHE_DEFAULT) -> dict[str, Any] | None:
    """The decoding of a generative benchmark under `method` (None for yes/no benchmarks)."""
    if spec.kind != GENERATIVE:
        return None
    used = decode_cache_used(spec, method, decode_cache)
    how = "with a KV cache per stream" if used == "on" else "cache-free"
    pick = {"greedy": "argmax (HF generate with KV cache)", "vcd": "sample from the VCD scores (per-item seeded "
            f"generator; VCD's published decoding), {how}", "pai": "argmax over the PAI scores (PAI's published "
            f"decoding), {how}"}[method]
    out: dict[str, Any] = {"max_new_tokens": spec.max_new_tokens, "pick": pick}
    if method != GREEDY:  # greedy's dict stays as before (existing greedy rows folders resume against it)
        out["decode_cache"] = used
    return {**out, "stop": "the model's eos ids (vlmhall.decoding.eos_token_ids)", "repetition_penalty": 1.0,
            "text": "decoded without special tokens, stripped"}


def method_applies(method: str, record: Mapping[str, Any]) -> bool:
    """VCD and PAI need an image (a noised copy to contrast; image keys to boost)."""
    return method != GREEDY and record.get("image") is not None


@dataclass
class ItemScorer:
    """Scores one benchmark item under a method into one row (see the module docstring)."""

    method: str
    params: Any  # None | vcd.VCDParams | pai.PAIParams
    seed: int
    decode_cache: str = DECODE_CACHE_DEFAULT  # generative items under vcd / pai: "on" KV-cached, "off" cache-free
    stats: dict[str, int] = field(default_factory=lambda: {"rows_method_not_applied": 0, "first_token_forwards": 0})

    def __post_init__(self) -> None:
        check_decode_cache(self.decode_cache)

    def _first(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], inputs: ModelInputs,
               forward: decoding.Forwarder, cache: bool = False) -> Any:
        if self.method == "vcd":
            noise = decoding.item_generator(self.seed, record, "vcd", "noise")
            return vcd.first_token(bundle, inputs, self.params, noise, forward, cache=cache)
        uncond = bench_inputs(bundle, spec, record["question"], None) if self.params.use_cfg else None
        return pai.first_token(bundle, inputs, uncond, self.params, forward, cache=cache)

    def probe_logits(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any]) -> list[torch.Tensor]:
        """Raw logits of the item's first answer position (a method's raw forwards; its scores are -inf outside the
        plausibility set by design)."""
        inputs = bench_inputs(bundle, spec, record["question"], record["image"])
        if not method_applies(self.method, record):
            return [bundle.next_token_logits(inputs)]
        step = self._first(bundle, spec, record, inputs, decoding.Forwarder(bundle))
        if self.method == "vcd":
            return [step.logits, step.logits_cd]
        return [t for t in (step.cond_logits, step.uncond_logits) if t is not None]

    def score(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], gate: TimingGate,
              greedy_check: bool) -> dict[str, Any] | None:
        """The item's row, or None if any logits were NaN / inf (the caller re-scores it in the fallback dtype)."""
        inputs = bench_inputs(bundle, spec, record["question"], record["image"])
        applied = method_applies(self.method, record)
        if self.method != GREEDY and not applied:
            self.stats["rows_method_not_applied"] += 1
        if spec.kind == YESNO:
            if applied:
                return self._yesno_method(bundle, spec, record, inputs, gate, greedy_check)
            return self._yesno_plain(bundle, spec, record, inputs, gate, greedy_check)
        if applied:
            return self._gen_method(bundle, spec, record, inputs, gate)
        return self._gen_greedy(bundle, spec, record, inputs, gate)

    # yes/no ------------------------------------------------------------------------------------------------------

    def _yesno_plain(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], inputs: ModelInputs,
                     gate: TimingGate, greedy_check: bool) -> dict[str, Any] | None:
        kind = "image" if inputs.has_image else "text"
        with gate.measure(kind):
            logits = bundle.next_token_logits(inputs)
        runtime = gate.times[kind][-1]
        if not all_finite(logits):
            return None
        y, n = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
        p = p_yes(y, n)
        pred = predict(p)
        top_id, top_tok = top_token(logits, bundle.tokenizer)
        greedy_text = ""
        if greedy_check:
            new_ids, text = bundle.greedy_generate(inputs)
            greedy_text = repr(text)
            _check_greedy(record, spec, text, pred, p, top_tok)
            if new_ids and new_ids[0] != top_id:
                log.warning("greedy first token %r != forward-pass argmax %r (%s %s q%s)",
                            bundle.tokenizer.convert_ids_to_tokens(new_ids[0]), top_tok, spec.name, record["split"],
                            record["question_id"])
        return make_row(bundle, spec, self.method, record, inputs, pred_answer=pred, yes_logit=y, no_logit=n, p=p,
                        mass=yes_no_mass(logits, bundle.yes_ids, bundle.no_ids), top=top_tok, greedy_text=greedy_text,
                        applied=self.method == GREEDY, n_forwards=1, runtime=runtime)

    def _yesno_method(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], inputs: ModelInputs,
                      gate: TimingGate, greedy_check: bool) -> dict[str, Any] | None:
        first = decoding.Forwarder(bundle, gate.measure)
        step = self._first(bundle, spec, record, inputs, first)
        if first.nonfinite:
            return None
        self.stats["first_token_forwards"] += first.n
        unmasked = step.unmasked if self.method == "pai" else step.diffs
        yn = decoding.masked_yes_no(step.scores, unmasked, bundle.yes_ids, bundle.no_ids)
        p = p_yes(yn.yes_logit, yn.no_logit)
        pred = predict(p)
        top_id, top_tok = top_token(step.scores, bundle.tokenizer)
        if yn.fallback:
            log.warning("%s %s %s q%s: no yes / no variant inside the plausibility set (top token %r); yes / no from "
                        "the unmasked scores", self.method, spec.name, record["split"], record["question_id"], top_tok)
        greedy_text = ""
        if greedy_check:
            fwd = decoding.Forwarder(bundle, gate.measure)
            module = vcd if self.method == "vcd" else pai
            res = module.generate(bundle, step, self.params, decoding.argmax_token, models.GREEDY_MAX_NEW_TOKENS, fwd)
            if fwd.nonfinite:
                return None
            text = bundle.tokenizer.decode(res.tokens, skip_special_tokens=True)
            greedy_text = repr(text)
            _check_greedy(record, spec, text, pred, p, top_tok)
            if res.tokens and res.tokens[0] != top_id:
                log.warning("greedy first token %r != the method scores' argmax %r (%s %s q%s)",
                            bundle.tokenizer.convert_ids_to_tokens(res.tokens[0]), top_tok, spec.name,
                            record["split"], record["question_id"])
        return make_row(bundle, spec, self.method, record, inputs, pred_answer=pred, yes_logit=yn.yes_logit,
                        no_logit=yn.no_logit, p=p, mass=yes_no_mass(step.scores, bundle.yes_ids, bundle.no_ids),
                        top=top_tok, greedy_text=greedy_text, applied=True, n_forwards=first.n,
                        runtime=first.seconds, plausible=(yn.yes_plausible, yn.no_plausible, yn.fallback))

    # generative ----------------------------------------------------------------------------------------------------

    def _gen_greedy(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], inputs: ModelInputs,
                    gate: TimingGate) -> dict[str, Any] | None:
        gen = greedy_generation(bundle, inputs, int(spec.max_new_tokens or 0), gate.device)
        if gen.nonfinite:
            return None
        per_step = gen.seconds / max(gen.n_forwards, 1)
        if gate.device == "cuda" and per_step > gate.threshold_s:  # H6 / S1 for runs with no gated image forward
            log.warning("SLOW CUDA generation: %.3f s per decoding step > %.1f s on %s q%s (S1: likely GPU memory "
                        "spilling into system RAM)", per_step, gate.threshold_s, spec.name, record["question_id"])
        return make_row(bundle, spec, self.method, record, inputs, pred_answer=decoding.decode_text(bundle, gen.tokens),
                        applied=self.method == GREEDY, n_forwards=gen.n_forwards, runtime=gen.seconds,
                        n_new_tokens=len(gen.tokens), stopped_on_eos=gen.stopped_on_eos)

    def _gen_method(self, bundle: Any, spec: BenchSpec, record: Mapping[str, Any], inputs: ModelInputs,
                    gate: TimingGate) -> dict[str, Any] | None:
        fwd = decoding.Forwarder(bundle, gate.measure)
        step = self._first(bundle, spec, record, inputs, fwd, cache=decode_cache_used(spec, self.method,
                                                                                      self.decode_cache) == "on")
        if fwd.nonfinite:
            return None
        self.stats["first_token_forwards"] += fwd.n
        if self.method == "vcd":
            sampler = decoding.item_generator(self.seed, record, "vcd", "sample")
            res = vcd.generate(bundle, step, self.params, lambda s: decoding.sample_token(s, sampler),
                               int(spec.max_new_tokens or 0), fwd)
        else:
            res = pai.generate(bundle, step, self.params, decoding.argmax_token, int(spec.max_new_tokens or 0), fwd)
        if fwd.nonfinite:
            return None
        return make_row(bundle, spec, self.method, record, inputs, pred_answer=decoding.decode_text(bundle, res.tokens),
                        applied=True, n_forwards=fwd.n, runtime=fwd.seconds, n_new_tokens=res.n_new_tokens,
                        stopped_on_eos=res.stopped_on_eos)


def _check_greedy(record: Mapping[str, Any], spec: BenchSpec, text: str, pred: str, p: float, top_tok: str) -> None:
    if first_word(text) != pred:
        log.warning("greedy check DISAGREES %s %s q%s: generated %r, logit answer %s (p_yes=%.3f, top token %r)",
                    spec.name, record["split"], record["question_id"], text, pred, p, top_tok)


def make_row(bundle: Any, spec: BenchSpec, method: str, record: Mapping[str, Any], inputs: ModelInputs, *,
             pred_answer: str, applied: bool, n_forwards: int, runtime: float, yes_logit: float | None = None,
             no_logit: float | None = None, p: float | None = None, mass: float | None = None, top: str = "",
             greedy_text: str = "", n_new_tokens: int | None = None, stopped_on_eos: bool | None = None,
             plausible: tuple[bool, bool, bool] | None = None) -> dict[str, Any]:
    """One ROW_COLUMNS row; yes/no fields are "" on generative rows and vice versa."""
    gt = str(record["answer"]).strip()
    yesno = spec.kind == YESNO

    def opt(x: Any) -> Any:
        return "" if x is None else x

    return {
        "benchmark": record["benchmark"], "split": record["split"], "question_id": record["question_id"],
        "method": method, "image_id": record["image_id"], "kind": spec.kind, "question": record["question"],
        "gt_answer": gt.lower() if yesno else gt, "pred_answer": pred_answer,
        "correct": int(pred_answer == gt.lower()) if yesno else "", "yes_logit": opt(yes_logit),
        "no_logit": opt(no_logit), "p_yes": opt(p), "yes_no_mass": opt(mass), "top_token": top,
        "greedy_text": greedy_text, "n_new_tokens": opt(n_new_tokens),
        "stopped_on_eos": "" if stopped_on_eos is None else int(stopped_on_eos),
        "max_new_tokens": "" if yesno else int(spec.max_new_tokens or 0), "method_applied": int(applied),
        "yes_plausible": "" if plausible is None else int(plausible[0]),
        "no_plausible": "" if plausible is None else int(plausible[1]),
        "two_way_fallback": "" if plausible is None else int(plausible[2]),
        "n_forwards": int(n_forwards), "runtime_s": round(float(runtime), 5),
        "n_visual_tokens": int(inputs.n_visual_tokens), "model": bundle.model_id, "dtype": bundle.dtype,
        "prompt_template": inputs.prompt,
    }


def row_ok(row: Mapping[str, str]) -> bool:
    """A complete row: yes/no rows need a finite p_yes; generative rows an integer n_new_tokens >= 1 and a 0/1
    stopped_on_eos. Anything else (a torn or malformed row) is False."""
    try:
        if row["kind"] == YESNO:
            return math.isfinite(float(row["p_yes"]))
        if row["kind"] == GENERATIVE:
            return int(row["n_new_tokens"]) >= 1 and row["stopped_on_eos"] in ("0", "1")
    except (KeyError, TypeError, ValueError):
        return False
    return False


def row_key(benchmark: str, split: str, question_id: str, method: str) -> tuple[str, str, str, str]:
    return (str(benchmark), str(split), str(question_id), str(method))


def plan_todo(selected: pd.DataFrame, method: str, done_keys: set[tuple[str, ...]]) -> list[int]:
    """Positions in `selected` whose (benchmark, split, question_id, method) row is not done yet."""
    return [pos for pos, r in enumerate(selected[["benchmark", "split", "question_id"]].itertuples(index=False))
            if row_key(r.benchmark, r.split, r.question_id, method) not in done_keys]


def rows_for_selection(df: pd.DataFrame, selected: pd.DataFrame, method: str) -> pd.DataFrame:
    """Rows of `df` whose (benchmark, split, question_id) is selected, of `method`."""
    if df.empty:
        return df
    keys = set(zip(selected["benchmark"].astype(str), selected["split"].astype(str),
                   selected["question_id"].astype(str), strict=True))
    mask = [(b, s, q) in keys and m == method for b, s, q, m in
            zip(df["benchmark"], df["split"], df["question_id"], df["method"], strict=True)]
    return df[pd.Series(mask, index=df.index, dtype=bool)].reset_index(drop=True)


# --------------------------------------------------------------------------- record sources

@dataclass(frozen=True)
class Sources:
    """Where each loader reads from; None = its default (the pinned HF parquet files, the data cache)."""

    mme: Any = None  # datasets.Dataset of the MME test split
    hallusionbench: Mapping[str, Any] | None = None  # {HF split: Dataset}
    cache: str | Path | None = None  # data cache (COCO images, AMBER json); default vlmhall.data.data_cache_dir()
    amber_images: str | Path | None = None  # default <data cache>/amber/image
    download: bool = True  # COCO images by URL on first use


@dataclass
class Loaded:
    """Per-run cache of the loaded HF datasets (loaded on first use)."""

    sources: Sources
    _mme: Any = None
    _hb: Mapping[str, Any] | None = None

    def mme(self) -> Any:
        if self._mme is None:
            self._mme = self.sources.mme if self.sources.mme is not None else mme.load_split()
        return self._mme

    def hallusionbench(self) -> Mapping[str, Any]:
        if self._hb is None:
            hb = self.sources.hallusionbench
            self._hb = hb if hb is not None else hallusionbench.load_splits()
        return self._hb


def iter_records(name: str, df: pd.DataFrame, loaded: Loaded) -> Iterator[dict[str, Any]]:
    """H2 records of the manifest rows `df` of benchmark `name`, in order, images loaded lazily."""
    src = loaded.sources
    if name == "mme_perception":
        return mme.iter_records(df, loaded.mme())
    if name == "hallusionbench":
        return hallusionbench.iter_records(df, loaded.hallusionbench())
    if name in ("amber_disc", "amber_gen"):
        return amber.iter_records(df, cache=src.cache, images=src.amber_images)
    if name == "chair_500":
        return coco.iter_records(df, cache=src.cache, download=src.download)
    if name == "vqav2_1000":
        return vqav2.iter_records(df, cache=src.cache, download=src.download)
    raise ValueError(f"unknown benchmark {name!r}")


def dataset_info(name: str, loaded: Loaded) -> dict[str, Any]:
    """Where the records came from, for the meta."""
    src = loaded.sources
    if name == "mme_perception":
        ds = loaded.mme()
        return {"dataset_id": mme.DATASET_ID if src.mme is None else "injected",
                "revision": mme.REVISION if src.mme is None else None, "n_rows": len(ds)}
    if name == "hallusionbench":
        dss = loaded.hallusionbench()
        return {"dataset_id": hallusionbench.DATASET_ID if src.hallusionbench is None else "injected",
                "revision": hallusionbench.REVISION if src.hallusionbench is None else None,
                "n_rows": {s: len(d) for s, d in dss.items()}}
    if name in ("amber_disc", "amber_gen"):
        images = Path(src.amber_images) if src.amber_images is not None else amber.image_dir(src.cache)
        return {"repo": amber.REPO, "commit": amber.COMMIT, "images": images.as_posix(),
                "images_url": amber.IMAGES_URL}
    return {"images": (coco.coco_dir(src.cache) / "val2014").as_posix(), "url": coco.IMAGE_URL,
            "download": src.download}


# --------------------------------------------------------------------------- summaries

def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def latency_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Per-sample latency (R4.5) over the rows: mean / median / max runtime_s, forwards, seconds per forward and,
    for generative rows, new tokens and seconds per new token."""
    if df.empty:
        return {"n_rows": 0}
    rt, nf = _num(df["runtime_s"]), _num(df["n_forwards"])
    out: dict[str, Any] = {"n_rows": len(df), "mean_s_per_sample": float(rt.mean()),
                           "median_s_per_sample": float(rt.median()), "max_s_per_sample": float(rt.max()),
                           "mean_forwards": float(nf.mean()),
                           "s_per_forward": float(rt.sum() / nf.sum()) if nf.sum() > 0 else None}
    nt = _num(df["n_new_tokens"]).dropna()
    if len(nt):
        gen_rt = rt[nt.index]
        out.update({"mean_new_tokens": float(nt.mean()), "max_new_tokens_seen": int(nt.max()),
                    "s_per_new_token": float(gen_rt.sum() / nt.sum()) if nt.sum() > 0 else None,
                    "n_stopped_on_eos": int((df.loc[nt.index, "stopped_on_eos"].astype(str) == "1").sum())})
    return out


def greedy_summary(df: pd.DataFrame) -> dict[str, Any]:
    """H5 check over the rows that carry a greedy_text (repr() of the generation)."""
    g = df[df["greedy_text"].astype(str) != ""] if not df.empty else df
    texts = [ast.literal_eval(t) for t in g["greedy_text"]] if not g.empty else []
    preds = [str(p) for p in g["pred_answer"]] if not g.empty else []
    n_agree, n, passed = greedy_agreement(preds, texts)
    disagreements = [{"split": str(r.split), "question_id": str(r.question_id), "greedy_text": t,
                      "pred_answer": str(r.pred_answer)}
                     for r, t in zip(g.itertuples(index=False), texts, strict=True)
                     if first_word(t) != str(r.pred_answer).strip().lower()]
    return {"n": n, "agree": n_agree, "passed": bool(passed), "rule": f">= {GREEDY_MIN_AGREE}/{GREEDY_OF} agree",
            "n_items_checked_per_benchmark": N_GREEDY_CHECK, "disagreements": disagreements}


def method_row_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Yes ratio, plausibility / fallback counts and rows where the method did not apply."""
    if df.empty:
        return {"n_rows": 0}
    out: dict[str, Any] = {"n_rows": len(df),
                           "n_method_not_applied": int((df["method_applied"].astype(str) == "0").sum())}
    yn = df[df["kind"] == YESNO]
    if len(yn):
        out.update({"yes_ratio": float((yn["pred_answer"] == "yes").mean()),
                    "n_yes_implausible": int((yn["yes_plausible"].astype(str) == "0").sum()),
                    "n_no_implausible": int((yn["no_plausible"].astype(str) == "0").sum()),
                    "n_two_way_fallback": int((yn["two_way_fallback"].astype(str) == "1").sum())})
    return out


# --------------------------------------------------------------------------- scoring (vlmhall.bench_metrics)

@dataclass
class ScoringResources:
    """Scorer inputs; None = load the official files / NLP on first use (tests inject stand-ins)."""

    cache: str | Path | None = None
    chair_vocab: Any = None  # bench_metrics.ChairVocab
    chair_lemmatize: Callable[[str], list[str]] | None = None
    chair_ground_truth: Callable[[list[int]], Mapping[int, set[str]]] | None = None
    amber_annotations: Sequence[Mapping[str, Any]] | None = None
    amber_resources: Any = None  # bench_metrics.AmberResources
    amber_nlp: Any = None  # bench_metrics.AmberNLPLike

    def chair(self, image_ids: list[int]) -> tuple[Mapping[int, set[str]], Any, Callable[[str], list[str]]]:
        vocab = self.chair_vocab if self.chair_vocab is not None else BM.read_chair_synonyms()
        lemmatize = self.chair_lemmatize if self.chair_lemmatize is not None else BM.chair_lemmas
        if self.chair_ground_truth is not None:
            gt = self.chair_ground_truth(image_ids)
        else:
            gt = BM.load_chair_ground_truth(image_ids, vocab, cache=self.cache, lemmatize=lemmatize)
        return gt, vocab, lemmatize

    def amber(self) -> tuple[Sequence[Mapping[str, Any]], Any, Any]:
        if self.amber_annotations is None or self.amber_resources is None:
            self.amber_annotations, self.amber_resources = BM.load_amber_scorer_data(self.cache)
        if self.amber_nlp is None:
            self.amber_nlp = BM.AmberNLP()
        return self.amber_annotations, self.amber_resources, self.amber_nlp


def scoring_frame(rows: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """The rows joined to their manifest rows on (split, question_id): every manifest column plus pred (the rows'
    pred_answer). Raises if a row has no manifest row."""
    m = manifest.drop(columns=[c for c in ("benchmark",) if c in manifest.columns])
    r = rows[["split", "question_id", "pred_answer"]].rename(columns={"pred_answer": "pred"})
    out = r.merge(m, on=["split", "question_id"], how="left", validate="one_to_one", indicator=True)
    missing = out["_merge"] != "both"
    if missing.any():
        raise ValueError(f"{int(missing.sum())} row(s) are not in the manifest, e.g. "
                         f"{out.loc[missing, ['split', 'question_id']].head(3).to_dict('records')}")
    return out.drop(columns="_merge")


def complete_mme_images(frame: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """MME rows of images whose every manifest question has a row (acc+ is per image); and the rows left out."""
    want = manifest.groupby(["split", "image_id"]).size()
    got = frame.groupby(["split", "image_id"]).size()
    ok = {k for k, n in got.items() if want.get(k) == n}
    keep = [(s, i) in ok for s, i in zip(frame["split"], frame["image_id"], strict=True)]
    kept = frame[pd.Series(keep, index=frame.index, dtype=bool)].reset_index(drop=True)
    return kept, int(len(frame) - len(kept))


def score_benchmark(spec: BenchSpec, rows: pd.DataFrame, manifest: pd.DataFrame,
                    resources: ScoringResources) -> dict[str, Any]:
    """bench_metrics scores of one benchmark's rows (one method), plus what was scored."""
    frame = scoring_frame(rows, manifest)
    info: dict[str, Any] = {"benchmark": spec.name, "scorer": spec.scorer, "scorer_source": BM.SCORER_SOURCES[
        spec.scorer], "n_rows": int(len(frame))}
    if spec.name == "mme_perception":
        kept, dropped = complete_mme_images(frame, manifest)
        info.update({"n_rows_scored": int(len(kept)), "n_rows_left_out_incomplete_image": dropped,
                     "note": "acc+ needs both questions of an image; images with a question missing from the rows "
                             "(e.g. a --limit run) are left out"})
        info["scores"] = BM.mme_scores(kept) if len(kept) else None
    elif spec.name == "hallusionbench":
        info["scores"] = BM.hallusionbench_scores(frame)
    elif spec.name == "amber_disc":
        info["scores"] = BM.amber_disc_scores(frame)
    elif spec.name == "amber_gen":
        annotations, res, nlp = resources.amber()
        info["scores"] = BM.amber_gen_scores(frame, annotations, res, nlp)
    elif spec.name == "chair_500":
        ids = [coco.coco_id_of(q) for q in frame["question_id"]]
        gt, vocab, lemmatize = resources.chair(ids)
        info["scores"] = BM.chair_scores(frame, gt, vocab, lemmatize)
    elif spec.name == "vqav2_1000":
        info["scoring_options"] = {"normalize_unanimous": True}
        info["scores"] = BM.vqa_scores(frame, normalize_unanimous=True)
    else:
        raise ValueError(f"unknown benchmark {spec.name!r}")
    return info


def headline(spec: BenchSpec, scored: Mapping[str, Any]) -> dict[str, Any]:
    """The main numbers of a score dict, for the log line."""
    s = scored.get("scores") or {}
    if spec.name == "mme_perception":
        return {"perception_total": s.get("perception_total"), "n_subtasks": s.get("n_subtasks")} if s else {}
    if spec.name == "hallusionbench":
        return {k: s.get(k) for k in ("all_accuracy", "pair_accuracy", "figure_accuracy")}
    if spec.name == "amber_disc":
        o = s.get("overall", {})
        return {"accuracy": o.get("accuracy"), "f1": o.get("f1")}
    if spec.name == "amber_gen":
        return {k: s.get(k) for k in ("chair", "cover", "hal", "cog")}
    if spec.name == "chair_500":
        return {k: s.get(k) for k in ("chair_s", "chair_i", "recall")}
    return {"accuracy": s.get("accuracy")}
