"""vlmhall.bench and scripts/run_bench.py offline: benchmark specs and prompts, the chat-input builder, row format,
summaries, scoring through vlmhall.bench_metrics with stand-in NLP, and end-to-end runs of all six benchmarks
(greedy, VCD, PAI) on fixture manifests with a tiny random LLaVA (tests.test_attention) behind a fake processor.

No downloads, no network, no GPU: MME / HallusionBench are in-memory fixture datasets, the AMBER and COCO images are
tiny files in tmp_path, the generation caps are shortened by monkeypatching vlmhall.bench.BENCHMARKS.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import subprocess
import sys
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from tests.fixtures.bench.fake_hf import make_fake_hallusionbench, make_fake_mme
from tests.test_attention import IMG_ID, N_LAYERS, _build
from tests.test_decoding import BIAS, NO_ID, YES_ID, TinyTokenizer
from vlmhall import bench as B
from vlmhall import bench_metrics as BM
from vlmhall import manifests as M
from vlmhall import models
from vlmhall.data import amber, coco, hallusionbench, mme, read_json, vqav2
from vlmhall.device import DTYPES
from vlmhall.io import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_bench.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bench"
SHORT_CAPS = {"amber_gen": 4, "chair_500": 3, "vqav2_1000": 2}
N_ROWS = {"mme_perception": 12, "hallusionbench": 12, "amber_disc": 9, "amber_gen": 2, "chair_500": 3,
          "vqav2_1000": 4}


@pytest.fixture(scope="module")
def rb() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_bench", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(autouse=True)
def short_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, cap in SHORT_CAPS.items():
        monkeypatch.setitem(B.BENCHMARKS, name, dataclasses.replace(B.BENCHMARKS[name], max_new_tokens=cap))


# --------------------------------------------------------------------------- fixtures: manifests, data, bundle

def solid_image(path: Path, colour: tuple[int, int, int], size: tuple[int, int] = (12, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path, format="PNG")


@dataclass
class Bench:
    manifest_dir: Path
    sources: B.Sources
    manifests: dict[str, pd.DataFrame]


@pytest.fixture(scope="module")
def fake_mme() -> Any:
    return make_fake_mme(n_images=2)


@pytest.fixture(scope="module")
def fake_hb() -> dict[str, Any]:
    return {s: make_fake_hallusionbench(s) for s in hallusionbench.HF_SPLITS}


@pytest.fixture()
def bench(tmp_path: Path, fake_mme: Any, fake_hb: dict[str, Any]) -> Bench:
    """The six manifests built from the bench fixtures by the real builders, plus the images they need."""
    mans: dict[str, pd.DataFrame] = {}
    mans["mme_perception"] = mme.build_manifest(mme.source_table(fake_mme))
    mans["hallusionbench"] = hallusionbench.build_manifest(
        {s: hallusionbench.source_table(ds, s) for s, ds in fake_hb.items()})
    src = amber.read_sources({f: FIXTURES / "amber" / f for f in amber.SOURCE_FILES})
    mans["amber_disc"] = amber.build_disc(src["annotations"], src["dimensions"])
    mans["amber_gen"] = amber.build_gen(src["annotations"], src["generative"])
    images = coco.val2014_images(read_json(FIXTURES / "coco" / "captions_val2014.json"))
    mans["chair_500"] = coco.build_chair(images, set(), n=3, seed=0)
    vsrc = vqav2.source_table(read_json(FIXTURES / "vqav2" / "questions.json"),
                              read_json(FIXTURES / "vqav2" / "annotations.json"))
    mans["vqav2_1000"] = vqav2.build_vqav2(vsrc, set(), n=4, seed=0)
    columns = {"mme_perception": mme.COLUMNS, "hallusionbench": hallusionbench.COLUMNS, "amber_disc": amber.COLUMNS,
               "amber_gen": amber.COLUMNS, "chair_500": coco.COLUMNS, "vqav2_1000": vqav2.COLUMNS}
    mdir = tmp_path / "manifests"
    for name, df in mans.items():
        M.write_bytes_atomic(mdir / f"{name}.csv", M.manifest_csv_bytes(df, columns[name]))
    cache = tmp_path / "data_cache"
    amber_images = tmp_path / "amber_images"
    for n in (1, 2):
        solid_image(amber_images / f"AMBER_{n}.jpg", (10 * n, 20 * n, 30 * n))
    for i, f in enumerate(sorted(set(mans["chair_500"]["file_name"]) | set(mans["vqav2_1000"]["file_name"]))):
        solid_image(coco.image_path(f, cache), (i * 9 % 256, 50, 200))
    loaded = {n: M.load_manifest(mdir / f"{n}.csv") for n in mans}
    return Bench(mdir, B.Sources(mme=fake_mme, hallusionbench=fake_hb, cache=cache, amber_images=amber_images,
                                 download=False), loaded)


class FakeProcessor:
    """A chat template and processor for the tiny LLaVA: words hashed to ids 10..49, the image placeholder expanded
    to 4 image tokens, the (letterboxed) image resized to the tiny vision tower's 28 px."""

    def apply_chat_template(self, messages: list[dict[str, Any]], tokenize: bool = False,
                            add_generation_prompt: bool = True) -> str:
        content = messages[0]["content"]
        image = any(c["type"] == "image" for c in content)
        text = next(c["text"] for c in content if c["type"] == "text")
        return f"USER: {'<image> ' if image else ''}{text} ASSISTANT:"

    def __call__(self, text: list[str], images: list[Any] | None = None, return_tensors: str = "pt",
                 **kwargs: Any) -> dict[str, torch.Tensor]:
        ids = [1]
        for w in text[0].split():
            ids += [IMG_ID] * 4 if w == "<image>" else [10 + zlib.crc32(w.encode("utf-8")) % 40]
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            arr = np.asarray(images[0].convert("RGB").resize((28, 28)), dtype=np.float32) / 255.0
            out["pixel_values"] = (torch.from_numpy(arr).permute(2, 0, 1)[None] - 0.5) / 0.5
        return out


@dataclass
class State:
    loads: list[str] = field(default_factory=list)
    nan_fp16_questions: set[str] = field(default_factory=set)  # NaN logits in float16 for these questions


class BenchBundle:
    """ModelBundle stand-in: the tiny LLaVA behind FakeProcessor; build_inputs is chat_inputs with the project
    prompt (as ModelBundle.build_inputs); the yes / no logits get +BIAS so they lead, as in a real yes/no prompt."""

    def __init__(self, model: nn.Module, dtype: str, state: State) -> None:
        self.name, self.model_id, self.dtype = "llava", models.MODEL_IDS["llava"], dtype
        self.model, self.processor, self.tokenizer = model, FakeProcessor(), TinyTokenizer()
        self.device, self.torch_dtype = torch.device("cpu"), DTYPES[dtype]
        self.image_side, self.pad_fill, self.n_layers = 336, (122, 116, 104), N_LAYERS
        self.image_mode, self.image_kwargs, self.prompt_suffix = "letterbox", {}, models.PROMPT_SUFFIX
        self.yes_ids, self.no_ids, self.image_token_id = [YES_ID], [NO_ID], IMG_ID
        self.token_report = {"yes_ids_used": [YES_ID], "no_ids_used": [NO_ID]}
        self.expected_visual_tokens = 4
        self.state = state

    def build_inputs(self, question: str, image: Any) -> models.ModelInputs:
        return B.chat_inputs(self, models.prompt_text(question, self.prompt_suffix), image)

    def next_token_logits(self, inputs: models.ModelInputs) -> torch.Tensor:
        if self.dtype == "float16" and any(q in inputs.prompt for q in self.state.nan_fp16_questions):
            return torch.full((64,), float("nan"))
        with torch.inference_mode():
            pv = inputs.tensors.get("pixel_values")
            tensors = dict(inputs.tensors)
            if isinstance(pv, torch.Tensor):
                tensors["pixel_values"] = pv.float()
            out = self.model(**tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float().clone()
            out[YES_ID] += BIAS
            out[NO_ID] += BIAS
        return out

    def greedy_generate(self, inputs: models.ModelInputs, max_new_tokens: int = 3) -> tuple[list[int], str]:
        tok = int(self.next_token_logits(inputs).argmax())
        return [tok], self.tokenizer.decode([tok], skip_special_tokens=True)

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "dtype": self.dtype, "n_layers": self.n_layers,
                "image_side": self.image_side, "pad_fill": list(self.pad_fill), "image_mode": self.image_mode,
                "token_ids": self.token_report}

    def unload(self) -> None:
        pass


@pytest.fixture(scope="module")
def tiny() -> nn.Module:
    return _build("llava").model


def make_loader(tiny: nn.Module, state: State) -> Any:
    def loader(name: str, device: str, dtype: str, image_mode: str = "letterbox") -> BenchBundle:
        assert image_mode == "letterbox"
        state.loads.append(dtype)
        return BenchBundle(tiny, dtype, state)

    return loader


def stand_in_scoring() -> B.ScoringResources:
    """CHAIR: the real synonym list, whitespace "lemmas", every image's ground truth {dog}; AMBER: the fixture
    annotations, an association over their objects, word-equality similarity."""
    annotations = read_json(FIXTURES / "amber" / "data" / "annotations.json")
    objects = sorted({o for a in annotations if a["type"] == "generative" for o in a["truth"] + a["hallu"]})

    class WordNLP:
        def nouns(self, text: str) -> list[str]:
            return text.split()

        def similarity(self, a: str, b: str) -> float:
            return 1.0 if a == b else 0.0

    return B.ScoringResources(
        chair_vocab=BM.read_chair_synonyms(), chair_lemmatize=lambda c: c.lower().split(),
        chair_ground_truth=lambda ids: {int(i): {"dog"} for i in ids}, amber_annotations=annotations,
        amber_resources=BM.AmberResources(association={o: [] for o in objects}, safe_words=[]),
        amber_nlp=WordNLP())


def run_cli(rb: ModuleType, bench: Bench, tiny: nn.Module, state: State, out: Path, *extra: str,
            benchmark: str = "all", scoring: B.ScoringResources | None = None) -> int:
    argv = ["--model", "llava", "--benchmark", benchmark, "--out", str(out), "--device", "cpu", "--dtype", "float16",
            "--fallback-dtype", "float32", *extra]
    return rb.main(argv, loader=make_loader(tiny, state), sources=bench.sources, manifest_dir=bench.manifest_dir,
                   scoring=scoring if scoring is not None else stand_in_scoring())


def read_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def read_json_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- pure logic

def test_benchmarks_prompts_and_caps() -> None:
    assert B.parse_benchmarks("all") == ["mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500",
                                         "vqav2_1000"]
    assert B.parse_benchmarks("chair_500, mme_perception") == ["chair_500", "mme_perception"]
    for bad in ("", "pope", "mme_perception,mme_perception", "all,chair_500"):
        with pytest.raises(ValueError):
            B.parse_benchmarks(bad)
    kinds = {n: s.kind for n, s in B.BENCHMARKS.items()}
    assert kinds == {"mme_perception": "yesno", "hallusionbench": "yesno", "amber_disc": "yesno",
                     "amber_gen": "generative", "chair_500": "generative", "vqav2_1000": "generative"}
    q = "What is on the table?"
    assert B.user_text(B.BENCHMARKS["vqav2_1000"], q) == q + "\nAnswer the question using a single word or phrase."
    assert B.user_text(B.BENCHMARKS["chair_500"], coco.PAI_CHAIR_PROMPT) == coco.PAI_CHAIR_PROMPT
    assert B.user_text(B.BENCHMARKS["amber_gen"], "Describe this image.") == "Describe this image."
    assert B.user_text(B.BENCHMARKS["mme_perception"], q) == models.prompt_text(q)
    real = B.BENCHMARKS  # the autouse fixture shortens the caps of a copy; the published ones are in the sources
    assert "max_new_tokens 2048" in real["amber_gen"].max_new_tokens_source
    assert "max_new_tokens 16" in real["vqav2_1000"].max_new_tokens_source
    assert "64" in real["chair_500"].max_new_tokens_source
    assert {s.scorer for s in real.values()} == set(BM.SCORER_SOURCES)
    assert B.output_dir_name("chair_500") == "chair_500" and B.output_dir_name("chair_500", "vcd") == "chair_500_vcd"
    assert B.generation_settings(real["mme_perception"], "greedy") is None
    assert B.generation_settings(real["chair_500"], "vcd")["pick"].startswith("sample")


def test_published_caps_unpatched() -> None:
    spec = importlib.util.spec_from_file_location("bench_fresh", PROJECT_ROOT / "vlmhall" / "bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        assert {n: s.max_new_tokens for n, s in mod.BENCHMARKS.items() if s.kind == "generative"} == {
            "amber_gen": 2048, "chair_500": 64, "vqav2_1000": 16}
    finally:
        sys.modules.pop(spec.name, None)


def test_chat_inputs_mirrors_build_inputs(tiny: nn.Module) -> None:
    bundle = BenchBundle(tiny, "float32", State())
    img = Image.new("RGB", (40, 20), (1, 2, 3))
    a = bundle.build_inputs("Is there a dog?", img)
    b = B.chat_inputs(bundle, "Is there a dog?\n" + models.PROMPT_SUFFIX, img)
    assert a.prompt == b.prompt and a.image_token_positions == b.image_token_positions == [2, 3, 4, 5]
    assert all(torch.equal(a.tensors[k], b.tensors[k]) for k in a.tensors)
    t = B.chat_inputs(bundle, "Describe.", None)
    assert t.n_visual_tokens == 0 and "pixel_values" not in t.tensors
    bundle.expected_visual_tokens = 5
    with pytest.raises(RuntimeError, match="image tokens"):
        B.chat_inputs(bundle, "x", img)
    bundle.image_mode = "native"
    with pytest.raises(ValueError, match="letterbox"):
        B.chat_inputs(bundle, "x", img)


def test_cut_at_eos_and_finite_watch() -> None:
    assert B.cut_at_eos([5, 6, 2, 7], [2]) == ([5, 6, 2], True)
    assert B.cut_at_eos([5, 6], [2, 9]) == ([5, 6], False)
    w = B.FiniteWatch()
    s = torch.zeros(1, 4)
    assert w(torch.zeros(1, 1), s) is s and not w.nonfinite
    w(torch.zeros(1, 1), torch.tensor([[0.0, float("nan"), 0.0, 0.0]]))
    assert w.nonfinite and w.steps == 2


def _row(kind: str, **kw: Any) -> dict[str, str]:
    base = {c: "" for c in B.ROW_COLUMNS}
    base.update({"benchmark": "mme", "split": "existence", "question_id": "q1", "method": "greedy", "kind": kind,
                 "runtime_s": "0.5", "n_forwards": "1"})
    base.update({k: str(v) for k, v in kw.items()})
    return base


def test_row_ok_plan_todo_and_selection() -> None:
    assert B.row_ok(_row("yesno", p_yes="0.7"))
    assert not B.row_ok(_row("yesno", p_yes="nan")) and not B.row_ok(_row("yesno"))
    assert B.row_ok(_row("generative", n_new_tokens="3", stopped_on_eos="1"))
    for bad in ({"n_new_tokens": "0", "stopped_on_eos": "1"}, {"n_new_tokens": "2", "stopped_on_eos": ""},
                {"n_new_tokens": "", "stopped_on_eos": "0"}):
        assert not B.row_ok(_row("generative", **bad))
    assert not B.row_ok(_row("other", p_yes="0.5"))
    sel = pd.DataFrame({"benchmark": ["mme"] * 3, "split": ["existence", "existence", "count"],
                        "question_id": ["a", "b", "a"]})
    done = {("mme", "existence", "a", "greedy"), ("mme", "count", "a", "vcd")}
    assert B.plan_todo(sel, "greedy", done) == [1, 2]
    assert B.plan_todo(sel, "vcd", done) == [0, 1]
    df = pd.DataFrame([_row("yesno", question_id="a", p_yes="0.1"), _row("yesno", question_id="z", p_yes="0.1"),
                       _row("yesno", question_id="b", method="pai", p_yes="0.1")])
    assert B.rows_for_selection(df, sel, "greedy")["question_id"].tolist() == ["a"]
    assert B.select_rows(sel, 2)["question_id"].tolist() == ["a", "b"] and len(B.select_rows(sel, None)) == 3


def test_latency_greedy_and_method_summaries() -> None:
    df = pd.DataFrame([
        _row("yesno", p_yes="0.9", pred_answer="yes", greedy_text=repr("Yes."), runtime_s="0.2", n_forwards="2",
             method_applied="1", yes_plausible="1", no_plausible="0", two_way_fallback="0"),
        _row("yesno", question_id="q2", p_yes="0.1", pred_answer="no", greedy_text=repr("Yes"), runtime_s="0.4",
             n_forwards="2", method_applied="0"),
        _row("generative", question_id="q3", n_new_tokens="4", stopped_on_eos="1", runtime_s="1.0", n_forwards="4",
             method_applied="1"),
    ])
    lat = B.latency_summary(df)
    assert lat["n_rows"] == 3 and math.isclose(lat["mean_s_per_sample"], 1.6 / 3)
    assert math.isclose(lat["s_per_forward"], 1.6 / 8) and lat["mean_new_tokens"] == 4.0
    assert math.isclose(lat["s_per_new_token"], 0.25) and lat["n_stopped_on_eos"] == 1
    g = B.greedy_summary(df)
    assert (g["n"], g["agree"], g["passed"]) == (2, 1, False)
    assert g["disagreements"] == [{"split": "existence", "question_id": "q2", "greedy_text": "Yes",
                                   "pred_answer": "no"}]
    s = B.method_row_summary(df)
    assert s["n_method_not_applied"] == 1 and s["yes_ratio"] == 0.5 and s["n_no_implausible"] == 1
    assert B.latency_summary(df.iloc[:0]) == {"n_rows": 0}


def test_scoring_frame_mme_pairs_and_all_scorers(bench: Bench) -> None:
    res = stand_in_scoring()
    for name, man in bench.manifests.items():
        spec = B.BENCHMARKS[name]
        pred = "yes" if spec.kind == "yesno" else "a dog on a table"
        rows = pd.DataFrame({"split": man["split"], "question_id": man["question_id"], "pred_answer": pred})
        scored = B.score_benchmark(spec, rows, man, res)
        assert scored["n_rows"] == len(man) and scored["scores"] is not None, name
        assert B.headline(spec, scored), name
    mme_man = bench.manifests["mme_perception"]
    rows = pd.DataFrame({"split": mme_man["split"], "question_id": mme_man["question_id"],
                         "pred_answer": mme_man["answer"]}).head(3)  # the second image has one question only
    scored = B.score_benchmark(B.BENCHMARKS["mme_perception"], rows, mme_man, res)
    assert scored["n_rows_left_out_incomplete_image"] == 1 and scored["n_rows_scored"] == 2
    assert scored["scores"]["perception_total"] == 200.0  # existence: acc 1, acc+ 1 on the complete image
    vqa = bench.manifests["vqav2_1000"]
    want = BM.vqa_scores(vqa.assign(pred=vqa["answer"]), normalize_unanimous=True)["accuracy"]
    got = B.score_benchmark(B.BENCHMARKS["vqav2_1000"], vqa.assign(pred_answer=vqa["answer"]), vqa, res)
    assert got["scores"]["accuracy"] == want and got["scoring_options"] == {"normalize_unanimous": True}
    with pytest.raises(ValueError, match="not in the manifest"):
        B.scoring_frame(pd.DataFrame({"split": ["x"], "question_id": ["y"], "pred_answer": ["yes"]}), vqa)


# --------------------------------------------------------------------------- end to end

def test_end_to_end_greedy_all_six_resume_meta_and_scores(rb: ModuleType, bench: Bench, tiny: nn.Module,
                                                          tmp_path: Path) -> None:
    out = tmp_path / "bench_out"
    state = State()
    assert run_cli(rb, bench, tiny, state, out) == 0
    assert state.loads == ["float16"]  # one model load for all six benchmarks
    for name, n in N_ROWS.items():
        spec = B.BENCHMARKS[name]
        d = out / name
        rows = read_rows(d / "rows.csv")
        man = bench.manifests[name]
        assert list(rows.columns) == list(B.ROW_COLUMNS) and len(rows) == n == len(man), name
        assert rows[["split", "question_id"]].values.tolist() == man[["split", "question_id"]].values.tolist()
        assert set(rows["method"]) == {"greedy"} and set(rows["kind"]) == {spec.kind}
        assert set(rows["method_applied"]) == {"1"}
        assert pd.to_numeric(rows["runtime_s"]).gt(0).all() and pd.to_numeric(rows["n_forwards"]).ge(1).all()
        meta = read_json_file(d / "rows.meta.json")
        assert meta["manifest"]["sha256"] == sha256_file(bench.manifest_dir / f"{name}.csv")
        assert {"git_commit", "git_dirty", "git_dirty_paths", "env", "command"} <= set(meta)
        assert meta["benchmark"] == name and meta["method"] == "greedy" and meta["counts"]["complete"] is True
        assert meta["latency"]["n_rows"] == n and meta["dtype"] == "float16" and meta["fallbacks"] == []
        assert meta["benchmark_spec"]["prompt_source"] and len(meta["runs"]) == 1
        assert (d / "rows.log").stat().st_size > 0
        scores = read_json_file(d / "scores.json")
        assert scores["rows"]["sha256"] == sha256_file(d / "rows.csv") and scores["rows"]["complete"] is True
        assert scores["scores"] is not None and scores["manifest"]["name"] == name
        if spec.kind == "yesno":
            assert set(rows["pred_answer"]) <= {"yes", "no"} and pd.to_numeric(rows["p_yes"]).between(0, 1).all()
            assert meta["greedy_check"]["passed"] is True and meta["greedy_check"]["n"] == min(n, 10)
            assert (rows["greedy_text"] != "").sum() == min(n, 10) and meta["generation"] is None
        else:
            assert (rows["p_yes"] == "").all() and (rows["greedy_text"] == "").all()
            assert pd.to_numeric(rows["n_new_tokens"]).between(1, SHORT_CAPS[name]).all()
            assert set(rows["max_new_tokens"]) == {str(SHORT_CAPS[name])}
            assert meta["greedy_check"] is None and meta["generation"]["max_new_tokens"] == SHORT_CAPS[name]
    hb = read_rows(out / "hallusionbench" / "rows.csv")
    text_only = hb["split"] == "non_image"
    assert (hb.loc[text_only, "n_visual_tokens"] == "0").all() and (hb.loc[~text_only, "n_visual_tokens"] == "4").all()
    vqa = read_rows(out / "vqav2_1000" / "rows.csv")
    assert all(p.endswith("Answer the question using a single word or phrase. ASSISTANT:")
               for p in vqa["prompt_template"])
    chair = read_rows(out / "chair_500" / "rows.csv")
    assert set(chair["prompt_template"]) == {f"USER: <image> {coco.PAI_CHAIR_PROMPT} ASSISTANT:"}

    # resume: nothing left to score -> no model load; the rows stay as they were and the meta lists two segments
    before = {n: (out / n / "rows.csv").read_bytes() for n in N_ROWS}
    assert run_cli(rb, bench, tiny, state, out) == 0
    assert state.loads == ["float16"]
    assert all((out / n / "rows.csv").read_bytes() == before[n] for n in N_ROWS)
    meta = read_json_file(out / "mme_perception" / "rows.meta.json")
    assert len(meta["runs"]) == 2 and meta["model_info_source"] == "previous meta"
    assert meta["counts"]["n_todo_this_run"] == 0

    # a torn last row is dropped and only that item is scored again
    path = out / "amber_disc" / "rows.csv"
    data = path.read_bytes()
    path.write_bytes(data[: data.rstrip(b"\n").rfind(b"\n") + 1] + b"amber,relation,11,greedy,AMB")
    assert run_cli(rb, bench, tiny, state, out, benchmark="amber_disc") == 0
    assert state.loads == ["float16", "float16"]
    again = read_rows(path)
    assert len(again) == N_ROWS["amber_disc"] and again["question_id"].tolist()[-1] == "11"
    assert read_json_file(path.with_name("rows.meta.json"))["counts"]["n_scored_this_run"] == 1

    # --score-only rescoring the same rows gives the same scores, without a model
    first = read_json_file(out / "chair_500" / "scores.json")["scores"]
    assert run_cli(rb, bench, tiny, state, out, "--score-only", benchmark="chair_500") == 0
    assert state.loads == ["float16", "float16"]
    assert read_json_file(out / "chair_500" / "scores.json")["scores"] == first


def test_limit_selects_the_first_rows_and_scores_partial_mme(rb: ModuleType, bench: Bench, tiny: nn.Module,
                                                             tmp_path: Path) -> None:
    out = tmp_path / "lim"
    assert run_cli(rb, bench, tiny, State(), out, "--limit", "3") == 0
    for name in N_ROWS:
        rows = read_rows(out / name / "rows.csv")
        n = min(3, N_ROWS[name])
        assert rows["question_id"].tolist() == bench.manifests[name]["question_id"].head(n).tolist(), name
        assert read_json_file(out / name / "rows.meta.json")["limit"] == 3
    sc = read_json_file(out / "mme_perception" / "scores.json")
    assert sc["n_rows_left_out_incomplete_image"] == 1 and sc["rows"]["n_rows_scored"] == 3


def test_methods_vcd_and_pai(rb: ModuleType, bench: Bench, tiny: nn.Module, tmp_path: Path) -> None:
    out = tmp_path / "methods"
    names = "hallusionbench,mme_perception,chair_500"
    for method in ("vcd", "pai"):
        state = State()
        assert run_cli(rb, bench, tiny, state, out, "--method", method, "--dtype", "float32", benchmark=names) == 0
        hb = read_rows(out / f"hallusionbench_{method}" / "rows.csv")
        assert set(hb["method"]) == {method} and len(hb) == N_ROWS["hallusionbench"]
        text_only = hb["split"] == "non_image"
        assert (hb.loc[text_only, "method_applied"] == "0").all()
        assert (hb.loc[~text_only, "method_applied"] == "1").all()
        assert (hb.loc[text_only, "yes_plausible"] == "").all()
        assert set(hb.loc[~text_only, "yes_plausible"]) <= {"0", "1"}
        assert (pd.to_numeric(hb.loc[~text_only, "n_forwards"]) == 2).all()  # two streams at the first token
        meta = read_json_file(out / f"hallusionbench_{method}" / "rows.meta.json")
        assert meta["method"] == method and meta["method_settings"]["method"] == method
        assert meta["method_summary"]["n_method_not_applied"] == int(text_only.sum())
        assert meta["greedy_check"]["passed"] is True and meta["method_params"]["matches_published"] in (True, False)
        chair = read_rows(out / f"chair_500_{method}" / "rows.csv")
        assert set(chair["method_applied"]) == {"1"} and pd.to_numeric(chair["n_new_tokens"]).le(3).all()
        n_tok = pd.to_numeric(chair["n_new_tokens"])
        assert (pd.to_numeric(chair["n_forwards"]) == 2 * n_tok).all()  # cache-free: two streams per token
        cmeta = read_json_file(out / f"chair_500_{method}" / "rows.meta.json")
        assert cmeta["generation"]["pick"].startswith("sample" if method == "vcd" else "argmax")
        assert (out / f"chair_500_{method}" / "scores.json").exists()
    assert not (out / "hallusionbench" / "rows.csv").exists()  # greedy rows live in their own folder
    # VCD is seeded per item: a second run into a new folder gives the same answers and scores
    again = tmp_path / "methods_again"
    assert run_cli(rb, bench, tiny, State(), again, "--method", "vcd", "--dtype", "float32", benchmark=names) == 0
    for name in ("hallusionbench_vcd", "chair_500_vcd"):
        a, b = read_rows(out / name / "rows.csv"), read_rows(again / name / "rows.csv")
        cols = ["question_id", "pred_answer", "p_yes", "yes_logit", "no_logit", "n_new_tokens"]
        assert a[cols].equals(b[cols]), name
    # a different setting refuses to resume into the same folder
    assert run_cli(rb, bench, tiny, State(), out, "--method", "vcd", "--vcd-alpha", "0.5", "--dtype", "float32",
                   benchmark="hallusionbench") == 1


def test_per_item_fp16_fallback(rb: ModuleType, bench: Bench, tiny: nn.Module, tmp_path: Path) -> None:
    man = bench.manifests["mme_perception"]
    bad_q = man.loc[3, "question"]
    state = State(nan_fp16_questions={bad_q})
    out = tmp_path / "fb"
    assert run_cli(rb, bench, tiny, state, out, benchmark="mme_perception") == 0
    assert state.loads == ["float16", "float32", "float16"]  # that item only, then back to the primary dtype
    rows = read_rows(out / "mme_perception" / "rows.csv")
    assert rows.loc[rows["question"] == bad_q, "dtype"].tolist() == ["float32"]
    assert set(rows.loc[rows["question"] != bad_q, "dtype"]) == {"float16"}
    meta = read_json_file(out / "mme_perception" / "rows.meta.json")
    assert [f["question_id"] for f in meta["fallbacks"]] == [man.loc[3, "question_id"]]
    assert meta["dtypes_in_rows"] == ["float16", "float32"]


def test_cli_guards(rb: ModuleType, bench: Bench, tiny: nn.Module, tmp_path: Path,
                    capsys: pytest.CaptureFixture[str]) -> None:
    for bad in (["--benchmark", "pope"], ["--limit", "0"], ["--method", "dola"], ["--seed", "-1"],
                ["--no-score", "--score-only"]):
        with pytest.raises(SystemExit):
            rb.parse_args(["--model", "llava", *bad])
    args = rb.parse_args(["--model", "qwen"])
    assert (args.benchmark, args.method, args.limit, args.out) == ("all", "greedy", None, None)
    assert rb.bench_root(None, "qwen", tmp_path) == tmp_path / "results" / "qwen" / "bench"
    p = rb.bench_paths(tmp_path, "chair_500", "pai")
    assert p.rows == tmp_path / "chair_500_pai" / "rows.csv" and p.scores.name == "scores.json"
    (bench.manifest_dir / "vqav2_1000.csv").unlink()
    out = tmp_path / "guard"
    assert run_cli(rb, bench, tiny, State(), out, benchmark="vqav2_1000") == 1
    assert "not found" in capsys.readouterr().err and not out.exists()
    # rows of another model are refused
    d = out / "chair_500"
    assert run_cli(rb, bench, tiny, State(), out, benchmark="chair_500") == 0
    rows = read_rows(d / "rows.csv")
    rows.loc[0, "model"] = models.MODEL_IDS["qwen"]
    rows.to_csv(d / "rows.csv", index=False, lineterminator="\n")
    state = State()
    assert run_cli(rb, bench, tiny, state, out, benchmark="chair_500") == 1 and state.loads == []


def test_script_help_runs_standalone() -> None:
    res = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120,
                         cwd=PROJECT_ROOT)
    assert res.returncode == 0 and "--benchmark" in res.stdout and "--score-only" in res.stdout
