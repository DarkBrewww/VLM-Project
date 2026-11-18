"""D2 demo logic: one yes/no question about one image -> answer, reliance, detector score and method answers.

An item is a POPE question of pope_full_9000 (image from the POPE data cache) or any image + yes/no question
(``custom_record``). For each item the demo computes, with the same code paths as the frozen runs:

- answer and p_yes: H5 logit scoring of the original letterbox canvas (vlmhall.scoring: logsumexp over the
  single-token yes / no variants at the first assistant position, 2-way softmax, answer "yes" iff p_yes > 0.5), as
  scripts/run_pope.py scores condition original. Next to it, a greedy decoding of up to GREEDY_MAX_NEW_TOKENS tokens
  (the H5 agreement check: does the generated first word equal the logit answer?).
- reliance under the RQ1 counterfactuals (vlmhall.conditions; gray, blur_low, blur_high, shuffle4, random_image,
  no_image): per condition p_yes, the answer, flip (answer differs from original), KL(original || condition) in nats
  on the 2-way yes / no softmax and the logit-gap shift (vlmhall.rq1.reliance_metrics). Stochastic conditions use the
  per-item seeds of vlmhall.conditions.condition_rng, so a POPE item gets the exact image the RQ1 run showed.
- detector: the final RQ3 detector's FP score (label fp, population all, feature set DETECTOR_FEATURE_SET) from the
  answer pass alone. Feature-set choice: of the sets that need no extra forward pass (confidence, cheap, onepass),
  onepass needs an eager-attention + logit-lens pass (scripts/run_rq3_features.py); "cheap" (the 7 answer features
  of vlmhall.features) comes from the logits the demo already has.
- methods: greedy (plain logit scoring, the answer above), vcd and pai, each scored at the first answer position
  with the settings of the frozen RQ4 runs (vlmhall.decoding.vcd / .pai; VCD's diffusion noise from the per-item
  seed of vlmhall.decoding.item_generator), plus a greedy decoding under the method (H5).

Detector coefficients and scaling: detector_final_coefficients_* holds the standardized coefficients and
detector_final_shift_* the training mean / sd, both printed to 6 significant digits; the fitted StandardScaler
itself is not saved, and the rounded values can move a score by more than 1e-4. ``refit_final_detector`` therefore
refits the detector deterministically on CPU from the training inputs named in detector_final_<manifest>.meta.json
(their sha256 checked), with vlmhall.detector.fit_detector (same features, C grid, grouped CV and seed), and checks
the chosen C and every standardized coefficient against the saved files (to their printed precision); a mismatch
raises.

``stored_values`` / ``compare_stored`` read the frozen rows of a POPE item (results/<m>/rq1, results/<m>/rq4/{vcd,pai},
detector_final_predictions_*) so the demo can print how far its numbers are from them; a stored value is compared
only when the stored run's settings equal the demo's.

Everything model-facing works with any bundle-like object (vlmhall.models.ModelBundle or a tiny stand-in in tests).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from vlmhall import decoding
from vlmhall.conditions import ConditionContext, ImageProvider, RandomImagePool, get_condition, letterbox
from vlmhall.decoding import pai, vcd
from vlmhall.detector import fit_detector, standardized_coefficients
from vlmhall.features import COUNTERFACTUALS as FEATURE_COUNTERFACTUALS
from vlmhall.features import FEATURE_SETS, build_features, extra_passes, h3a_split
from vlmhall.io import sha256_file
from vlmhall.manifests import POPE_SPLITS, make_item_key, normalize_answer, outcome_labels
from vlmhall.models import GREEDY_MAX_NEW_TOKENS
from vlmhall.rq1 import ORIGINAL, RQ1_CONDITIONS, reliance_metrics
from vlmhall.scoring import first_word, p_yes, predict, top_token, yes_no_logits, yes_no_mass

GREEDY = "greedy"  # plain logit scoring of the original canvas (run_pope's default --method)
METHODS: tuple[str, ...] = (GREEDY, "vcd", "pai")
ALL_METHODS = "all"
DEMO_CONDITIONS: tuple[str, ...] = RQ1_CONDITIONS  # original + the six RQ1 counterfactuals, SPEC R1.1 order
CUSTOM = "custom"  # benchmark and split of an item that is not a POPE question
POPE_MANIFEST = "pope_full_9000"
DETECTOR_LABEL = "fp"
DETECTOR_POPULATION = "all"
DETECTOR_FEATURE_SET = "cheap"
DETECTOR_TEST_SET = "pope_h3a_test"
REFIT_FEATURE_SETS: tuple[str, ...] = ("confidence", "cheap")  # zero-pass sets built from the RQ1 answer rows
COEF_RTOL, COEF_ATOL = 1e-5, 1e-6  # saved coefficients and C are printed with %.6g
DETECTOR_ROW_COLUMNS: tuple[str, ...] = ("split", "question_id", "image_id", "condition", "gt_answer", "pred_answer",
                                         "yes_logit", "no_logit", "yes_no_mass", "model")  # train_detector.ROW_COLUMNS
ROW_COLUMNS: tuple[str, ...] = (
    "benchmark", "split", "question_id", "image_id", "condition", "method", "question", "gt_answer", "pred_answer",
    "yes_logit", "no_logit", "p_yes", "yes_no_mass", "top_token", "n_visual_tokens", "n_forwards", "runtime_s",
    "greedy_text", "two_way_fallback", "dtype", "model",
)
KEY_COLUMNS: tuple[str, ...] = ("benchmark", "split", "question_id", "condition")
STORED_ROW_COLUMNS: tuple[str, ...] = ("split", "question_id", "condition", "p_yes", "pred_answer", "dtype")

Timer = Callable[[str], Any]  # TimingGate.measure-like: kind -> context manager


# --------------------------------------------------------------------------- arguments

def parse_pope_ref(ref: str) -> tuple[str, str]:
    """"adversarial:556" -> ("adversarial", "556"); ValueError for an unknown split or an empty question_id."""
    split, sep, qid = str(ref).strip().partition(":")
    split, qid = split.strip(), qid.strip()
    if not sep or not qid:
        raise ValueError(f"expected <split>:<question_id>, got {ref!r}")
    if split not in POPE_SPLITS:
        raise ValueError(f"unknown POPE split {split!r} in {ref!r}; choose from {list(POPE_SPLITS)}")
    return split, qid


def parse_methods(spec: str | Iterable[str]) -> list[str]:
    """Comma-separated (or an iterable of) method names in METHODS, or "all"; returned in METHODS order."""
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else spec)]
    if not names or any(not s for s in names):
        raise ValueError(f"empty method name in {spec!r}")
    if ALL_METHODS in names:
        if len(names) > 1:
            raise ValueError(f"'all' cannot be combined with other methods: {spec!r}")
        return list(METHODS)
    unknown = [s for s in names if s not in METHODS]
    if unknown:
        raise ValueError(f"unknown method(s) {unknown}; choose from {list(METHODS)} or 'all'")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate methods in {spec!r}")
    return [m for m in METHODS if m in names]


def demo_conditions(conditions: Sequence[str]) -> list[str]:
    """The conditions to score: original first (the reference), then the given counterfactuals in SPEC order."""
    unknown = [c for c in conditions if c not in DEMO_CONDITIONS]
    if unknown:
        raise ValueError(f"unknown condition(s) {unknown}; choose from {list(DEMO_CONDITIONS)}")
    return [c for c in DEMO_CONDITIONS if c == ORIGINAL or c in set(conditions)]


def method_settings(method: str, params: vcd.VCDParams | pai.PAIParams | None, seed: int) -> dict[str, Any] | None:
    """What a method row depends on, in the form scripts/run_pope.py stores as the meta's method_settings."""
    if params is None:
        return None
    out = {"method": method, **params.settings()}
    if method == "vcd":
        out["seed"] = int(seed)
    return out


# --------------------------------------------------------------------------- items

def custom_question_id(image: Image.Image, question: str) -> str:
    """A stable id for an (image, question) pair: sha256 of the RGB pixels, the size and the question (16 hex)."""
    rgb = image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.size[0]}x{rgb.size[1]}|".encode())
    h.update(rgb.tobytes())
    h.update(b"|" + str(question).strip().encode("utf-8"))
    return h.hexdigest()[:16]


def custom_record(image: Image.Image, question: str, image_name: str = "image") -> dict[str, Any]:
    """An H2-style record for any image + yes/no question (no ground truth: answer "")."""
    question = str(question).strip()
    if not question:
        raise ValueError("the question is empty")
    qid = custom_question_id(image, question)
    image_id = f"{CUSTOM}:{image_name}"
    return {"benchmark": CUSTOM, "split": CUSTOM, "question_id": qid, "image_id": image_id, "image": image,
            "question": question, "answer": "", "meta": {"item_key": make_item_key(image_id, question)}}


def select_pope_rows(manifest: pd.DataFrame, refs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """The manifest rows of the (split, question_id) refs, in the refs' order; KeyError naming missing refs."""
    if len(set(refs)) != len(refs):
        raise ValueError(f"repeated POPE items in {list(refs)}")
    keyed = manifest.assign(_k=list(zip(manifest["split"].astype(str), manifest["question_id"].astype(str),
                                        strict=True))).set_index("_k")
    missing = [f"{s}:{q}" for s, q in refs if (s, q) not in keyed.index]
    if missing:
        raise KeyError(f"not in the manifest: {missing}")
    return keyed.loc[list(refs)].reset_index(drop=True)


def image_provider(dataset: Any, pool_manifest: pd.DataFrame) -> ImageProvider:
    """image_id -> PIL image from the POPE dataset row with the smallest row_index showing it (as scripts/run_pope.py),
    checking that the dataset row shows that image."""
    rows: dict[str, int] = {}
    for img, idx in zip(pool_manifest["image_id"].astype(str), pool_manifest["row_index"], strict=True):
        if img not in rows or int(idx) < rows[img]:
            rows[img] = int(idx)

    def provide(image_id: str) -> Image.Image:
        if image_id not in rows:
            raise KeyError(f"image {image_id!r} is not in the random_image pool")
        src = dataset[rows[image_id]]
        if str(src["image_source"]) != image_id:
            raise ValueError(f"dataset row {rows[image_id]} shows {src['image_source']}, the pool says {image_id}; "
                             "wrong dataset revision?")
        return src["image"]

    return provide


def make_context(bundle: Any, seed: int = 0, provider: ImageProvider | None = None,
                 pool: RandomImagePool | None = None) -> ConditionContext:
    return ConditionContext(side=int(bundle.image_side), fill=tuple(bundle.pad_fill), seed=int(seed),
                            image_provider=provider, pool=pool)


def shown_image(record: Mapping[str, Any], condition: str, ctx: ConditionContext) -> Image.Image | None:
    """What the model is shown for `condition` (None: a text-only chat): the condition applied to the letterbox
    canvas, as scripts/run_pope.py show_image (letterbox mode)."""
    canvas = letterbox(record["image"], ctx.side, ctx.fill)
    return get_condition(condition)(canvas, record, ctx)


# --------------------------------------------------------------------------- scoring (model-facing)

def _row(record: Mapping[str, Any], bundle: Any, condition: str, method: str, yes_logit: float, no_logit: float,
         scores: torch.Tensor, inputs: Any, n_forwards: int, runtime_s: float, greedy_text: str | None,
         two_way_fallback: bool = False) -> dict[str, Any]:
    p = p_yes(yes_logit, no_logit)
    return {"benchmark": record["benchmark"], "split": record["split"], "question_id": record["question_id"],
            "image_id": record["image_id"], "condition": condition, "method": method,
            "question": record["question"], "gt_answer": normalize_answer(record["answer"]), "pred_answer": predict(p),
            "yes_logit": yes_logit, "no_logit": no_logit, "p_yes": p,
            "yes_no_mass": yes_no_mass(scores, bundle.yes_ids, bundle.no_ids),
            "top_token": top_token(scores, bundle.tokenizer)[1], "n_visual_tokens": inputs.n_visual_tokens,
            "n_forwards": n_forwards, "runtime_s": round(runtime_s, 5),
            "greedy_text": "" if greedy_text is None else repr(greedy_text),
            "two_way_fallback": int(two_way_fallback), "dtype": bundle.dtype, "model": bundle.model_id}


def score_condition(bundle: Any, record: Mapping[str, Any], condition: str, ctx: ConditionContext,
                    timer: Timer | None = None, greedy: bool = False) -> tuple[dict[str, Any] | None, bool]:
    """Plain logit scoring of one condition -> (row, finite). greedy: also decode greedily (H5). Non-finite logits
    give (None, False) so the caller can re-score the item in the fallback dtype."""
    shown = shown_image(record, condition, ctx)
    inputs = bundle.build_inputs(record["question"], shown)
    fwd = decoding.Forwarder(bundle, timer)
    logits = fwd(inputs, "text" if shown is None else "image")
    if fwd.nonfinite:
        return None, False
    y, n = yes_no_logits(logits, bundle.yes_ids, bundle.no_ids)
    text = bundle.greedy_generate(inputs)[1] if greedy else None
    return _row(record, bundle, condition, GREEDY, y, n, logits, inputs, fwd.n, fwd.seconds, text), True


def score_method(bundle: Any, record: Mapping[str, Any], method: str, params: vcd.VCDParams | pai.PAIParams,
                 seed: int, ctx: ConditionContext, timer: Timer | None = None,
                 greedy: bool = False) -> tuple[dict[str, Any] | None, bool]:
    """VCD or PAI on the original canvas, scored at the first answer position (as scripts/run_pope.py --method):
    yes / no from the method scores (vlmhall.decoding.masked_yes_no). greedy: also decode greedily under the method.
    -> (row, finite); non-finite logits give (None, False)."""
    if method not in ("vcd", "pai"):
        raise ValueError(f"score_method takes vcd or pai, not {method!r}")
    inputs = bundle.build_inputs(record["question"], shown_image(record, ORIGINAL, ctx))
    fwd = decoding.Forwarder(bundle, timer)
    if method == "vcd":
        noise = decoding.item_generator(seed, record, "vcd", "noise")
        step: Any = vcd.first_token(bundle, inputs, params, noise, fwd)
        unmasked = step.diffs
    else:
        uncond = bundle.build_inputs(record["question"], None) if params.use_cfg else None
        step = pai.first_token(bundle, inputs, uncond, params, fwd)
        unmasked = step.unmasked
    if fwd.nonfinite:
        return None, False
    yn = decoding.masked_yes_no(step.scores, unmasked, bundle.yes_ids, bundle.no_ids)
    text = None
    if greedy:
        g = decoding.Forwarder(bundle, timer)
        module = vcd if method == "vcd" else pai
        res = module.generate(bundle, step, params, decoding.argmax_token, GREEDY_MAX_NEW_TOKENS, g)
        if g.nonfinite:
            return None, False
        text = bundle.tokenizer.decode(res.tokens, skip_special_tokens=True)
    return _row(record, bundle, method, method, yn.yes_logit, yn.no_logit, step.scores, inputs, fwd.n, fwd.seconds,
                text, yn.fallback), True


def expected_conditions(conditions: Sequence[str], methods: Sequence[str]) -> list[str]:
    """Row conditions of one item: the image conditions, then one row per method other than greedy (whose answer is
    the original row)."""
    return [*conditions, *[m for m in methods if m != GREEDY]]


def score_item(bundle: Any, record: Mapping[str, Any], conditions: Sequence[str], methods: Sequence[str],
               method_params: Mapping[str, Any], seed: int, ctx: ConditionContext, timer: Timer | None = None,
               greedy: bool = True, skip: Iterable[str] = ()) -> tuple[list[dict[str, Any]], bool]:
    """Rows of one item for every condition and method not in `skip` -> (rows, finite). Greedy decoding (H5) runs on
    the original condition and every method row. On the first non-finite forward the item stops with ([], False)."""
    done = set(skip)
    rows: list[dict[str, Any]] = []
    for cond in conditions:
        if cond in done:
            continue
        row, ok = score_condition(bundle, record, cond, ctx, timer, greedy=greedy and cond == ORIGINAL)
        if not ok:
            return [], False
        rows.append(row)
    for m in methods:
        if m == GREEDY or m in done:
            continue
        row, ok = score_method(bundle, record, m, method_params[m], seed, ctx, timer, greedy=greedy)
        if not ok:
            return [], False
        rows.append(row)
    return rows, True


# --------------------------------------------------------------------------- summaries (pure)

def _f(v: Any) -> float:
    return float(v) if v not in ("", None) else math.nan


def _text(v: Any) -> str | None:
    """The decoded greedy text of a row (stored as repr), None if the row has none."""
    if v in ("", None):
        return None
    try:
        out = ast.literal_eval(str(v))
    except (ValueError, SyntaxError):
        return str(v)
    return str(out)


def reliance_table(rows: Mapping[str, Mapping[str, Any]], conditions: Sequence[str]) -> list[dict[str, Any]]:
    """Per counterfactual in `conditions` (rows keyed by condition; original required): p_yes, answer, flip,
    KL(original || condition) in nats and gap shift (vlmhall.rq1.reliance_metrics)."""
    if ORIGINAL not in rows:
        raise KeyError("reliance needs the original condition's row")
    o = rows[ORIGINAL]
    out = []
    for c in conditions:
        if c == ORIGINAL or c not in rows:
            continue
        r = rows[c]
        met = reliance_metrics([_f(o["yes_logit"])], [_f(o["no_logit"])], [normalize_answer(o["pred_answer"])],
                               [_f(r["yes_logit"])], [_f(r["no_logit"])], [normalize_answer(r["pred_answer"])])
        out.append({"condition": c, "p_yes": _f(r["p_yes"]), "answer": normalize_answer(r["pred_answer"]),
                    "flip": int(met["flip"][0]), "kl": float(met["kl"][0]), "gap_shift": float(met["gap_shift"][0])})
    return out


def answer_feature_frame(row: Mapping[str, Any], item_key: str = "") -> pd.DataFrame:
    """The detector's answer features (vlmhall.features.build_features, no counterfactual) of one original row."""
    rows = pd.DataFrame([{c: row[c] for c in ("split", "question_id", "image_id", "condition", "gt_answer",
                                                "pred_answer", "yes_logit", "no_logit", "yes_no_mass")}])
    for c in ("yes_logit", "no_logit", "yes_no_mass"):
        rows[c] = pd.to_numeric(rows[c])
    man = pd.DataFrame([{"split": str(row["split"]), "question_id": str(row["question_id"]), "item_key": item_key}])
    return build_features(rows, man, counterfactuals=())


def item_summary(record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], conditions: Sequence[str],
                 methods: Sequence[str], detector: LinearDetector | None = None,
                 detector_error: str | None = None) -> dict[str, Any]:
    """Everything the demo reports for one item, from its rows (fresh or read back from rows.csv)."""
    by = {str(r["condition"]): r for r in rows}
    if ORIGINAL not in by:
        raise KeyError(f"no original row for {record['split']}/{record['question_id']}")
    o = by[ORIGINAL]
    gt = normalize_answer(record["answer"])
    answer = normalize_answer(o["pred_answer"])
    greedy_text = _text(o["greedy_text"])
    out: dict[str, Any] = {
        "item": {"benchmark": record["benchmark"], "split": record["split"], "question_id": record["question_id"],
                 "image_id": record["image_id"], "question": record["question"], "gt_answer": gt or None},
        "answer": answer, "p_yes": _f(o["p_yes"]),
        "outcome": str(outcome_labels([gt], [answer])[0]) if gt in ("yes", "no") else None,
        "greedy_text": greedy_text,
        "greedy_agrees": None if greedy_text is None else first_word(greedy_text) == answer,
        "dtype": str(o["dtype"]),
        "reliance": reliance_table(by, conditions),
    }
    if detector is not None:
        feats = answer_feature_frame(o, str(record.get("meta", {}).get("item_key", "")))
        out["detector"] = {**detector.describe(), "fp_score": detector.score_frame(feats)[0],
                           "features": {f: float(feats[f].iloc[0]) for f in detector.features}}
    else:
        out["detector"] = {"fp_score": None, "error": detector_error or "no detector"}
    meth = []
    for m in methods:
        r = o if m == GREEDY else by.get(m)
        if r is None:
            continue
        text = _text(r["greedy_text"])
        ans = normalize_answer(r["pred_answer"])
        meth.append({"method": m, "answer": ans, "p_yes": _f(r["p_yes"]), "greedy_text": text,
                     "greedy_agrees": None if text is None else first_word(text) == ans,
                     "two_way_fallback": bool(int(_f(r["two_way_fallback"]) or 0)), "dtype": str(r["dtype"])})
    out["methods"] = meth
    return out


# --------------------------------------------------------------------------- the final detector

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class LinearDetector:
    """A fitted Pipeline(StandardScaler, LogisticRegression) as plain arrays: p = sigmoid(b + coef . (x - mean) /
    scale), the binary LogisticRegression predict_proba."""

    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    C: float
    label: str = DETECTOR_LABEL
    population: str = DETECTOR_POPULATION
    feature_set: str = DETECTOR_FEATURE_SET
    model_id: str = ""
    manifest: str = ""
    source: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_pipeline(cls, pipeline: Any, features: Sequence[str], C: float, **info: Any) -> LinearDetector:
        scaler, lr = pipeline.named_steps["scale"], pipeline.named_steps["lr"]
        return cls(features=tuple(features), mean=np.asarray(scaler.mean_, float).copy(),
                   scale=np.asarray(scaler.scale_, float).copy(), coef=np.asarray(lr.coef_[0], float).copy(),
                   intercept=float(lr.intercept_[0]), C=float(C), **info)

    def score_frame(self, df: pd.DataFrame) -> np.ndarray:
        x = df[list(self.features)].to_numpy(float)
        return _sigmoid(self.intercept + ((x - self.mean) / self.scale) @ self.coef)

    def describe(self) -> dict[str, Any]:
        return {"label": self.label, "population": self.population, "feature_set": self.feature_set,
                "features": list(self.features), "extra_passes": extra_passes(self.features), "C": self.C,
                "model_id": self.model_id, "manifest": self.manifest, "source": dict(self.source)}


def detector_meta_path(rq3_dir: Path) -> Path:
    """The registered final detector's meta: detector_final_<manifest>.meta.json (not clipped, no --limit)."""
    found = sorted(p for p in Path(rq3_dir).glob("detector_final_*.meta.json")
                   if not p.name.startswith("detector_final_clipped") and "_limit" not in p.name)
    if len(found) != 1:
        raise FileNotFoundError(f"expected one detector_final_<manifest>.meta.json in {Path(rq3_dir).as_posix()}, "
                                f"found {[p.name for p in found]}")
    return found[0]


def _detector_inputs(meta: Mapping[str, Any], root: Path) -> dict[str, tuple[str, Path]]:
    """{rows, manifest, partition: (the path as the detector_final meta lists it, the file)}; listed paths are
    relative to the project root `root`."""
    name = str(meta["manifest_name"])
    found: dict[str, str] = {}
    for listed in meta["inputs"]:
        p = Path(listed)
        if p.name == "rows.csv" and p.parent.name == "rq1":
            found["rows"] = listed
        elif p.name == f"{name}.csv":
            found["manifest"] = listed
        elif "partition" in p.name:
            found["partition"] = listed
    missing = [k for k in ("rows", "manifest", "partition") if k not in found]
    if missing:
        raise ValueError(f"the detector meta lists no {missing} input(s): {list(meta['inputs'])}")
    return {k: (v, Path(v) if Path(v).is_absolute() else root / v) for k, v in found.items()}


def _population(df: pd.DataFrame, population: str) -> pd.DataFrame:
    if population == "all":
        return df
    if population == "pred_yes":
        return df[df["pred_yes"] == 1]
    raise ValueError(f"unknown population {population!r}")


def refit_final_detector(rq3_dir: str | Path, root: str | Path, label: str = DETECTOR_LABEL,
                         population: str = DETECTOR_POPULATION,
                         feature_set: str = DETECTOR_FEATURE_SET) -> LinearDetector:
    """The final detector of one task, refit deterministically on CPU and checked against the saved files.

    Reads detector_final_<manifest>.meta.json, checks the sha256 of its RQ1 rows, manifest and partition inputs,
    builds the answer features (vlmhall.features.build_features), takes the POPE H3a train rows of the population and
    refits with vlmhall.detector.fit_detector (C tuned by the same grouped CV, the meta's seed). Then the chosen C must
    equal the saved metrics row's C and every standardized coefficient the saved one, to the files' %.6g precision.
    Raises ValueError on any mismatch, FileNotFoundError for missing files.
    """
    if feature_set not in REFIT_FEATURE_SETS:
        raise ValueError(f"feature set {feature_set!r} needs more than the RQ1 answer rows; choose from "
                         f"{list(REFIT_FEATURE_SETS)}")
    rq3_dir, root = Path(rq3_dir), Path(root)
    meta_path = detector_meta_path(rq3_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("limit") is not None:
        raise ValueError(f"{meta_path.name} is a --limit run")
    name = str(meta["manifest_name"])
    inputs = _detector_inputs(meta, root)
    for listed, path in inputs.values():
        got, want = sha256_file(path), meta["inputs"][listed]
        if got != want:
            raise ValueError(f"{path.as_posix()} has sha256 {got}; the detector was trained on {want}")
    files = {k: path for k, (_, path) in inputs.items()}
    features = list(FEATURE_SETS[feature_set])
    rows = pd.read_csv(files["rows"], usecols=list(DETECTOR_ROW_COLUMNS), dtype={"question_id": str})
    manifest = pd.read_csv(files["manifest"], dtype={"question_id": str})
    partition = pd.read_csv(files["partition"], dtype=str)
    needed_cf = [c for c in FEATURE_COUNTERFACTUALS if any(f.endswith(f"_{c}") for f in features)]
    feats = build_features(rows, manifest, partition, counterfactuals=needed_cf)
    train, _ = h3a_split(feats)
    tr = _population(train, population)
    fit = fit_detector(tr, features, label, seed=int(meta.get("seed", 0)))

    metrics = pd.read_csv(rq3_dir / f"detector_final_{name}.csv")
    task = metrics[(metrics["test_set"] == DETECTOR_TEST_SET) & (metrics["label"] == label)
                   & (metrics["population"] == population) & (metrics["feature_set"] == feature_set)]
    if len(task) != 1:
        raise ValueError(f"detector_final_{name}.csv has {len(task)} rows for {DETECTOR_TEST_SET} {label}/{population}/"
                         f"{feature_set}")
    saved_c = float(task["C"].iloc[0])
    if not math.isclose(fit["C"], saved_c, rel_tol=COEF_RTOL):
        raise ValueError(f"refit chose C = {fit['C']}, the saved detector has C = {saved_c}")
    if int(task["n_train"].iloc[0]) != len(tr):
        raise ValueError(f"refit has {len(tr)} training rows, the saved detector {int(task['n_train'].iloc[0])}")
    coefs = pd.read_csv(rq3_dir / f"detector_final_coefficients_{name}.csv")
    saved = coefs[(coefs["label"] == label) & (coefs["population"] == population)
                  & (coefs["feature_set"] == feature_set)].set_index("feature")["coef"]
    refit = standardized_coefficients(fit["model"], features).set_index("feature")["coef"]
    if list(saved.index) != list(refit.index):
        raise ValueError(f"saved coefficients are for {list(saved.index)}, the refit for {list(refit.index)}")
    diff = (refit - saved).abs()
    if not np.allclose(refit.to_numpy(), saved.to_numpy(), rtol=COEF_RTOL, atol=COEF_ATOL):
        raise ValueError(f"refit coefficients differ from detector_final_coefficients_{name}.csv (max |diff| "
                         f"{float(diff.max()):.3g})")
    source = {"method": "refit on CPU from the training inputs of the saved detector (fitted scaler not saved)",
              "meta": meta_path.name, "inputs": {k: listed for k, (listed, _) in inputs.items()},
              "checked_against": [f"detector_final_{name}.csv (C, n_train)", f"detector_final_coefficients_{name}.csv"],
              "max_abs_coef_diff_vs_saved": float(diff.max()), "n_train": int(len(tr)),
              "n_train_pos": int(tr[label].sum()), "seed": int(meta.get("seed", 0))}
    return LinearDetector.from_pipeline(fit["model"], features, fit["C"], label=label, population=population,
                                        feature_set=feature_set, model_id=str(meta.get("model", "")), manifest=name,
                                        source=source)


# --------------------------------------------------------------------------- frozen results of a POPE item

def _read_meta(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stored_rows(path: Path, split: str, qid: str, conditions: Sequence[str]) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=list(STORED_ROW_COLUMNS), dtype=str, keep_default_na=False)
    df = df[(df["split"] == split) & (df["question_id"] == qid) & df["condition"].isin(list(conditions))]
    return {str(r["condition"]): {"p_yes": float(r["p_yes"]), "pred_answer": str(r["pred_answer"]),
                                  "dtype": str(r["dtype"])} for r in df.to_dict("records")}


def stored_values(results_dir: str | Path, model: str, split: str, qid: str,
                  conditions: Sequence[str] = DEMO_CONDITIONS, methods: Sequence[str] = ("vcd", "pai"),
                  detector: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The frozen rows of one POPE item: rq1 conditions (results/<m>/rq1/rows.csv, with the run's seed), vcd / pai
    (results/<m>/rq4/<method>/rows.csv, with the run's method_settings) and the final detector's stored score
    (detector_final_predictions_*, pope_h3a_test). Missing files or rows are left out."""
    base = Path(results_dir) / model
    out: dict[str, Any] = {"rq1": {}, "methods": {}, "detector": None}
    rq1 = base / "rq1" / "rows.csv"
    rq1_meta = _read_meta(rq1.with_name("rows.meta.json"))
    out["rq1"] = {"path": rq1.as_posix(), "seed": None if rq1_meta is None else rq1_meta.get("seed"),
                  "rows": _stored_rows(rq1, split, qid, conditions)}
    for m in methods:
        p = base / "rq4" / m / "rows.csv"
        meta = _read_meta(p.with_name("rows.meta.json"))
        out["methods"][m] = {"path": p.as_posix(), "method_settings": None if meta is None else
                             meta.get("method_settings"), "row": _stored_rows(p, split, qid, [m]).get(m)}
    det = dict(detector or {})
    rq3 = base / "rq3"
    try:
        name = json.loads(detector_meta_path(rq3).read_text(encoding="utf-8"))["manifest_name"]
    except (FileNotFoundError, KeyError, ValueError):
        return out
    pred = rq3 / f"detector_final_predictions_{name}.csv"
    if pred.exists():
        df = pd.read_csv(pred, dtype=str, keep_default_na=False)
        sel = df[(df["test_set"] == DETECTOR_TEST_SET) & (df["label"] == det.get("label", DETECTOR_LABEL))
                 & (df["population"] == det.get("population", DETECTOR_POPULATION))
                 & (df["feature_set"] == det.get("feature_set", DETECTOR_FEATURE_SET))
                 & (df["split"] == split) & (df["question_id"] == qid)]
        if len(sel) == 1:
            out["detector"] = {"path": pred.as_posix(), "score": float(sel["score"].iloc[0])}
    return out


def compare_stored(summary: Mapping[str, Any], stored: Mapping[str, Any], seed: int,
                   settings: Mapping[str, Mapping[str, Any] | None]) -> list[dict[str, Any]]:
    """|demo - stored| per quantity: original and every counterfactual p_yes (rq1 rows; comparable iff the stored seed
    equals the demo's), each method's p_yes (comparable iff the stored method_settings equal the demo's `settings`)
    and the detector score. Quantities without a stored value are left out."""
    out: list[dict[str, Any]] = []
    rq1 = stored.get("rq1") or {}
    srows = rq1.get("rows") or {}
    demo_p = {ORIGINAL: summary["p_yes"], **{r["condition"]: r["p_yes"] for r in summary["reliance"]}}
    for cond, p in demo_p.items():
        if cond not in srows:
            continue
        ok = rq1.get("seed") == seed
        out.append({"quantity": f"p_yes {cond}", "demo": p, "stored": srows[cond]["p_yes"],
                    "abs_diff": abs(p - srows[cond]["p_yes"]), "comparable": ok, "stored_dtype": srows[cond]["dtype"],
                    "source": rq1.get("path"), "note": "" if ok else f"stored seed {rq1.get('seed')} != {seed}"})
    for m in summary["methods"]:
        s = (stored.get("methods") or {}).get(m["method"])
        if not s or not s.get("row"):
            continue
        ok = s.get("method_settings") == settings.get(m["method"])
        out.append({"quantity": f"p_yes {m['method']}", "demo": m["p_yes"], "stored": s["row"]["p_yes"],
                    "abs_diff": abs(m["p_yes"] - s["row"]["p_yes"]), "comparable": ok,
                    "stored_dtype": s["row"]["dtype"], "source": s.get("path"),
                    "note": "" if ok else "the stored run used other method settings"})
    det, sdet = summary.get("detector") or {}, stored.get("detector")
    if sdet and det.get("fp_score") is not None:
        out.append({"quantity": "detector fp score", "demo": det["fp_score"], "stored": sdet["score"],
                    "abs_diff": abs(det["fp_score"] - sdet["score"]), "comparable": True, "stored_dtype": None,
                    "source": sdet["path"], "note": ""})
    return out


# --------------------------------------------------------------------------- where the reported rows were computed

THIS_RUN = "this run"
EARLIER_RUN = "the run that wrote these rows"


def rows_dtype(dtypes: Iterable[Any]) -> str | None:
    """The dtype(s) of the reported rows ("float16", or "float16+float32" after a fallback); None if there are none."""
    found = sorted({str(d) for d in dtypes if d not in ("", None)})
    return "+".join(found) if found else None


def rows_provenance(this_run: Mapping[str, Any], loaded_model: bool, model_info: Mapping[str, Any] | None,
                    row_dtypes: Iterable[Any], previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Device, dtype, GPU and seconds per forward of the run(s) that computed the reported rows.

    A run that loaded a model reports its own device, GPU and timing (source THIS_RUN). A run that loaded none (every
    row was already on disk) reports the run that wrote the rows (source EARLIER_RUN): the device from the model_info
    that run recorded (else `previous`, the provenance or last scoring run of the previous meta), GPU and timing from
    `previous` when it has them (else None). dtype is always that of the rows themselves (rows_dtype), falling back
    to the recorded dtype.
    """
    dtype = rows_dtype(row_dtypes)
    if loaded_model:
        return {"source": THIS_RUN, "device": this_run.get("device"), "dtype": dtype or this_run.get("dtype"),
                "gpu": this_run.get("gpu"), "s_per_forward": this_run.get("s_per_forward"),
                "started_at_utc": this_run.get("started_at_utc")}
    prev = dict(previous or {})
    info = dict(model_info or {})
    return {"source": EARLIER_RUN, "device": info.get("device") or prev.get("device"),
            "dtype": dtype or prev.get("dtype") or info.get("dtype"), "gpu": prev.get("gpu"),
            "s_per_forward": prev.get("s_per_forward"), "started_at_utc": prev.get("started_at_utc")}


def previous_provenance(prev_meta: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a previous demo.meta.json recorded about the run that wrote its rows: its rows_provenance, else its last
    run entry that wrote rows; None if neither exists."""
    if prev_meta.get("rows_provenance"):
        return dict(prev_meta["rows_provenance"])
    wrote = [r for r in prev_meta.get("runs", []) if r.get("n_rows_written")]
    return dict(wrote[-1]) if wrote else None


def format_header(model: str, model_id: str, prov: Mapping[str, Any], device_this_run: str) -> str:
    """The report's first line: the device / dtype / GPU / s per forward of the rows (rows_provenance), labelled with
    where they come from when this run loaded no model."""
    parts = [f"device {prov.get('device') or 'unknown'}", f"dtype {prov.get('dtype') or 'unknown'}"]
    gpu = prov.get("gpu") or {}
    if gpu.get("name"):
        parts.append(f"GPU {gpu['name']}")
    spf = prov.get("s_per_forward") or {}
    parts += [f"{spf[k]['mean_s']:.3f} s per {k} forward" for k in ("image", "text")
              if isinstance(spf.get(k), Mapping) and spf[k].get("mean_s") is not None]
    line = f"Model: {model} ({model_id})  " + ", ".join(parts)
    if prov.get("source") != THIS_RUN:
        when = f", started {prov['started_at_utc']}" if prov.get("started_at_utc") else ""
        line += f"  ({EARLIER_RUN}{when}; this run loaded no model and ran on {device_this_run})"
    return line


# --------------------------------------------------------------------------- text report

def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def _greedy_note(text: str | None, agrees: bool | None) -> str:
    if text is None:
        return ""
    return f"greedy decoding {text!r} ({'agrees' if agrees else 'DISAGREES'})"


def format_summary(s: Mapping[str, Any]) -> str:
    """The item's report as plain text (display rounding only; demo.json has the full numbers)."""
    it = s["item"]
    where = (f"{it['benchmark']} {it['split']}/{it['question_id']}" if it["benchmark"] != CUSTOM
             else f"custom image {it['image_id'].split(':', 1)[-1]}")
    lines = [f"Item: {where}  (image {it['image_id']})", f"Question: {it['question']}"]
    gt = f"   ground truth: {it['gt_answer']}  outcome: {s['outcome']}" if it["gt_answer"] else ""
    lines.append(f"Answer: {s['answer']}   p_yes {_fmt(s['p_yes'])}   ({s['dtype']}){gt}")
    note = _greedy_note(s["greedy_text"], s["greedy_agrees"])
    if note:
        lines.append(f"  H5 check: {note}")
    if s["reliance"]:
        lines += ["", "Reliance under the RQ1 counterfactuals (vs original; descriptive):",
                  f"  {'condition':<13}{'p_yes':>8}  {'answer':<7}{'flip':>5}{'KL nats':>10}{'gap shift':>11}"]
        for r in s["reliance"]:
            lines.append(f"  {r['condition']:<13}{_fmt(r['p_yes']):>8}  {r['answer']:<7}{r['flip']:>5}"
                         f"{_fmt(r['kl']):>10}{_fmt(r['gap_shift'], 3):>11}")
    det = s["detector"]
    lines.append("")
    if det.get("fp_score") is None:
        lines.append(f"Detector FP score: unavailable ({det.get('error')})")
    else:
        lines.append(f"Detector FP score: {_fmt(det['fp_score'])}   (final RQ3 detector, label {det['label']}, "
                     f"population {det['population']}, feature set {det['feature_set']}, {det['extra_passes']} extra "
                     f"passes; trained on POPE H3a train, {det['manifest']})")
    if s["methods"]:
        lines += ["", "Methods (scored at the first answer position):",
                  f"  {'method':<8}{'answer':<8}{'p_yes':>8}  greedy decoding under the method"]
        for m in s["methods"]:
            fb = "  [two-way fallback]" if m["two_way_fallback"] else ""
            g = _greedy_note(m["greedy_text"], m["greedy_agrees"]).removeprefix("greedy decoding ")
            lines.append(f"  {m['method']:<8}{m['answer']:<8}{_fmt(m['p_yes']):>8}  {g}{fb}")
    cmp_ = s.get("stored_comparison") or []
    if cmp_:
        lines += ["", "Frozen results for this item (|demo - stored|):"]
        for c in cmp_:
            tag = "" if c["comparable"] else f"  [not comparable: {c['note']}]"
            dt = f", stored {c['stored_dtype']}" if c["stored_dtype"] else ""
            lines.append(f"  {c['quantity']:<26}demo {_fmt(c['demo'], 6)}  stored {_fmt(c['stored'], 6)}  "
                         f"|diff| {c['abs_diff']:.2e}{dt}{tag}")
    return "\n".join(lines)


def json_clean(x: Any) -> Any:
    """Strict-JSON copy: NaN/inf -> None, numpy scalars and arrays -> Python values."""
    if isinstance(x, Mapping):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [json_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_clean(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
