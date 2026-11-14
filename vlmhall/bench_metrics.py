"""Benchmark scorers (SPEC H2, R4.5; PLAN Phase 3): MME, HallusionBench, AMBER, CHAIR and VQAv2.

Each scorer follows the official code named in its section (SCORER_SOURCES, read at a pinned commit on
2026-11-13; provenance in external/benchmarks.md "Scorers"). Inputs are result rows, a DataFrame or an
iterable of mappings, with the manifest columns plus `pred`, the model's answer. Yes/no answers may be
"yes"/"no" in any case or bools.

Conventions: rates are fractions in [0, 1]. MME scores are in the official points (100 * acc + 100 * acc+ per
subtask, summed over subtasks). Undefined ratios are NaN. Nothing is rounded. The official scripts print
rounded percentages, and the AMBER script starts every denominator at 0.001 (data/metrics.txt) to avoid a
division by zero, so compare with them at their printed precision.

The pure logic needs no downloads. The AMBER generative and CHAIR scorers also need the NLP tools the official
scorers use (nltk word_tokenize, pos_tag and the WordNet lemmatizer; spaCy en_core_web_lg for the AMBER word
similarity). They are loaded on first use, and NLPUnavailable names the install commands if they are missing.
Both scorers take the NLP as an argument, so tests can pass a stand-in.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from vlmhall.data import amber, check_sha256, coco, read_json
from vlmhall.data.mme import PERCEPTION_SUBTASKS
from vlmhall.io import PROJECT_ROOT

SCORER_SOURCES: dict[str, str] = {
    "mme": "github.com/BradyFU/Awesome-Multimodal-Large-Language-Models@dd2950902889cd614d4edf606827240166d29381 "
           "tools/eval_tool.zip:eval_tool/calculation.py",
    "hallusionbench": "github.com/tianyi-lab/HallusionBench@744007c232c292942c7f80eb61edb2465482da31 "
                      "utils.py, gpt4v_benchmark.py",
    "amber": f"github.com/{amber.REPO}@{amber.COMMIT} inference.py, data/relation.json, data/safe_words.txt",
    "chair": "github.com/LALBJ/PAI@9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58 chair.py (a Python 3 port of "
             "github.com/LisaAnne/Hallucination@6e4d33c4bedf6dfcd24c61bf527f40714717be47 utils/chair.py)",
    "vqav2": "github.com/GT-Vision-Lab/VQA@a013f0043c1e2cdc995922dfe257f7149aa9af06 "
             "PythonEvaluationTools/vqaEvaluation/vqaEval.py",
}

INSTALL_HINT = (
    "install the scorer NLP (P3-2): .venv/Scripts/python -m pip install nltk==3.10.4 spacy==3.8.18; "
    ".venv/Scripts/python -m spacy download en_core_web_lg; .venv/Scripts/python -c \"import nltk; "
    "[nltk.download(r, download_dir='.venv/nltk_data') for r in ('punkt_tab', 'averaged_perceptron_tagger_eng', "
    "'wordnet')]\""
)


class NLPUnavailable(RuntimeError):
    """nltk, its data, spaCy or en_core_web_lg is missing."""


# --------------------------------------------------------------------------- shared helpers

def _frame(rows: pd.DataFrame | Iterable[Mapping[str, Any]], columns: Sequence[str], name: str) -> pd.DataFrame:
    df = rows.reset_index(drop=True) if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} rows lack columns {missing}")
    return df


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else math.nan


def _f1(precision: float, recall: float) -> float:
    """2PR / (P + R); 0 if P = R = 0; NaN if either is undefined."""
    if math.isnan(precision) or math.isnan(recall):
        return math.nan
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def yes_no_label(pred: Any) -> str:
    """'yes' / 'no' for a yes/no label (any case, surrounding spaces ignored) or a bool, else 'other'."""
    if isinstance(pred, bool | np.bool_):
        return "yes" if pred else "no"
    p = str(pred).strip().lower()
    return p if p in ("yes", "no") else "other"


def _gold(series: pd.Series, name: str) -> pd.Series:
    gold = series.astype(str).str.strip().str.lower()
    bad = sorted(set(gold) - {"yes", "no"})
    if bad:
        raise ValueError(f"{name} answers must be yes/no, got {bad[:5]}")
    return gold


def _text(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


# --------------------------------------------------------------------------- MME (perception)
# calculation.py: parse_pred_ans, compute_metric (acc = sklearn accuracy_score, "other" answers count as wrong)
# and process_result (acc+ = share of images whose two questions are both right; subtask score = 100 * acc +
# 100 * acc+; the perception total is the sum over the 10 perception subtasks).

def mme_parse_pred(pred: Any) -> str:
    """calculation.py parse_pred_ans on the lowercased answer: "yes"/"no" as is; else "yes" if its first 4
    characters contain "yes", else "no" if they contain "no", else "other". Bools map to yes/no."""
    if isinstance(pred, bool | np.bool_):
        return "yes" if pred else "no"
    p = str(pred).lower()
    if p in ("yes", "no"):
        return p
    head = p[:4]
    if "yes" in head:
        return "yes"
    if "no" in head:
        return "no"
    return "other"


def mme_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """MME perception: acc, acc+ and score per subtask, and the perception total (max 2000).

    Columns: split (the subtask), image_id, answer (yes/no), pred. Every image of a subtask must have exactly
    two questions (calculation.py asserts it). Returns {"subtasks": {subtask: {n_questions, n_images, n_other,
    acc, acc_plus, score}}, "perception_total", "n_subtasks", "missing_subtasks"}, subtasks in the official
    order; the total sums the subtasks present.
    """
    df = _frame(rows, ("split", "image_id", "answer", "pred"), "MME")
    split = df["split"].astype(str)
    unknown = sorted(set(split) - set(PERCEPTION_SUBTASKS))
    if unknown:
        raise ValueError(f"not MME perception subtasks: {unknown}")
    gold = _gold(df["answer"], "MME")
    pred = df["pred"].map(mme_parse_pred)
    correct = pred == gold
    image = df["image_id"].astype(str)
    subtasks: dict[str, dict[str, Any]] = {}
    for s in PERCEPTION_SUBTASKS:
        m = split == s
        if not m.any():
            continue
        sizes = image[m].value_counts()
        if (sizes != 2).any():
            bad = sizes[sizes != 2]
            raise ValueError(f"MME {s}: every image needs exactly 2 questions; {len(bad)} do not, e.g. "
                             f"{bad.head(3).to_dict()}")
        acc = float(correct[m].mean())
        acc_plus = float(correct[m].groupby(image[m]).all().mean())
        subtasks[s] = {"n_questions": int(m.sum()), "n_images": int(len(sizes)),
                       "n_other": int((pred[m] == "other").sum()), "acc": acc, "acc_plus": acc_plus,
                       "score": acc * 100 + acc_plus * 100}
    return {"subtasks": subtasks, "perception_total": float(sum(v["score"] for v in subtasks.values())),
            "n_subtasks": len(subtasks), "missing_subtasks": [s for s in PERCEPTION_SUBTASKS if s not in subtasks]}


# --------------------------------------------------------------------------- HallusionBench
# utils.py get_eval_all (aAcc: per question), get_eval_pair_all (qAcc: a question is right if it is right on
# every figure it is asked on; key category_subcategory_set_id_question_id), get_eval_fig (fAcc: a figure is
# right if every question on it is right; key category_subcategory_set_id_figure_id; VS questions with
# figure_id 0 have no figure and are left out), as printed by gpt4v_benchmark.py. assign_correctness counts an
# "uncertain" judgement as right on VS questions without a figure. A yes/no answer is never uncertain, so here
# correct = (pred == answer).

HB_COLUMNS: tuple[str, ...] = ("category", "subcategory", "set_id", "figure_id", "hb_question_id", "answer", "pred")


def _join(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    return df[list(cols)].astype(str).agg("_".join, axis=1)


def hallusionbench_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """HallusionBench all-question (aAcc), question-pair (qAcc) and figure (fAcc) accuracy.

    Columns: HB_COLUMNS (the manifest's grouping columns; hb_question_id is the dataset question_id), answer
    (yes/no), pred. Raises if a question (category, subcategory, set_id, figure_id, question_id) repeats.
    """
    df = _frame(rows, HB_COLUMNS, "HallusionBench")
    qkey = _join(df, ("category", "subcategory", "set_id", "figure_id", "hb_question_id"))
    if qkey.duplicated().any():
        raise ValueError(f"HallusionBench questions repeat, e.g. {qkey[qkey.duplicated()].head(3).tolist()}")
    correct = df["pred"].map(yes_no_label) == _gold(df["answer"], "HallusionBench")
    pairs = correct.groupby(_join(df, ("category", "subcategory", "set_id", "hb_question_id"))).all()
    has_fig = ~((df["category"].astype(str) == "VS") & (df["figure_id"].astype(str) == "0"))
    figs = correct[has_fig].groupby(_join(df[has_fig], ("category", "subcategory", "set_id", "figure_id"))).all()
    return {"n_questions": int(len(df)), "all_accuracy": _ratio(correct.sum(), len(df)),
            "n_pairs": int(len(pairs)), "pair_accuracy": _ratio(pairs.sum(), len(pairs)),
            "n_figures": int(len(figs)), "figure_accuracy": _ratio(figs.sum(), len(figs))}


# --------------------------------------------------------------------------- AMBER discriminative
# inference.py (discriminative branch): accuracy, and precision / recall / F1 with "no" as the positive class
# (precision = right "No" answers / "No" answers; recall = right "No" answers / questions whose truth is no),
# overall and per dimension. Types: discriminative-hallucination = existence; attribute-state / -number /
# -action = attribute (also reported separately); every other type = relation (the script's else branch).
# The script compares the response with "Yes" / "No" exactly; here pred is a yes/no label in any case.
# Its F1 is computed from P and R already rounded to 0.1 points, with + 0.0001 (existence: + 0.001) in the
# denominator; here F1 = 2PR / (P + R) unrounded, 0 if P = R = 0.

AMBER_DISC_GROUPS: tuple[str, ...] = ("overall", "existence", "attribute", "state", "number", "action", "relation")
_AMBER_TYPE_GROUP: dict[str, str] = {
    "discriminative-hallucination": "existence",
    "discriminative-attribute-state": "state",
    "discriminative-attribute-number": "number",
    "discriminative-attribute-action": "action",
}


def amber_type_group(amber_type: str) -> str:
    """existence, state, number, action or relation (inference.py's type branches)."""
    if amber_type == amber.GENERATIVE_TYPE:
        raise ValueError("generative AMBER rows go to amber_gen_scores")
    return _AMBER_TYPE_GROUP.get(amber_type, "relation")


def _amber_prf(gold: pd.Series, pred: pd.Series) -> dict[str, Any]:
    n_truth_no, n_pred_no = int((gold == "no").sum()), int((pred == "no").sum())
    n_right_no = int(((gold == "no") & (pred == "no")).sum())
    precision, recall = _ratio(n_right_no, n_pred_no), _ratio(n_right_no, n_truth_no)
    return {"n": int(len(gold)), "accuracy": _ratio((gold == pred).sum(), len(gold)), "precision": precision,
            "recall": recall, "f1": _f1(precision, recall), "n_truth_no": n_truth_no, "n_pred_no": n_pred_no,
            "n_right_no": n_right_no}


def amber_disc_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """AMBER discriminative accuracy, precision, recall and F1 ("no" positive) per AMBER_DISC_GROUPS.

    Columns: amber_type (the annotation type), answer (the annotation truth, yes/no), pred. A pred that is not
    yes/no is wrong and is not a "No" answer.
    """
    df = _frame(rows, ("amber_type", "answer", "pred"), "AMBER discriminative")
    group = df["amber_type"].astype(str).map(amber_type_group)
    gold = _gold(df["answer"], "AMBER discriminative")
    pred = df["pred"].map(yes_no_label)
    masks = {"overall": pd.Series(True, index=df.index), "existence": group == "existence",
             "attribute": group.isin(("state", "number", "action")), "state": group == "state",
             "number": group == "number", "action": group == "action", "relation": group == "relation"}
    return {g: _amber_prf(gold[masks[g]], pred[masks[g]]) for g in AMBER_DISC_GROUPS}


# --------------------------------------------------------------------------- AMBER generative
# inference.py (generative branch). Nouns = nltk word_tokenize (no lowercasing), pos_tag, keep tags NN*,
# WordNet-lemmatize as nouns; only nouns in relation.json (its keys and their related words) count. Per noun:
# skip it if it is in safe_words.txt; else if it equals a truth object or a word related to one, that truth
# object is covered; else (it may first mark a hallucination object it equals) mark the first hallucination
# object or related word whose spaCy similarity is > 0.8, then look for a truth object or related word with
# similarity > 0.8: found = covered, not found = a hallucinated noun. CHAIR = hallucinated nouns / counted
# nouns (safe words included); Cover = covered truth objects / truth objects; Hal = share of responses with a
# hallucinated noun; Cog = covered hallucination objects / hallucination objects.

AMBER_SIMILARITY_THRESHOLD = 0.8  # inference.py --similarity_score default
AMBER_SPACY_MODEL = "en_core_web_lg"  # inference.py: spacy.load("en_core_web_lg")
AMBER_RELATION_FILE = "data/relation.json"
AMBER_SAFE_WORDS_FILE = "data/safe_words.txt"
# repo path -> sha256 at amber.COMMIT (raw.githubusercontent.com copies, 2026-11-13)
AMBER_SCORER_FILES: dict[str, str] = {
    AMBER_RELATION_FILE: "c4c1491e9bbc3209abc1888c12a1bf8413bdbab8a0d8be04b990a2e7680cf23e",
    AMBER_SAFE_WORDS_FILE: "f92cf1123f4578a2630832fac3e6ac4de36212ea55859d3bed4fd233723f4043",
}


class AmberNLPLike(Protocol):
    def nouns(self, text: str) -> list[str]: ...

    def similarity(self, a: str, b: str) -> float: ...


@dataclass(frozen=True)
class AmberResources:
    """relation.json (object -> related words) and safe_words.txt (nouns never counted as hallucinated)."""

    association: Mapping[str, Sequence[str]]
    safe_words: Sequence[str]

    @property
    def hallucination_words(self) -> frozenset[str]:
        return frozenset(self.association) | frozenset(w for v in self.association.values() for w in v)


def read_amber_resources(relation: str | Path, safe_words: str | Path) -> AmberResources:
    """AmberResources from the two files (safe words: one per line, as inference.py reads them)."""
    assoc = json.loads(Path(relation).read_text(encoding="utf-8"))
    with Path(safe_words).open(encoding="utf-8", newline="") as f:
        safe = [line.split("\n")[0] for line in f]
    return AmberResources(association={str(k): [str(w) for w in v] for k, v in assoc.items()}, safe_words=safe)


def load_amber_scorer_data(cache: str | Path | None = None, *, download: bool = True
                           ) -> tuple[list[dict[str, Any]], AmberResources]:
    """(annotations.json, AmberResources) from the pinned AMBER commit, fetched into the data cache and
    sha256-checked (vlmhall.data.amber.fetch_sources)."""
    files = {amber.ANNOTATIONS_FILE: amber.SOURCE_FILES[amber.ANNOTATIONS_FILE], **AMBER_SCORER_FILES}
    paths = amber.fetch_sources(cache, download=download, files=files)
    return (read_json(paths[amber.ANNOTATIONS_FILE]),
            read_amber_resources(paths[AMBER_RELATION_FILE], paths[AMBER_SAFE_WORDS_FILE]))


_NLTK: list[tuple[Any, Any, Any]] = []


def _nltk_tools() -> tuple[Any, Any, Any]:
    """(nltk, WordNetLemmatizer(), wordnet), checked once on a probe sentence."""
    if _NLTK:
        return _NLTK[0]
    try:
        import nltk
        from nltk.corpus import wordnet
        from nltk.stem import WordNetLemmatizer
    except ImportError as e:
        raise NLPUnavailable(f"nltk is not installed; {INSTALL_HINT}") from e
    lemmatizer = WordNetLemmatizer()
    try:
        nltk.pos_tag(nltk.word_tokenize("Two dogs."))
        lemmatizer.lemmatize("dogs")
    except LookupError as e:
        lines = [ln.strip() for ln in str(e).splitlines() if "Resource" in ln]
        raise NLPUnavailable(f"nltk data missing ({lines[0] if lines else e}); {INSTALL_HINT}") from e
    _NLTK.append((nltk, lemmatizer, wordnet))
    return _NLTK[0]


_SPACY: dict[str, Any] = {}


def _spacy_model(name: str = AMBER_SPACY_MODEL) -> Any:
    if name not in _SPACY:
        try:
            import spacy
        except ImportError as e:
            raise NLPUnavailable(f"spaCy is not installed; {INSTALL_HINT}") from e
        try:
            _SPACY[name] = spacy.load(name)
        except OSError as e:
            raise NLPUnavailable(f"spaCy model {name} is not installed; {INSTALL_HINT}") from e
    return _SPACY[name]


class AmberNLP:
    """inference.py's extract_nouns (nltk) and check_synonyms_word similarity (spaCy en_core_web_lg).

    similarity(a, b) = nlp(a).similarity(nlp(b)), as in the script; docs and scores are cached per word.
    """

    def __init__(self, spacy_model: str = AMBER_SPACY_MODEL) -> None:
        self._nltk, self._lemmatizer, _ = _nltk_tools()
        self._nlp = _spacy_model(spacy_model)
        self._docs: dict[str, Any] = {}
        self._sims: dict[tuple[str, str], float] = {}

    def nouns(self, text: str) -> list[str]:
        tagged = self._nltk.pos_tag(self._nltk.word_tokenize(text))
        return [self._lemmatizer.lemmatize(w) for w, pos in tagged if pos.startswith("NN")]

    def _doc(self, word: str) -> Any:
        if word not in self._docs:
            self._docs[word] = self._nlp(word)
        return self._docs[word]

    def similarity(self, a: str, b: str) -> float:
        key = (a, b)
        if key not in self._sims:
            with warnings.catch_warnings():  # W008 for words without a vector (inference.py ignores it too)
                warnings.simplefilter("ignore", UserWarning)
                self._sims[key] = float(self._doc(a).similarity(self._doc(b)))
        return self._sims[key]


def _expand(objects: Sequence[str], association: Mapping[str, Sequence[str]]) -> tuple[list[str], list[int]]:
    """inference.py's word list for truth / hallu objects: every object's related words, then the objects;
    with the index of the object each entry stands for."""
    words: list[str] = []
    owner: list[int] = []
    for k, obj in enumerate(objects):
        related = list(association[obj])
        words += related
        owner += [k] * len(related)
    return words + list(objects), owner + list(range(len(objects)))


def amber_gen_item(response: str, truth: Sequence[str], hallu: Sequence[str], resources: AmberResources,
                   nlp: AmberNLPLike, threshold: float = AMBER_SIMILARITY_THRESHOLD) -> dict[str, Any]:
    """One generative response, scored as inference.py does: {nouns (counted), hallucinated_nouns,
    truth_covered, hallu_covered (one bool per object)}."""
    vocab = resources.hallucination_words
    nouns = [n for n in nlp.nouns(response) if n in vocab]
    safe_words, safe_owner = _expand(truth, resources.association)
    ha_words, ha_owner = _expand(hallu, resources.association)
    truth_covered = [False] * len(truth)
    hallu_covered = [False] * len(hallu)
    hallucinated: list[str] = []
    for noun in nouns:
        if noun in resources.safe_words:
            continue
        if noun in safe_words:
            truth_covered[safe_owner[safe_words.index(noun)]] = True
            continue
        if noun in ha_words:
            hallu_covered[ha_owner[ha_words.index(noun)]] = True
        for j, word in enumerate(ha_words):
            if nlp.similarity(noun, word) > threshold:
                hallu_covered[ha_owner[j]] = True
                break
        match = next((j for j, word in enumerate(safe_words) if nlp.similarity(noun, word) > threshold), None)
        if match is not None:
            truth_covered[safe_owner[match]] = True
            continue
        hallucinated.append(noun)
    return {"nouns": nouns, "hallucinated_nouns": hallucinated, "truth_covered": truth_covered,
            "hallu_covered": hallu_covered}


def amber_gen_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]], annotations: Sequence[Mapping[str, Any]],
                     resources: AmberResources, nlp: AmberNLPLike | None = None, *,
                     threshold: float = AMBER_SIMILARITY_THRESHOLD, id_column: str = "question_id"
                     ) -> dict[str, Any]:
    """AMBER generative CHAIR, Cover, Hal and Cog over the rows, plus their counts.

    Columns: `id_column` (the AMBER id) and pred (the response). `annotations` is annotations.json; every id
    must be a generative annotation. nlp defaults to AmberNLP() (nltk + spaCy).
    """
    df = _frame(rows, (id_column, "pred"), "AMBER generative")
    ann = {int(a["id"]): a for a in annotations}
    nlp = nlp if nlp is not None else AmberNLP()
    n_nouns = n_hal_nouns = n_truth = n_truth_cov = n_hallu = n_hallu_cov = n_hal_resp = 0
    for qid, pred in zip(df[id_column], df["pred"], strict=True):
        a = ann.get(int(qid))
        if a is None or a.get("type") != amber.GENERATIVE_TYPE:
            raise ValueError(f"AMBER id {qid} is not a generative annotation")
        item = amber_gen_item(_text(pred), a["truth"], a["hallu"], resources, nlp, threshold)
        n_nouns += len(item["nouns"])
        n_hal_nouns += len(item["hallucinated_nouns"])
        n_truth += len(item["truth_covered"])
        n_truth_cov += sum(item["truth_covered"])
        n_hallu += len(item["hallu_covered"])
        n_hallu_cov += sum(item["hallu_covered"])
        n_hal_resp += bool(item["hallucinated_nouns"])
    n = int(len(df))
    return {"n": n, "chair": _ratio(n_hal_nouns, n_nouns), "cover": _ratio(n_truth_cov, n_truth),
            "hal": _ratio(n_hal_resp, n), "cog": _ratio(n_hallu_cov, n_hallu), "n_nouns": n_nouns,
            "n_hallucinated_nouns": n_hal_nouns, "n_truth_objects": n_truth, "n_truth_covered": n_truth_cov,
            "n_hallu_objects": n_hallu, "n_hallu_covered": n_hallu_cov, "n_hallucinated_responses": n_hal_resp}


# --------------------------------------------------------------------------- CHAIR (Rohrbach et al., 2018)
# PAI chair.py (CHAIR.__init__, caption_to_words, get_annotations*, compute_chair). Captions are lowercased,
# nltk-tokenized, POS-tagged and WordNet-lemmatized (the original's pattern.en singularize is replaced by
# this in the PAI and OPERA ports); COCO double words are merged; "seat" is dropped from a caption that also
# says "toilet"; words in the synonym list map to their COCO object. Ground-truth objects of an image = its
# instance categories + the objects in its reference captions. CHAIRs = captions with a hallucinated object /
# captions; CHAIRi = hallucinated object mentions / object mentions; Recall = ground-truth objects mentioned /
# ground-truth objects (summed over captions).

CHAIR_SYNONYMS_FILE = PROJECT_ROOT / "external" / "chair_synonyms.txt"
CHAIR_SYNONYMS_SHA256 = "b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2"
# PAI chair.py CHAIR.__init__
CHAIR_DOUBLE_WORDS: tuple[str, ...] = (
    "motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal", "stop light",
    "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball", "baseball bat", "baseball glove",
    "tennis racket", "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear", "hair drier",
    "potted plant", "bow tie", "laptop computer", "stove top oven", "hot dog", "teddy bear", "home plate",
    "train track")
CHAIR_ANIMAL_WORDS: tuple[str, ...] = ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                                       "giraffe", "animal", "cub")
CHAIR_VEHICLE_WORDS: tuple[str, ...] = ("jet", "train")


@dataclass(frozen=True)
class ChairVocab:
    """The CHAIR synonym list: objects (every listed word), inverse (word -> its COCO object, the line's first
    word) and double_words (two-word phrase -> the word it is read as)."""

    objects: frozenset[str]
    inverse: Mapping[str, str]
    double_words: Mapping[str, str]


def read_chair_synonyms(path: str | Path = CHAIR_SYNONYMS_FILE, *, sha256: str | None = CHAIR_SYNONYMS_SHA256
                        ) -> ChairVocab:
    """ChairVocab from the synonym list, parsed as chair.py does (line.strip().split(', '); a later line wins
    for a repeated word), with chair.py's double-word rules. The file's sha256 is checked."""
    check_sha256(path, sha256)
    inverse: dict[str, str] = {}
    objects: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        words = line.strip().split(", ")
        objects.update(words)
        for w in words:
            inverse[w] = words[0]
    double = {w: w for w in CHAIR_DOUBLE_WORDS}
    for a in CHAIR_ANIMAL_WORDS:
        double[f"baby {a}"] = a
        double[f"adult {a}"] = a
    for v in CHAIR_VEHICLE_WORDS:
        double[f"passenger {v}"] = v
    double["bow tie"] = "tie"
    double["toilet seat"] = "toilet"
    double["wine glas"] = "wine glass"
    return ChairVocab(objects=frozenset(objects), inverse=inverse, double_words=double)


def chair_lemmas(caption: str) -> list[str]:
    """chair.py caption_to_words preprocessing: word_tokenize(caption.lower()), pos_tag, and WordNet
    lemmatize with the tag's WordNet POS (J adj, V verb, N noun, R adv; noun otherwise)."""
    nltk, lemmatizer, wordnet = _nltk_tools()
    pos_of = {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}
    tagged = nltk.pos_tag(nltk.word_tokenize(caption.lower()))
    return [lemmatizer.lemmatize(w, pos=pos_of.get(tag[:1], wordnet.NOUN)) for w, tag in tagged]


def chair_objects(lemmas: Sequence[str], vocab: ChairVocab) -> tuple[list[str], list[str]]:
    """(words, objects): the synonym-list words of a lemmatized caption, in order, and their COCO objects
    (chair.py caption_to_words after preprocessing)."""
    merged: list[str] = []
    i = 0
    while i < len(lemmas):
        pair = " ".join(lemmas[i:i + 2])
        if pair in vocab.double_words:
            merged.append(vocab.double_words[pair])
            i += 2
        else:
            merged.append(lemmas[i])
            i += 1
    if "toilet" in merged and "seat" in merged:
        merged = [w for w in merged if w != "seat"]
    words = [w for w in merged if w in vocab.objects]
    return words, [vocab.inverse[w] for w in words]


def chair_ground_truth(instances: Mapping[str, Any], captions: Mapping[str, Any], image_ids: Iterable[int],
                       vocab: ChairVocab, lemmatize: Callable[[str], list[str]] = chair_lemmas
                       ) -> dict[int, set[str]]:
    """{coco id: ground-truth objects} for the given images, from an instances_*.json dict (category of every
    instance) and a captions_*.json dict (objects named in the reference captions)."""
    gt: dict[int, set[str]] = {int(i): set() for i in image_ids}
    names = {int(c["id"]): str(c["name"]) for c in instances["categories"]}
    for a in instances["annotations"]:
        im = int(a["image_id"])
        if im in gt:
            gt[im].add(vocab.inverse[names[int(a["category_id"])]])
    for a in captions["annotations"]:
        im = int(a["image_id"])
        if im in gt:
            gt[im].update(chair_objects(lemmatize(str(a["caption"])), vocab)[1])
    return gt


def load_chair_ground_truth(image_ids: Iterable[int], vocab: ChairVocab | None = None, *,
                            cache: str | Path | None = None, download: bool = True,
                            lemmatize: Callable[[str], list[str]] = chair_lemmas) -> dict[int, set[str]]:
    """chair_ground_truth from instances_val2014.json and captions_val2014.json in the pinned COCO 2014
    annotations zip (vlmhall.data.coco.fetch_annotations)."""
    z = coco.fetch_annotations(cache, download=download)
    return chair_ground_truth(read_json(z, coco.INSTANCES_MEMBER), read_json(z, coco.CAPTIONS_MEMBER), image_ids,
                              vocab if vocab is not None else read_chair_synonyms(), lemmatize)


def chair_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]], ground_truth: Mapping[int, set[str]],
                 vocab: ChairVocab, lemmatize: Callable[[str], list[str]] = chair_lemmas, *,
                 id_column: str = "question_id") -> dict[str, Any]:
    """CHAIRs, CHAIRi and Recall of generated captions.

    Columns: `id_column` (the COCO image: numeric id or COCO_val2014_<id>) and pred (the caption).
    ground_truth: chair_ground_truth for these images (an image missing from it raises).
    """
    df = _frame(rows, (id_column, "pred"), "CHAIR")
    n_hal_caps = n_mentions = n_hal_mentions = n_recalled = n_gt = 0
    for image, pred in zip(df[id_column], df["pred"], strict=True):
        cid = coco.coco_id_of(image)
        if cid not in ground_truth:
            raise KeyError(f"no CHAIR ground truth for COCO image {cid}")
        gt = ground_truth[cid]
        _, objects = chair_objects(lemmatize(_text(pred)), vocab)
        hallucinated = [o for o in objects if o not in gt]
        n_mentions += len(objects)
        n_hal_mentions += len(hallucinated)
        n_hal_caps += bool(hallucinated)
        n_recalled += len({o for o in objects if o in gt})
        n_gt += len(gt)
    n = int(len(df))
    return {"n_captions": n, "chair_s": _ratio(n_hal_caps, n), "chair_i": _ratio(n_hal_mentions, n_mentions),
            "recall": _ratio(n_recalled, n_gt), "n_hallucinated_captions": n_hal_caps, "n_mentions": n_mentions,
            "n_hallucinated_mentions": n_hal_mentions, "n_gt_objects": n_gt, "n_recalled_objects": n_recalled}


# --------------------------------------------------------------------------- VQAv2
# vqaEval.py VQAEval.evaluate, processPunctuation, processDigitArticle. Both sides are stripped (newlines and
# tabs become spaces). Only if the 10 human answers are not all the same are they and the prediction
# normalised (punctuation, then number words, articles and contractions). Accuracy of a question =
# mean over the 10 leave-one-out sets of the other 9 answers of min(1, matches / 3).

VQA_CONTRACTIONS: dict[str, str] = {  # vqaEval.py self.contractions, verbatim (including its quirks)
    'aint': "ain't", 'arent': "aren't", 'cant': "can't", 'couldve': "could've", 'couldnt': "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've", 'didnt': "didn't", 'doesnt': "doesn't",
    'dont': "don't", 'hadnt': "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", 'hasnt': "hasn't",
    'havent': "haven't", 'hed': "he'd", "hed've": "he'd've", "he'dve": "he'd've", 'hes': "he's", 'howd': "how'd",
    'howll': "how'll", 'hows': "how's", "Id've": "I'd've", "I'dve": "I'd've", 'Im': "I'm", 'Ive': "I've",
    'isnt': "isn't", 'itd': "it'd", "itd've": "it'd've", "it'dve": "it'd've", 'itll': "it'll", "let's": "let's",
    'maam': "ma'am", 'mightnt': "mightn't", "mightnt've": "mightn't've", "mightn'tve": "mightn't've",
    'mightve': "might've", 'mustnt': "mustn't", 'mustve': "must've", 'neednt': "needn't", 'notve': "not've",
    'oclock': "o'clock", 'oughtnt': "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at",
    'shant': "shan't", "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's", 'shouldve': "should've",
    'shouldnt': "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": 'somebodyd',
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", 'somebodyll': "somebody'll",
    'somebodys': "somebody's", 'someoned': "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've",
    'someonell': "someone'll", 'someones': "someone's", 'somethingd': "something'd",
    "somethingd've": "something'd've", "something'dve": "something'd've", 'somethingll': "something'll",
    'thats': "that's", 'thered': "there'd", "thered've": "there'd've", "there'dve": "there'd've",
    'therere': "there're", 'theres': "there's", 'theyd': "they'd", "theyd've": "they'd've", "they'dve": "they'd've",
    'theyll': "they'll", 'theyre': "they're", 'theyve': "they've", 'twas': "'twas", 'wasnt': "wasn't",
    "wed've": "we'd've", "we'dve": "we'd've", 'weve': "we've", 'werent': "weren't", 'whatll': "what'll",
    'whatre': "what're", 'whats': "what's", 'whatve': "what've", 'whens': "when's", 'whered': "where'd",
    'wheres': "where's", 'whereve': "where've", 'whod': "who'd", "whod've": "who'd've", "who'dve": "who'd've",
    'wholl': "who'll", 'whos': "who's", 'whove': "who've", 'whyll': "why'll", 'whyre': "why're", 'whys': "why's",
    'wont': "won't", 'wouldve': "would've", 'wouldnt': "wouldn't", "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've", 'yall': "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll",
    "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", 'youd': "you'd",
    "youd've": "you'd've", "you'dve": "you'd've", 'youll': "you'll", 'youre': "you're", 'youve': "you've",
}
VQA_MANUAL_MAP: dict[str, str] = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                                  "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
VQA_ARTICLES: tuple[str, ...] = ("a", "an", "the")
VQA_PUNCT: tuple[str, ...] = (";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@",
                              "`", ",", "?", "!")
_VQA_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")  # verbatim, including the "(?!<=" typo
_VQA_COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
# vqaEval.py calls periodStrip.sub("", outText, re.UNICODE): the flag lands in `count`, so at most 32 periods
# are removed. Kept for equivalence.
_VQA_PERIOD_COUNT = int(re.UNICODE)


def vqa_process_punctuation(text: str) -> str:
    """vqaEval.py processPunctuation."""
    out = text
    for p in VQA_PUNCT:
        if (p + " " in text or " " + p in text) or (_VQA_COMMA_STRIP.search(text) is not None):
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return _VQA_PERIOD_STRIP.sub("", out, count=_VQA_PERIOD_COUNT)


def vqa_process_digit_article(text: str) -> str:
    """vqaEval.py processDigitArticle: lowercase, number words to digits, drop articles, add apostrophes."""
    words = [VQA_MANUAL_MAP.get(w, w) for w in text.lower().split()]
    words = [w for w in words if w not in VQA_ARTICLES]
    return " ".join(VQA_CONTRACTIONS.get(w, w) for w in words)


def vqa_normalize(text: str) -> str:
    """The official answer normalisation: processPunctuation, then processDigitArticle."""
    return vqa_process_digit_article(vqa_process_punctuation(text))


def _vqa_clean(text: Any) -> str:
    return _text(text).replace("\n", " ").replace("\t", " ").strip()


def vqa_accuracy(pred: Any, answers: Sequence[str], *, normalize_unanimous: bool = False) -> float:
    """VQA accuracy of one prediction against the human answers (vqaEval.py evaluate).

    normalize_unanimous=False is the official code: when all answers agree, the prediction is only stripped,
    so "Yes" scores 0 against ten "yes". True normalises in that case too (the processing that
    visualqa.org/evaluation.html describes for every answer).
    """
    gts = [_vqa_clean(a) for a in answers]
    if not gts:
        raise ValueError("VQA accuracy needs at least one human answer")
    res = _vqa_clean(pred)
    if len(set(gts)) > 1 or normalize_unanimous:
        gts = [vqa_normalize(a) for a in gts]
        res = vqa_normalize(res)
    accs = [min(1.0, sum(1 for j, a in enumerate(gts) if j != i and a == res) / 3) for i in range(len(gts))]
    return float(sum(accs)) / len(accs)


def vqa_scores(rows: pd.DataFrame | Iterable[Mapping[str, Any]], *, normalize_unanimous: bool = False
               ) -> dict[str, Any]:
    """VQAv2 accuracy overall and per answer_type (if the column is there).

    Columns: answers (the human answers: a list or the manifest's JSON list), pred; optional answer_type.
    """
    df = _frame(rows, ("answers", "pred"), "VQAv2")
    answers = [json.loads(a) if isinstance(a, str) else list(a) for a in df["answers"]]
    acc = pd.Series([vqa_accuracy(p, a, normalize_unanimous=normalize_unanimous)
                     for p, a in zip(df["pred"], answers, strict=True)], index=df.index, dtype=float)
    out: dict[str, Any] = {"n": int(len(df)), "accuracy": float(acc.mean()) if len(acc) else math.nan}
    if "answer_type" in df.columns:
        out["by_answer_type"] = {str(t): {"n": int(len(g)), "accuracy": float(g.mean())}
                                 for t, g in acc.groupby(df["answer_type"].astype(str), sort=True)}
    return out
