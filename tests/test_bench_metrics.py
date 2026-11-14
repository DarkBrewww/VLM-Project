"""Benchmark scorers (SPEC H2, R4.5; PLAN Phase 3 "each scorer is checked on a tiny fixture with a known answer").

Fixtures (tests/fixtures/bench_metrics/*.json) are hand-built; each holds the answer worked out by hand from the
official code (its "notes" show the arithmetic). Offline. The tests that run the real nltk / spaCy pipelines
skip with the install commands when those are missing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from vlmhall import bench_metrics as B
from vlmhall.data.mme import PERCEPTION_SUBTASKS

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bench_metrics"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def assert_close(got: Any, want: Any, path: str = "") -> None:
    """Recursive equality; floats to 1e-12, NaN == NaN."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), f"{path}: keys {sorted(got)} != {sorted(want)}"
        for k in want:
            assert_close(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        assert list(got) == want, f"{path}: {got} != {want}"
    elif isinstance(want, float):
        assert isinstance(got, int | float), f"{path}: {got!r} is not a number"
        assert (math.isnan(want) and math.isnan(got)) or got == pytest.approx(want, abs=1e-12), \
            f"{path}: {got} != {want}"
    else:
        assert got == want, f"{path}: {got!r} != {want!r}"


def nltk_or_skip() -> None:
    try:
        B._nltk_tools()
    except B.NLPUnavailable as e:
        pytest.skip(f"nltk or its data is missing: {e}")


def amber_nlp_or_skip() -> B.AmberNLP:
    try:
        return B.AmberNLP()
    except B.NLPUnavailable as e:
        pytest.skip(f"nltk/spaCy for the AMBER scorer is missing: {e}")


# --------------------------------------------------------------------------- MME

def test_mme_parse_pred_follows_calculation_py() -> None:
    cases = {"yes": "yes", "No": "no", "Yes, there is.": "yes", "no.": "no", "nope": "no", "none": "no",
             "Maybe": "other", "There is no dog": "other", "": "other", True: "yes", False: "no"}
    assert {k: B.mme_parse_pred(k) for k in cases} == cases


def test_mme_fixture_known_answer() -> None:
    fx = load("mme.json")
    assert_close(B.mme_scores(fx["rows"]), fx["expected"])
    assert_close(B.mme_scores(pd.DataFrame(fx["rows"]).iloc[::-1]), fx["expected"])  # row order is irrelevant


def test_mme_full_perception_total_is_sum_of_subtasks() -> None:
    rows = [{"split": s, "image_id": f"{s}/i.jpg", "answer": a, "pred": a} for s in PERCEPTION_SUBTASKS
            for a in ("yes", "no")]
    out = B.mme_scores(rows)
    assert out["n_subtasks"] == 10 and out["missing_subtasks"] == []
    assert out["perception_total"] == pytest.approx(2000.0)


def test_mme_rejects_bad_input() -> None:
    fx = load("mme.json")
    with pytest.raises(ValueError, match="exactly 2 questions"):
        B.mme_scores(fx["rows"][:-1])
    with pytest.raises(ValueError, match="not MME perception"):
        B.mme_scores([{**r, "split": "code_reasoning"} for r in fx["rows"]])
    with pytest.raises(ValueError, match="yes/no"):
        B.mme_scores([{**r, "answer": "maybe"} for r in fx["rows"]])


# --------------------------------------------------------------------------- HallusionBench

def test_hallusionbench_fixture_known_answer() -> None:
    fx = load("hallusionbench.json")
    assert_close(B.hallusionbench_scores(fx["rows"]), fx["expected"])


def test_hallusionbench_rejects_repeated_question() -> None:
    fx = load("hallusionbench.json")
    with pytest.raises(ValueError, match="repeat"):
        B.hallusionbench_scores(fx["rows"] + fx["rows"][:1])


# --------------------------------------------------------------------------- AMBER discriminative

def test_amber_disc_fixture_known_answer() -> None:
    fx = load("amber_disc.json")
    assert_close(B.amber_disc_scores(fx["rows"]), fx["expected"])


def test_amber_disc_rejects_generative_rows() -> None:
    with pytest.raises(ValueError, match="generative"):
        B.amber_disc_scores([{"amber_type": "generative", "answer": "yes", "pred": "yes"}])


# --------------------------------------------------------------------------- AMBER generative

class TableNLP:
    """Stand-in NLP: nouns = the response's words; similarity from a table (1 for equal words, else 0)."""

    def __init__(self, table: list[list[Any]]) -> None:
        self.table = {frozenset((a, b)): float(s) for a, b, s in table}

    def nouns(self, text: str) -> list[str]:
        return text.split()

    def similarity(self, a: str, b: str) -> float:
        return 1.0 if a == b else self.table.get(frozenset((a, b)), 0.0)


def amber_resources(fx: dict[str, Any], tmp_path: Path) -> B.AmberResources:
    rel, safe = tmp_path / "relation.json", tmp_path / "safe_words.txt"
    rel.write_text(json.dumps(fx["association"]), encoding="utf-8")
    safe.write_bytes("\n".join(fx["safe_words"]).encode("utf-8"))  # no final newline, like the official file
    return B.read_amber_resources(rel, safe)


def test_amber_resources_reader(tmp_path: Path) -> None:
    fx = load("amber_gen.json")
    res = amber_resources(fx, tmp_path)
    assert list(res.safe_words) == fx["safe_words"]
    assert "puppy" in res.hallucination_words and "dog" in res.hallucination_words
    assert "house" not in res.hallucination_words


def test_amber_gen_fixture_known_answer(tmp_path: Path) -> None:
    fx = load("amber_gen.json")
    res, nlp = amber_resources(fx, tmp_path), TableNLP(fx["similarity"])
    ann = {str(a["id"]): a for a in fx["annotations"]}
    for row in fx["rows"]:
        a = ann[row["question_id"]]
        assert_close(B.amber_gen_item(row["pred"], a["truth"], a["hallu"], res, nlp),
                     fx["expected_items"][row["question_id"]], f"id {row['question_id']}")
    assert_close(B.amber_gen_scores(fx["rows"], fx["annotations"], res, nlp), fx["expected"])


def test_amber_gen_rejects_non_generative_id(tmp_path: Path) -> None:
    fx = load("amber_gen.json")
    with pytest.raises(ValueError, match="not a generative"):
        B.amber_gen_scores([{"question_id": "1005", "pred": "a dog"}], fx["annotations"],
                           amber_resources(fx, tmp_path), TableNLP([]))


def test_amber_gen_real_nlp_known_answer(tmp_path: Path) -> None:
    nlp = amber_nlp_or_skip()
    fx = load("amber_gen.json")
    res = amber_resources(fx, tmp_path)
    ann = {a["id"]: a for a in fx["annotations"]}
    for case in fx["real_nlp"]:
        a = ann[case["id"]]
        assert_close(B.amber_gen_item(case["pred"], a["truth"], a["hallu"], res, nlp), case["expected"],
                     case["pred"])


def test_amber_scorer_file_pins_match_the_loader_commit() -> None:
    assert set(B.AMBER_SCORER_FILES) == {B.AMBER_RELATION_FILE, B.AMBER_SAFE_WORDS_FILE}
    assert all(len(s) == 64 for s in B.AMBER_SCORER_FILES.values())
    assert B.amber.COMMIT in B.SCORER_SOURCES["amber"]


# --------------------------------------------------------------------------- CHAIR

def plural_lemmatizer(plurals: dict[str, str]):
    def lemmatize(caption: str) -> list[str]:
        words = caption.lower().replace(".", " .").split()
        return [plurals.get(w, w) for w in words]
    return lemmatize


def test_chair_synonym_list_is_the_pinned_official_one() -> None:
    vocab = B.read_chair_synonyms()
    assert len(set(vocab.inverse.values())) == 80  # one line per COCO category
    assert vocab.inverse["woman"] == "person" and vocab.inverse["bow tie"] == "tie"
    assert vocab.inverse["seat"] == "chair" and vocab.inverse["wine glass"] == "wine glass"
    assert " motor bike" in vocab.objects  # chair.py's split(', ') keeps the list's double-space quirk
    assert vocab.double_words["baby dog"] == "dog" and vocab.double_words["toilet seat"] == "toilet"
    assert vocab.double_words["passenger jet"] == "jet" and vocab.double_words["bow tie"] == "tie"


def test_chair_synonym_list_sha_is_checked(tmp_path: Path) -> None:
    p = tmp_path / "synonyms.txt"
    p.write_text("person, man\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256"):
        B.read_chair_synonyms(p)
    assert B.read_chair_synonyms(p, sha256=None).inverse == {"person": "person", "man": "person"}


@pytest.mark.parametrize("real", [False, True], ids=["stand_in_lemmatizer", "nltk"])
def test_chair_fixture_known_answer(real: bool) -> None:
    if real:
        nltk_or_skip()
    fx = load("chair.json")
    vocab = B.read_chair_synonyms()
    lemmatize = B.chair_lemmas if real else plural_lemmatizer(fx["plurals"])
    gt = B.chair_ground_truth(fx["instances"], fx["captions"], [100, 200, 300], vocab, lemmatize)
    assert {str(k): sorted(v) for k, v in gt.items()} == fx["ground_truth"]
    for row in fx["rows"]:
        cid = B.coco.coco_id_of(row["question_id"])
        assert B.chair_objects(lemmatize(row["pred"]), vocab)[1] == fx["expected_objects"][str(cid)]
    assert_close(B.chair_scores(fx["rows"], gt, vocab, lemmatize), fx["expected"])


def test_chair_missing_ground_truth_raises() -> None:
    vocab = B.read_chair_synonyms()
    with pytest.raises(KeyError, match="ground truth"):
        B.chair_scores([{"question_id": "5", "pred": "a dog"}], {}, vocab, str.split)


# --------------------------------------------------------------------------- VQAv2

def test_vqa_normalize_cases() -> None:
    for text, want in load("vqav2.json")["normalize"]:
        assert B.vqa_normalize(text) == want, text


@pytest.mark.parametrize("normalized", [False, True], ids=["official", "normalize_unanimous"])
def test_vqa_fixture_known_answer(normalized: bool) -> None:
    fx = load("vqav2.json")
    key = "expected_normalized" if normalized else "expected"
    for c in fx["cases"]:
        got = B.vqa_accuracy(c["pred"], c["answers"], normalize_unanimous=normalized)
        assert got == pytest.approx(c[key], abs=1e-12), c["id"]
    rows = [{"pred": c["pred"], "answers": json.dumps(c["answers"]), "answer_type": c["answer_type"]}
            for c in fx["cases"]]
    assert_close(B.vqa_scores(rows, normalize_unanimous=normalized), fx[key])


def test_vqa_leave_one_out_is_by_position_not_by_value() -> None:
    # held-out "cat": the other 9 still hold 2 cats -> 2/3; held-out "dog": 3 cats -> 1. (Leaving out by value
    # would drop all 3 cats and give 0.7.)
    assert B.vqa_accuracy("cat", ["cat", "cat", "cat", "dog", "dog", "dog", "dog", "dog", "dog", "dog"]) == \
        pytest.approx((3 * 2 / 3 + 7 * 1) / 10)
