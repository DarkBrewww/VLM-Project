"""vlmhall.scoring: token ids, logsumexp scoring, 2-way softmax, R1.2 metrics, greedy check (H5)."""

import math

import numpy as np
import pytest
import torch

from vlmhall import scoring
from vlmhall.scoring import (
    NO_VARIANTS,
    YES_VARIANTS,
    first_word,
    greedy_agreement,
    kl_two_way,
    logit_gap,
    p_yes,
    predict,
    single_token_ids,
    top_token,
    yes_no_logits,
    yes_no_mass,
)


class FakeTokenizer:
    """Maps whole strings to fixed id lists; ids map back to '<id>' tokens."""

    def __init__(self, vocab: dict[str, list[int]]) -> None:
        self.vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return list(self.vocab[text])

    def convert_ids_to_tokens(self, i: int) -> str:
        return f"<{i}>"


def _logits(n: int = 50, seed: int = 0) -> torch.Tensor:
    return torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float32) * 3


def test_variants_match_smoke_test() -> None:
    assert YES_VARIANTS == ("Yes", "yes", " Yes")
    assert NO_VARIANTS == ("No", "no", " No")


def test_single_token_ids_drops_multi_token_variants() -> None:
    tok = FakeTokenizer({"Yes": [10], "yes": [11], " Yes": [12, 13], "No": [20], "no": [21, 22], " No": [23]})
    yes_ids, yes_report = single_token_ids(tok, YES_VARIANTS)
    no_ids, no_report = single_token_ids(tok, NO_VARIANTS)
    assert yes_ids == [10, 11]
    assert no_ids == [20, 23]
    assert yes_report == {"Yes": [10], "yes": [11], " Yes": [12, 13]}
    assert no_report["no"] == [21, 22]


def test_single_token_ids_dedupes_and_sorts() -> None:
    tok = FakeTokenizer({"Yes": [30], "yes": [5], " Yes": [30]})
    assert single_token_ids(tok, YES_VARIANTS)[0] == [5, 30]


def test_single_token_ids_raises_if_none_single() -> None:
    tok = FakeTokenizer({"Yes": [1, 2], "yes": [3, 4], " Yes": [5, 6]})
    with pytest.raises(RuntimeError, match="single token"):
        single_token_ids(tok, YES_VARIANTS)


def test_yes_no_logits_equals_manual_logsumexp() -> None:
    logits = _logits()
    yes_ids, no_ids = [3, 7, 9], [4, 8]
    yes, no = yes_no_logits(logits, yes_ids, no_ids)
    vals = logits.double().tolist()
    assert yes == pytest.approx(math.log(sum(math.exp(vals[i]) for i in yes_ids)), rel=1e-6, abs=1e-6)
    assert no == pytest.approx(math.log(sum(math.exp(vals[i]) for i in no_ids)), rel=1e-6, abs=1e-6)
    # Bit-identical to the smoke test's float32 expression.
    assert yes == torch.logsumexp(logits[yes_ids], 0).item()
    assert no == torch.logsumexp(logits[no_ids], 0).item()


def test_yes_no_logits_single_id_is_the_logit() -> None:
    logits = _logits()
    yes, no = yes_no_logits(logits, [2], [5])
    assert yes == logits[2].item() and no == logits[5].item()


def test_yes_no_logits_accepts_numpy_and_upcasts_half() -> None:
    logits = _logits()
    yes_ids, no_ids = [1, 2], [3]
    ref = yes_no_logits(logits, yes_ids, no_ids)
    assert yes_no_logits(logits.numpy(), yes_ids, no_ids) == ref
    half = logits.half()
    assert yes_no_logits(half, yes_ids, no_ids) == yes_no_logits(half.float(), yes_ids, no_ids)


def test_yes_no_logits_rejects_bad_ids_and_shapes() -> None:
    logits = _logits()
    with pytest.raises(ValueError, match="overlap"):
        yes_no_logits(logits, [1, 2], [2, 3])
    with pytest.raises(ValueError, match="non-empty"):
        yes_no_logits(logits, [], [3])
    with pytest.raises(ValueError, match="1-D"):
        yes_no_logits(logits.reshape(5, 10), [1], [2])


@pytest.mark.parametrize("y,n", [(2.0, -1.0), (0.0, 0.0), (-3.5, 4.25), (0.3, 0.2)])
def test_p_yes_equals_two_way_softmax(y: float, n: float) -> None:
    expected = math.exp(y) / (math.exp(y) + math.exp(n))
    assert p_yes(y, n) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert p_yes(y, n) + p_yes(n, y) == pytest.approx(1.0, abs=1e-12)


def test_p_yes_is_stable_for_large_logits() -> None:
    assert p_yes(1000.0, 0.0) == 1.0
    assert p_yes(0.0, 1000.0) == 0.0
    assert p_yes(500.0, 500.0) == 0.5


def test_p_yes_from_logsumexp_scores() -> None:
    logits = _logits(seed=1)
    yes_ids, no_ids = [0, 1, 2], [10, 11]
    probs = torch.softmax(logits.double(), 0)
    expected = probs[yes_ids].sum() / (probs[yes_ids].sum() + probs[no_ids].sum())
    assert p_yes(*yes_no_logits(logits, yes_ids, no_ids)) == pytest.approx(expected.item(), rel=1e-6)


def test_predict_threshold() -> None:
    assert predict(0.51) == "yes"
    assert predict(0.5) == "no"
    assert predict(0.1) == "no"


def test_yes_no_mass_matches_manual_softmax() -> None:
    logits = _logits(seed=2)
    yes_ids, no_ids = [4, 5], [6]
    probs = torch.softmax(logits.double(), 0)
    assert yes_no_mass(logits, yes_ids, no_ids) == pytest.approx(probs[[4, 5, 6]].sum().item(), rel=1e-12)
    small = torch.tensor([0.5, -1.0, 2.0, 0.0])
    assert yes_no_mass(small, [0, 1], [2, 3]) == pytest.approx(1.0, abs=1e-12)


def test_top_token() -> None:
    logits = torch.zeros(8)
    logits[6] = 5.0
    assert top_token(logits, FakeTokenizer({})) == (6, "<6>")


def test_kl_two_way_zero_for_identical_and_matches_manual() -> None:
    y = np.array([1.0, -2.0, 0.5])
    n = np.array([0.0, 1.0, 0.5])
    np.testing.assert_allclose(kl_two_way(y, n, y, n), 0.0, atol=1e-15)
    # Shifting both logits of a pair by a constant leaves the 2-way softmax unchanged.
    np.testing.assert_allclose(kl_two_way(y, n, y + 7.0, n + 7.0), 0.0, atol=1e-12)

    yq, nq = np.array([0.0, 0.0, 3.0]), np.array([1.0, 0.0, -1.0])
    kl = kl_two_way(y, n, yq, nq)
    for i in range(3):
        p = 1 / (1 + math.exp(n[i] - y[i]))
        q = 1 / (1 + math.exp(nq[i] - yq[i]))
        manual = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
        assert kl[i] == pytest.approx(manual, rel=1e-10, abs=1e-14)
    assert (kl >= 0).all()
    assert not np.allclose(kl, kl_two_way(yq, nq, y, n))  # KL is not symmetric


def test_kl_two_way_accepts_scalars() -> None:
    kl = kl_two_way(2.0, 0.0, 0.0, 0.0)
    assert kl.shape == (1,)
    p = 1 / (1 + math.exp(-2.0))
    assert kl[0] == pytest.approx(p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p)), rel=1e-10)


def test_logit_gap_and_shift() -> None:
    gap = logit_gap([2.0, -1.0], [0.5, 1.0])
    np.testing.assert_allclose(gap, [1.5, -2.0])
    shift = logit_gap([1.0, -1.0], [1.0, 2.0]) - gap
    np.testing.assert_allclose(shift, [-1.5, -1.0])
    assert logit_gap(3.0, 1.0).shape == (1,)


@pytest.mark.parametrize(
    "text,word",
    [("Yes.", "yes"), ("  no, there is not", "no"), ("YES", "yes"), (" 123 No", "no"), ("", ""), ("42!", "")],
)
def test_first_word(text: str, word: str) -> None:
    assert first_word(text) == word


def _greedy_case(n_agree: int, n: int = 10) -> tuple[list[str], list[str]]:
    preds = ["yes" if i % 2 else "no" for i in range(n)]
    texts = [("Yes." if p == "yes" else " No") if i < n_agree else ("No" if p == "yes" else "yes,")
             for i, p in enumerate(preds)]
    return preds, texts


def test_greedy_agreement_passes_at_9_of_10() -> None:
    assert greedy_agreement(*_greedy_case(9)) == (9, 10, True)
    assert greedy_agreement(*_greedy_case(10)) == (10, 10, True)


def test_greedy_agreement_fails_at_8_of_10() -> None:
    assert greedy_agreement(*_greedy_case(8)) == (8, 10, False)


def test_greedy_agreement_scales_with_n_and_edge_cases() -> None:
    assert greedy_agreement(*_greedy_case(18, 20)) == (18, 20, True)
    assert greedy_agreement(*_greedy_case(17, 20)) == (17, 20, False)
    assert greedy_agreement([], []) == (0, 0, False)
    assert scoring.GREEDY_MIN_AGREE == 9 and scoring.GREEDY_OF == 10 and scoring.N_GREEDY_CHECK == 10
    with pytest.raises(ValueError):
        greedy_agreement(["yes"], [])
