"""Tests for vlmhall.stats (SPEC H7) on tiny synthetic fixtures."""

import ast
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import precision_recall_curve, roc_auc_score

from vlmhall import stats

SMOKE = Path(__file__).resolve().parents[1] / "smoke_test" / "smoke_test.py"


def _smoke_function(name: str) -> Callable:
    """Load one function from the frozen smoke test without importing it (it imports torch and datasets)."""
    tree = ast.parse(SMOKE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"np": np, "math": math, "N_BOOT": 1000}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SMOKE), "exec"), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def normal_200() -> np.ndarray:
    return np.random.default_rng(1).normal(loc=0.3, size=200)


# --------------------------------------------------------------------------- (1) AUROC


@pytest.mark.parametrize("round_to", [None, 1])
def test_auroc_matches_sklearn(round_to: int | None) -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500)
    score = rng.normal(size=500) + 0.8 * y
    if round_to is not None:  # many tied scores
        score = np.round(score, round_to)
    res = stats.auroc(y, score)
    assert abs(res["auroc"] - roc_auc_score(y, score)) <= 1e-12
    assert res["n"] == 500 and res["n_pos"] + res["n_neg"] == 500 and res["n_pos"] == int(y.sum())


def test_auroc_toy_and_label_forms() -> None:
    assert stats.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])["auroc"] == pytest.approx(0.75, abs=1e-12)
    assert stats.auroc(["no", "no", "yes", "yes"], [0.1, 0.4, 0.35, 0.8])["auroc"] == pytest.approx(0.75, abs=1e-12)
    assert stats.auroc([0, 1], [0.5, 0.5])["auroc"] == pytest.approx(0.5, abs=1e-12)


def test_auroc_one_class_is_nan_and_bad_input_raises() -> None:
    assert math.isnan(stats.auroc([1, 1, 1], [0.1, 0.2, 0.3])["auroc"])
    with pytest.raises(ValueError):
        stats.auroc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        stats.auroc([0, 1], [0.1, math.nan])
    with pytest.raises(ValueError):
        stats.auroc([0, 1, 1], [0.1, 0.2])


# --------------------------------------------------------------------------- (2) precision at recall

TOY_Y = [1, 0, 1, 1, 0, 1]
TOY_S = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
# By hand (flag score >= t): t=0.9 P=1 R=.25 | 0.8 P=.5 R=.25 | 0.7 P=2/3 R=.5 | 0.6 P=.75 R=.75
#                            0.5 P=.6 R=.75 | 0.4 P=2/3 R=1


@pytest.mark.parametrize(("target", "precision", "recall", "threshold"), [
    (0.9, 2 / 3, 1.0, 0.4),
    (0.75, 0.75, 0.75, 0.6),
    (0.5, 0.75, 0.75, 0.6),
    (0.25, 1.0, 0.25, 0.9),
])
def test_precision_at_recall_hand_built(target: float, precision: float, recall: float, threshold: float) -> None:
    res = stats.precision_at_recall(TOY_Y, TOY_S, recall=target)
    assert res["precision"] == pytest.approx(precision, abs=1e-12)
    assert res["recall"] == pytest.approx(recall, abs=1e-12)
    assert res["threshold"] == threshold
    assert res["n"] == 6 and res["n_pos"] == 4 and res["target_recall"] == target


def test_precision_at_recall_takes_best_precision_not_highest_threshold() -> None:
    # t=2: P=3/5 R=.75; t=1: P=4/6 R=1. Best precision with recall >= .75 is 2/3, at the lower threshold.
    res = stats.precision_at_recall([1, 0, 0, 1, 1, 1], [6, 5, 4, 3, 2, 1], recall=0.75)
    assert res["precision"] == pytest.approx(2 / 3, abs=1e-12)
    assert res["recall"] == 1.0 and res["threshold"] == 1.0


def test_precision_at_recall_ties_flagged_together() -> None:
    # t=0.8 flags both 0.8 items: P=.5 R=.5; t=0.5: P=.5 R=1. Equal precision -> higher recall.
    res = stats.precision_at_recall([1, 0, 1, 0], [0.8, 0.8, 0.5, 0.5], recall=0.5)
    assert res["precision"] == 0.5 and res["recall"] == 1.0 and res["threshold"] == 0.5


def test_precision_at_recall_matches_sklearn_pr_curve() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=300)
    score = np.round(rng.normal(size=300) + y, 1)
    prec, rec, _ = precision_recall_curve(y, score)
    expected = prec[rec >= 0.9].max()
    assert stats.precision_at_recall(y, score)["precision"] == pytest.approx(expected, abs=1e-12)


def test_precision_at_recall_no_positives_and_bad_target() -> None:
    assert math.isnan(stats.precision_at_recall([0, 0], [0.1, 0.2])["precision"])
    with pytest.raises(ValueError):
        stats.precision_at_recall([0, 1], [0.1, 0.2], recall=0.0)


# --------------------------------------------------------------------------- (3) ECE


def test_ece_perfectly_calibrated_is_zero() -> None:
    p = [0.0] * 3 + [0.25] * 4 + [0.5] * 4 + [0.75] * 4 + [1.0] * 2
    y = [0] * 3 + [1, 0, 0, 0] + [1, 1, 0, 0] + [1, 1, 1, 0] + [1, 1]
    res = stats.ece(y, p)
    assert res["ece"] == 0.0
    assert res["n"] == 17 and res["n_bins"] == 15 and len(res["bin_count"]) == 15
    assert sum(res["bin_count"]) == 17 and res["bin_count"][0] == 3 and res["bin_count"][14] == 2


def test_ece_two_bins_hand_computed() -> None:
    # bin [0, .5): p .2 .3 (mean .25), y 0 1 (.5); bin [.5, 1]: p .6 .9 (mean .75), y 1 1 (1).
    # ECE = 2/4 * .25 + 2/4 * .25 = .25
    res = stats.ece([0, 1, 1, 1], [0.2, 0.3, 0.6, 0.9], n_bins=2)
    assert res["ece"] == pytest.approx(0.25, abs=1e-12)
    assert res["bin_count"] == [2, 2]
    assert res["bin_mean_p"] == pytest.approx([0.25, 0.75], abs=1e-12)
    assert res["bin_frac_pos"] == [0.5, 1.0]


def test_ece_bin_edge_goes_to_upper_bin() -> None:
    # p = .5 sits on the edge and goes to [.5, 1]: ECE = (.1 + .5) / 2
    res = stats.ece([0, 0], [0.1, 0.5], n_bins=2)
    assert res["bin_count"] == [1, 1]
    assert res["ece"] == pytest.approx(0.3, abs=1e-12)


def test_ece_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        stats.ece([0, 1], [0.2, 1.1])
    with pytest.raises(ValueError):
        stats.ece([0, 1], [0.2, 0.3], n_bins=0)


# --------------------------------------------------------------------------- (4) McNemar


@pytest.mark.parametrize(("b", "c"), [(3, 12), (40, 25), (7, 7), (0, 0)])
def test_mcnemar_matches_smoke_test(b: int, c: int) -> None:
    expected = _smoke_function("mcnemar")(b, c)
    res = stats.mcnemar(b, c)
    assert {k: res[k] for k in expected} == expected
    assert res["n"] == b + c


def test_mcnemar_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        stats.mcnemar(-1, 3)
    with pytest.raises(ValueError):
        stats.mcnemar(2.5, 3)


# --------------------------------------------------------------------------- (5) bootstrap and paired bootstrap


def test_bootstrap_ci_deterministic_and_contains_estimate(normal_200: np.ndarray) -> None:
    r1 = stats.bootstrap_ci(normal_200, seed=7)
    r2 = stats.bootstrap_ci(normal_200, seed=7)
    r3 = stats.bootstrap_ci(normal_200, seed=8)
    assert r1 == r2
    assert r1["ci95"] != r3["ci95"]
    assert r1["ci95"][0] <= r1["estimate"] <= r1["ci95"][1]
    assert r1["estimate"] == pytest.approx(normal_200.mean(), abs=1e-12)
    assert r1["n"] == 200 and r1["n_boot"] == 1000 and r1["seed"] == 7 and r1["n_groups"] is None


def test_bootstrap_ci_matches_smoke_test_with_fresh_rng(normal_200: np.ndarray) -> None:
    smoke_ci = _smoke_function("bootstrap_ci")(normal_200, np.random.default_rng(5), 1000)
    np.testing.assert_allclose(stats.bootstrap_ci(normal_200, seed=5)["ci95"], smoke_ci, rtol=0, atol=1e-12)


@pytest.mark.parametrize("grouped", [False, True])
def test_bootstrap_generic_stat_matches_vectorised_mean(normal_200: np.ndarray, grouped: bool) -> None:
    groups = np.arange(200) // 7 if grouped else None
    fast = stats.bootstrap_ci(normal_200, seed=3, groups=groups)
    slow = stats.bootstrap_ci(normal_200, seed=3, groups=groups, stat=lambda v: float(np.mean(v)))
    np.testing.assert_allclose(slow["ci95"], fast["ci95"], rtol=0, atol=1e-12)


def test_bootstrap_other_stat(normal_200: np.ndarray) -> None:
    res = stats.bootstrap_ci(normal_200, seed=0, stat=np.median)
    assert res["estimate"] == pytest.approx(float(np.median(normal_200)), abs=1e-12)
    assert res["ci95"][0] <= res["estimate"] <= res["ci95"][1]


def test_paired_bootstrap_deterministic_and_contains_diff() -> None:
    rng = np.random.default_rng(4)
    a = rng.normal(size=150)
    b = a - 0.2 + 0.1 * rng.normal(size=150)
    r1 = stats.paired_bootstrap_diff(a, b, seed=11)
    assert r1 == stats.paired_bootstrap_diff(a, b, seed=11)
    assert r1["diff"] == pytest.approx(a.mean() - b.mean(), abs=1e-12)
    assert r1["ci95"][0] <= r1["diff"] <= r1["ci95"][1]
    assert r1["n"] == 150 and r1["estimate_a"] == pytest.approx(a.mean(), abs=1e-12)
    # Paired: the same question indices for a and b, so for the mean it is the bootstrap of a - b.
    np.testing.assert_allclose(r1["ci95"], stats.bootstrap_ci(a - b, seed=11)["ci95"], rtol=0, atol=1e-12)


def test_paired_bootstrap_rejects_unaligned() -> None:
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff([1.0, 2.0], [1.0], allow_small=True, n_boot=10)


def test_bootstrap_requires_1000_resamples_and_int_seed(normal_200: np.ndarray) -> None:
    with pytest.raises(ValueError):
        stats.bootstrap_ci(normal_200, n_boot=999)
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff(normal_200, normal_200, n_boot=500)
    assert stats.bootstrap_ci(normal_200, n_boot=50, allow_small=True)["n_boot"] == 50
    with pytest.raises(TypeError):
        stats.bootstrap_ci(normal_200, seed=None)
    with pytest.raises(TypeError):
        stats.bootstrap_ci(normal_200, seed=1.5)


def test_bootstrap_empty_is_nan() -> None:
    res = stats.bootstrap_ci([])
    assert res["n"] == 0 and math.isnan(res["estimate"]) and all(math.isnan(v) for v in res["ci95"])
    assert stats.paired_bootstrap_diff([], [])["n"] == 0


# --------------------------------------------------------------------------- (6) grouped bootstrap


def test_grouped_bootstrap_resamples_whole_groups() -> None:
    sizes = [1, 2, 3, 4, 5, 3]
    groups = np.repeat([f"img{i}" for i in range(len(sizes))], sizes)
    perm = np.random.default_rng(0).permutation(len(groups))  # members need not be contiguous
    groups = groups[perm]
    n, n_groups = len(groups), len(sizes)
    for idx in stats.bootstrap_indices(n, n_boot=200, seed=9, groups=groups, allow_small=True):
        times = np.bincount(idx, minlength=n)
        drawn = 0
        for g in np.unique(groups):
            member_times = times[groups == g]
            assert (member_times == member_times[0]).all(), "a group was split"
            drawn += int(member_times[0])
        assert drawn == n_groups


def test_grouped_bootstrap_singletons_equal_ungrouped(normal_200: np.ndarray) -> None:
    grouped = stats.bootstrap_ci(normal_200, seed=2, groups=np.arange(200))
    np.testing.assert_allclose(grouped["ci95"], stats.bootstrap_ci(normal_200, seed=2)["ci95"], rtol=0, atol=1e-12)
    assert grouped["n_groups"] == 200


def test_grouped_bootstrap_widens_ci_for_clustered_data() -> None:
    cluster_means = np.random.default_rng(6).normal(size=10)
    x = np.repeat(cluster_means, 20)  # 10 clusters of 20 identical values
    groups = np.repeat(np.arange(10), 20)
    naive = stats.bootstrap_ci(x, seed=0)
    clustered = stats.bootstrap_ci(x, seed=0, groups=groups)
    assert clustered["n_groups"] == 10 and clustered["n"] == 200
    assert np.diff(clustered["ci95"])[0] > 2 * np.diff(naive["ci95"])[0]
    paired = stats.paired_bootstrap_diff(x, np.zeros(200), seed=0, groups=groups)
    np.testing.assert_allclose(paired["ci95"], clustered["ci95"], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- (6b) unpaired bootstrap (P1-5)


def _two_samples() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12)
    return rng.normal(loc=1.0, size=40), rng.normal(loc=0.2, size=90)


def test_unpaired_bootstrap_deterministic_and_contains_diff() -> None:
    a, b = _two_samples()
    r1 = stats.unpaired_bootstrap_diff(a, b, seed=3)
    assert r1 == stats.unpaired_bootstrap_diff(a, b, seed=3)
    assert r1["ci95"] != stats.unpaired_bootstrap_diff(a, b, seed=4)["ci95"]
    assert r1["diff"] == pytest.approx(a.mean() - b.mean(), abs=1e-12)
    assert r1["estimate_a"] == pytest.approx(a.mean(), abs=1e-12)
    assert r1["estimate_b"] == pytest.approx(b.mean(), abs=1e-12)
    assert r1["ci95"][0] <= r1["diff"] <= r1["ci95"][1]
    assert r1["ci95"][0] > 0  # the samples differ by 0.8 standard deviations
    assert (r1["n"], r1["n_a"], r1["n_b"], r1["n_boot"], r1["seed"]) == (130, 40, 90, 1000, 3)
    assert r1["n_groups_a"] is None and r1["n_groups_b"] is None and r1["n_groups_shared"] is None


def test_unpaired_bootstrap_sign_flips_with_order() -> None:
    a, b = _two_samples()
    ab, ba = stats.unpaired_bootstrap_diff(a, b, seed=0), stats.unpaired_bootstrap_diff(b, a, seed=0)
    assert ba["diff"] == pytest.approx(-ab["diff"], abs=1e-12)
    assert ba["ci95"][1] < 0 < ab["ci95"][0]


def test_unpaired_bootstrap_matches_smoke_test_with_fresh_rng() -> None:
    a, b = _two_samples()
    smoke_ci = _smoke_function("bootstrap_diff_ci")(a, b, np.random.default_rng(9), 1000)
    np.testing.assert_allclose(stats.unpaired_bootstrap_diff(a, b, seed=9)["ci95"], smoke_ci, rtol=0, atol=1e-12)


def test_unpaired_bootstrap_resamples_independently() -> None:
    # Not paired: equal arrays still give a CI of non-zero width (a paired bootstrap would give [0, 0]).
    a = np.random.default_rng(0).normal(size=50)
    res = stats.unpaired_bootstrap_diff(a, a.copy(), seed=0)
    assert res["diff"] == 0.0 and res["ci95"][0] < 0 < res["ci95"][1]
    assert stats.paired_bootstrap_diff(a, a.copy(), seed=0)["ci95"] == [0.0, 0.0]


def test_unpaired_bootstrap_generic_stat_matches_mean() -> None:
    a, b = _two_samples()
    ga, gb = np.arange(40) // 4, np.arange(90) // 5
    fast = stats.unpaired_bootstrap_diff(a, b, seed=1, groups_a=ga, groups_b=gb)
    slow = stats.unpaired_bootstrap_diff(a, b, seed=1, groups_a=ga, groups_b=gb, stat=lambda v: float(np.mean(v)))
    np.testing.assert_allclose(slow["ci95"], fast["ci95"], rtol=0, atol=1e-12)


def test_unpaired_bootstrap_clusters() -> None:
    rng = np.random.default_rng(6)
    a = np.repeat(rng.normal(size=8), 10)  # 8 clusters of 10 identical values
    b = np.repeat(rng.normal(size=12), 10)
    ga = np.repeat([f"k{i}" for i in range(8)], 10)
    gb = np.repeat([f"k{i}" for i in range(6, 18)], 10)  # k6, k7 occur in both samples
    naive = stats.unpaired_bootstrap_diff(a, b, seed=0)
    clustered = stats.unpaired_bootstrap_diff(a, b, seed=0, groups_a=ga, groups_b=gb)
    assert (clustered["n_groups_a"], clustered["n_groups_b"], clustered["n_groups_shared"]) == (8, 12, 2)
    assert clustered["diff"] == pytest.approx(naive["diff"], abs=1e-12)
    assert np.diff(clustered["ci95"])[0] > 2 * np.diff(naive["ci95"])[0]
    # Singleton clusters labelled in item order draw exactly the iid resamples.
    single = stats.unpaired_bootstrap_diff(a, b, seed=0, groups_a=np.arange(80), groups_b=np.arange(120))
    np.testing.assert_allclose(single["ci95"], naive["ci95"], rtol=0, atol=1e-12)


def test_unpaired_bootstrap_empty_small_and_bad_groups() -> None:
    res = stats.unpaired_bootstrap_diff([], [1.0, 2.0])
    assert res["n_a"] == 0 and res["n_b"] == 2 and math.isnan(res["diff"]) and math.isnan(res["ci95"][0])
    assert res["estimate_b"] == pytest.approx(1.5) and math.isnan(res["estimate_a"])
    with pytest.raises(ValueError):
        stats.unpaired_bootstrap_diff([1.0, 2.0], [1.0], n_boot=999)
    assert stats.unpaired_bootstrap_diff([1.0, 2.0], [1.0], n_boot=10, allow_small=True)["n_boot"] == 10
    with pytest.raises(ValueError):
        stats.unpaired_bootstrap_diff([1.0, 2.0], [1.0], groups_a=[0])
    with pytest.raises(TypeError):
        stats.unpaired_bootstrap_diff([1.0, 2.0], [1.0], seed=None)


# --------------------------------------------------------------------------- (7) POPE metrics


def test_pope_metrics_toy_confusion_matrix() -> None:
    gt = ["yes"] * 5 + ["no"] * 5
    pred = ["yes", "yes", "yes", "no", "no"] + ["yes", "no", "no", "no", "no"]  # TP 3 FN 2 | FP 1 TN 4
    res = stats.pope_metrics(gt, pred)
    assert (res["tp"], res["fn"], res["fp"], res["tn"]) == (3, 2, 1, 4)
    assert res["n"] == 10
    assert res["accuracy"] == pytest.approx(0.7, abs=1e-12)
    assert res["precision"] == pytest.approx(0.75, abs=1e-12)
    assert res["recall"] == pytest.approx(0.6, abs=1e-12)
    assert res["f1"] == pytest.approx(2 / 3, abs=1e-12)
    assert res["yes_ratio"] == pytest.approx(0.4, abs=1e-12)
    as_bool = stats.pope_metrics(np.array(gt) == "yes", np.array(pred) == "yes")
    assert as_bool == res


def test_pope_metrics_undefined_and_bad_labels() -> None:
    res = stats.pope_metrics(["yes", "no"], ["no", "no"])
    assert math.isnan(res["precision"]) and res["recall"] == 0.0 and math.isnan(res["f1"])
    with pytest.raises(ValueError):
        stats.pope_metrics(["yes", "maybe"], ["no", "no"])
    with pytest.raises(ValueError):
        stats.pope_metrics(["Yes", "no"], ["no", "no"])


# --------------------------------------------------------------------------- every result reports n


def test_every_result_dict_includes_n() -> None:
    y, s = [0, 1, 1, 0], [0.2, 0.7, 0.6, 0.4]
    assert stats.mcnemar(2, 3)["n"] == 5
    four_items = [
        stats.bootstrap_ci(s, n_boot=10, allow_small=True),
        stats.paired_bootstrap_diff(s, s, n_boot=10, allow_small=True),
        stats.unpaired_bootstrap_diff(s[:2], s[2:], n_boot=10, allow_small=True),
        stats.auroc(y, s),
        stats.precision_at_recall(y, s),
        stats.ece(y, s),
        stats.pope_metrics(y, [0, 1, 0, 0]),
    ]
    assert [r["n"] for r in four_items] == [4] * len(four_items)
