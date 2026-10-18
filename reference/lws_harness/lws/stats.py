"""POPE metrics, paired condition comparisons and RQ1 reliance scores.

bootstrap_ci, bootstrap_diff_ci, kl_two_way, mcnemar, classification and paired are the
smoke test's functions, unchanged. The reliance section is new (RQ1).

Reliance definitions (per question, against the with_image answer):
    flip_c      1 if the yes/no answer under counterfactual c differs from with_image
    kl_c        KL(P_with || P_c) in nats on the 2-way yes/no softmax
    reliance_flip_all6 / reliance_kl_all6   mean over the six counterfactuals
    reliance_flip_visual5 / reliance_kl_visual5   mean over the five that still show an image
                (no_image left out; used where no_image would be circular, see stratified_diff)
Outcome groups use the with_image answer: TP, TN, FP (hallucination: said yes, object
absent), FN, and correct = TP + TN.

Primary RQ1 contrast: FP vs TP. Both answered 'yes', so they differ only in whether the
object is there. FP vs TN (and vs correct) also changes the answer direction, and the
counterfactuals are not neutral: gray and random images push both models towards 'no', so
'yes' answers flip under them far more often than 'no' answers whatever the image did.
"""
from __future__ import annotations

import ast
import math

import numpy as np
import pandas as pd

from .conditions import COUNTERFACTUALS, REFERENCE
from .models import first_word

N_BOOT = 1000
VISUAL_CF = [c for c in COUNTERFACTUALS if c != "no_image"]


# --------------------------------------------------------------------------- smoke-test statistics

def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [math.nan, math.nan]
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    """95% CI for mean(a) - mean(b), resampling the two groups independently."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return [math.nan, math.nan]
    diff = (a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
            - b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1))
    return [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


def kl_two_way(yes_p, no_p, yes_q, no_q) -> np.ndarray:
    """KL(P || Q) in nats between the 2-way softmaxes of (yes, no) logit pairs."""
    lp = np.stack([np.asarray(yes_p, float), np.asarray(no_p, float)], axis=1)
    lq = np.stack([np.asarray(yes_q, float), np.asarray(no_q, float)], axis=1)
    lp = lp - np.logaddexp(lp[:, :1], lp[:, 1:])
    lq = lq - np.logaddexp(lq[:, :1], lq[:, 1:])
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def mcnemar(b: int, c: int) -> dict:
    """b: correct only in the reference condition; c: correct only in the other condition."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_exact": 1.0, "chi2_cc": 0.0, "p_chi2_cc": 1.0}
    p_exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "p_exact": p_exact, "chi2_cc": chi2, "p_chi2_cc": math.erfc(math.sqrt(chi2 / 2))}


def classification(g: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    y = g["gt_answer"].eq("yes").to_numpy()
    p = g["pred_answer"].eq("yes").to_numpy()
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else math.nan
    return {
        "n": len(g), "accuracy": (tp + tn) / len(g), "accuracy_ci95": bootstrap_ci(y == p, rng, n_boot),
        "precision": precision, "recall": recall, "f1": f1, "yes_ratio": float(p.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "mean_yes_no_mass": float(g["yes_no_mass"].mean()),
        "frac_yes_no_mass_below_0.5": float((g["yes_no_mass"] < 0.5).mean()),
        "top_tokens": g["top_token"].value_counts().head(5).to_dict(),
        "n_visual_tokens": sorted(int(v) for v in g["n_visual_tokens"].unique()),
    }


def paired(both: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """`both` joins the reference (_ref) and other (_cond) condition rows of the same questions."""
    kl = kl_two_way(both["yes_logit_ref"], both["no_logit_ref"], both["yes_logit_cond"], both["no_logit_cond"])
    gt_yes = both["gt_answer_ref"].eq("yes").to_numpy()
    pred_yes = both["pred_answer_ref"].eq("yes").to_numpy()
    groups = {
        "all": np.ones(len(both), dtype=bool),
        "correct": gt_yes == pred_yes,
        "false_positive": ~gt_yes & pred_yes,  # hallucination: said yes, object absent
        "false_negative": gt_yes & ~pred_yes,
        "true_positive": gt_yes & pred_yes,
        "true_negative": ~gt_yes & ~pred_yes,
    }
    kl_stats = {
        name: {"n": int(m.sum()),
               "mean": float(kl[m].mean()) if m.any() else math.nan,
               "mean_ci95": bootstrap_ci(kl[m], rng, n_boot),
               "median": float(np.median(kl[m])) if m.any() else math.nan}
        for name, m in groups.items()
    }
    fp_kl, tn_kl = kl[groups["false_positive"]], kl[groups["true_negative"]]
    ref_ok = both["correct_ref"].to_numpy() == 1
    cond_ok = both["correct_cond"].to_numpy() == 1
    return {
        "n_pairs": len(both),
        "flip_rate": float((both["pred_answer_ref"] != both["pred_answer_cond"]).mean()),
        "kl_definition": "KL(P_ref || P_cond) in nats on the 2-way yes/no softmax; groups use the ref outcome",
        "kl_by_ref_outcome": kl_stats,
        # Clean hallucination contrast: FP and TN are both absent-object questions.
        "kl_fp_minus_tn": {
            "diff": float(fp_kl.mean() - tn_kl.mean()) if len(fp_kl) and len(tn_kl) else math.nan,
            "ci95": bootstrap_diff_ci(fp_kl, tn_kl, rng, n_boot),
        },
        "mcnemar": mcnemar(int((ref_ok & ~cond_ok).sum()), int((~ref_ok & cond_ok).sum())),
    }


def condition_summary(df: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT,
                      reference: str = REFERENCE) -> dict:
    """The smoke test's per-condition and paired blocks, for one slice of rows (a split, or all)."""
    order = [c for c in [reference, *COUNTERFACTUALS] if c in set(df["condition"])]
    out: dict = {"per_condition": {}, "paired": {}}
    for cond in order:
        out["per_condition"][cond] = classification(df[df["condition"] == cond], rng, n_boot)
    keyed = {c: df[df["condition"] == c].set_index(["split", "question_id"]) for c in order}
    if reference in keyed:
        for cond in order:
            if cond == reference:
                continue
            both = keyed[reference].join(keyed[cond], how="inner", lsuffix="_ref", rsuffix="_cond")
            if len(both):
                out["paired"][f"{reference}_vs_{cond}"] = paired(both, rng, n_boot)
    return out


# --------------------------------------------------------------------------- RQ1 reliance

def outcome(gt: pd.Series, pred: pd.Series) -> pd.Series:
    g, p = gt.eq("yes"), pred.eq("yes")
    return pd.Series(np.select([g & p, ~g & ~p, ~g & p, g & ~p], ["TP", "TN", "FP", "FN"], default=""), index=gt.index)


def reliance_table(df: pd.DataFrame, reference: str = REFERENCE) -> pd.DataFrame:
    """One row per question that has the reference and all six counterfactuals."""
    keyed = {c: g.set_index(["split", "question_id"]) for c, g in df.groupby("condition")}
    if reference not in keyed:
        return pd.DataFrame()
    ref = keyed[reference]
    present = [c for c in COUNTERFACTUALS if c in keyed]
    out = ref[["image_id", "gt_answer", "pred_answer", "p_yes", "correct"]].copy()
    out["outcome"] = outcome(ref["gt_answer"], ref["pred_answer"])
    out["ref_confidence"] = (ref["p_yes"] - 0.5).abs() * 2
    for c in present:
        cond = keyed[c].reindex(ref.index)
        out[f"pred_{c}"] = cond["pred_answer"]
        out[f"flip_{c}"] = (cond["pred_answer"] != ref["pred_answer"]).astype(float).where(cond["pred_answer"].notna())
        out[f"kl_{c}"] = pd.Series(kl_two_way(ref["yes_logit"], ref["no_logit"], cond["yes_logit"],
                                              cond["no_logit"]), index=ref.index)
    out = out.dropna(subset=[f"flip_{c}" for c in present])
    if len(present) == len(COUNTERFACTUALS):
        for kind in ("flip", "kl"):
            out[f"reliance_{kind}_all6"] = out[[f"{kind}_{c}" for c in COUNTERFACTUALS]].mean(axis=1)
            out[f"reliance_{kind}_visual5"] = out[[f"{kind}_{c}" for c in VISUAL_CF]].mean(axis=1)
        out["prior_agree"] = out["pred_no_image"] == out["pred_answer"]
    return out.reset_index()


GROUPS = {
    "correct": lambda t: t["outcome"].isin(["TP", "TN"]),
    "hallucinated (FP)": lambda t: t["outcome"].eq("FP"),
    "TN": lambda t: t["outcome"].eq("TN"),
    "TP": lambda t: t["outcome"].eq("TP"),
    "FN": lambda t: t["outcome"].eq("FN"),
}


def _boot_means(x: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    return x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)


def contrast(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """mean(a) - mean(b) and the relative reduction 1 - mean(a)/mean(b), each with a 95% bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    res = {"n_a": len(a), "n_b": len(b), "mean_a": float(a.mean()) if len(a) else math.nan,
           "mean_b": float(b.mean()) if len(b) else math.nan}
    if len(a) < 2 or len(b) < 2:
        return {**res, "diff": math.nan, "diff_ci95": [math.nan] * 2, "rel_reduction": math.nan,
                "rel_reduction_ci95": [math.nan] * 2}
    ma, mb = _boot_means(a, rng, n_boot), _boot_means(b, rng, n_boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(mb != 0, 1 - ma / np.where(mb != 0, mb, 1), np.nan)
    return {**res, "diff": res["mean_a"] - res["mean_b"],
            "diff_ci95": [float(np.percentile(ma - mb, 2.5)), float(np.percentile(ma - mb, 97.5))],
            "rel_reduction": 1 - res["mean_a"] / res["mean_b"] if res["mean_b"] else math.nan,
            "rel_reduction_ci95": [float(np.nanpercentile(rel, 2.5)), float(np.nanpercentile(rel, 97.5))]}


def stratified_diff(values: np.ndarray, a: np.ndarray, b: np.ndarray, strata: np.ndarray,
                    rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """mean(a) - mean(b) within each stratum, averaged with weights = a's count per stratum.

    Strata with fewer than 2 members of either group are skipped. The bootstrap resamples
    each group within each stratum.
    """
    values = np.asarray(values, float)
    cells, weights, per = [], [], {}
    for s in pd.unique(strata):
        va, vb = values[a & (strata == s)], values[b & (strata == s)]
        per[str(s)] = {"n_a": len(va), "n_b": len(vb),
                       "diff": float(va.mean() - vb.mean()) if len(va) and len(vb) else math.nan}
        if len(va) >= 2 and len(vb) >= 2:
            cells.append((va, vb))
            weights.append(len(va))
    if not cells:
        return {"diff": math.nan, "ci95": [math.nan] * 2, "n_a_used": 0, "per_stratum": per}
    w = np.asarray(weights, float) / sum(weights)
    point = float(sum(wi * (va.mean() - vb.mean()) for wi, (va, vb) in zip(w, cells)))
    boots = sum(wi * (_boot_means(va, rng, n_boot) - _boot_means(vb, rng, n_boot)) for wi, (va, vb) in zip(w, cells))
    return {"diff": point, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_a_used": int(sum(weights)), "per_stratum": per}


def reliance_summary(t: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """RQ1 numbers for one reliance table (a split, or all splits pooled)."""
    if t.empty or "reliance_kl_all6" not in t:
        return {"note": "needs with_image and all six counterfactuals"}
    metrics = ["reliance_flip_all6", "reliance_kl_all6", "reliance_flip_visual5", "reliance_kl_visual5",
               *[f"flip_{c}" for c in COUNTERFACTUALS], *[f"kl_{c}" for c in COUNTERFACTUALS]]
    masks = {g: f(t).to_numpy() for g, f in GROUPS.items()}
    groups = {g: {m: {"n": int(mk.sum()), "mean": float(t.loc[mk, m].mean()) if mk.any() else math.nan,
                      "ci95": bootstrap_ci(t.loc[mk, m].to_numpy(), rng, n_boot)} for m in metrics}
              for g, mk in masks.items()}
    fp, tn, ok, tp = masks["hallucinated (FP)"], masks["TN"], masks["correct"], masks["TP"]
    contrasts = {
        "fp_vs_tp": {m: contrast(t.loc[fp, m], t.loc[tp, m], rng, n_boot) for m in metrics},
        "fp_vs_tn": {m: contrast(t.loc[fp, m], t.loc[tn, m], rng, n_boot) for m in metrics},
        "fp_vs_correct": {m: contrast(t.loc[fp, m], t.loc[ok, m], rng, n_boot) for m in metrics},
    }
    # Robustness. (1) Prior agreement: FP answers 'yes' and the text-only prior mostly says
    # 'yes' too, so FP agrees with the prior far more often than TN does, and agreement alone
    # lowers flip and KL. Comparing FP with TN within 'agrees with the no-image answer' strata
    # (visual5 metrics, which exclude no_image itself) removes that. (2) Confidence: KL on a
    # 2-way softmax is small when P_with is near 0.5, and FP answers tend to be less confident.
    conf_bins = pd.qcut(t["ref_confidence"].rank(method="first"), 5, labels=False).to_numpy() \
        if len(t) >= 5 else np.zeros(len(t), int)
    # FP vs TP within confidence quintiles of the 'yes' answers: FP answers are less confident,
    # and low-confidence answers flip more easily under any perturbation.
    yes = fp | tp
    yes_bins = np.full(len(t), -1)
    if yes.sum() >= 5:
        yes_bins[yes] = pd.qcut(t.loc[yes, "ref_confidence"].rank(method="first"), 5, labels=False).to_numpy()
    robust = {}
    for m in metrics:
        if m.startswith("reliance_") and m.endswith("all6"):
            continue
        robust.setdefault(m, {})["fp_minus_tp_within_confidence_quintiles"] = \
            stratified_diff(t[m].to_numpy(), fp, tp, yes_bins, rng, n_boot)
    for m in ("reliance_flip_visual5", "reliance_kl_visual5"):
        v = t[m].to_numpy()
        robust[m] |= {
            "fp_minus_tn_within_prior_agreement": stratified_diff(v, fp, tn, t["prior_agree"].to_numpy(), rng, n_boot),
            "fp_minus_tn_within_confidence_quintiles": stratified_diff(v, fp, tn, conf_bins, rng, n_boot),
        }
    return {"n_questions": len(t), "group_counts": {g: int(mk.sum()) for g, mk in masks.items()},
            "prior_agreement_rate": {g: float(t.loc[mk, "prior_agree"].mean()) if mk.any() else math.nan
                                     for g, mk in masks.items()},
            "groups": groups, "contrasts": contrasts, "robustness": robust}


# --------------------------------------------------------------------------- whole-model summary

def summarize(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    splits = sorted(set(df["split"]))
    out: dict = {"splits": splits, "by_split": {}, "reliance": {}}
    for s in [*splits, "all"]:
        part = df if s == "all" else df[df["split"] == s]
        out["by_split"][s] = condition_summary(part, rng, n_boot)
        out["reliance"][s] = reliance_summary(reliance_table(part), rng, n_boot)

    conds = [c for c in [REFERENCE, *COUNTERFACTUALS] if c in set(df["condition"])]
    image_rows = df[df["n_visual_tokens"] > 0]["runtime_s"]
    text_rows = df[df["n_visual_tokens"] == 0]["runtime_s"]
    out["timing"] = {
        "mean_s_per_forward": {c: float(df[df["condition"] == c]["runtime_s"].mean()) for c in conds},
        "s_per_image_forward": float(image_rows.mean()) if len(image_rows) else math.nan,
        "s_per_text_forward": float(text_rows.mean()) if len(text_rows) else math.nan,
        "total_forward_hours": float(df["runtime_s"].sum() / 3600),
    }
    out["dtype_counts"] = {f"{c}/{d}": int(n) for (c, d), n in df.groupby(["condition", "dtype"]).size().items()}
    out["device_counts"] = {str(d or "unrecorded"): int(n) for d, n in df["device"].value_counts().items()}

    g = df[df["greedy_text"] != ""]
    disagreements = []
    for r in g.itertuples():
        text = ast.literal_eval(r.greedy_text)
        if first_word(text) != r.pred_answer:
            disagreements.append({"split": r.split, "question_id": r.question_id, "condition": r.condition,
                                  "greedy_text": text, "logit_answer": r.pred_answer, "p_yes": r.p_yes,
                                  "yes_no_mass": r.yes_no_mass})
    out["greedy_check"] = {"n": len(g), "agree": len(g) - len(disagreements), "disagreements": disagreements}
    low = {c: float(df[df["condition"] == c]["yes_no_mass"].mean()) for c in conds}
    out["warnings"] = [f"{c}: mean yes/no probability mass {m:.2f} < 0.9; the 2-way softmax may miss the "
                       f"model's actual answer tokens" for c, m in low.items() if m < 0.9]
    if disagreements:
        out["warnings"].append(f"greedy check: {len(disagreements)}/{len(g)} generations disagree with the logit answer")
    return out
