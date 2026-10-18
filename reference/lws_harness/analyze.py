#!/usr/bin/env python3
"""Summarize every POPE run in results/pope/: baseline tables, RQ1 reliance, figures.

    python analyze.py                                  # all models found in results/pope
    python analyze.py --compare-smoke ../smoketest/results/smoke_qwen25vl3b.csv

Shards of one run (<model>.shard1of3.csv, ...) are merged automatically. Outputs go to
results/analysis/: report.md (read this first), per-model summary JSON and reliance CSV,
cross-model tables (CSV) and figures (PNG).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from lws.conditions import COUNTERFACTUALS, REFERENCE
from lws.results import read_results
from lws.stats import N_BOOT, reliance_table, summarize

# Reference palette (dataviz skill, light mode): categorical slots 1-3, text and surface tokens.
SERIES = {"TP": "#2a78d6", "hallucinated (FP)": "#eb6834", "TN": "#1baf7a"}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COND_LABELS = {"gray": "gray", "blur_mild": "blur\nmild", "blur_strong": "blur\nstrong",
               "patch_shuffle": "patch\nshuffle", "random_image": "random\nimage", "no_image": "no\nimage"}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _f(x, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(ci, nd: int = 3) -> str:
    return f"[{_f(ci[0], nd)}, {_f(ci[1], nd)}]"


def find_runs(results_dir: Path) -> dict[str, list[Path]]:
    runs: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(results_dir.glob("*.csv")):
        runs[re.sub(r"\.shard\d+of\d+$", "", p.stem)].append(p)
    return dict(runs)


# --------------------------------------------------------------------------- tables

def baseline_rows(short: str, s: dict) -> list[dict]:
    rows = []
    for split, block in s["by_split"].items():
        r = block["per_condition"].get(REFERENCE)
        if r:
            rows.append({"model": short, "split": split, "n": r["n"], "accuracy": r["accuracy"],
                         "accuracy_ci_lo": r["accuracy_ci95"][0], "accuracy_ci_hi": r["accuracy_ci95"][1],
                         "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
                         "yes_ratio": r["yes_ratio"], "mean_yes_no_mass": r["mean_yes_no_mass"]})
    return rows


def condition_rows(short: str, s: dict, split: str = "all") -> list[dict]:
    block = s["by_split"][split]
    rows = []
    for cond, r in block["per_condition"].items():
        p = block["paired"].get(f"{REFERENCE}_vs_{cond}", {})
        rows.append({"model": short, "split": split, "condition": cond, "n": r["n"], "accuracy": r["accuracy"],
                     "f1": r["f1"], "yes_ratio": r["yes_ratio"], "flip_rate_vs_with_image": p.get("flip_rate"),
                     "mean_kl_vs_with_image": p.get("kl_by_ref_outcome", {}).get("all", {}).get("mean"),
                     "mcnemar_p": p.get("mcnemar", {}).get("p_exact")})
    return rows


def rq1_rows(short: str, s: dict, split: str = "all") -> list[dict]:
    rel = s["reliance"][split]
    if "contrasts" not in rel:
        return []
    rows = []
    for metric in ("reliance_flip_all6", "reliance_kl_all6", "reliance_flip_visual5", "reliance_kl_visual5",
                   *[f"{k}_{c}" for k in ("flip", "kl") for c in COUNTERFACTUALS]):
        g = rel["groups"]
        fp_tn, fp_ok = rel["contrasts"]["fp_vs_tn"][metric], rel["contrasts"]["fp_vs_correct"][metric]
        fp_tp = rel["contrasts"]["fp_vs_tp"][metric]
        row = {"model": short, "split": split, "metric": metric,
               "n_correct": g["correct"][metric]["n"], "n_fp": g["hallucinated (FP)"][metric]["n"],
               "n_tn": g["TN"][metric]["n"], "n_tp": g["TP"][metric]["n"],
               "mean_correct": g["correct"][metric]["mean"], "mean_tn": g["TN"][metric]["mean"],
               "mean_fp": g["hallucinated (FP)"][metric]["mean"], "mean_tp": g["TP"][metric]["mean"],
               "fp_minus_tp": fp_tp["diff"], "fp_minus_tp_ci_lo": fp_tp["diff_ci95"][0],
               "fp_minus_tp_ci_hi": fp_tp["diff_ci95"][1],
               "fp_minus_tn": fp_tn["diff"], "fp_minus_tn_ci_lo": fp_tn["diff_ci95"][0],
               "fp_minus_tn_ci_hi": fp_tn["diff_ci95"][1],
               "fp_vs_tn_rel_reduction": fp_tn["rel_reduction"],
               "fp_vs_tn_rel_reduction_ci_lo": fp_tn["rel_reduction_ci95"][0],
               "fp_vs_tn_rel_reduction_ci_hi": fp_tn["rel_reduction_ci95"][1],
               "fp_vs_correct_rel_reduction": fp_ok["rel_reduction"],
               "fp_vs_correct_rel_reduction_ci_lo": fp_ok["rel_reduction_ci95"][0],
               "fp_vs_correct_rel_reduction_ci_hi": fp_ok["rel_reduction_ci95"][1]}
        if metric in rel["robustness"]:
            for name, r in rel["robustness"][metric].items():
                row[f"{name}"] = r["diff"]
                row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = r["ci95"]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- figures

def _style(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def reliance_figure(summaries: dict[str, dict], kind: str, out: Path) -> Path | None:
    """Dot + 95% CI per condition and outcome group, one panel per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m, s in summaries.items() if "groups" in s["reliance"]["all"]]
    if not models:
        return None
    ylabel = "flip rate vs with_image" if kind == "flip" else "KL(with_image || condition), nats"
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models) + 0.6, 3.6), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    offsets = {"TP": -0.2, "hallucinated (FP)": 0.0, "TN": 0.2}
    for ax, m in zip(axes[0], models):
        groups = summaries[m]["reliance"]["all"]["groups"]
        for gname, color in SERIES.items():
            ys, lo, hi, xs = [], [], [], []
            for i, c in enumerate(COUNTERFACTUALS):
                r = groups[gname][f"{kind}_{c}"]
                if r["n"] and r["mean"] is not None and not math.isnan(r["mean"]):
                    xs.append(i + offsets[gname])
                    ys.append(r["mean"])
                    lo.append(r["mean"] - r["ci95"][0])
                    hi.append(r["ci95"][1] - r["mean"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=6, color=color, ecolor=color, elinewidth=1.5,
                        capsize=0, label=gname, markeredgecolor=SURFACE, markeredgewidth=1)
        counts = {g: groups[g][f"{kind}_{COUNTERFACTUALS[0]}"]["n"] for g in SERIES}
        ax.set_xticks(range(len(COUNTERFACTUALS)), [COND_LABELS[c] for c in COUNTERFACTUALS])
        ax.set_title(m, color=INK, fontsize=10, loc="left", pad=16)
        ax.text(0, 1.01, "n: " + ", ".join(f"{g.split(' ')[0]} {n}" for g, n in counts.items()),
                transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom", ha="left")
        _style(ax, ylabel if ax is axes[0][0] else "")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.suptitle(f"RQ1: {'answer flips' if kind == 'flip' else 'answer-distribution shift'} under each "
                 "counterfactual, by with_image outcome (POPE, all splits; dots = mean, bars = 95% CI)",
                 color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def condition_figure(cond_df: pd.DataFrame, metric: str, ylabel: str, out: Path) -> Path | None:
    """Bars per condition, one panel per model (accuracy or yes-ratio)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(cond_df["model"]))
    if not models:
        return None
    order = [REFERENCE, *COUNTERFACTUALS]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models) + 0.6, 3.2), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, m in zip(axes[0], models):
        d = cond_df[cond_df["model"] == m].set_index("condition").reindex([c for c in order if c in
                                                                           set(cond_df[cond_df["model"] == m]["condition"])])
        xs = np.arange(len(d))
        ax.bar(xs, d[metric], width=0.62, color=SERIES["TP"], edgecolor=SURFACE, linewidth=2)
        for x, v in zip(xs, d[metric]):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK_2)
        if metric == "yes_ratio":
            ax.axhline(0.5, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=3)
        ax.set_xticks(xs, [COND_LABELS.get(c, "with\nimage") for c in d.index])
        ax.set_ylim(0, 1.08)
        ax.set_title(m, color=INK, fontsize=10, loc="left", pad=14)
        _style(ax, ylabel if ax is axes[0][0] else "")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- report

def compare_smoke(df: pd.DataFrame, smoke_csv: Path) -> str:
    """Agreement between this harness and the smoke test on the questions both scored."""
    smoke = read_results(smoke_csv)
    keys = ["split", "question_id", "condition"]
    both = df.merge(smoke, on=keys, suffixes=("", "_smoke"))
    both = both[both["model"] == both["model_smoke"]]
    if both.empty:
        return "No overlapping rows between the harness and the smoke-test CSV.\n"
    lines = [f"Harness vs smoke test on {len(both)} shared (question, condition) rows "
             f"({both['device'].iloc[0] or 'unrecorded'} vs the smoke test's machine):", ""]
    lines.append("| condition | n | answer agreement | max abs diff p_yes | corr p_yes | acc harness | acc smoke |")
    lines.append("|---|---|---|---|---|---|---|")
    for c, g in both.groupby("condition"):
        corr = np.corrcoef(g["p_yes"], g["p_yes_smoke"])[0, 1] if len(g) > 2 else math.nan
        lines.append(f"| {c} | {len(g)} | {(g['pred_answer'] == g['pred_answer_smoke']).mean():.3f} | "
                     f"{(g['p_yes'] - g['p_yes_smoke']).abs().max():.4f} | {_f(corr)} | "
                     f"{g['correct'].mean():.3f} | {g['correct_smoke'].mean():.3f} |")
    return "\n".join(lines) + "\n"


def report_md(summaries: dict[str, dict], base: pd.DataFrame, cond: pd.DataFrame, rq1: pd.DataFrame,
              smoke_note: str) -> str:
    L = ["# POPE baseline and RQ1 report", ""]
    L += ["## 1. POPE baseline (with_image)", "",
          "| model | split | n | accuracy [95% CI] | precision | recall | F1 | yes-ratio |", "|---|---|---|---|---|---|---|---|"]
    for r in base.itertuples():
        L.append(f"| {r.model} | {r.split} | {r.n} | {_f(r.accuracy)} [{_f(r.accuracy_ci_lo)}, {_f(r.accuracy_ci_hi)}] | "
                 f"{_f(r.precision)} | {_f(r.recall)} | {_f(r.f1)} | {_f(r.yes_ratio)} |")
    if len(cond):
        L += ["", "## 2. All conditions (all splits pooled)", "",
              "| model | condition | accuracy | F1 | yes-ratio | flip rate vs with_image | mean KL | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
        for r in cond.itertuples():
            L.append(f"| {r.model} | {r.condition} | {_f(r.accuracy)} | {_f(r.f1)} | {_f(r.yes_ratio)} | "
                     f"{_f(r.flip_rate_vs_with_image)} | {_f(r.mean_kl_vs_with_image)} | "
                     f"{'' if r.mcnemar_p is None or pd.isna(r.mcnemar_p) else f'{r.mcnemar_p:.2g}'} |")
    if len(rq1):
        tp_col = "fp_minus_tp_within_confidence_quintiles"
        L += ["", "## 3. RQ1: do hallucinated answers depend on the image less? (all splits pooled)", "",
              "Reliance = answer flips (flip) or KL shift (kl) against with_image, per counterfactual or averaged "
              "(all6 = all six counterfactuals; visual5 = without no_image). FP = hallucination (said yes, object "
              "absent); TP = said yes, object present.", "",
              "### 3a. Primary contrast: FP vs TP (same 'yes' answer, object absent vs present)", "",
              "Negative FP - TP = hallucinations move less when the image changes (the RQ1 hypothesis). "
              "The last column compares FP with TP of similar confidence (quintiles of the 'yes' answers).", "",
              "| model | metric | n FP / TP | FP | TP | FP - TP [95% CI] | FP - TP within confidence quintiles [95% CI] |",
              "|---|---|---|---|---|---|---|"]
        for r in rq1[~rq1["metric"].str.endswith("all6")].itertuples():
            L.append(f"| {r.model} | {r.metric} | {r.n_fp} / {r.n_tp} | {_f(r.mean_fp)} | {_f(r.mean_tp)} | "
                     f"{_f(r.fp_minus_tp)} [{_f(r.fp_minus_tp_ci_lo)}, {_f(r.fp_minus_tp_ci_hi)}] | "
                     f"{_f(getattr(r, tp_col))} [{_f(getattr(r, tp_col + '_ci_lo'))}, "
                     f"{_f(getattr(r, tp_col + '_ci_hi'))}] |")
        rq1_agg = rq1[rq1["metric"].str.startswith("reliance_")]
        L += ["", "### 3b. FP vs TN and FP vs correct (answer direction differs; read with care)", "",
              "FP answered 'yes' and TN 'no'. Gray and random images push both models towards 'no', so 'yes' "
              "answers flip under them whatever the image contributed; this contrast mostly measures answer "
              "direction, not reliance.", "",
              "| model | metric | n FP / TN / correct | FP | TN | correct | FP - TN [95% CI] | FP lower than TN by [95% CI] | "
              "FP lower than correct by [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rq1_agg.itertuples():
            L.append(f"| {r.model} | {r.metric} | {r.n_fp} / {r.n_tn} / {r.n_correct} | {_f(r.mean_fp)} | "
                     f"{_f(r.mean_tn)} | {_f(r.mean_correct)} | {_f(r.fp_minus_tn)} [{_f(r.fp_minus_tn_ci_lo)}, "
                     f"{_f(r.fp_minus_tn_ci_hi)}] | {_f(100 * r.fp_vs_tn_rel_reduction, 0)}% "
                     f"[{_f(100 * r.fp_vs_tn_rel_reduction_ci_lo, 0)}, {_f(100 * r.fp_vs_tn_rel_reduction_ci_hi, 0)}] | "
                     f"{_f(100 * r.fp_vs_correct_rel_reduction, 0)}% [{_f(100 * r.fp_vs_correct_rel_reduction_ci_lo, 0)}, "
                     f"{_f(100 * r.fp_vs_correct_rel_reduction_ci_hi, 0)}] |")
        L += ["", "Robustness (visual5 metrics; FP - TN within strata, weighted by FP count):", "",
              "| model | metric | within prior-agreement strata [95% CI] | within confidence quintiles [95% CI] |",
              "|---|---|---|---|"]
        for r in rq1_agg[rq1_agg["metric"].str.endswith("visual5")].itertuples():
            a = "fp_minus_tn_within_prior_agreement"
            b = "fp_minus_tn_within_confidence_quintiles"
            L.append(f"| {r.model} | {r.metric} | {_f(getattr(r, a))} [{_f(getattr(r, a + '_ci_lo'))}, "
                     f"{_f(getattr(r, a + '_ci_hi'))}] | {_f(getattr(r, b))} [{_f(getattr(r, b + '_ci_lo'))}, "
                     f"{_f(getattr(r, b + '_ci_hi'))}] |")
        L += ["", "Prior agreement rate (with_image answer == no_image answer) by group:", ""]
        for m, s in summaries.items():
            pa = s["reliance"]["all"].get("prior_agreement_rate")
            if pa:
                L.append(f"- {m}: " + ", ".join(f"{g} {_f(v, 2)}" for g, v in pa.items()))
    L += ["", "## 4. Checks", ""]
    for m, s in summaries.items():
        gc = s["greedy_check"]
        t = s["timing"]
        L.append(f"- **{m}**: greedy check {gc['agree']}/{gc['n']} agree; {_f(t['s_per_image_forward'], 2)} s per image "
                 f"pass, {_f(t['s_per_text_forward'], 2)} s per text-only pass; {_f(t['total_forward_hours'], 2)} h of "
                 f"forward passes; dtypes {s['dtype_counts']}; devices {s['device_counts']}")
        for w in s["warnings"]:
            L.append(f"  - WARNING: {w}")
    if smoke_note:
        L += ["", "## 5. Harness vs smoke test", "", smoke_note]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results/pope")
    p.add_argument("--out-dir", default="results/analysis")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare-smoke", default=None, help="the smoke test's CSV, to check the harness reproduces it")
    args = p.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(Path(args.results_dir))
    if not runs:
        raise SystemExit(f"no result CSVs in {args.results_dir}")
    summaries, base, cond, rq1, smoke_note = {}, [], [], [], ""
    for short, paths in runs.items():
        df = read_results(paths)
        for model_id in sorted(set(df["model"])):
            d = df[df["model"] == model_id]
            s = summarize(d, n_boot=args.n_boot, seed=args.seed)
            s["meta"] = {"model": model_id, "files": [str(p) for p in paths], "rows": len(d)}
            summaries[short] = s
            (out / f"{short}_summary.json").write_text(json.dumps(_jsonable(s), indent=2))
            rt = reliance_table(d)
            if len(rt):
                rt.to_csv(out / f"{short}_reliance.csv", index=False)
            base += baseline_rows(short, s)
            cond += condition_rows(short, s)
            rq1 += rq1_rows(short, s)
            if args.compare_smoke and "qwen" in model_id.lower():
                smoke_note = compare_smoke(d, Path(args.compare_smoke))
    base_df, cond_df, rq1_df = pd.DataFrame(base), pd.DataFrame(cond), pd.DataFrame(rq1)
    base_df.to_csv(out / "pope_baseline.csv", index=False)
    cond_df.to_csv(out / "pope_conditions.csv", index=False)
    rq1_df.to_csv(out / "rq1_reliance_contrasts.csv", index=False)
    figs = [reliance_figure(summaries, "flip", out / "fig_rq1_flip.png"),
            reliance_figure(summaries, "kl", out / "fig_rq1_kl.png")]
    if cond_df["condition"].nunique() > 1:
        figs += [condition_figure(cond_df, "accuracy", "POPE accuracy", out / "fig_conditions_accuracy.png"),
                 condition_figure(cond_df, "yes_ratio", "share of 'yes' answers (dashed: 0.5)", out / "fig_conditions_yes_ratio.png")]
    report = report_md(summaries, base_df, cond_df, rq1_df, smoke_note)
    (out / "report.md").write_text(report)
    print(report)
    print("wrote", out, "figures:", [str(f) for f in figs if f])
    return out


if __name__ == "__main__":
    main()
