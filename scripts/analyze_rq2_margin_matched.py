"""Margin-matched FP vs TP knockout contrasts for RQ2 (the RQ2 half of the margin-confound check).

The registered RQ2 contrast (scripts/analyze_rq2.py, rq2_contrasts_by_layer.csv, report Table 14) compares the
knockout drop -delta log p(gt) of FP and TP answers at each layer. Two things make that contrast hard to read:

1. Margin. FP answers start near p(yes) = 0.5, TP answers near 1, where log p(gt) saturates. RQ1 removed this by
   matching each FP with TP answers that started at a similar yes-no logit gap (scripts/analyze_confidence_matched.py).
   This script applies the same matching (vlmhall.matching, same bins, weights and bootstrap) per layer.
2. Sign. log p(gt) is signed by the ground truth: gt is "no" for FP and "yes" for TP. If knockout moves both answers'
   yes-no gap g by the same amount dg, then drop_FP ~ sigma(g) dg and drop_TP ~ -sigma(-g) dg, so
   drop_FP - drop_TP ~ dg: the drop contrast is non-zero even when the layer treats FP and TP identically. The
   matched drop contrast is reported for continuity with Table 14, but it is not a test of a hallucination-specific
   effect.

So the primary metric here is the signed gap shift: gap_shift = g(knockout at layer l) - g(unmasked), in yes-no
logits (negative = toward "no"). Both groups answered "yes", so a gap shift means the same for both, and the matched
FP minus TP gap shift asks: at the same starting margin, does knocking out the image at this layer move a
hallucinated "yes" differently from a correct "yes"?

Per model and layer, for metric in (gap_shift, drop): raw and matched FP minus TP with 95% unpaired cluster-bootstrap
CIs by item_key (vlmhall.matching.contrast). Groups are the ones of scripts/analyze_rq2.py: vlmhall.rq2.prepare labels
each question from its own eager rq2_unmasked row. Bin edges = quantiles of the FP unmasked gap (--n-bins, default
5), fixed once per model. The raw drop contrast must reproduce rq2_contrasts_by_layer.csv (FP_vs_TP, drop) exactly,
or the script exits 1. With ~30 layers per model, about 5% of per-layer CIs exclude zero by chance; the summary
reports that expectation next to the counts. CPU only: no model, dataset or network.

Outputs in --out (default results/<model>/rq2), stem <manifest> (+ "_bins<N>" when --n-bins is not 5, + "_limit<K>"):
- rq2_margin_matched_<stem>.csv: one row per (layer, metric).
- rq2_margin_matched_<stem>.meta.json: settings, inputs + sha256, bin balance, per-metric summary, checks.
- analyze_rq2_margin_matched_<stem>.log: the run log (appended).

    .venv/Scripts/python scripts/analyze_rq2_margin_matched.py --model qwen
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall import models, rq2  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.matching import bin_balance, contrast  # noqa: E402
from vlmhall.rq1 import json_clean  # noqa: E402
from vlmhall.scoring import logit_gap  # noqa: E402
from vlmhall.stats import N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.analyze_rq2_margin_matched")

SCRIPT = "scripts/analyze_rq2_margin_matched.py"
KEY = list(rq2.KEY)
METRICS = ("gap_shift", "drop")  # gap_shift is primary (see the module docstring)
DEFAULT_N_BINS = 5
CHECK_TOLERANCE = 1e-9
CHANCE_RATE = 0.05


def knockout_table(rows: pd.DataFrame, data: rq2.RQ2Data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(questions with the unmasked gap, knockout rows with gap, drop and gap_shift); groups from data."""
    logits = rows[KEY + ["condition", "yes_logit", "no_logit"]].copy()
    logits["yes_logit"] = pd.to_numeric(logits["yes_logit"])
    logits["no_logit"] = pd.to_numeric(logits["no_logit"])
    logits["g"] = logit_gap(logits["yes_logit"], logits["no_logit"])
    logits = logits.drop_duplicates(KEY + ["condition"], keep="last").set_index(KEY + ["condition"])["g"]

    q = data.questions[KEY + ["item_key", "outcome"]].copy()
    q["gap"] = logits.reindex(pd.MultiIndex.from_frame(q[KEY].assign(condition=rq2.UNMASKED))).to_numpy()
    if q["gap"].isna().any():
        raise ValueError(f"{int(q['gap'].isna().sum())} questions have no {rq2.UNMASKED} logits")

    k = data.knockout[KEY + ["item_key", "outcome", "layer", "delta_logp_gt"]].copy()
    k["condition"] = [rq2.knockout_condition(int(x)) for x in k["layer"]]
    k["g_knock"] = logits.reindex(pd.MultiIndex.from_frame(k[KEY + ["condition"]])).to_numpy()
    if k["g_knock"].isna().any():
        raise ValueError(f"{int(k['g_knock'].isna().sum())} knockout rows have no logits")
    k = k.merge(q[KEY + ["gap"]], on=KEY, how="left")
    k["gap_shift"] = k["g_knock"] - k["gap"]
    k["drop"] = -pd.to_numeric(k["delta_logp_gt"])
    return q, k


def layer_table(k: pd.DataFrame, edges: np.ndarray, n_layers: int, n_boot: int, seed: int) -> pd.DataFrame:
    recs = []
    for layer in range(n_layers):
        d = k[k["layer"] == layer]
        fp, tp = d[d["outcome"] == "FP"], d[d["outcome"] == "TP"]
        for met in METRICS:
            r = contrast(fp, tp, met, edges, n_boot, seed)
            recs.append({"layer": layer, "rel_depth_start": layer / n_layers, "rel_depth_end": (layer + 1) / n_layers,
                         "metric": met, "primary": met == METRICS[0], **r, "n_boot": n_boot, "seed": seed,
                         "resampling": rq2.RESAMPLING})
    return pd.DataFrame(recs)


def check_against_registered(table: pd.DataFrame, path: Path) -> dict:
    """Max |deviation| of the raw drop contrast from rq2_contrasts_by_layer.csv (FP_vs_TP, drop), per layer."""
    ref = pd.read_csv(path)
    ref = ref[(ref["contrast"] == "FP_vs_TP") & (ref["metric"] == rq2.DROP)].set_index("layer")
    mine = table[table["metric"] == "drop"].set_index("layer")
    j = mine.join(ref[["diff", "ci_lo", "ci_hi", "n_a", "n_b"]], how="inner")
    dev = float(np.max(np.abs(j[["raw_diff", "raw_ci_lo", "raw_ci_hi"]].to_numpy()
                              - j[["diff", "ci_lo", "ci_hi"]].to_numpy())))
    counts_ok = bool((j["n_fp"] == j["n_a"]).all() and (j["n_tp"] == j["n_b"]).all())
    return {"against": path.as_posix(), "layers_compared": len(j), "layers_expected": len(mine),
            "max_abs_deviation": dev, "group_counts_match": counts_ok,
            "passed": bool(len(j) == len(mine) and dev <= CHECK_TOLERANCE and counts_ok)}


def summarize(table: pd.DataFrame) -> dict:
    out = {}
    for met in METRICS:
        t = table[table["metric"] == met]
        raw_sig = (t["raw_ci_lo"] > 0) | (t["raw_ci_hi"] < 0)
        m_sig = t["matched_ci_excludes_0"].astype(bool)
        i_raw = t["raw_diff"].abs().idxmax()
        i_m = t["matched_diff"].abs().idxmax()
        out[met] = {"n_layers": int(len(t)), "expected_by_chance": round(CHANCE_RATE * len(t), 2),
                    "raw_ci_excludes_0": int(raw_sig.sum()), "matched_ci_excludes_0": int(m_sig.sum()),
                    "raw_layers_excluding_0": t.loc[raw_sig, "layer"].tolist(),
                    "matched_layers_excluding_0": t.loc[m_sig, "layer"].tolist(),
                    "largest_raw": {"layer": int(t.loc[i_raw, "layer"]), "diff": float(t.loc[i_raw, "raw_diff"])},
                    "largest_matched": {"layer": int(t.loc[i_m, "layer"]), "diff": float(t.loc[i_m, "matched_diff"]),
                                        "ci": [float(t.loc[i_m, "matched_ci_lo"]), float(t.loc[i_m, "matched_ci_hi"])]},
                    "mean_abs_raw": float(t["raw_diff"].abs().mean()),
                    "mean_abs_matched": float(t["matched_diff"].abs().mean())}
    return out


def output_stem(manifest_name: str, n_bins: int, limit: int | None) -> str:
    stem = manifest_name
    if n_bins != DEFAULT_N_BINS:
        stem += f"_bins{n_bins}"
    if limit is not None:
        stem += f"_limit{limit}"
    return stem


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=["qwen", "internvl", "llava"])
    p.add_argument("--manifest", default=M.RQ2_NAME, help=f"manifest name or CSV (default {M.RQ2_NAME})")
    p.add_argument("--rows", type=Path, help="RQ2 rows.csv (default results/<model>/rq2/rows.csv)")
    p.add_argument("--contrasts", type=Path, help="registered rq2_contrasts_by_layer.csv to check the raw drop "
                                                  "contrast against (default: next to --rows)")
    p.add_argument("--out", type=Path, help="output directory (default: the rows' directory)")
    p.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest keys (manifest order)")
    a = p.parse_args(argv)
    if a.n_bins < 1:
        p.error(f"--n-bins must be >= 1, got {a.n_bins}")
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    rows_path = a.rows or PROJECT_ROOT / "results" / a.model / "rq2" / "rows.csv"
    contrasts_path = a.contrasts or rows_path.parent / "rq2_contrasts_by_layer.csv"
    manifest_file = M.manifest_path(a.manifest)
    m_name = manifest_file.stem
    out_dir = a.out or rows_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(m_name, a.n_bins, a.limit)
    setup_logging(out_dir / f"analyze_rq2_margin_matched_{stem}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))

    rows = read_results(rows_path)
    model_id = models.model_id(a.model)
    found = sorted(set(rows["model"].astype(str)))
    if found != [model_id]:
        log.error("%s holds model(s) %s, expected %s", rows_path.as_posix(), found, model_id)
        return 1
    manifest = M.load_manifest(manifest_file)
    data = rq2.prepare(rows, manifest, limit=a.limit, outcome_column=M.outcome_column(a.model),
                       allow_partial=a.limit is not None)
    q, k = knockout_table(rows, data)
    fp_gap = q.loc[q["outcome"] == "FP", "gap"].to_numpy()
    tp_q = q[q["outcome"] == "TP"]
    if len(fp_gap) == 0 or tp_q.empty:
        log.error("no FP or no TP questions (%d FP, %d TP)", len(fp_gap), len(tp_q))
        return 1
    edges = np.quantile(fp_gap, np.linspace(0, 1, a.n_bins + 1))
    log.info("%s on %s: %d questions (%d FP, %d TP), %d layers, %d bins", a.model, m_name, len(q), len(fp_gap),
             len(tp_q), data.n_layers, a.n_bins)

    table = layer_table(k, edges, data.n_layers, a.n_boot, a.seed)
    table.insert(0, "manifest", m_name)
    table.insert(0, "model", a.model)
    table["n_bins"] = a.n_bins

    check = None
    if a.limit is None:
        check = check_against_registered(table, contrasts_path)
        log.info("raw drop contrast vs %s: %s", contrasts_path.as_posix(), check)
        if not check["passed"]:
            log.error("the raw drop contrast does not reproduce %s", contrasts_path.as_posix())
            return 1
    summary = summarize(table)
    for met, s in summary.items():
        log.info("%s: CI excludes 0 at %d of %d layers raw, %d matched (%.2f expected by chance); largest matched "
                 "%+.4f at layer %d [%+.4f, %+.4f]; mean |diff| raw %.4f, matched %.4f", met, s["raw_ci_excludes_0"],
                 s["n_layers"], s["matched_ci_excludes_0"], s["expected_by_chance"], s["largest_matched"]["diff"],
                 s["largest_matched"]["layer"], *s["largest_matched"]["ci"], s["mean_abs_raw"], s["mean_abs_matched"])

    csv_path = out_dir / f"rq2_margin_matched_{stem}.csv"
    table.to_csv(csv_path, index=False, float_format="%.6g", lineterminator="\n")
    inputs = [rows_path, manifest_file] + ([contrasts_path] if check else [])
    tp_gap = tp_q["gap"].to_numpy()
    meta = {"script": SCRIPT, "model": a.model, "manifest_name": m_name, "limit": a.limit, "n_questions": len(q),
            "n_layers": data.n_layers, "n_bins": a.n_bins, "n_boot": a.n_boot, "seed": a.seed,
            "inputs": {p.as_posix(): sha256_file(p) for p in inputs},
            "outcome_counts": q["outcome"].value_counts().to_dict(),
            "fp_gap_bin_edges": [float(e) for e in edges],
            "bin_balance": bin_balance(q[q["outcome"] == "FP"], tp_q, edges),
            "tp_outside_fp_range": int(((tp_gap < edges[0]) | (tp_gap > edges[-1])).sum()),
            "summary": summary, "method": __doc__.split("\n\n")[1:4], "raw_drop_check": check,
            "output": csv_path.as_posix()}
    write_meta(csv_path.with_suffix(".meta.json"), json_clean(meta), manifest=manifest_file, device="cpu",
               env=env_info("cpu"), argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("wrote %s (%d rows) and its .meta.json", csv_path.as_posix(), len(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
