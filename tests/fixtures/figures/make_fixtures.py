"""Writes the synthetic Phase 3-4 inputs of tests/test_make_figures.py under tests/fixtures/figures/results/.

Schemas as written by analyze_bench, analyze_confidence_matched, train_detector (final) and analyze_rq4_full; every
value is synthetic (a fixed formula per cell, no RNG) and distinct per model and cell, so that a test can tell which
CSV value a plotted point came from. Gaps on purpose: llava has no complete CHAIR-500 row (status missing), llava's
confidence-matched and internvl's detector outputs are absent (skipped models), full_v2 has no AMBER rows, llava's
AMBER VCD / PAI rows in rq4_full.csv are status missing. Manifest sha256s are placeholders (64 zeros).

    .venv/Scripts/python tests/fixtures/figures/make_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
ZERO_SHA = "0" * 64
CHECKPOINTS = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf",
               "llava": "llava-hf/llava-1.5-7b-hf"}
MANIFEST = {"qwen": "pope_full_9000", "internvl": "pope_analysis_1500", "llava": "pope_analysis_1500"}
BENCH_N = {"mme_perception": 2114, "hallusionbench": 1129, "amber_disc": 14216, "amber_gen": 1004, "chair_500": 500,
           "vqav2_1000": 1000}
UNITS = {"mme_perception": "cluster:image, within subtask", "hallusionbench": "cluster:set (category, subcategory, "
         "set_id)", "amber_disc": "iid:question", "amber_gen": "iid:response", "chair_500": "iid:caption",
         "vqav2_1000": "iid:question"}


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def cell(v: object) -> str:
        s = "" if v is None else str(v)
        return f'"{s}"' if "," in s else s

    lines = [",".join(columns)] + [",".join(cell(r.get(c)) for c in columns) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_meta(path: Path, meta: dict[str, object]) -> None:
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def manifests(names: list[str]) -> dict[str, dict[str, str]]:
    return {n: {"path": f"manifests/{n}.csv", "sha256": ZERO_SHA} for n in names}


def bench() -> None:
    cols = ["model", "benchmark", "metric", "scale", "status", "n_manifest", "n_rows", "n_scored", "estimate",
            "ci_lo", "ci_hi", "resampling", "n_units", "n_boot", "n_boot_undefined", "seed", "scores_json",
            "rows_path", "rows_sha256", "model_id", "limit", "note"]
    cells = [("mme_perception", "perception_total"), ("hallusionbench", "all_accuracy"),
             ("hallusionbench", "pair_accuracy"), ("amber_disc", "accuracy"), ("amber_disc", "f1"),
             ("amber_gen", "hal"), ("chair_500", "chair_s"), ("vqav2_1000", "accuracy")]
    rows = []
    for i, m in enumerate(CHECKPOINTS):
        for j, (b, metric) in enumerate(cells):
            n = BENCH_N[b]
            if b == "mme_perception":
                est, lo, hi, scale = 1500.5 + 25 * i, 1460.25 + 25 * i, 1541.75 + 25 * i, "points"
            else:
                est = round(0.5 + 0.05 * j + 0.01 * i, 4)
                lo, hi, scale = round(est - 0.03, 4), round(est + 0.04, 4), "fraction"
            row = {"model": m, "benchmark": b, "metric": metric, "scale": scale, "status": "complete",
                   "n_manifest": n, "n_rows": n, "n_scored": n, "estimate": est, "ci_lo": lo, "ci_hi": hi,
                   "resampling": UNITS[b], "n_units": n, "n_boot": 1000, "n_boot_undefined": 0, "seed": 0,
                   "scores_json": "match", "rows_path": f"results/{m}/bench/{b}/rows.csv", "rows_sha256": ZERO_SHA,
                   "model_id": CHECKPOINTS[m], "limit": "", "note": ""}
            if m == "llava" and b == "chair_500":
                row.update(status="missing", n_rows=0, n_scored=0, estimate="", ci_lo="", ci_hi="",
                           note="rows.csv not found")
            rows.append(row)
    write_csv(ROOT / "bench_baselines" / "bench_baselines.csv", cols, rows)
    write_meta(ROOT / "bench_baselines" / "bench_baselines.meta.json",
               {"script": "scripts/analyze_bench.py", "models": list(CHECKPOINTS), "n_boot": 1000, "seed": 0,
                "limit": None, "manifests": manifests(list(BENCH_N))})


def confidence_matched() -> None:
    cols = ["model", "manifest", "counterfactual", "metric", "n_fp", "n_tp", "n_clusters_fp", "n_clusters_tp",
            "fp_mean", "tp_mean", "raw_diff", "raw_ci_lo", "raw_ci_hi", "matched_diff", "matched_ci_lo",
            "matched_ci_hi", "matched_ci_excludes_0", "share_of_raw_remaining", "tp_used", "tp_per_bin",
            "fp_per_bin", "n_bins", "n_boot", "seed", "resampling"]
    counts = {"qwen": (40, 300, 210), "internvl": (8, 90, 61)}  # n_fp, n_tp, tp_used; internvl n_FP < 10
    for i, (m, (n_fp, n_tp, used)) in enumerate(counts.items()):
        rows = []
        for k, (cf, metric) in enumerate((cf, mt) for cf in ("gray", "shuffle4", "no_image")
                                         for mt in ("flip", "kl", "gap_shift")):
            raw = round(-0.3 + 0.07 * k + 0.011 * i, 4)
            matched = round(raw / 3 + 0.002, 4)
            rows.append({"model": CHECKPOINTS[m], "manifest": MANIFEST[m], "counterfactual": cf, "metric": metric,
                         "n_fp": n_fp, "n_tp": n_tp, "n_clusters_fp": n_fp - 2, "n_clusters_tp": n_tp // 3,
                         "fp_mean": 0.5, "tp_mean": round(0.5 - raw, 4), "raw_diff": raw,
                         "raw_ci_lo": round(raw - 0.05, 4), "raw_ci_hi": round(raw + 0.06, 4),
                         "matched_diff": matched, "matched_ci_lo": round(matched - 0.08, 4),
                         "matched_ci_hi": round(matched + 0.07, 4), "matched_ci_excludes_0": "False",
                         "share_of_raw_remaining": "", "tp_used": used, "tp_per_bin": "1/2/3/4/5",
                         "fp_per_bin": "1/1/2/2/2", "n_bins": 5, "n_boot": 1000, "seed": 0,
                         "resampling": "cluster:item_key"})
        csv = ROOT / m / "rq1" / f"rq1_confidence_matched_{MANIFEST[m]}.csv"
        write_csv(csv, cols, rows)
        write_meta(csv.with_name(csv.stem + ".meta.json"),
                   {"script": "scripts/analyze_confidence_matched.py", "model": CHECKPOINTS[m],
                    "manifest_name": MANIFEST[m], "limit": None, "n_bins": 5, "n_boot": 1000, "seed": 0,
                    "manifest": {"name": MANIFEST[m], "path": f"manifests/{MANIFEST[m]}.csv", "sha256": ZERO_SHA}})


def detector() -> None:
    cols = ["model", "manifest", "test_set", "label", "population", "test_population", "feature_set", "n_features",
            "extra_passes", "n_train", "n_test", "n_test_pos", "auroc", "auroc_ci_lo", "auroc_ci_hi", "small_n",
            "n_boot", "seed", "resampling"]
    sets = {"confidence": (1, 0), "cheap": (7, 0), "cheap_text": (11, 1), "full": (31, 6), "onepass": (24, 0),
            "full_v2": (48, 6)}
    amber_sets = ("confidence", "cheap", "onepass")
    sizes = {"qwen": (1500, {"fp": 55, "error": 213}), "llava": (248, {"fp": 10, "error": 44})}  # llava FP small
    for i, (m, (n_pope, pos)) in enumerate(sizes.items()):
        rows = []
        for t, (label, pop) in enumerate((("fp", "all"), ("error", "all"), ("fp", "pred_yes"))):
            for test_set, names in (("pope_h3a_test", tuple(sets)), ("amber_disc", amber_sets)):
                for k, fs in enumerate(names):
                    auroc = round(0.6 + 0.03 * k + 0.011 * i + 0.05 * t + (0.004 if test_set == "amber_disc" else 0),
                                  4)
                    n_test = n_pope if test_set == "pope_h3a_test" else 14216
                    n_pos = pos.get(label, 0) if test_set == "pope_h3a_test" else 700 + 100 * t + 7 * i
                    rows.append({"model": CHECKPOINTS[m], "manifest": MANIFEST[m], "test_set": test_set,
                                 "label": label, "population": pop, "test_population": pop, "feature_set": fs,
                                 "n_features": sets[fs][0], "extra_passes": sets[fs][1], "n_train": 3000,
                                 "n_test": n_test, "n_test_pos": n_pos, "auroc": auroc,
                                 "auroc_ci_lo": round(auroc - 0.04, 4), "auroc_ci_hi": round(auroc + 0.03, 4),
                                 "small_n": str(n_pos < 20), "n_boot": 1000, "seed": 0,
                                 "resampling": "cluster:image_id"})
        csv = ROOT / m / "rq3" / f"detector_final_{MANIFEST[m]}.csv"
        write_csv(csv, cols, rows)
        write_meta(csv.with_name(csv.stem + ".meta.json"),
                   {"script": "scripts/train_detector.py", "model": CHECKPOINTS[m], "manifest_name": MANIFEST[m],
                    "detector": "final", "limit": None, "n_boot": 1000, "seed": 0, "small_n_threshold": 20,
                    "test_sets": {"pope_h3a_test": "adversarial questions of the H3a test images; all sets",
                                  "amber_disc": "amber_disc; sets ['confidence', 'cheap', 'onepass']"},
                    "training_data": "POPE H3a train only (synthetic fixture)",
                    "not_tested_on_amber": ["cheap_text, full, full_v2: no counterfactual passes on AMBER"],
                    "manifest": {"name": MANIFEST[m], "path": f"manifests/{MANIFEST[m]}.csv", "sha256": ZERO_SHA}})


def rq4() -> None:
    cols = ["section", "model", "benchmark", "scope", "method", "compared_to", "metric", "scale", "status", "basis",
            "n_manifest", "n_rows", "n", "n_units", "value", "ci_lo", "ci_hi", "n_boot_undefined", "resampling",
            "reference_value", "diff", "diff_ci_lo", "diff_ci_hi", "diff_n_boot_undefined", "mcnemar_b",
            "mcnemar_c", "mcnemar_p", "control_target_yes_ratio", "control_achieved_yes_ratio", "control_delta",
            "threshold", "regression_flag", "machine", "reference_machine", "rows_path", "reference_rows_path",
            "note", "n_boot", "seed", "limit"]
    panels = [("pope", "pooled", "accuracy", 8500), ("pope", "random", "accuracy", 2834),
              ("mme_perception", "all", "perception_total", 2114), ("hallusionbench", "all", "pair_accuracy", 1129),
              ("amber_disc", "all", "accuracy", 14216), ("amber_gen", "all", "hal", 1004),
              ("chair_500", "all", "chair_s", 500), ("vqav2_1000", "all", "accuracy", 1000)]
    rows = []
    for i, m in enumerate(("qwen", "llava")):
        for c, method in enumerate(("vcd", "pai", "rebalance_vcd")):
            for j, (b, scope, metric, n) in enumerate(panels):
                points = b == "mme_perception"
                diff = -12.5 + 5 * i + 3 * c if points else round(-0.02 + 0.004 * j + 0.003 * i + 0.011 * c, 4)
                half = 20.25 if points else 0.0125
                row = {"section": "vs_greedy", "model": m, "benchmark": b, "scope": scope, "method": method,
                       "compared_to": "greedy", "metric": metric, "scale": "points" if points else "fraction",
                       "status": "complete", "basis": f"paired on the same n={n} items", "n": n,
                       "diff": diff, "diff_ci_lo": round(diff - half, 4), "diff_ci_hi": round(diff + half * 0.8, 4),
                       "resampling": "iid", "n_boot": 1000, "seed": 0}
                if m == "llava" and b in ("amber_disc", "amber_gen") and method != "rebalance_vcd":
                    row.update(status="missing", basis="", n=0, diff="", diff_ci_lo="", diff_ci_hi="",
                               note=f"{method} input missing: results/llava/bench/{b}_{method}/rows.csv not found")
                rows.append(row)
        for method in ("vcd", "pai", "rebalance_vcd"):
            for b, metric, bound in (("mme_perception", "perception_total", "20"), ("vqav2_1000", "accuracy", "0.01")):
                na = method == "rebalance_vcd" and b == "vqav2_1000"
                rows.append({"section": "regression", "model": m, "benchmark": b, "scope": "all", "method": method,
                             "compared_to": "greedy", "metric": metric, "status": "n/a" if na else "complete",
                             "threshold": bound, "regression_flag": "n/a" if na else ("fail" if method == "vcd"
                                                                                       else "pass"),
                             "n_boot": 1000, "seed": 0})
        rows.append({"section": "value", "model": m, "benchmark": "pope", "scope": "pooled", "method": "vcd",
                     "compared_to": "", "metric": "accuracy", "scale": "fraction", "status": "complete", "n": 8500,
                     "value": 0.86, "ci_lo": 0.85, "ci_hi": 0.87, "n_boot": 1000, "seed": 0})
    write_csv(ROOT / "rq4_full" / "rq4_full.csv", cols, rows)
    write_meta(ROOT / "rq4_full" / "rq4_full.meta.json",
               {"script": "scripts/analyze_rq4_full.py", "models": ["qwen", "llava"], "methods": ["vcd", "pai"],
                "limit": None, "n_boot": 1000, "seed": 0,
                "manifests": manifests(["pope_full_9000", "pope_tune_500", *BENCH_N])})


if __name__ == "__main__":
    bench()
    confidence_matched()
    detector()
    rq4()
