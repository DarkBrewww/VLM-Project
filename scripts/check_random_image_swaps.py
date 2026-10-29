"""Check the random_image replacements against COCO object lists, and redo the FP vs TP random_image contrast
without the swaps that contain the queried object (midterm risk "random image contains the asked object").

The random_image rule (vlmhall.conditions.RandomImagePool) excludes only pool images that POPE marks "yes" for the
queried object. POPE asks 3 "yes" objects per image, so a pool image can still contain the object. This script:

1. rebuilds every question's replacement image with the harness's own RandomImagePool (from --pool-manifest) and
   its choose(record, seed); with --run-meta it checks the pool's exclusion_summary against the run's
   rows.meta.json and exits 1 on a mismatch;
2. flags a swap as contaminated when the replacement image's full COCO object list (POPE's
   segmentation/coco_ground_truth_segmentation.json, --gt) contains the queried object; it also checks that the
   own image's list agrees with the POPE answer;
3. recomputes the pooled FP vs TP random_image contrasts (flip, kl, gap_shift) on all questions and on clean
   swaps only, with vlmhall.stats.unpaired_bootstrap_diff (clusters = item_key); with --contrasts the
   all-question numbers must equal rq1_contrasts_<m>.csv (exit 1 otherwise).

Outputs in --out (default: the rows' directory), named by the manifest <m> plus "_limit<K>" with --limit:
- rq1_random_image_swaps_<m>.csv: per question: split, question_id, image_id, object, outcome, swap_image_id,
  swap_has_object, own_has_object.
- rq1_random_image_clean_<m>.csv: per metric: FP vs TP on all questions and on clean swaps only.
- rq1_random_image_clean_<m>.meta.json: settings, inputs + sha256, contamination rates, checks (write_meta).
- check_random_image_swaps_<m>.log: the run log (appended).

    .venv/Scripts/python scripts/check_random_image_swaps.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --pool-manifest manifests/pope_full_9000.csv \\
        --gt external/pope_coco_ground_truth_segmentation.json --run-meta results/qwen/rq1/rows.meta.json \\
        --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv --out results/qwen/rq1
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall.conditions import RandomImagePool, question_object  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.scoring import kl_two_way, logit_gap  # noqa: E402
from vlmhall.stats import N_BOOT, unpaired_bootstrap_diff  # noqa: E402

log = logging.getLogger("vlmhall.check_random_image_swaps")

SCRIPT = "scripts/check_random_image_swaps.py"
METRICS = ("flip", "kl", "gap_shift")
EXCLUSION_KEYS = ("n_records", "removed_mean", "removed_min", "removed_max", "n_object_exclusion_fallback")
CI_TOLERANCE = 1e-9


def load_gt(path: Path) -> dict[str, set[str]]:
    """POPE's COCO object lists: one JSON object per line, {"image": "COCO_val2014_....jpg", "objects": [...]}."""
    gt = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gt[r["image"].rsplit(".", 1)[0]] = {str(o).lower() for o in r["objects"]}
    return gt


def rebuild_swaps(manifest: pd.DataFrame, pool: RandomImagePool, gt: dict[str, set[str]], seed: int) -> pd.DataFrame:
    """Per manifest question: the harness's replacement image and whether its COCO list holds the queried object."""
    missing = [i for i in pool.image_ids if i not in gt]
    if missing:
        raise SystemExit(f"{len(missing)} pool images have no COCO object list, e.g. {missing[:3]}")
    recs = []
    for r in manifest.to_dict(orient="records"):
        rec = {**r, "image_id": str(r["image_id"]), "question_id": str(r["question_id"])}
        o = question_object(rec["question"])
        pick = pool.choose(rec, seed)
        recs.append({"split": rec["split"], "question_id": rec["question_id"], "item_key": rec["item_key"],
                     "image_id": rec["image_id"], "object": o, "swap_image_id": pick,
                     "swap_has_object": o in gt[pick], "own_has_object": o in gt.get(rec["image_id"], set()),
                     "gt_answer": str(rec["answer"]).strip().lower()})
    return pd.DataFrame(recs)


def fp_vs_tp(sel: pd.DataFrame, metric: str, n_boot: int, seed: int) -> dict:
    fp, tp = sel[sel.outcome == "FP"], sel[sel.outcome == "TP"]
    r = unpaired_bootstrap_diff(fp[metric].to_numpy(float), tp[metric].to_numpy(float), n_boot=n_boot, seed=seed,
                                groups_a=fp.item_key.to_numpy(), groups_b=tp.item_key.to_numpy())
    return {"n_fp": r["n_a"], "n_tp": r["n_b"], "fp_mean": r["estimate_a"], "tp_mean": r["estimate_b"],
            "diff": r["diff"], "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--pool-manifest", required=True, type=Path, help="the random_image pool (pope_full_9000.csv)")
    p.add_argument("--gt", required=True, type=Path, help="POPE segmentation/coco_ground_truth_segmentation.json")
    p.add_argument("--run-meta", type=Path, help="the run's rows.meta.json, to check the rebuilt swaps")
    p.add_argument("--contrasts", type=Path, help="rq1_contrasts_<m>.csv, to check the all-question numbers")
    p.add_argument("--out", type=Path, help="output directory (default: the rows' directory)")
    p.add_argument("--seed", type=int, default=0, help="the run's --seed (rows.meta.json seed)")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest questions (manifest order)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    m_name = a.manifest.stem
    stem = m_name + (f"_limit{a.limit}" if a.limit is not None else "")
    out_dir = a.out or a.rows.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / f"check_random_image_swaps_{stem}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))

    pool = RandomImagePool.from_manifest(pd.read_csv(a.pool_manifest, dtype={"question_id": str}),
                                         source=a.pool_manifest.stem)
    man = pd.read_csv(a.manifest, dtype={"question_id": str})
    if a.limit is not None:
        man = man.head(a.limit)
    sw = rebuild_swaps(man, pool, load_gt(a.gt), a.seed)
    rebuilt = pool.exclusion_summary(man.astype({"image_id": str}).to_dict(orient="records"))

    meta_check = None
    if a.run_meta and a.limit is None:
        run = json.loads(a.run_meta.read_text(encoding="utf-8"))
        ref = run["condition_params"]["random_image"]["exclusion_over_selection"]
        same = all(ref[k] == rebuilt[k] for k in EXCLUSION_KEYS if k != "removed_mean") and \
            abs(ref["removed_mean"] - rebuilt["removed_mean"]) < 1e-9 and run.get("seed") == a.seed
        meta_check = {"run_meta": a.run_meta.as_posix(), "run": ref, "rebuilt": rebuilt, "run_seed": run.get("seed"),
                      "passed": bool(same)}
        log.info("rebuilt swaps vs %s: passed=%s", a.run_meta.as_posix(), same)
        if not same:
            log.error("rebuilt swaps do not match the run: %s", meta_check)
            return 1
    elif a.run_meta:
        meta_check = {"run_meta": a.run_meta.as_posix(), "skipped": "--limit set", "rebuilt": rebuilt}

    rows = pd.read_csv(a.rows, usecols=["split", "question_id", "condition", "pred_answer", "yes_logit", "no_logit",
                                        "model"], dtype={"question_id": str})
    key = ["split", "question_id"]
    q = sw.set_index(key)
    o = rows[rows.condition == "original"].set_index(key).reindex(q.index)
    s = rows[rows.condition == "random_image"].set_index(key).reindex(q.index)
    if o.yes_logit.isna().any() or s.yes_logit.isna().any():
        log.error("some manifest questions lack an original or random_image row")
        return 1
    pred = o.pred_answer.str.lower()
    y, p = q.gt_answer == "yes", pred == "yes"
    q["outcome"] = np.select([y & p, ~y & p, ~y & ~p], ["TP", "FP", "TN"], "FN")
    q["flip"] = (s.pred_answer.str.lower() != pred).astype(float)
    q["kl"] = kl_two_way(o.yes_logit, o.no_logit, s.yes_logit, s.no_logit)
    q["gap_shift"] = logit_gap(s.yes_logit, s.no_logit) - logit_gap(o.yes_logit, o.no_logit)
    q = q.reset_index()

    model = str(rows.model.iloc[0])
    table = []
    for scope, sel in (("all", q), ("clean_swaps", q[~q.swap_has_object])):
        for met in METRICS:
            r = fp_vs_tp(sel, met, a.n_boot, a.seed)
            table.append({"model": model, "manifest": m_name, "counterfactual": "random_image", "scope": scope,
                          "metric": met, **r, "ci_excludes_0": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0),
                          "n_boot": a.n_boot, "seed": a.seed, "resampling": "cluster:item_key"})
    df = pd.DataFrame(table)

    contrast_check = None
    if a.contrasts and a.limit is None:
        ref = pd.read_csv(a.contrasts)
        ref = ref[(ref.contrast == "FP_vs_TP") & (ref.split == "pooled") & (ref.counterfactual == "random_image")]
        j = df[df.scope == "all"].set_index("metric").join(ref.set_index("metric")[["diff", "ci_lo", "ci_hi"]],
                                                           rsuffix="_ref", how="inner")
        dev = float(np.nanmax(np.abs(j[["diff", "ci_lo", "ci_hi"]].to_numpy()
                                     - j[["diff_ref", "ci_lo_ref", "ci_hi_ref"]].to_numpy())))
        contrast_check = {"against": a.contrasts.as_posix(), "rows_compared": len(j), "max_abs_deviation": dev,
                          "passed": bool(len(j) == len(METRICS) and dev <= CI_TOLERANCE)}
        log.info("all-question contrasts vs %s: %s", a.contrasts.as_posix(), contrast_check)
        if not contrast_check["passed"]:
            log.error("all-question contrasts do not reproduce %s", a.contrasts.as_posix())
            return 1
    elif a.contrasts:
        contrast_check = {"against": a.contrasts.as_posix(), "skipped": "--limit set"}

    swaps_path = out_dir / f"rq1_random_image_swaps_{stem}.csv"
    clean_path = out_dir / f"rq1_random_image_clean_{stem}.csv"
    q[["split", "question_id", "image_id", "object", "outcome", "swap_image_id", "swap_has_object",
       "own_has_object"]].to_csv(swaps_path, index=False, lineterminator="\n")
    df.to_csv(clean_path, index=False, float_format="%.6g", lineterminator="\n")
    by_outcome = q.groupby("outcome").agg(n=("swap_has_object", "size"), contaminated=("swap_has_object", "sum"))
    flip_by = q.groupby(["outcome", "swap_has_object"]).flip.mean().unstack()
    inputs = [a.rows, a.manifest, a.pool_manifest, a.gt] + [x for x in (a.run_meta, a.contrasts) if x]
    meta = {"script": SCRIPT, "model": model, "manifest_name": m_name, "limit": a.limit, "n_questions": len(q),
            "seed": a.seed, "n_boot": a.n_boot, "pool": pool.describe(),
            "inputs": {p.as_posix(): sha256_file(p) for p in inputs},
            "own_image_gt_agrees_with_pope": float((q.own_has_object == (q.gt_answer == "yes")).mean()),
            "contaminated": int(q.swap_has_object.sum()), "contaminated_rate": float(q.swap_has_object.mean()),
            "contaminated_by_outcome": {k: {"n": int(v.n), "contaminated": int(v.contaminated),
                                            "rate": float(v.contaminated / v.n)} for k, v in by_outcome.iterrows()},
            "contaminated_rate_by_split_answer": {f"{sp}|{ans}": float(v) for (sp, ans), v in
                                                  q.groupby(["split", "gt_answer"]).swap_has_object.mean().items()},
            "random_image_flip_by_outcome": {oc: {"clean": float(r.get(False, np.nan)),
                                                  "contaminated": float(r.get(True, np.nan))}
                                             for oc, r in flip_by.iterrows()},
            "swap_rebuild_check": meta_check, "contrast_check": contrast_check,
            "outputs": [swaps_path.as_posix(), clean_path.as_posix()]}
    write_meta(clean_path.with_suffix(".meta.json"), meta, manifest=a.manifest, device="cpu", env=env_info("cpu"),
               argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("contaminated %d/%d swaps (%.4f); wrote %s and %s", meta["contaminated"], len(q),
             meta["contaminated_rate"], swaps_path.as_posix(), clean_path.as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
