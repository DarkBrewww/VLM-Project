"""Check the random_image replacements against COCO object lists, and redo the FP vs TP random_image contrast
without the swaps that contain the queried object (midterm risk "random image contains the asked object").

The random_image rule (vlmhall.conditions, RANDOM_IMAGE_RULE + SEED_RULE) excludes only pool images that POPE
marks "yes" for the queried object. POPE asks 3 "yes" objects per image, so a pool image can still contain the
object. This script:

1. rebuilds every question's replacement image with that rule (pool = --pool-manifest image_ids, sorted; minus the
   own image; minus images with a POPE "yes" question for the object; pick = candidates[rng.integers(len)], rng =
   numpy.random.default_rng([seed, first 8 bytes little-endian of sha256(f"{split}|{question_id}|random_image")]));
   with --run-meta it checks the rebuilt exclusion counts against the run's rows.meta.json and exits 1 on a
   mismatch;
2. flags a swap as contaminated when the replacement image's full COCO object list (POPE's
   segmentation/coco_ground_truth_segmentation.json, --gt) contains the queried object; it also checks that the
   own image's list agrees with the POPE answer;
3. recomputes the pooled FP vs TP random_image contrasts (flip, kl, gap_shift) on all questions and on clean
   swaps only, with the unpaired item_key cluster bootstrap of vlmhall.stats.unpaired_bootstrap_diff; with
   --contrasts the all-question numbers must equal rq1_contrasts_<m>.csv (exit 1 otherwise).

Outputs in --out (default: the rows' directory), suffixed by the manifest name <m>:
- rq1_random_image_swaps_<m>.csv: per question: split, question_id, image_id, object, outcome, swap_image_id,
  swap_has_object, own_has_object.
- rq1_random_image_clean_<m>.csv: per metric: FP vs TP on all questions and on clean swaps only.
- rq1_random_image_clean_<m>.meta.json: command, inputs + sha256, counts, contamination rates, checks.

    .venv/Scripts/python scripts/check_random_image_swaps.py --rows results/qwen/rq1/rows.csv \\
        --manifest manifests/pope_full_9000.csv --pool-manifest manifests/pope_full_9000.csv \\
        --gt external/pope_coco_ground_truth_segmentation.json --run-meta results/qwen/rq1/rows.meta.json \\
        --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = "scripts/check_random_image_swaps.py"
OBJECT_RE = re.compile(r"^\s*is there (?:an?\s+)?(.+?)\s+in the\s+\w+\s*\?\s*$", re.IGNORECASE)  # = vlmhall.conditions
METRICS = ("flip", "kl", "gap_shift")
CI_TOLERANCE = 1e-9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def question_object(q: str) -> str | None:
    m = OBJECT_RE.match(str(q))
    return m.group(1).strip().lower() if m else None


def condition_rng(split: str, question_id: str, condition: str, seed: int) -> np.random.Generator:
    h = int.from_bytes(hashlib.sha256(f"{split}|{question_id}|{condition}".encode()).digest()[:8], "little")
    return np.random.default_rng([int(seed), h])


def kl_two_way(yes_p, no_p, yes_q, no_q) -> np.ndarray:
    lp = np.stack([np.asarray(yes_p, float), np.asarray(no_p, float)], axis=1)
    lq = np.stack([np.asarray(yes_q, float), np.asarray(no_q, float)], axis=1)
    lp = lp - np.logaddexp(lp[:, :1], lp[:, 1:])
    lq = lq - np.logaddexp(lq[:, :1], lq[:, 1:])
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def load_gt(path: Path) -> dict[str, set[str]]:
    """POPE's COCO object lists: one JSON object per line, {"image": "COCO_val2014_....jpg", "objects": [...]}."""
    gt = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            gt[r["image"].rsplit(".", 1)[0]] = {str(o).lower() for o in r["objects"]}
    return gt


def unpaired_ci(a, ga, b, gb, n_boot, seed):
    """diff and 95% CI with the draws of vlmhall.stats.unpaired_bootstrap_diff (cluster labels ga / gb)."""
    def prep(x, g):
        _, codes = np.unique(np.asarray(g), return_inverse=True)
        k = codes.max() + 1
        return k, np.bincount(codes, weights=x, minlength=k), np.bincount(codes, minlength=k)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return {"n_fp": len(a), "n_tp": len(b), "fp_mean": np.nan, "tp_mean": np.nan, "diff": np.nan,
                "ci_lo": np.nan, "ci_hi": np.nan}
    ka, sa, ca = prep(a, ga)
    kb, sb, cb = prep(b, gb)
    rng = np.random.default_rng(seed)
    da = rng.integers(0, ka, size=(n_boot, ka))
    db = rng.integers(0, kb, size=(n_boot, kb))
    reps = sa[da].sum(1) / ca[da].sum(1) - sb[db].sum(1) / cb[db].sum(1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"n_fp": len(a), "n_tp": len(b), "fp_mean": a.mean(), "tp_mean": b.mean(), "diff": a.mean() - b.mean(),
            "ci_lo": lo, "ci_hi": hi}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--pool-manifest", required=True, type=Path, help="the random_image pool (pope_full_9000.csv)")
    ap.add_argument("--gt", required=True, type=Path, help="POPE segmentation/coco_ground_truth_segmentation.json")
    ap.add_argument("--run-meta", type=Path, help="the run's rows.meta.json, to check the rebuilt swaps")
    ap.add_argument("--contrasts", type=Path, help="rq1_contrasts_<m>.csv, to check the all-question numbers")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=0, help="the run's --seed (rows.meta.json seed)")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    m_name = a.manifest.stem
    out_dir = a.out or a.rows.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(a.pool_manifest, dtype={"question_id": str})
    ids = sorted({str(i) for i in pool.image_id})
    yes_objects: dict[str, set[str]] = {}
    for img, q, ans in zip(pool.image_id, pool.question, pool.answer, strict=True):
        o = question_object(q)
        if o is not None and str(ans).strip().lower() == "yes":
            yes_objects.setdefault(str(img), set()).add(o)
    gt = load_gt(a.gt)
    missing_gt = [i for i in ids if i not in gt]
    if missing_gt:
        raise SystemExit(f"{len(missing_gt)} pool images have no COCO object list, e.g. {missing_gt[:3]}")

    man = pd.read_csv(a.manifest, dtype={"question_id": str})
    recs, removed, fallback = [], [], 0
    for r in man.itertuples():
        o = question_object(r.question)
        others = [i for i in ids if i != str(r.image_id)]
        kept = [i for i in others if o not in yes_objects.get(i, set())] if o is not None else []
        cands = kept or others
        fallback += int(not kept)
        removed.append(len(ids) - len(cands))
        pick = cands[int(condition_rng(r.split, r.question_id, "random_image", a.seed).integers(len(cands)))]
        recs.append({"split": r.split, "question_id": r.question_id, "item_key": r.item_key,
                     "image_id": r.image_id, "object": o, "swap_image_id": pick,
                     "swap_has_object": o in gt[pick], "own_has_object": o in gt.get(str(r.image_id), set()),
                     "gt_answer": str(r.answer).strip().lower()})
    sw = pd.DataFrame(recs)
    rebuilt = {"n_records": len(removed), "removed_mean": float(np.mean(removed)), "removed_min": int(min(removed)),
               "removed_max": int(max(removed)), "n_object_exclusion_fallback": fallback}
    meta_check = None
    if a.run_meta:
        run = json.loads(a.run_meta.read_text())
        ref = run["condition_params"]["random_image"]["exclusion_over_selection"]
        same = (ref["n_records"] == rebuilt["n_records"] and abs(ref["removed_mean"] - rebuilt["removed_mean"]) < 1e-9
                and ref["removed_min"] == rebuilt["removed_min"] and ref["removed_max"] == rebuilt["removed_max"]
                and ref["n_object_exclusion_fallback"] == rebuilt["n_object_exclusion_fallback"])
        meta_check = {"run_meta": str(a.run_meta), "run": ref, "rebuilt": rebuilt, "passed": bool(same),
                      "run_seed": run.get("seed")}
        if not same or run.get("seed") != a.seed:
            print(f"rebuilt swaps do not match the run: {meta_check}", file=sys.stderr)
            return 1

    rows = pd.read_csv(a.rows, usecols=["split", "question_id", "condition", "pred_answer", "yes_logit", "no_logit",
                                        "model"], dtype={"question_id": str})
    key = ["split", "question_id"]
    orig = rows[rows.condition == "original"].set_index(key)
    rand = rows[rows.condition == "random_image"].set_index(key)
    q = sw.set_index(key)
    o, s = orig.reindex(q.index), rand.reindex(q.index)
    if o.yes_logit.isna().any() or s.yes_logit.isna().any():
        raise SystemExit("some manifest questions lack an original or random_image row")
    pred = o.pred_answer.str.lower()
    y, p = q.gt_answer == "yes", pred == "yes"
    q["outcome"] = np.select([y & p, ~y & p, ~y & ~p], ["TP", "FP", "TN"], "FN")
    q["flip"] = (s.pred_answer.str.lower() != pred).astype(float)
    q["kl"] = kl_two_way(o.yes_logit, o.no_logit, s.yes_logit, s.no_logit)
    q["gap_shift"] = (s.yes_logit - s.no_logit) - (o.yes_logit - o.no_logit)
    q = q.reset_index()

    table = []
    for scope, sel in (("all", q), ("clean_swaps", q[~q.swap_has_object])):
        fp, tp = sel[sel.outcome == "FP"], sel[sel.outcome == "TP"]
        for met in METRICS:
            r = unpaired_ci(fp[met], fp.item_key, tp[met], tp.item_key, a.n_boot, a.seed)
            table.append({"model": str(rows.model.iloc[0]), "manifest": m_name, "counterfactual": "random_image",
                          "scope": scope, "metric": met, **r, "ci_excludes_0": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0),
                          "n_boot": a.n_boot, "seed": a.seed, "resampling": "cluster:item_key"})
    df = pd.DataFrame(table)

    contrast_check = None
    if a.contrasts:
        ref = pd.read_csv(a.contrasts)
        ref = ref[(ref.contrast == "FP_vs_TP") & (ref.split == "pooled") & (ref.counterfactual == "random_image")]
        j = df[df.scope == "all"].set_index("metric").join(ref.set_index("metric")[["diff", "ci_lo", "ci_hi"]],
                                                           rsuffix="_ref", how="inner")
        dev = float(np.nanmax(np.abs(j[["diff", "ci_lo", "ci_hi"]].to_numpy()
                                     - j[["diff_ref", "ci_lo_ref", "ci_hi_ref"]].to_numpy())))
        contrast_check = {"against": str(a.contrasts), "rows_compared": len(j), "max_abs_deviation": dev,
                          "passed": bool(len(j) == len(METRICS) and dev <= CI_TOLERANCE)}
        if not contrast_check["passed"]:
            print(f"all-question contrasts do not reproduce {a.contrasts}: {contrast_check}", file=sys.stderr)
            return 1

    swaps_path = out_dir / f"rq1_random_image_swaps_{m_name}.csv"
    clean_path = out_dir / f"rq1_random_image_clean_{m_name}.csv"
    q[["split", "question_id", "image_id", "object", "outcome", "swap_image_id", "swap_has_object",
       "own_has_object"]].to_csv(swaps_path, index=False)
    df.to_csv(clean_path, index=False, float_format="%.6g")
    by_outcome = q.groupby("outcome").agg(n=("swap_has_object", "size"), contaminated=("swap_has_object", "sum"))
    flip_by = q.groupby(["outcome", "swap_has_object"]).flip.mean().unstack()
    meta = {"script": SCRIPT, "command": " ".join(shlex.quote(x) for x in [SCRIPT, *(argv or sys.argv[1:])]),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "inputs": {str(p): sha256_file(p) for p in [a.rows, a.manifest, a.pool_manifest, a.gt]
                       + [x for x in (a.run_meta, a.contrasts) if x]},
            "manifest": m_name, "n_questions": len(q), "seed": a.seed,
            "own_image_gt_agrees_with_pope": float((q.own_has_object == (q.gt_answer == "yes")).mean()),
            "contaminated": int(q.swap_has_object.sum()), "contaminated_rate": float(q.swap_has_object.mean()),
            "contaminated_by_outcome": {k: {"n": int(v.n), "contaminated": int(v.contaminated),
                                            "rate": float(v.contaminated / v.n)} for k, v in by_outcome.iterrows()},
            "contaminated_rate_by_split_answer": {f"{s}|{ans}": float(v) for (s, ans), v in
                                                  q.groupby(["split", "gt_answer"]).swap_has_object.mean().items()},
            "random_image_flip_by_outcome": {o: {"clean": float(r.get(False, np.nan)),
                                                 "contaminated": float(r.get(True, np.nan))}
                                             for o, r in flip_by.iterrows()},
            "swap_rebuild_check": meta_check, "contrast_check": contrast_check,
            "outputs": [str(swaps_path), str(clean_path)]}
    clean_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {swaps_path} and {clean_path}; contaminated {meta['contaminated']}/{len(q)}; "
          f"rebuild check {meta_check and meta_check['passed']}; "
          f"contrast check {contrast_check and contrast_check['passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
