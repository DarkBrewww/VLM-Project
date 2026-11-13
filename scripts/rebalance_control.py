"""R4.3 rebalancing control: POPE scores after a constant yes/no logit shift (no image information; CPU only).

For each scope (each POPE split with its own constant, then all splits pooled with one constant), the greedy
baseline's yes-no gap (--condition, default original) is shifted by delta so the yes ratio hits a target
(vlmhall.rebalance.shift_for_ratio). Targets come from:
- --targets: fixed yes ratios (default 0.5, POPE's balanced ratio), and/or
- --match-rows + --match-condition: the yes ratio of a method under test (e.g. VCD) in the same scope, as R4.3
  asks. The method's rows must cover the same (split, question_id) keys. Its scores are then compared with the
  rebalanced baseline on the same questions: this is the "does the method beat rebalancing" test.

Per row: baseline, rebalanced (and method) accuracy / precision / recall / F1 / yes ratio; rebalanced minus
baseline and method minus rebalanced, each with paired bootstrap CIs (per split iid, pooled by item_key) and
McNemar on correctness. Also a descriptive curve: the metrics at yes ratios --curve-min..--curve-max.

The delta uses no labels, so the evaluation questions can be scored directly (I4 is about tuning on labels);
pass --exclude manifests/pope_tune_500.csv to drop the RQ4 tuning questions anyway.

Outputs in --out (default results/<model>/rq4), stem <manifest> (+ "_limit<K>"):
- rebalance_<m>.csv, rebalance_curve_<m>.csv, rebalance_<m>.meta.json, rebalance_control_<m>.log.

    .venv/Scripts/python scripts/rebalance_control.py --rows results/llava/rq1/rows.csv \\
        --manifest manifests/pope_analysis_1500.csv --out results/llava/rq4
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

from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.manifests import normalize_answer  # noqa: E402
from vlmhall.rebalance import paired_metric_diffs, predict_shifted, shift_for_ratio  # noqa: E402
from vlmhall.rq1 import CLUSTER, IID, POOLED, split_order  # noqa: E402
from vlmhall.scoring import logit_gap  # noqa: E402
from vlmhall.stats import N_BOOT, pope_metrics  # noqa: E402

log = logging.getLogger("vlmhall.rebalance_control")

SCRIPT = "scripts/rebalance_control.py"
KEY = ["split", "question_id"]
METRICS = ("accuracy", "precision", "recall", "f1", "yes_ratio")
DIFFS = ("accuracy", "f1", "precision", "recall", "yes_ratio")


def load_condition(path: Path, condition: str, manifest: pd.DataFrame) -> pd.DataFrame:
    """Rows of one condition on the manifest keys, in manifest order (with item_key and gap)."""
    rows = pd.read_csv(path, usecols=[*KEY, "condition", "gt_answer", "pred_answer", "yes_logit", "no_logit",
                                      "model"], dtype={"question_id": str})
    rows = rows[rows["condition"] == condition]
    if rows.empty:
        raise SystemExit(f"{path}: no rows for condition {condition!r}")
    if rows.duplicated(KEY).any():
        raise SystemExit(f"{path}: duplicate (split, question_id) rows for condition {condition!r}")
    d = manifest[[*KEY, "item_key"]].merge(rows, on=KEY, how="left")
    if d["yes_logit"].isna().any():
        raise SystemExit(f"{path}: {int(d['yes_logit'].isna().sum())} manifest questions have no "
                         f"{condition!r} row")
    d["gap"] = logit_gap(d["yes_logit"], d["no_logit"])
    d["gt"] = d["gt_answer"].map(normalize_answer).to_numpy() == "yes"
    d["pred"] = d["pred_answer"].map(normalize_answer).to_numpy() == "yes"
    if not (d["pred"] == (d["gap"] > 0)).all():
        raise SystemExit(f"{path}: pred_answer disagrees with yes_logit > no_logit on "
                         f"{int((d['pred'] != (d['gap'] > 0)).sum())} rows")
    return d


def scopes(df: pd.DataFrame):
    for s in split_order(df["split"]):
        yield s, df[df["split"] == s], IID
    yield POOLED, df, CLUSTER


def _prefixed(prefix: str, m: dict) -> dict:
    return {f"{prefix}_{k}": m[k] for k in METRICS}


def _diffs(prefix: str, d: dict) -> dict:
    out = {f"{prefix}_{k}": d[f"{k}_diff"] for k in DIFFS}
    for k in DIFFS:
        out[f"{prefix}_{k}_ci_lo"], out[f"{prefix}_{k}_ci_hi"] = d[f"{k}_diff_ci_lo"], d[f"{k}_diff_ci_hi"]
    out[f"{prefix}_mcnemar_b"], out[f"{prefix}_mcnemar_c"] = d["mcnemar_b"], d["mcnemar_c"]
    out[f"{prefix}_mcnemar_p"] = d["mcnemar_p"]
    return out


def rebalance_rows(base: pd.DataFrame, targets: list[float], method: pd.DataFrame | None, method_name: str | None,
                   n_boot: int, seed: int, allow_small: bool = False) -> list[dict]:
    recs = []
    sources: list[tuple[str, float | None]] = [(f"fixed:{t:g}", t) for t in targets]
    if method is not None:
        sources.append((f"match:{method_name}", None))
    for source, fixed in sources:
        for scope, d, resampling in scopes(base):
            groups = d["item_key"].to_numpy().astype(str) if resampling == CLUSTER else None
            m = None if method is None else method.loc[d.index]
            target = fixed if fixed is not None else float(m["pred"].mean())
            sh = shift_for_ratio(d["gap"], target)
            rb = predict_shifted(d["gap"], sh["delta"])
            gt, pred = d["gt"].to_numpy(), d["pred"].to_numpy()
            rec = {"target_source": source, "scope": scope, "n": len(d), "target_yes_ratio": target,
                   "delta": sh["delta"], "achieved_yes_ratio": sh["achieved"],
                   **_prefixed("base", pope_metrics(gt, pred)), **_prefixed("rb", pope_metrics(gt, rb)),
                   **_diffs("rb_minus_base", paired_metric_diffs(gt, rb, pred, n_boot=n_boot, seed=seed,
                                                                  groups=groups, allow_small=allow_small))}
            if fixed is None:
                mp = m["pred"].to_numpy()
                rec.update(_prefixed("method", pope_metrics(gt, mp)))
                rec.update(_diffs("method_minus_rb", paired_metric_diffs(gt, mp, rb, n_boot=n_boot, seed=seed,
                                                                         groups=groups, allow_small=allow_small)))
            rec.update(resampling=resampling, n_boot=n_boot, seed=seed)
            recs.append(rec)
    return recs


def curve_rows(base: pd.DataFrame, ratios: np.ndarray) -> list[dict]:
    recs = []
    for scope, d, _ in scopes(base):
        gt = d["gt"].to_numpy()
        for t in ratios:
            sh = shift_for_ratio(d["gap"], float(t))
            m = pope_metrics(gt, predict_shifted(d["gap"], sh["delta"]))
            recs.append({"scope": scope, "target_yes_ratio": round(float(t), 6), "delta": sh["delta"],
                         "achieved_yes_ratio": sh["achieved"], **{k: m[k] for k in METRICS if k != "yes_ratio"}})
    return recs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", required=True, type=Path, help="baseline rows.csv (e.g. results/<m>/rq1/rows.csv)")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--condition", default="original", help="baseline condition in --rows")
    p.add_argument("--targets", type=float, nargs="*", default=[0.5], help="fixed target yes ratios")
    p.add_argument("--match-rows", type=Path, help="rows.csv of the method under test")
    p.add_argument("--match-condition", help="condition/method name in --match-rows")
    p.add_argument("--exclude", type=Path, help="manifest of questions to drop (e.g. pope_tune_500.csv)")
    p.add_argument("--out", type=Path, help="output directory (default: results/<model>/rq4)")
    p.add_argument("--curve-min", type=float, default=0.30)
    p.add_argument("--curve-max", type=float, default=0.70)
    p.add_argument("--curve-step", type=float, default=0.01)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest questions (manifest order)")
    a = p.parse_args(argv)
    if (a.match_rows is None) != (a.match_condition is None):
        p.error("--match-rows and --match-condition go together")
    if not a.targets and a.match_rows is None:
        p.error("give --targets and/or --match-rows")
    if any(not 0 <= t <= 1 for t in a.targets):
        p.error("--targets must be in [0, 1]")
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if not 0 <= a.curve_min <= a.curve_max <= 1 or a.curve_step <= 0:
        p.error("need 0 <= --curve-min <= --curve-max <= 1 and --curve-step > 0")
    return a


def main(argv: list[str] | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    m_name = a.manifest.stem
    manifest = pd.read_csv(a.manifest, dtype={"question_id": str})
    n_excluded = 0
    if a.exclude is not None:
        ex = pd.read_csv(a.exclude, dtype={"question_id": str})[KEY]
        keep = ~manifest.set_index(KEY).index.isin(ex.set_index(KEY).index)
        n_excluded = int((~keep).sum())
        manifest = manifest[keep]
        m_name += f"_minus_{a.exclude.stem}"
    if a.limit is not None:
        manifest = manifest.head(a.limit)
    manifest = manifest.reset_index(drop=True)
    base = load_condition(a.rows, a.condition, manifest)
    model = str(base["model"].iloc[0])
    out_dir = a.out or a.rows.parent.parent / "rq4"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = m_name + (f"_limit{a.limit}" if a.limit is not None else "")
    setup_logging(out_dir / f"rebalance_control_{stem}.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))
    method = None
    if a.match_rows is not None:
        method = load_condition(a.match_rows, a.match_condition, manifest)
        if not (method["gt"].to_numpy() == base["gt"].to_numpy()).all():
            raise SystemExit("gt_answer differs between --rows and --match-rows")
    log.info("%s on %s: %d questions (%d excluded); baseline yes ratio %.4f", model, m_name, len(base), n_excluded,
             base["pred"].mean())

    recs = rebalance_rows(base, a.targets, method, a.match_condition, a.n_boot, a.seed,
                          allow_small=a.limit is not None)
    table = pd.DataFrame(recs)
    table.insert(0, "condition", a.condition)
    table.insert(0, "manifest", m_name)
    table.insert(0, "model", model)
    ratios = np.round(np.arange(a.curve_min, a.curve_max + a.curve_step / 2, a.curve_step), 6)
    curve = pd.DataFrame(curve_rows(base, ratios))
    curve.insert(0, "condition", a.condition)
    curve.insert(0, "manifest", m_name)
    curve.insert(0, "model", model)
    for r in recs:
        log.info("%s %-11s yes %.3f -> %.3f (delta %+.3f): acc %.4f -> %.4f (%+.4f [%+.4f, %+.4f]), "
                 "F1 %.4f -> %.4f (%+.4f [%+.4f, %+.4f])", r["target_source"], r["scope"], r["base_yes_ratio"],
                 r["achieved_yes_ratio"], r["delta"], r["base_accuracy"], r["rb_accuracy"],
                 r["rb_minus_base_accuracy"], r["rb_minus_base_accuracy_ci_lo"], r["rb_minus_base_accuracy_ci_hi"],
                 r["base_f1"], r["rb_f1"], r["rb_minus_base_f1"], r["rb_minus_base_f1_ci_lo"],
                 r["rb_minus_base_f1_ci_hi"])

    csv_path = out_dir / f"rebalance_{stem}.csv"
    curve_path = out_dir / f"rebalance_curve_{stem}.csv"
    table.to_csv(csv_path, index=False, float_format="%.6g", lineterminator="\n")
    curve.to_csv(curve_path, index=False, float_format="%.6g", lineterminator="\n")
    inputs = [a.rows, a.manifest] + [p for p in (a.match_rows, a.exclude) if p is not None]
    meta = {"script": SCRIPT, "model": model, "manifest_name": m_name, "condition": a.condition,
            "targets": a.targets, "match": None if method is None else {"rows": a.match_rows.as_posix(),
                                                                         "condition": a.match_condition},
            "n_questions": len(base), "n_excluded": n_excluded, "limit": a.limit, "n_boot": a.n_boot,
            "seed": a.seed, "inputs": {p.as_posix(): sha256_file(p) for p in inputs},
            "outputs": {"table": csv_path.as_posix(), "curve": curve_path.as_posix()}}
    write_meta(csv_path.with_suffix(".meta.json"), meta, manifest=a.manifest, device="cpu", env=env_info("cpu"),
               argv=[SCRIPT, *argv], started_at=started, git=git)
    log.info("wrote %s (%d rows), %s (%d rows) and the .meta.json", csv_path.as_posix(), len(table),
             curve_path.as_posix(), len(curve))
    return 0


if __name__ == "__main__":
    sys.exit(main())
