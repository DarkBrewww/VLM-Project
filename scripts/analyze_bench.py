"""Phase 3 benchmark baselines: greedy headline metrics per model x benchmark with 95% bootstrap CIs (CPU only).

Reads run_bench.py outputs; loads no model. SPEC H2, I1-I5; PLAN Phase 3 ("greedy baselines for 3 models on all
benchmarks").

Inputs (read only), one --in <model>=<dir> per model (a run_bench --out folder, e.g. results/<m>/bench):
- <dir>/<benchmark>/rows.csv: run_bench rows (vlmhall.bench.ROW_COLUMNS; torn rows skipped). Only method-greedy rows
  of the benchmark's frozen manifest (<manifest-dir>/<benchmark>.csv; its first --limit rows with --limit) are used.
- <dir>/<benchmark>/scores.json when present: run_bench's bench_metrics scores. Used as a cross-check: when its rows
  sha256 and row count equal the rows used, its headline must equal ours (column scores_json: match / mismatch /
  stale / absent / unreadable). For CHAIR and AMBER generative without the scorer NLP it is the only estimate (no CI).
Every project model (qwen, internvl, llava; plus any other --in model) gets a row per benchmark and headline metric.
A model without --in, a missing folder or rows.csv, or fewer rows than the manifest is flagged (status missing /
partial, n_rows vs n_manifest), never dropped. complete = every manifest item has a row; error = the rows could not
be scored (the note says why).

Headline metrics (HEADLINE: the metrics vlmhall.bench.headline logs; definitions in vlmhall.bench_metrics):
mme_perception perception_total (points, max 2000); hallusionbench all_accuracy, pair_accuracy, figure_accuracy;
amber_disc accuracy, f1 ("no" positive); amber_gen chair, cover, hal, cog; chair_500 chair_s, chair_i, recall;
vqav2_1000 accuracy (official answer processing on every prediction, as run_bench scores it).
The estimate is computed from per-unit counts whose sums are bench_metrics' totals: checked against bench_metrics
on the whole frame (yes/no benchmarks, VQAv2) and against scores.json when it is fresh; a mismatch is status error.
CHAIR and AMBER generative counts come from bench_metrics' own scorer run on one item at a time (its totals are
sums over items).

95% CI: percentile bootstrap over units, --n-boot replicates, one numpy default_rng(--seed) per (model, benchmark):
- mme_perception: images (an image's two questions move together; acc+ is per image), drawn within each subtask
  (the total is a sum of subtask scores);
- hallusionbench: question sets (category, subcategory, set_id), in which question pairs and figures nest;
- amber_disc, amber_gen, chair_500, vqav2_1000: items (questions, responses, captions), iid.
Replicates where a ratio is undefined are left out of the CI and counted in n_boot_undefined.

Outputs in --out (default results/baselines): bench_baselines.csv (one row per model x benchmark x headline metric,
unrounded), bench_baselines.md (the model x benchmark table, display rounded; flagged cells listed),
bench_baselines.meta.json (command, environment, git, inputs and manifests with sha256), analyze_bench.log.
Exit code 0 also when inputs are missing (they are flagged); 1 on bad arguments.

    .venv/Scripts/python scripts/analyze_bench.py --in qwen=results/qwen/bench --in internvl=results/internvl/bench \\
        --in llava=results/llava/bench --out results/baselines
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vlmhall import bench as B  # noqa: E402
from vlmhall import bench_metrics as BM  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall.data import coco  # noqa: E402
from vlmhall.data.mme import PERCEPTION_SUBTASKS  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.stats import CI_PERCENTILES, MIN_N_BOOT, N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.analyze_bench")

SCRIPT = "scripts/analyze_bench.py"
STEM = "bench_baselines"
MODELS: tuple[str, ...] = ("qwen", "internvl", "llava")
COMPLETE, PARTIAL, MISSING, ERROR = "complete", "partial", "missing", "error"
HEADLINE: dict[str, tuple[str, ...]] = {
    "mme_perception": ("perception_total",),
    "hallusionbench": ("all_accuracy", "pair_accuracy", "figure_accuracy"),
    "amber_disc": ("accuracy", "f1"),
    "amber_gen": ("chair", "cover", "hal", "cog"),
    "chair_500": ("chair_s", "chair_i", "recall"),
    "vqav2_1000": ("accuracy",),
}
POINTS, FRACTION = "points", "fraction"
SCALE: dict[str, str] = {name: POINTS if name == "mme_perception" else FRACTION for name in HEADLINE}
RESAMPLING: dict[str, str] = {
    "mme_perception": "cluster:image, within subtask",
    "hallusionbench": "cluster:set (category, subcategory, set_id)",
    "amber_disc": "iid:question", "amber_gen": "iid:response", "chair_500": "iid:caption", "vqav2_1000": "iid:question",
}
SCORES_NAME = "scores.json"  # run_bench.py SCORES_NAME
COLUMNS: tuple[str, ...] = (
    "model", "benchmark", "metric", "scale", "status", "n_manifest", "n_rows", "n_scored", "estimate", "ci_lo",
    "ci_hi", "resampling", "n_units", "n_boot", "n_boot_undefined", "seed", "scores_json", "rows_path", "rows_sha256",
    "model_id", "limit", "note",
)

Sums = Mapping[str, np.ndarray]
MetricFn = Callable[[Sums], np.ndarray]


# --------------------------------------------------------------------------- per-unit counts

@dataclass(frozen=True)
class Units:
    """One row of counts per resampling unit; each headline metric is a function of the column sums."""

    counts: pd.DataFrame
    metrics: Mapping[str, MetricFn]
    resampling: str
    strata: np.ndarray | None = None  # units are drawn within each stratum (None: one stratum)


def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _f1(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """bench_metrics._f1, vectorised: 2PR / (P + R); 0 if P = R = 0; NaN if either is undefined."""
    p, r = np.asarray(p, dtype=float), np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1.0), 0.0)
    return np.where(np.isnan(p) | np.isnan(r), np.nan, f)


def _gold(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def mme_units(frame: pd.DataFrame) -> Units:
    """MME units = images (split, image_id). Per subtask s: questions q|s, right answers c|s, images i|s and images
    with both answers right a|s; total = sum over the subtasks present of 100 * c/q + 100 * a/i (bench_metrics.
    mme_scores). `frame`: complete images only (vlmhall.bench.complete_mme_images)."""
    split = frame["split"].astype(str)
    correct = (frame["pred"].map(BM.mme_parse_pred) == _gold(frame["answer"])).astype(int)
    key = split + "\x1f" + frame["image_id"].astype(str)
    g = pd.DataFrame({"split": split.to_numpy(), "key": key.to_numpy(), "correct": correct.to_numpy()})
    per = g.groupby("key", sort=True).agg(split=("split", "first"), n_q=("correct", "size"), n_c=("correct", "sum"))
    per["all"] = (per["n_c"] == per["n_q"]).astype(int)
    subtasks = [s for s in PERCEPTION_SUBTASKS if s in set(per["split"])]
    cols: dict[str, Any] = {}
    for s in subtasks:
        m = (per["split"] == s).astype(int)
        cols[f"q|{s}"], cols[f"c|{s}"] = per["n_q"] * m, per["n_c"] * m
        cols[f"i|{s}"], cols[f"a|{s}"] = m, per["all"] * m
    counts = pd.DataFrame(cols, index=per.index).reset_index(drop=True)

    def total(x: Sums) -> np.ndarray:
        parts = [100 * _div(x[f"c|{s}"], x[f"q|{s}"]) + 100 * _div(x[f"a|{s}"], x[f"i|{s}"]) for s in subtasks]
        return np.sum(parts, axis=0) if parts else np.array([math.nan])

    return Units(counts, {"perception_total": total}, RESAMPLING["mme_perception"], per["split"].to_numpy(dtype=str))


def hallusionbench_units(frame: pd.DataFrame) -> Units:
    """HallusionBench units = question sets (category, subcategory, set_id). Per set: questions and right ones,
    question pairs (category_subcategory_set_id_question_id) right on every figure, figures (category_subcategory_
    set_id_figure_id; VS questions with figure_id 0 have no figure) right on every question (bench_metrics.
    hallusionbench_scores)."""
    s = {c: frame[c].astype(str) for c in ("category", "subcategory", "set_id", "figure_id", "hb_question_id")}
    correct = frame["pred"].map(BM.yes_no_label) == _gold(frame["answer"])
    set_key = s["category"] + "_" + s["subcategory"] + "_" + s["set_id"]
    pair_key = set_key + "_" + s["hb_question_id"]
    fig_key = set_key + "_" + s["figure_id"]
    has_fig = ~((s["category"] == "VS") & (s["figure_id"] == "0"))
    pairs = correct.groupby(pair_key).all()
    pair_set = set_key.groupby(pair_key).first()
    figs = correct[has_fig].groupby(fig_key[has_fig]).all()
    fig_set = set_key[has_fig].groupby(fig_key[has_fig]).first()
    sets = sorted(set(set_key))
    counts = pd.DataFrame({
        "n_q": correct.groupby(set_key).size(), "c_q": correct.astype(int).groupby(set_key).sum(),
        "n_pair": pairs.groupby(pair_set).size(), "c_pair": pairs.astype(int).groupby(pair_set).sum(),
        "n_fig": figs.groupby(fig_set).size(), "c_fig": figs.astype(int).groupby(fig_set).sum(),
    }).reindex(sets).fillna(0).reset_index(drop=True)
    return Units(counts, {"all_accuracy": lambda x: _div(x["c_q"], x["n_q"]),
                          "pair_accuracy": lambda x: _div(x["c_pair"], x["n_pair"]),
                          "figure_accuracy": lambda x: _div(x["c_fig"], x["n_fig"])},
                 RESAMPLING["hallusionbench"])


def amber_disc_units(frame: pd.DataFrame) -> Units:
    """AMBER discriminative units = questions: right answer, truth "no", answered "no", right "no" (overall
    accuracy and F1 with "no" positive, bench_metrics.amber_disc_scores)."""
    gold, pred = _gold(frame["answer"]), frame["pred"].map(BM.yes_no_label)
    counts = pd.DataFrame({"n": 1, "correct": (gold == pred).astype(int), "truth_no": (gold == "no").astype(int),
                           "pred_no": (pred == "no").astype(int),
                           "right_no": ((gold == "no") & (pred == "no")).astype(int)}).reset_index(drop=True)
    return Units(counts, {"accuracy": lambda x: _div(x["correct"], x["n"]),
                          "f1": lambda x: _f1(_div(x["right_no"], x["pred_no"]), _div(x["right_no"], x["truth_no"]))},
                 RESAMPLING["amber_disc"])


def vqa_units(frame: pd.DataFrame) -> Units:
    """VQAv2 units = questions: the official accuracy of each answer, every prediction normalised
    (bench_metrics.vqa_accuracy(normalize_unanimous=True), as vlmhall.bench.score_benchmark)."""
    acc = [BM.vqa_accuracy(p, json.loads(a) if isinstance(a, str) else list(a), normalize_unanimous=True)
           for p, a in zip(frame["pred"], frame["answers"], strict=True)]
    counts = pd.DataFrame({"n": np.ones(len(acc)), "acc": np.asarray(acc, dtype=float)})
    return Units(counts, {"accuracy": lambda x: _div(x["acc"], x["n"])}, RESAMPLING["vqav2_1000"])


AMBER_GEN_COUNTS = ("n", "n_nouns", "n_hallucinated_nouns", "n_truth_objects", "n_truth_covered", "n_hallu_objects",
                    "n_hallu_covered", "n_hallucinated_responses")
CHAIR_COUNTS = ("n_captions", "n_hallucinated_captions", "n_mentions", "n_hallucinated_mentions", "n_gt_objects",
                "n_recalled_objects")


def amber_gen_units(frame: pd.DataFrame, annotations: Sequence[Mapping[str, Any]], resources: Any,
                    nlp: Any) -> Units:
    """AMBER generative units = responses: bench_metrics.amber_gen_scores counts of each response on its own
    (CHAIR = hallucinated / counted nouns; Cover, Hal, Cog likewise)."""
    by_id = {int(a["id"]): a for a in annotations}
    recs = []
    for i in range(len(frame)):
        one = frame.iloc[[i]]
        a = by_id.get(int(one["question_id"].iloc[0]))
        scored = BM.amber_gen_scores(one, [a] if a is not None else [], resources, nlp)
        recs.append({k: scored[k] for k in AMBER_GEN_COUNTS})
    counts = pd.DataFrame(recs, columns=list(AMBER_GEN_COUNTS))
    return Units(counts, {"chair": lambda x: _div(x["n_hallucinated_nouns"], x["n_nouns"]),
                          "cover": lambda x: _div(x["n_truth_covered"], x["n_truth_objects"]),
                          "hal": lambda x: _div(x["n_hallucinated_responses"], x["n"]),
                          "cog": lambda x: _div(x["n_hallu_covered"], x["n_hallu_objects"])},
                 RESAMPLING["amber_gen"])


def chair_units(frame: pd.DataFrame, ground_truth: Mapping[int, set[str]], vocab: Any,
                lemmatize: Callable[[str], list[str]]) -> Units:
    """CHAIR units = captions: bench_metrics.chair_scores counts of each caption on its own."""
    recs = []
    for i in range(len(frame)):
        scored = BM.chair_scores(frame.iloc[[i]], ground_truth, vocab, lemmatize)
        recs.append({k: scored[k] for k in CHAIR_COUNTS})
    counts = pd.DataFrame(recs, columns=list(CHAIR_COUNTS))
    return Units(counts, {"chair_s": lambda x: _div(x["n_hallucinated_captions"], x["n_captions"]),
                          "chair_i": lambda x: _div(x["n_hallucinated_mentions"], x["n_mentions"]),
                          "recall": lambda x: _div(x["n_recalled_objects"], x["n_gt_objects"])},
                 RESAMPLING["chair_500"])


# --------------------------------------------------------------------------- bootstrap

def unit_draws(n: int, strata: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """One bootstrap replicate: unit indices drawn with replacement, as many per stratum as it has units (strata in
    sorted label order; None = one stratum)."""
    if strata is None:
        return rng.integers(0, n, size=n)
    labels = np.asarray(strata).astype(str)
    parts = [np.flatnonzero(labels == s) for s in sorted(set(labels.tolist()))]
    return np.concatenate([pos[rng.integers(0, len(pos), size=len(pos))] for pos in parts])


def point_estimates(units: Units) -> dict[str, float]:
    """Each headline metric on all units."""
    sums = {c: np.array([float(units.counts[c].sum())]) for c in units.counts.columns}
    return {name: (float(fn(sums)[0]) if len(units.counts) else math.nan) for name, fn in units.metrics.items()}


def bootstrap_units(units: Units, n_boot: int = N_BOOT, seed: int = 0, allow_small: bool = False
                    ) -> dict[str, dict[str, Any]]:
    """{metric: {estimate, ci_lo, ci_hi, n_boot_undefined, n_units}}: 95% percentile CI over n_boot replicates of
    the units (np.random.default_rng(seed); see unit_draws). NaN CI with 0 units."""
    n_boot = int(n_boot)
    if n_boot < 1 or (n_boot < MIN_N_BOOT and not allow_small):
        raise ValueError(f"n_boot={n_boot} < {MIN_N_BOOT} (SPEC H7); allowed only with --limit")
    counts = units.counts.to_numpy(dtype=float)
    n = len(counts)
    est = point_estimates(units)
    out: dict[str, dict[str, Any]] = {}
    if n == 0:
        return {m: {"estimate": math.nan, "ci_lo": math.nan, "ci_hi": math.nan, "n_boot_undefined": n_boot,
                    "n_units": 0} for m in units.metrics}
    rng = np.random.default_rng(int(seed))
    reps = np.empty((n_boot, counts.shape[1]), dtype=float)
    for r in range(n_boot):
        reps[r] = counts[unit_draws(n, units.strata, rng)].sum(axis=0)
    rep_sums = {c: reps[:, j] for j, c in enumerate(units.counts.columns)}
    for name, fn in units.metrics.items():
        vals = np.asarray(fn(rep_sums), dtype=float)
        fin = vals[np.isfinite(vals)]
        lo, hi = (float(v) for v in np.percentile(fin, CI_PERCENTILES)) if len(fin) else (math.nan, math.nan)
        out[name] = {"estimate": est[name], "ci_lo": lo, "ci_hi": hi, "n_boot_undefined": int(n_boot - len(fin)),
                     "n_units": n}
    return out


# --------------------------------------------------------------------------- one model x benchmark

def status_of(n_rows: int, n_manifest: int) -> str:
    if n_rows == 0:
        return MISSING
    return COMPLETE if n_rows >= n_manifest else PARTIAL


def same_value(a: Any, b: Any) -> bool:
    """Equal floats (relative 1e-9), or both missing / NaN."""
    fa = math.nan if a is None else float(a)
    fb = math.nan if b is None else float(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)


def scores_json_check(path: Path, name: str, rows_sha: str | None, n_rows: int
                      ) -> tuple[str, dict[str, Any] | None]:
    """(absent | unreadable | stale | fresh, its headline): fresh = method greedy, same rows sha256 and row count."""
    if not path.is_file():
        return "absent", None
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        rows = s.get("rows") or {}
        head = B.headline(B.BENCHMARKS[name], s) if s.get("scores") else {}
        fresh = (s.get("method", B.GREEDY) == B.GREEDY and rows.get("sha256") == rows_sha
                 and int(rows.get("n_rows_scored", -1)) == int(n_rows))
    except (OSError, ValueError, TypeError, AttributeError) as e:
        log.warning("%s: unreadable (%s)", path.as_posix(), e)
        return "unreadable", None
    return ("fresh" if fresh else "stale"), {m: head.get(m) for m in HEADLINE[name]}


def build_units(name: str, frame: pd.DataFrame, manifest: pd.DataFrame, resources: B.ScoringResources
                ) -> tuple[Units, pd.DataFrame, dict[str, Any] | None]:
    """(units, the frame scored, bench_metrics' headline on the whole frame or None when not recomputed)."""
    spec = B.BENCHMARKS[name]
    if name == "mme_perception":
        kept, _ = B.complete_mme_images(frame, manifest)
        check = B.headline(spec, {"scores": BM.mme_scores(kept)}) if len(kept) else None
        return mme_units(kept), kept, check
    if name == "hallusionbench":
        return hallusionbench_units(frame), frame, B.headline(spec, {"scores": BM.hallusionbench_scores(frame)})
    if name == "amber_disc":
        return amber_disc_units(frame), frame, B.headline(spec, {"scores": BM.amber_disc_scores(frame)})
    if name == "vqav2_1000":
        return vqa_units(frame), frame, B.headline(spec, {"scores": BM.vqa_scores(frame, normalize_unanimous=True)})
    if name == "amber_gen":
        annotations, res, nlp = resources.amber()
        return amber_gen_units(frame, annotations, res, nlp), frame, None
    if name == "chair_500":
        gt, vocab, lemmatize = resources.chair([coco.coco_id_of(q) for q in frame["question_id"]])
        return chair_units(frame, gt, vocab, lemmatize), frame, None
    raise ValueError(f"unknown benchmark {name!r}")


def analyze_cell(model: str, root: Path | None, name: str, manifest: pd.DataFrame, n_manifest: int,
                 resources: B.ScoringResources, *, n_boot: int, seed: int, allow_small: bool,
                 limit: int | None) -> list[dict[str, Any]]:
    """The rows of one model x benchmark (one per headline metric); problems are flagged, never raised."""
    base: dict[str, Any] = {"model": model, "benchmark": name, "scale": SCALE[name], "status": MISSING,
                            "n_manifest": n_manifest, "n_rows": 0, "n_scored": 0, "resampling": RESAMPLING[name],
                            "n_boot": n_boot, "seed": seed, "scores_json": "absent", "limit": limit}
    notes: list[str] = []
    results: dict[str, dict[str, Any]] = {}

    def finish() -> list[dict[str, Any]]:
        base["note"] = "; ".join(notes)
        return [{**{c: "" for c in COLUMNS}, **base, "metric": m, **results.get(m, {})} for m in HEADLINE[name]]

    if root is None:
        notes.append("no --in given for this model")
        return finish()
    folder = root / B.output_dir_name(name)
    rows_path = folder / "rows.csv"
    base["rows_path"] = rows_path.as_posix()
    if not rows_path.is_file():
        notes.append(f"{rows_path.as_posix()} not found")
        return finish()
    base["rows_sha256"] = sha256_file(rows_path)
    try:
        df = read_results(rows_path, B.ROW_COLUMNS, key_cols=B.KEY_COLS, row_ok=B.row_ok)
    except (ValueError, OSError) as e:
        base["status"] = ERROR
        notes.append(f"unreadable rows: {e}")
        return finish()
    greedy = df[df["method"] == B.GREEDY] if not df.empty else df
    used = B.rows_for_selection(greedy, manifest, B.GREEDY)
    if len(greedy) > len(used):
        notes.append(f"{len(greedy) - len(used)} greedy row(s) outside the manifest selection ignored")
    if len(df) > len(greedy):
        notes.append(f"{len(df) - len(greedy)} non-greedy row(s) ignored")
    ids = sorted(set(used["model"])) if not used.empty else []
    base.update(n_rows=len(used), status=status_of(len(used), n_manifest), model_id=";".join(ids))
    if len(ids) > 1:
        base["status"] = ERROR
        notes.append(f"rows of several models: {ids}")
        return finish()
    if base["status"] == PARTIAL:
        notes.append(f"{len(used)} of {n_manifest} manifest items have rows")
    sj_status, sj_head = scores_json_check(folder / SCORES_NAME, name, base["rows_sha256"], len(used))
    base["scores_json"] = sj_status
    if used.empty:
        return finish()
    try:
        frame = B.scoring_frame(used, manifest)
        units, scored, check = build_units(name, frame, manifest, resources)
    except (BM.NLPUnavailable, ImportError, OSError) as e:  # scorer NLP or data files unavailable
        notes.append(f"no per-item counts, so no CI ({type(e).__name__}: {e})")
        if sj_status == "fresh" and sj_head is not None:
            results = {m: {"estimate": "" if sj_head.get(m) is None else sj_head[m]} for m in HEADLINE[name]}
            base.update(scores_json="used", n_scored=len(used))
            notes.append("estimate from scores.json (same rows)")
        return finish()
    except (ValueError, RuntimeError, KeyError) as e:
        base["status"] = ERROR
        notes.append(f"scoring failed ({type(e).__name__}: {e})")
        return finish()
    base["n_scored"] = len(scored)
    if len(scored) < len(used):
        notes.append(f"{len(used) - len(scored)} row(s) of images with a question missing left out (acc+ is per "
                     "image)")
    res = bootstrap_units(units, n_boot=n_boot, seed=seed, allow_small=allow_small)
    if check is not None and not all(same_value(res[m]["estimate"], check.get(m)) for m in HEADLINE[name]):
        base["status"] = ERROR
        notes.append(f"per-unit estimate {({m: res[m]['estimate'] for m in HEADLINE[name]})} != bench_metrics "
                     f"{check}")
    if sj_status == "fresh" and sj_head is not None:
        ok = all(same_value(res[m]["estimate"], sj_head.get(m)) for m in HEADLINE[name])
        base["scores_json"] = "match" if ok else "mismatch"
        if not ok:
            base["status"] = ERROR
            notes.append(f"scores.json headline {sj_head} != ours")
    results = {m: {k: res[m][k] for k in ("estimate", "ci_lo", "ci_hi", "n_boot_undefined", "n_units")}
               for m in HEADLINE[name]}
    return finish()


# --------------------------------------------------------------------------- tables

def _fmt(x: Any, scale: str) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(v):
        return "nan"
    return f"{v:.1f}" if scale == POINTS else f"{100 * v:.1f}"


def _blank(x: Any) -> bool:
    return x is None or (isinstance(x, str) and x == "")


def cell_text(rows: pd.DataFrame) -> str:
    """One model x benchmark cell of the md table: each metric with its CI, then *status n_rows/n_manifest*."""
    r0 = rows.iloc[0]
    parts = []
    for r in rows.itertuples(index=False):
        if _blank(r.estimate):
            continue
        ci = "" if _blank(r.ci_lo) else f" [{_fmt(r.ci_lo, r.scale)}, {_fmt(r.ci_hi, r.scale)}]"
        parts.append(f"{r.metric} {_fmt(r.estimate, r.scale)}{ci}")
    tag = f"{r0['status']} {r0['n_rows']}/{r0['n_manifest']}"
    return "<br>".join([*parts, f"*{tag}*"]) if parts else f"*{tag}*"


def markdown(table: pd.DataFrame, models: Sequence[str], meta: Mapping[str, Any]) -> str:
    lines = ["# Benchmark baselines (greedy), model x benchmark", "",
             f"Generated by `{SCRIPT}` at {meta['generated_utc']}. Values: fractions shown x100, MME perception in "
             "points (max 2000); 95% bootstrap CI in brackets (units per benchmark in the csv `resampling` column, "
             f"{meta['n_boot']} replicates, seed {meta['seed']}). Display rounded to 1 decimal; "
             f"`{STEM}.csv` has the unrounded values. Each cell ends with *status n_rows/n_manifest*.", "",
             "| model | " + " | ".join(HEADLINE) + " |", "|---|" + "---|" * len(HEADLINE)]
    for m in models:
        cells = [cell_text(table[(table["model"] == m) & (table["benchmark"] == b)]) for b in HEADLINE]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    flagged = table.drop_duplicates(["model", "benchmark"])
    flagged = flagged[flagged["status"] != COMPLETE]
    lines += ["", f"## Flagged cells ({len(flagged)} of {len(models) * len(HEADLINE)})", ""]
    if flagged.empty:
        lines.append("None: every cell is complete.")
    for r in flagged.itertuples(index=False):
        lines.append(f"- {r.model} / {r.benchmark}: **{r.status}**, {r.n_rows} of {r.n_manifest} rows; scores.json "
                     f"{r.scores_json}" + (f"; {r.note}" if r.note else ""))
    lines += ["", "Headline metrics: " + "; ".join(f"{b}: {', '.join(ms)}" for b, ms in HEADLINE.items()) + ".", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def parse_inputs(specs: Sequence[str]) -> dict[str, Path]:
    """--in <model>=<dir> values -> {model: dir} (order kept)."""
    out: dict[str, Path] = {}
    for s in specs:
        model, sep, path = s.partition("=")
        model = model.strip()
        if not sep or not model or not path.strip():
            raise ValueError(f"--in wants <model>=<dir>, got {s!r}")
        if model in out:
            raise ValueError(f"--in given twice for model {model!r}")
        out[model] = Path(path.strip())
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="inputs", action="append", default=[], metavar="MODEL=DIR",
                   help="run_bench output folder of a model (repeatable), e.g. qwen=results/qwen/bench")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "baselines")
    p.add_argument("--manifest-dir", type=Path, default=M.MANIFEST_DIR)
    p.add_argument("--data-cache", type=Path, default=None, help="scorer data cache (default: vlmhall.data's)")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest items of each benchmark")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.n_boot < MIN_N_BOOT and a.limit is None:
        p.error(f"--n-boot below {MIN_N_BOOT} needs --limit (SPEC H7)")
    try:
        a.input_dirs = parse_inputs(a.inputs)
    except ValueError as e:
        p.error(str(e))
    return a


def main(argv: Sequence[str] | None = None, *, scoring: B.ScoringResources | None = None) -> int:
    started, git = utc_now(), git_state()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    setup_logging(a.out / "analyze_bench.log")
    log.info("command: %s", shlex.join([SCRIPT, *argv]))
    resources = scoring if scoring is not None else B.ScoringResources(cache=a.data_cache)
    models = [*MODELS, *[m for m in a.input_dirs if m not in MODELS]]
    manifests: dict[str, dict[str, Any]] = {}
    selections: dict[str, tuple[pd.DataFrame, int]] = {}
    for name in HEADLINE:
        mpath = M.manifest_path(name, a.manifest_dir)
        full = M.load_manifest(mpath)
        selections[name] = (B.select_rows(full, a.limit), len(full))
        manifests[name] = {"path": mpath.as_posix(), "sha256": sha256_file(mpath), "n_rows": len(full),
                           "n_selected": len(selections[name][0])}
    recs: list[dict[str, Any]] = []
    for model in models:
        for name in HEADLINE:
            selected, n_full = selections[name]
            cell = analyze_cell(model, a.input_dirs.get(model), name, selected, n_full, resources,
                                n_boot=a.n_boot, seed=a.seed, allow_small=a.limit is not None, limit=a.limit)
            recs.extend(cell)
            r0 = cell[0]
            log.info("%-8s %-15s %-8s %s/%s rows: %s", model, name, r0["status"], r0["n_rows"], r0["n_manifest"],
                     {r["metric"]: r["estimate"] for r in cell})
    table = pd.DataFrame(recs, columns=list(COLUMNS))
    csv_path, md_path = a.out / f"{STEM}.csv", a.out / f"{STEM}.md"
    table.to_csv(csv_path, index=False, lineterminator="\n")
    meta = {"script": SCRIPT, "generated_utc": utc_now(), "models": models,
            "inputs": {m: d.as_posix() for m, d in a.input_dirs.items()}, "headline": HEADLINE,
            "resampling": RESAMPLING, "n_boot": a.n_boot, "seed": a.seed, "limit": a.limit, "manifests": manifests,
            "rows": {r["rows_path"]: r["rows_sha256"] for r in recs if r["rows_path"]},
            "status_counts": table.drop_duplicates(["model", "benchmark"])["status"].value_counts().to_dict(),
            "outputs": {"table": csv_path.as_posix(), "markdown": md_path.as_posix()}}
    md_path.write_text(markdown(table, models, meta), encoding="utf-8", newline="\n")
    write_meta(a.out / f"{STEM}.meta.json", meta, device="cpu", env=env_info("cpu"), argv=[SCRIPT, *argv],
               started_at=started, git=git)
    log.info("wrote %s (%d rows), %s and the .meta.json", csv_path.as_posix(), len(table), md_path.as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
