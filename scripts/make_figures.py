"""Figures from results/ only (SPEC D4): the RQ1 figures (P2-5a), the RQ2 figures (P2-5b), the Phase 3-4
figures (P5-1) and slide versions (B7, B9).

RQ1 inputs (read only): scripts/analyze_rq1.py outputs in <results>/<model>/rq1/, i.e. summary_<m>.json plus the
table a figure needs (rq1_condition_metrics_<m>.csv, rq1_contrasts_<m>.csv or pope_baseline_<m>.csv), for
m = pope_analysis_1500 (qwen, internvl, llava: the 3-model figures) and m = pope_full_9000 (qwen only, R1.4).
RQ2 inputs (read only): scripts/analyze_rq2.py outputs in <results>/<model>/rq2/ (summary.json, rq2_band.csv,
rq2_knockout_by_layer.csv, rq2_attention_by_layer.csv, rq2_contrasts_by_layer.csv) and <results>/rq2_cross_model.json,
for qwen, internvl and llava on pope_rq2_300 (SPEC R2.1; outputs for another manifest render, flagged not reportable).
Phase 3-4 inputs (read only; each with its .meta.json, both hashed in manifest.json):
  results/bench_baselines/bench_baselines.csv (analyze_bench), <results>/<model>/rq1/rq1_confidence_matched_<m>.csv
  (analyze_confidence_matched), <results>/<model>/rq3/detector_final_<m>.csv (train_detector, final detector) with
  m = pope_full_9000 for qwen and pope_analysis_1500 for internvl and llava, and results/rq4_full/rq4_full.csv
  (analyze_rq4_full; qwen and llava).
A model whose files are missing is skipped with a logged note, never faked; a figure with no model left is skipped.

Registry FIGURES (in this order; --limit K takes the first K entries); one render function per figure kind:
  1. rq1_reliance_<m>        flip rate, KL(original || cf), yes-no gap shift per counterfactual, all questions (R1.2)
  2. rq1_fp_vs_tp_<m>        primary R1.3 contrast mean(FP) - mean(TP) per counterfactual; n_FP / n_TP (S3)
  3. rq1_fp_vs_tn_<m>        secondary contrast mean(FP) - mean(TN); S2 caveat in the footnote and the caption
  4. pope_baseline_<m>       POPE accuracy and F1 of the original condition per split and pooled (H9)
  5. rq2_knockout            per model: knockout drop -mean delta log p(gt) per layer, all questions, 95% CI band, the
                             R2.3 image-access band shaded and its 10%-of-max threshold drawn (R2.2, R2.3)
  6. rq2_knockout_fp_vs_tp   per model: the drop per layer for FP vs TP (primary, R2.4) with CI bands and n per group
                             (S3), and the FP - TP difference with its unpaired CI
  7. rq2_attention_fp_vs_tp  per model: attention mass answer position -> image tokens per layer, FP vs TP, and
                             FP - TP; descriptive (R2.5: attention is descriptive, the knockout is causal)
  8. rq2_cross_family        drop curves of all models on relative depth l/L, each model's band, the regions where
                             >= 2 families' bands overlap and, marked apart, where all (>= 3) families' bands overlap,
                             and the cross-family consistency verdict of rq2_cross_model.json (R2.3)
  9. bench_baselines         greedy headline metric per benchmark x model with its 95% CI (MME perception total,
                             HallusionBench all / pair accuracy, AMBER disc accuracy, AMBER gen Hal, CHAIR-500 CHAIR_s,
                             VQAv2 accuracy); fractions drawn as percent, MME perception in points
 10. rq1_confidence_matched  FP - TP difference per model, raw vs margin-matched (quantile bins of the FP logit gap),
                             with CIs, for no_image (KL, flip) and shuffle4 (flip)
 11. rq3_detector_final      test AUROC with CI by feature set (confidence, cheap, onepass, full_v2) per model; columns
                             test POPE H3a and test AMBER discriminative; rows task FP vs all other answers and any
                             error vs correct
 12. rq4_vs_greedy           forest plot of paired VCD / PAI minus greedy diffs with CIs per model x headline metric,
                             the R4.6 regression bounds of rq4_full.csv (section regression) drawn, cells without a
                             complete row labelled "not run"; differences of fractions in points (x 100), MME
                             perception in points
 13. slide_rq4               slide version of 12 (reports/final/slides.md): VCD and PAI minus greedy with paired CIs per
                             model on POPE pooled accuracy, CHAIR-500 CHAIR_s, HallusionBench pair accuracy and VQAv2
                             accuracy, in points; 2 x 2 panels
 14. slide_rq1               slide version of 10: FP - TP no_image KL per model, raw vs margin-matched, one panel
 15. slide_rq2_depth         slide version of 8 (B9): drop curves on relative depth, each model's band and the regions
                             where all families' bands overlap, labelled with their range; no >= 2 row, no verdict text
 16. slide_rq2_fp            slide version of 6 (B9): knockout drop per layer for FP vs TP, one panel per model
 17. slide_bench             slide version of 9 (B9): AMBER discriminative accuracy, AMBER generative Hal and CHAIR-500
                             CHAIR_s per model, in percent
 18. slide_rq3_pope          slide version of 11 (B9): test POPE H3a AUROC, FP vs all, four feature sets
 19. slide_qualitative       qualitative example (B13): one POPE image with qwen's p(yes) for a hallucinated "yes" (FP)
                             and a correct "yes" (TP) on it, original vs image removed, chosen by the rule QUAL_RULE
                             from <results>/qwen/rq1/rows.csv (run_rq1); its pixels come from the POPE dataset (HF
                             cache) through vlmhall.data.pope and the frozen manifest, the one figure input outside
                             results/ (manifest.json: pixels, d4_note)
Phase 3-4 figures draw only values read from their CSV (estimates and CI bounds as written; figures 9, 12, 13 and 17
times the DISPLAY_FACTORS of the row's scale column: fraction x 100, points x 1); a cell without a complete row is
labelled, never drawn. The slide figures (13-19) are rendered under SLIDE_STYLE at a size that build_slides places at
a scale >= 1 next to a text column, so every text is >= SLIDE_MIN_FONT_PT (14 pt) on the slide; no footnote (caption
only).
Every drawn marker and CI bar carries a gid "<figure>|<panel>|<model>|<role>" so that the tests read the plotted values
back.
RQ1 figures have one column per split plus pooled (R1.3 per split) and counterfactuals in R1.1 order. Every point
is a value analyze_rq1 wrote, with its 95% bootstrap CI as error bar (per split: questions iid; pooled: item_key
clusters). Each model has one fixed Okabe-Ito colour, marker and x offset in every figure. In the contrast figures
(2, 3) a point where either group has n < MIN_GROUP_N (10) questions is drawn hollow, its CI bar dotted and without
caps, and the caption says that its bootstrap CI is not meaningful (S3; e.g. one FP question in a split).
RQ2 curves are values analyze_rq2 wrote (95% percentile bootstrap CIs over item_key clusters as shaded bands), at the
0-based LLM layer (figures 5-7) or the centre of the layer's relative-depth interval [l/L, (l+1)/L) (figure 8).
Degenerate or partial RQ2 inputs (partial or --limit analyze_rq2 output, fewer than 2 item_key clusters, an empty
FP or TP group) render with a visible "DEGENERATE / PARTIAL INPUT" note in the model's panels.

Outputs in --out (default figures/): <figure>.png (300 dpi) and <figure>.pdf (vector) per rendered figure;
manifest.json (vlmhall.io.write_meta: command, environment, git state at start): per figure its file names and
sha256, the input files and sha256, caption, notes, command and git state at start (contrast figures also
"small_n": the threshold and the hollow points per model and split); skipped figures and models with the reason;
min_group_n; registry files in --out that this run did not write ("stale_files"); make_figures.log.
Figures are reportable only when made from the project's results/ with complete, non --limit analyze_rq1 /
analyze_rq2 outputs (RQ2: on pope_rq2_300, consistent with rq2_cross_model.json) (manifest.json:
reportable_inputs, per figure not_reportable).

Exit codes: 0 done (also when nothing could be rendered); 1 malformed analyze_rq1 / analyze_rq2 output.

    .venv/Scripts/python scripts/make_figures.py --out figures/
    .venv/Scripts/python scripts/make_figures.py --results-root checks/rq2_analysis_1 --out checks/figures_rq2/
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import re
import shlex
import sys
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no display; set before anything imports pyplot

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from vlmhall import rq1, rq2  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.manifests import POPE_SPLITS, RQ2_NAME  # noqa: E402

log = logging.getLogger("vlmhall.make_figures")

SCRIPT = "scripts/make_figures.py"
MANIFEST_NAME = "manifest.json"
LOG_NAME = "make_figures.log"
MODELS: tuple[str, ...] = ("qwen", "internvl", "llava")
OUR_CHECKPOINTS: dict[str, str] = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf",
                                   "llava": "llava-hf/llava-1.5-7b-hf"}
# Okabe-Ito (colour-blind safe): blue, orange, bluish green; marker shape and x offset repeat the model identity.
MODEL_COLORS: dict[str, str] = {"qwen": "#0072B2", "internvl": "#E69F00", "llava": "#009E73"}
MODEL_MARKERS: dict[str, str] = {"qwen": "o", "internvl": "s", "llava": "^"}
MODEL_OFFSETS: dict[str, float] = {"qwen": -0.22, "internvl": 0.0, "llava": 0.22}
ANALYSIS_1500 = "pope_analysis_1500"
FULL_9000 = "pope_full_9000"
MANIFEST_MODELS: dict[str, tuple[str, ...]] = {ANALYSIS_1500: MODELS, FULL_9000: ("qwen",)}  # R1.4 coverage
CONDITION_ORDER: tuple[str, ...] = rq1.COUNTERFACTUALS  # R1.1 order without 'original'
SCOPE_ORDER: tuple[str, ...] = (*POPE_SPLITS, rq1.POOLED)
METRICS: tuple[str, ...] = rq1.METRICS
METRIC_LABELS: dict[str, str] = {"flip": "flip rate\n(fraction of questions)",
                                 "kl": "KL(original ‖ counterfactual)\n(nats)",
                                 "gap_shift": "yes−no logit-gap shift\n(logits, cf − original)"}
METRIC_SHORT: dict[str, str] = {"flip": "flip rate (fraction)", "kl": "KL (nats)", "gap_shift": "gap shift (logits)"}
POPE_FIG_METRICS: tuple[str, ...] = ("accuracy", "f1")
POPE_LABELS: dict[str, str] = {"accuracy": "accuracy (fraction correct)", "f1": "F1 ('yes' = positive; 0–1)"}
CONTRAST_SPECS: dict[str, tuple[str, str, bool, str]] = {name: (ga, gb, primary, caveat)
                                                         for name, ga, gb, primary, caveat in rq1.CONTRASTS}
DPI = 300
FORMATS: tuple[str, ...] = ("png", "pdf")
SAVE_METADATA: dict[str, dict[str, Any] | None] = {"png": None, "pdf": {"CreationDate": None}}  # reproducible PDF
CAP_HALF_WIDTH = 0.05  # error-bar cap half width, x units
# Contrast points (figures 2, 3) where either group has fewer questions than this: hollow marker, dotted CI bar
# without caps (S3: with so few questions the bootstrap CI of the group mean is not meaningful, e.g. n_FP = 1).
MIN_GROUP_N = 10
SMALL_N_SENTENCE = f"Hollow markers: n < {MIN_GROUP_N} in a group; the bootstrap CI is not meaningful."
SMALL_N_STYLE = "hollow marker, CI bar dotted without caps"
STYLE: dict[str, Any] = {
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 7, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "figure.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 100,
}
FOOTNOTE_FONTSIZE = 6.5
TITLE_FONTSIZE = 9

# analyze_rq1 output schema (scripts/analyze_rq1.py, vlmhall/rq1.py)
SUMMARY_PATTERN = "summary_{manifest}.json"
TABLE_PATTERNS: dict[str, str] = {"condition_metrics": "rq1_condition_metrics_{manifest}.csv",
                                  "contrasts": "rq1_contrasts_{manifest}.csv",
                                  "pope_baseline": "pope_baseline_{manifest}.csv"}
_COMMON = ("model", "manifest", "split", "resampling", "n_boot", "partial")
# analyze_rq2 output schema (scripts/analyze_rq2.py: <model>/rq2/ tables are vlmhall.rq2 columns tagged with model,
# manifest and partial; rq2_band.csv is analyze_rq2.band_table)
RQ2_EXPERIMENT = "rq2"
RQ2_SUMMARY = "summary.json"
RQ2_CROSS = "rq2_cross_model.json"
RQ2_FILES: dict[str, str] = {"rq2_band": "rq2_band.csv", "rq2_knockout": "rq2_knockout_by_layer.csv",
                             "rq2_attention": "rq2_attention_by_layer.csv",
                             "rq2_contrasts": "rq2_contrasts_by_layer.csv"}
# scripts/analyze_rq2_margin_matched.py output (same <model>/rq2/ folder), read by the slide_rq2_fp figure
RQ2_MATCHED_FILE = "rq2_margin_matched_{manifest}.csv"
RQ2_MATCHED_META = "rq2_margin_matched_{manifest}.meta.json"
RQ2_MATCHED_METRIC = "gap_shift"
RQ2_MATCHED_COLUMNS: tuple[str, ...] = ("model", "manifest", "layer", "metric", "n_fp", "n_tp", "fp_mean", "tp_mean",
                                        "matched_diff", "matched_ci_lo", "matched_ci_hi", "matched_ci_excludes_0",
                                        "n_boot", "resampling", "n_bins")
RQ2_BAND_COLUMNS: tuple[str, ...] = ("layer", "rel_depth_start", "rel_depth_end", rq2.DROP, "drop_ci_lo", "drop_ci_hi",
                                     "n", "n_clusters", "n_fp", "ci_excludes_0", "at_least_fraction_of_max",
                                     "in_band", "max_drop", "threshold", "fraction")
RQ2_SUMMARY_KEYS: tuple[str, ...] = ("model", "model_id", "family", "manifest_name", "n_layers", "partial", "limit",
                                     "band", "outcome_counts")
RQ2_BAND_KEYS: tuple[str, ...] = ("runs", "relative_runs", "layers", "threshold", "max_drop", "reason",
                                  "n_clusters_min", "warning")
RQ2_COUNT_KEYS: tuple[str, ...] = ("n", "FP", "TP")
RQ2_CROSS_KEYS: tuple[str, ...] = ("manifest_name", "models_analysed", "partial", "limit", "per_model",
                                   "cross_family", "summary_text")
RQ2_VERDICT_KEYS: tuple[str, ...] = ("consistent", "reason", "overlap_regions", "n_families_analysed")
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "condition_metrics": (*_COMMON, "counterfactual", "group", "metric", "estimate", "ci_lo", "ci_hi", "n", "n_fp"),
    "contrasts": (*_COMMON, "counterfactual", "contrast", "group_a", "group_b", "metric", "diff", "ci_lo", "ci_hi",
                  "n_a", "n_b", "n_fp"),
    "pope_baseline": (*_COMMON, "n", "fp", *[f"{m}{s}" for m in POPE_FIG_METRICS for s in ("", "_ci_lo", "_ci_hi")]),
    "rq2_band": ("model", "manifest", *RQ2_BAND_COLUMNS, "partial"),
    "rq2_knockout": ("model", "manifest", *rq2.CURVE_COLUMNS, "partial"),
    "rq2_attention": ("model", "manifest", *rq2.ATTENTION_COLUMNS, "partial"),
    "rq2_contrasts": ("model", "manifest", *rq2.CONTRAST_COLUMNS, "partial"),
}
TEXT_COLUMNS: dict[str, tuple[str, ...]] = {
    "condition_metrics": ("model", "manifest", "split", "resampling", "counterfactual", "group", "metric"),
    "contrasts": ("model", "manifest", "split", "resampling", "counterfactual", "contrast", "group_a", "group_b",
                  "metric"),
    "pope_baseline": ("model", "manifest", "split", "resampling"),
    "rq2_band": ("model", "manifest"),
    "rq2_knockout": ("model", "manifest", "group", "resampling"),
    "rq2_attention": ("model", "manifest", "group", "metric", "resampling"),
    "rq2_contrasts": ("model", "manifest", "metric", "contrast", "group_a", "group_b", "resampling"),
}
BOOL_COLUMNS: dict[str, tuple[str, ...]] = {  # True/False columns; every other table: ("partial",)
    "rq2_band": ("ci_excludes_0", "at_least_fraction_of_max", "in_band", "partial"),
    "rq2_contrasts": ("primary", "partial"),
}


class FigureInputError(ValueError):
    """An analyze_rq1 / analyze_rq2 output is malformed (the message names the file)."""


# --------------------------------------------------------------------------- paths


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


@functools.lru_cache(maxsize=8)
def _frozen_manifest_sha256(path: Path) -> str | None:
    return sha256_file(path) if path.exists() else None


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class InputFile:
    model: str
    manifest: str
    kind: str
    path: Path
    sha256: str

    def record(self) -> dict[str, str]:
        return {"model": self.model, "manifest": self.manifest, "kind": self.kind, "path": _display(self.path),
                "sha256": self.sha256}


@dataclass
class ModelTable:
    """One model's analyze_rq1 table for one figure, restricted to the figure's rows (FigureSpec.select)."""
    model: str
    manifest: str
    kind: str
    table: pd.DataFrame
    checkpoint: str
    not_reportable: bool
    files: list[InputFile]
    manifest_sha256: str | None = None
    notes: list[str] = field(default_factory=list)
    pope_manifest: bool = True  # manifest / manifest_sha256 name a POPE manifest (manifest.json pope_manifests_sha256)


@dataclass
class RQ2Model(ModelTable):
    """One model's analyze_rq2 outputs for one figure: summary.json and the figure's tables (frames by kind; `table`
    is the primary one). flags: why its curves are degenerate or partial, drawn as a note in its panels."""
    family: str = ""
    n_layers: int = 0
    summary: dict[str, Any] = field(default_factory=dict)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


@dataclass
class FigureInputs:
    tables: dict[str, ModelTable] = field(default_factory=dict)  # present models, registry order
    skipped: dict[str, str] = field(default_factory=dict)  # model -> reason
    notes: list[str] = field(default_factory=list)  # figure-level notes (e.g. rq2_cross_model.json checks)
    extra_files: list[InputFile] = field(default_factory=list)  # figure-level inputs (rq2_cross_model.json)
    flagged: bool = False  # a figure-level input makes the figure not reportable
    cross: dict[str, Any] | None = None  # rq2_cross_model.json (figure rq2_cross_family)
    record: dict[str, Any] = field(default_factory=dict)  # extra manifest.json fields (Phase 3-4: input manifests)

    @property
    def not_reportable(self) -> bool:
        return self.flagged or any(t.not_reportable for t in self.tables.values())

    @property
    def files(self) -> list[InputFile]:
        return [f for t in self.tables.values() for f in t.files] + self.extra_files


@dataclass
class Rendered:
    fig: Figure
    caption: str
    notes: list[str] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)  # extra fields of the figure's manifest.json record


@dataclass(frozen=True)
class FigureSpec:
    """One registry entry. load(results_root, models, spec) -> FigureInputs; render(inputs, spec) -> Rendered.
    manifest: the manifest the figure is for (RQ2: the expected one, pope_rq2_300); source: the script whose outputs
    it reads; extra_tables: further per-model tables (RQ2 figures read more than one); style: the rcParams the figure
    is rendered and saved under (None: STYLE, the report figures; the slide figures: SLIDE_STYLE)."""
    fig_id: str
    kind: str
    description: str
    manifest: str
    models: tuple[str, ...]
    table: str
    load: Callable[[Path, Sequence[str], FigureSpec], FigureInputs]
    render: Callable[[FigureInputs, FigureSpec], Rendered]
    select: Mapping[str, str] = field(default_factory=dict)
    source: str = "analyze_rq1"
    extra_tables: tuple[str, ...] = ()
    style: Mapping[str, Any] | None = None

    @property
    def rc(self) -> dict[str, Any]:
        """The rcParams of this figure (STYLE unless the spec names its own)."""
        return dict(STYLE if self.style is None else self.style)


def parse_bool_column(values: pd.Series, where: str, column: str = "partial") -> np.ndarray:
    """'True'/'False' (any case, or bools) -> bool array; anything else raises FigureInputError."""
    s = values.astype(str).str.strip().str.lower()
    bad = ~s.isin(("true", "false"))
    if bad.any():
        raise FigureInputError(f"{where}: column {column!r} holds {sorted(set(s[bad]))[:3]}, expected True/False")
    return s.eq("true").to_numpy()


def read_summary(path: Path) -> dict[str, Any]:
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise FigureInputError(f"{_display(path)} is not valid JSON: {e}") from e
    if not isinstance(summary, dict):
        raise FigureInputError(f"{_display(path)} is not a JSON object")
    return summary


def read_table(path: Path, kind: str) -> pd.DataFrame:
    """An analyze_rq1 / analyze_rq2 CSV with its columns checked; numbers as float (empty cell = NaN, undefined)."""
    where = _display(path)
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise FigureInputError(f"{where} is not a readable CSV: {e}") from e
    missing = [c for c in TABLE_COLUMNS[kind] if c not in df.columns]
    if missing:
        source = "analyze_rq2" if kind in RQ2_FILES else "analyze_rq1"
        raise FigureInputError(f"{where} lacks column(s) {missing} (expected {source} {kind} output)")
    bools = BOOL_COLUMNS.get(kind, ("partial",))
    numeric = [c for c in TABLE_COLUMNS[kind] if c not in TEXT_COLUMNS[kind] and c not in bools]
    for c in numeric:
        try:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        except (ValueError, TypeError) as e:
            raise FigureInputError(f"{where}: column {c!r} is not numeric ({e})") from e
    for c in TEXT_COLUMNS[kind]:
        if df[c].isna().any():
            raise FigureInputError(f"{where}: column {c!r} has empty cells")
        df[c] = df[c].astype(str)
    for c in bools:
        df[c] = parse_bool_column(df[c], where, c)
    return df


def rq1_paths(results_root: Path, model: str, manifest: str, kind: str) -> dict[str, Path]:
    d = results_root / model / "rq1"
    return {"summary": d / SUMMARY_PATTERN.format(manifest=manifest),
            kind: d / TABLE_PATTERNS[kind].format(manifest=manifest)}


def load_rq1_model(results_root: Path, model: str, spec: FigureSpec) -> ModelTable | str:
    """The model's table for `spec`, or the reason it is skipped (files missing, no matching rows)."""
    paths = rq1_paths(results_root, model, spec.manifest, spec.table)
    missing = [_display(p) for p in paths.values() if not p.exists()]
    if missing:
        return "no analyze_rq1 output (" + ", ".join(missing) + " not found)"
    summary = read_summary(paths["summary"])
    table = read_table(paths[spec.table], spec.table)
    where = _display(paths[spec.table])
    manifests = sorted(set(table["manifest"]))
    if summary.get("manifest_name") != spec.manifest or manifests not in ([], [spec.manifest]):
        raise FigureInputError(f"{where} / summary are for manifest(s) {manifests} / "
                               f"{summary.get('manifest_name')!r}, expected {spec.manifest!r}")
    checkpoints = sorted(set(table["model"]))
    if len(checkpoints) > 1 or (checkpoints and summary.get("model") != checkpoints[0]):
        raise FigureInputError(f"{where} model(s) {checkpoints} do not match the summary's {summary.get('model')!r}")
    sel = table
    for col, value in spec.select.items():
        sel = sel[sel[col] == value]
    if sel.empty:
        return f"{where} has no rows" + (f" with {dict(spec.select)}" if spec.select else "")
    checkpoint = checkpoints[0] if checkpoints else str(summary.get("model", ""))
    notes: list[str] = []
    not_reportable = False
    if bool(table["partial"].any()) or bool(summary.get("partial")):
        notes.append(f"{model}: analyze_rq1 output flagged partial (not reportable)")
        not_reportable = True
    if summary.get("limit") is not None:
        notes.append(f"{model}: analyze_rq1 ran with --limit {summary.get('limit')} (not reportable)")
        not_reportable = True
    if checkpoint != OUR_CHECKPOINTS.get(model):
        notes.append(f"{model}: rows are for checkpoint {checkpoint!r}, expected {OUR_CHECKPOINTS.get(model)!r}")
    man = summary.get("manifest") if isinstance(summary.get("manifest"), dict) else {}
    manifest_sha = man.get("sha256")
    frozen = PROJECT_ROOT / "manifests" / f"{spec.manifest}.csv"
    frozen_sha = _frozen_manifest_sha256(frozen)
    if frozen_sha is not None and manifest_sha != frozen_sha:
        notes.append(f"{model}: summary manifest sha256 differs from {_display(frozen)}")
    files = [InputFile(model, spec.manifest, k, p, sha256_file(p)) for k, p in paths.items()]
    return ModelTable(model=model, manifest=spec.manifest, kind=spec.table, table=sel.reset_index(drop=True),
                      checkpoint=checkpoint, not_reportable=not_reportable, files=files,
                      manifest_sha256=manifest_sha, notes=notes)


def load_rq1_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    out = FigureInputs()
    for m in models:
        res = load_rq1_model(results_root, m, spec)
        if isinstance(res, str):
            out.skipped[m] = res
        else:
            out.tables[m] = res
    return out


# --------------------------------------------------------------------------- pure helpers


def ordered(values: Iterable[Any], order: Sequence[str]) -> list[str]:
    """Distinct values in `order` first (fixed order), then any others sorted."""
    present = list(dict.fromkeys(str(v) for v in values))
    return [v for v in order if v in present] + sorted(v for v in present if v not in order)


def aligned(df: pd.DataFrame, key_col: str, keys: Sequence[str], cols: Sequence[str]) -> dict[str, np.ndarray]:
    """Columns `cols` of `df` as float arrays aligned to `keys` on `key_col`; NaN where a key has no row."""
    dup = df[key_col].duplicated(keep=False)
    if dup.any():
        raise FigureInputError(f"rows repeat {key_col} {sorted(set(df.loc[dup, key_col]))[:5]} within one panel")
    idx = df.set_index(key_col)
    return {c: idx[c].reindex(list(keys)).to_numpy(dtype=float) for c in cols}


def n_range(values: Iterable[Any]) -> str:
    """'16' if every finite count is 16, '15–16' if they vary, 'n/a' if none."""
    v = [int(x) for x in pd.to_numeric(pd.Series(list(values), dtype=object), errors="coerce") if np.isfinite(x)]
    if not v:
        return "n/a"
    lo, hi = min(v), max(v)
    return str(lo) if lo == hi else f"{lo}–{hi}"


def ci_masks(est: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """(point drawn, CI bar drawn): a point needs a finite estimate, a bar also finite bounds."""
    e, a, b = (np.asarray(x, dtype=float) for x in (est, lo, hi))
    point = np.isfinite(e)
    return point, point & np.isfinite(a) & np.isfinite(b)


def small_group_mask(n_a: Sequence[float], n_b: Sequence[float], min_n: int = MIN_GROUP_N) -> np.ndarray:
    """True where either group's count is finite and below min_n (such a contrast point is drawn hollow). An empty
    count (NaN) does not by itself make a point hollow."""
    a, b = (np.asarray(x, dtype=float) for x in (n_a, n_b))
    return (np.isfinite(a) & (a < min_n)) | (np.isfinite(b) & (b < min_n))


def small_n_cells(table: pd.DataFrame, value_col: str = "diff", min_n: int = MIN_GROUP_N) -> dict[str, int]:
    """{split: number of drawn points (finite value) with n < min_n in a group} of one model's contrast rows,
    splits in SCOPE_ORDER; {} if none."""
    drawn = np.isfinite(table[value_col].to_numpy(dtype=float))
    hollow = small_group_mask(table["n_a"], table["n_b"], min_n) & drawn
    counts = table.loc[hollow, "split"].value_counts()
    return {s: int(counts[s]) for s in ordered(counts.index, SCOPE_ORDER)}


def resampling_text(tables: Iterable[pd.DataFrame]) -> str:
    """'adversarial, popular, random: iid; pooled: cluster:item_key' from the tables' split / resampling columns."""
    by_method: dict[str, list[str]] = {}
    pairs = pd.concat([t[["split", "resampling"]] for t in tables]).drop_duplicates()
    for s in ordered(pairs["split"], SCOPE_ORDER):
        for r in sorted(set(pairs.loc[pairs["split"] == s, "resampling"])):
            by_method.setdefault(r, []).append(s)
    return "; ".join(f"{', '.join(v)}: {k}" for k, v in by_method.items())


def n_boot_text(tables: Iterable[pd.DataFrame]) -> str:
    return n_range(pd.concat([t["n_boot"] for t in tables]))


def count_listing(tables: Mapping[str, pd.DataFrame], scopes: Sequence[str],
                  fn: Callable[[pd.DataFrame], str]) -> str:
    """'qwen: adversarial 16/230, ..., pooled 48/690; internvl: ...' with fn(rows of one model and scope)."""
    parts = []
    for m, t in tables.items():
        cells = [f"{s} {fn(t[t['split'] == s])}" for s in scopes if (t["split"] == s).any()]
        parts.append(f"{m}: " + ", ".join(cells))
    return "; ".join(parts)


def wrap_footnote(lines: Sequence[str], width_in: float) -> list[str]:
    chars = max(40, int(width_in * 72 / (FOOTNOTE_FONTSIZE * 0.52)))
    return [w for line in lines for w in textwrap.wrap(line, chars)]


# --------------------------------------------------------------------------- drawing


def model_label(t: ModelTable) -> str:
    return f"{t.model} ({t.checkpoint})" + (" [not reportable]" if t.not_reportable else "")


def draw_points(ax: Axes, x: np.ndarray, est: np.ndarray, lo: np.ndarray, hi: np.ndarray, model: str,
                hollow: Sequence[bool] | np.ndarray | None = None) -> tuple[int, int]:
    """Markers at the estimates and vertical 95% CI bars with caps; returns (points not drawn, points without a CI
    bar). hollow (one bool per point; contrast figures, n < MIN_GROUP_N in a group): open marker and a dotted CI bar
    without caps. hollow=None (or all False) draws exactly as without it."""
    xs = np.asarray(x, dtype=float) + MODEL_OFFSETS[model]
    est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    point, bar = ci_masks(est, lo, hi)
    open_ = np.zeros_like(point) if hollow is None else np.asarray(hollow, dtype=bool)
    if open_.shape != point.shape:
        raise ValueError(f"hollow has shape {open_.shape}, expected {point.shape}")
    color = MODEL_COLORS[model]
    solid, dotted = bar & ~open_, bar & open_
    if solid.any():
        ax.vlines(xs[solid], lo[solid], hi[solid], colors=color, linewidth=1.1, zorder=2)
        for y in (lo[solid], hi[solid]):
            ax.hlines(y, xs[solid] - CAP_HALF_WIDTH, xs[solid] + CAP_HALF_WIDTH, colors=color, linewidth=1.1,
                      zorder=2)
    if dotted.any():
        ax.vlines(xs[dotted], lo[dotted], hi[dotted], colors=color, linewidth=0.9, linestyles=":", zorder=2)
    filled, empty = point & ~open_, point & open_
    if filled.any():
        ax.plot(xs[filled], est[filled], linestyle="none", marker=MODEL_MARKERS[model], markersize=4.5, color=color,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    if empty.any():
        ax.plot(xs[empty], est[empty], linestyle="none", marker=MODEL_MARKERS[model], markersize=4.5,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.9, zorder=3)
    return int((~point).sum()), int((point & ~bar).sum())


def figure_title(title: str, inputs: FigureInputs) -> str:
    return title + ("\n[NOT REPORTABLE: partial or --limit analyze_rq1 input]" if inputs.not_reportable else "")


def new_figure(width: float, axes_height: float, title: str, inputs: FigureInputs, footnote: Sequence[str]) -> Figure:
    """Figure with three fixed bands around the constrained-layout axes area: title + model legend on top,
    footnote at the bottom (so they never overlap the panels or each other)."""
    title_in = (title.count("\n") + 1) * TITLE_FONTSIZE * 1.3 / 72 + 0.1
    legend_in = STYLE["legend.fontsize"] * 1.3 / 72 + 0.16
    foot_in = len(footnote) * FOOTNOTE_FONTSIZE * 1.35 / 72 + 0.1 if footnote else 0.0
    total = axes_height + title_in + legend_in + foot_in
    fig = Figure(figsize=(width, total), layout="constrained")
    fig.get_layout_engine().set(rect=(0, foot_in / total, 1, axes_height / total))
    fig.text(0.5, 1 - 0.06 / total, title, ha="center", va="top", fontsize=TITLE_FONTSIZE)
    handles = [Line2D([], [], linestyle="none", marker=MODEL_MARKERS[m], color=MODEL_COLORS[m], markersize=5,
                      markeredgecolor="white", markeredgewidth=0.5, label=model_label(t))
               for m, t in inputs.tables.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - title_in / total),
               ncols=len(handles), frameon=False, borderaxespad=0.0)
    if footnote:
        fig.text(0.005, 0.04 / total, "\n".join(footnote), ha="left", va="bottom", fontsize=FOOTNOTE_FONTSIZE,
                 color="0.25")
    return fig


def skipped_footnote(inputs: FigureInputs) -> list[str]:
    return [f"Not shown: {m} (no analyze_rq1 output for this manifest)." for m in inputs.skipped]


def _missing_notes(m: str, n_missing: int, n_no_ci: int, where: str) -> list[str]:
    notes = []
    if n_missing:
        notes.append(f"{m}: {n_missing} point(s) without an estimate in {where} (undefined or absent) are not drawn")
    if n_no_ci:
        notes.append(f"{m}: {n_no_ci} point(s) have an undefined CI in {where} and are drawn without a bar")
    return notes


def _input_name(t: ModelTable) -> str:
    return next(_display(f.path) for f in t.files if f.kind == t.kind)


def _scope_grid(inputs: FigureInputs, value_col: str, header: Callable[[pd.DataFrame], str],
                ylabel: Callable[[str], str], zero_line: Callable[[str], bool], footnote: list[str],
                title: str, n_cols: tuple[str, str] | None = None) -> tuple[Figure, list[str], list[str]]:
    """Rows = METRICS, columns = splits + pooled, x = counterfactuals; one series per model. n_cols (the two group
    count columns of a contrast): points with n < MIN_GROUP_N in either group are drawn hollow (draw_points)."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    conds = ordered(pd.concat([t["counterfactual"] for t in tables.values()]), CONDITION_ORDER)
    scopes = ordered(pd.concat([t["split"] for t in tables.values()]), SCOPE_ORDER)
    metrics = ordered(pd.concat([t["metric"] for t in tables.values()]), METRICS)
    x = np.arange(len(conds), dtype=float)
    width = max(4.0, 1.9 + 2.3 * len(scopes))
    fig = new_figure(width, 1.2 + 2.1 * len(metrics) + 0.12 * len(tables), figure_title(title, inputs), inputs,
                     wrap_footnote(footnote, width))
    axes = fig.subplots(len(metrics), len(scopes), sharex=True, sharey="row", squeeze=False)
    counts: dict[str, list[int]] = {m: [0, 0] for m in tables}
    for i, metric in enumerate(metrics):
        for j, scope in enumerate(scopes):
            ax = axes[i][j]
            if zero_line(metric):
                ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
            for m, t in tables.items():
                d = t[(t["metric"] == metric) & (t["split"] == scope)]
                if d.empty:
                    counts[m][0] += len(conds)
                    continue
                v = aligned(d, "counterfactual", conds, (value_col, "ci_lo", "ci_hi", *(n_cols or ())))
                hollow = small_group_mask(v[n_cols[0]], v[n_cols[1]]) if n_cols else None
                n_missing, n_no_ci = draw_points(ax, x, v[value_col], v["ci_lo"], v["ci_hi"], m, hollow)
                counts[m][0] += n_missing
                counts[m][1] += n_no_ci
            if i == 0:
                lines = [scope] + [f"{m}: {header(t[t['split'] == scope])}" for m, t in tables.items()
                                   if (t["split"] == scope).any()]
                ax.set_title("\n".join(lines), loc="center")
            if j == 0:
                ax.set_ylabel(ylabel(metric))
            if i == len(metrics) - 1:
                ax.set_xlabel("counterfactual condition")
            ax.set_xlim(-0.6, len(conds) - 0.4)
            ax.set_xticks(x, conds, rotation=40, ha="right", rotation_mode="anchor")
    notes =[n for m, (a, b) in counts.items() for n in _missing_notes(m, a, b, _input_name(inputs.tables[m]))]
    return fig, scopes, notes


# --------------------------------------------------------------------------- figure kinds


def render_reliance(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 1: flip rate, KL and gap shift per counterfactual for all questions (R1.2), per split and pooled."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    resampling = resampling_text(tables.values())
    footnote = [f"Points: means over all questions; bars: 95% percentile bootstrap CIs ({resampling}; "
                f"n_boot={n_boot_text(tables.values())}). Column headers: n questions per model.",
                *skipped_footnote(inputs)]
    fig, scopes, notes = _scope_grid(
        inputs, "estimate", header=lambda d: f"n={n_range(d['n'])}", ylabel=lambda metric: METRIC_LABELS[metric],
        zero_line=lambda metric: metric == "gap_shift", footnote=footnote,
        title=f"RQ1 reliance on the image by counterfactual condition, all questions ({spec.manifest})")
    caption = (
        f"RQ1 reliance metrics (SPEC R1.2) by counterfactual condition, all questions, manifest {spec.manifest}. "
        "Rows: flip rate (fraction of questions whose yes/no prediction differs from the original image's); "
        "KL(original || counterfactual) in nats on the 2-way yes/no softmax; shift in the yes-no logit gap "
        "(counterfactual minus original, logits). Columns: POPE splits and all splits pooled. Points: means; error "
        f"bars: 95% percentile bootstrap CIs written by analyze_rq1 ({resampling}; n_boot="
        f"{n_boot_text(tables.values())}). Counterfactuals in SPEC R1.1 order. n questions per model and column: "
        f"{count_listing(tables, scopes, lambda d: n_range(d['n']))}. FP counts (S3): "
        f"{count_listing(tables, scopes, lambda d: n_range(d['n_fp']))}.")
    return Rendered(fig, _caption_tail(caption, inputs), notes)


def render_contrast(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figures 2 and 3: diff = mean(group_a) - mean(group_b) per counterfactual with its CI (R1.3; S2, S3)."""
    name = spec.select["contrast"]
    ga, gb, primary, caveat = CONTRAST_SPECS[name]
    tables = {m: t.table for m, t in inputs.tables.items()}
    for m, t in tables.items():
        got = sorted(set(zip(t["group_a"], t["group_b"], strict=True)))
        if got != [(ga, gb)]:
            raise FigureInputError(f"{_input_name(inputs.tables[m])}: contrast {name} has groups {got}, "
                                   f"expected [({ga!r}, {gb!r})]")
    resampling = resampling_text(tables.values())
    n_boot = n_boot_text(tables.values())
    footnote = [f"Points: diff = mean({ga}) − mean({gb}) of the per-question metric; bars: unpaired bootstrap "
                f"95% CIs ({resampling}; n_boot={n_boot}). Outcomes from the original condition. Column headers: "
                f"n_{ga} / n_{gb} per model (S3)."]
    small = {m: c for m, c in ((m, small_n_cells(t)) for m, t in tables.items()) if c}
    if small:
        footnote.append(f"{SMALL_N_SENTENCE} Their CI bar is dotted, without caps.")
    if caveat:
        footnote.append(f"Caveat {caveat}.")
    footnote += skipped_footnote(inputs)
    kind = "primary contrast (SPEC R1.3)" if primary else "secondary contrast"
    fig, scopes, notes = _scope_grid(
        inputs, "diff", header=lambda d: f"n_{ga}={n_range(d['n_a'])}, n_{gb}={n_range(d['n_b'])}",
        ylabel=lambda metric: f"{ga} − {gb} difference\n{METRIC_SHORT[metric]}", zero_line=lambda metric: True,
        footnote=footnote, title=f"RQ1 {kind}: {ga} vs {gb} by counterfactual condition ({spec.manifest})",
        n_cols=("n_a", "n_b"))
    for m, cells in small.items():
        notes.append(f"{m}: {sum(cells.values())} point(s) with n < {MIN_GROUP_N} in a group drawn hollow, CI bar "
                     "dotted without caps (" + ", ".join(f"{s} {k}" for s, k in cells.items()) + ")")
    listing = count_listing(tables, scopes, lambda d: f"{n_range(d['n_a'])}/{n_range(d['n_b'])}")
    caption = (
        f"RQ1 {kind}: {ga} vs {gb}, manifest {spec.manifest}. Outcome labels (TP/FP/TN/FN, 'yes' = positive) come "
        f"from the original condition. Each point is diff = mean over {ga} questions minus mean over {gb} questions "
        "of the per-question reliance metric (rows: flip, KL(original || counterfactual) in nats, yes-no logit-gap "
        "shift in logits) for one counterfactual; columns: POPE splits and all splits pooled. Error bars: unpaired "
        f"bootstrap 95% percentile CIs written by analyze_rq1 ({resampling}; n_boot={n_boot}). "
        f"n_{ga} / n_{gb} per model and column (S3): {listing}.")
    if small:
        caption += (f" {SMALL_N_SENTENCE} Their CI bar is dotted, without caps. Hollow (n < {MIN_GROUP_N} in a "
                    "group) per model: " + "; ".join(f"{m}: {', '.join(c)}" for m, c in small.items()) + ".")
    if name == "FP_vs_TP":
        caption += " FP and TP share the predicted answer ('yes'), so this is the primary contrast (S2)."
    if caveat:
        caption += f" {rq1.S2_CAVEAT}"
    record = {"small_n": {"min_group_n": MIN_GROUP_N, "style": SMALL_N_STYLE, "hollow_points": small}}
    return Rendered(fig, _caption_tail(caption, inputs), notes, record)


def render_pope_baseline(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 4: POPE accuracy and F1 of the original condition per split and pooled, with CIs (H9)."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    scopes = ordered(pd.concat([t["split"] for t in tables.values()]), SCOPE_ORDER)
    resampling = resampling_text(tables.values())
    n_boot = n_boot_text(tables.values())
    x = np.arange(len(scopes), dtype=float)
    footnote = wrap_footnote([f"Points: POPE metric of the original condition; bars: 95% percentile bootstrap CIs "
                              f"({resampling}; n_boot={n_boot}); undefined replicates left out by analyze_rq1.",
                              *skipped_footnote(inputs)], 7.5)
    title = figure_title(f"POPE baseline, original condition ({spec.manifest})", inputs)
    fig = new_figure(7.5, 3.0, title, inputs, footnote)
    axes = fig.subplots(1, len(POPE_FIG_METRICS), squeeze=False)[0]
    counts: dict[str, list[int]] = {m: [0, 0] for m in tables}
    for ax, metric in zip(axes, POPE_FIG_METRICS, strict=True):
        for m, t in tables.items():
            v = aligned(t, "split", scopes, (metric, f"{metric}_ci_lo", f"{metric}_ci_hi"))
            a, b = draw_points(ax, x, v[metric], v[f"{metric}_ci_lo"], v[f"{metric}_ci_hi"], m)
            counts[m][0] += a
            counts[m][1] += b
        if rq1.POOLED in scopes and len(scopes) > 1:
            ax.axvline(scopes.index(rq1.POOLED) - 0.5, color="0.8", linewidth=0.6, linestyle=":", zorder=1)
        ax.set_xlim(-0.6, len(scopes) - 0.4)
        ax.set_xticks(x, scopes)
        ax.set_xlabel("POPE split")
        ax.set_ylabel(POPE_LABELS[metric])
    notes =[n for m, (a, b) in counts.items() for n in _missing_notes(m, a, b, _input_name(inputs.tables[m]))]
    caption = (
        f"POPE baseline of the original condition (H9), manifest {spec.manifest}: accuracy and F1 ('yes' = positive) "
        "per split and pooled over the splits (one confusion matrix). Error bars: 95% percentile bootstrap CIs "
        f"written by analyze_rq1 ({resampling}; n_boot={n_boot}; replicates with an undefined metric left out). "
        f"n questions per model and split: {count_listing(tables, scopes, lambda d: n_range(d['n']))}. "
        f"FP counts: {count_listing(tables, scopes, lambda d: n_range(d['fp']))}.")
    return Rendered(fig, _caption_tail(caption, inputs), notes)


def _caption_tail(caption: str, inputs: FigureInputs) -> str:
    parts = [caption, "Models: " + ", ".join(f"{m} = {t.checkpoint}" for m, t in inputs.tables.items()) + "."]
    if inputs.skipped:
        parts.append("Not shown (no analyze_rq1 output): " + ", ".join(inputs.skipped) + ".")
    if inputs.not_reportable:
        parts.append("NOT REPORTABLE: " + "; ".join(n for t in inputs.tables.values() for n in t.notes
                                                    if "not reportable" in n) + ".")
    return " ".join(parts)


# --------------------------------------------------------------------------- RQ2 inputs


def rq2_paths(results_root: Path, model: str, kinds: Sequence[str]) -> dict[str, Path]:
    d = results_root / model / RQ2_EXPERIMENT
    return {"summary": d / RQ2_SUMMARY, **{k: d / RQ2_FILES[k] for k in kinds}}


def require_keys(obj: Any, keys: Sequence[str], where: str) -> None:
    """FigureInputError unless `obj` is a mapping holding every key (the message names the file)."""
    if not isinstance(obj, Mapping):
        raise FigureInputError(f"{where} is not a JSON object")
    missing = [k for k in keys if k not in obj]
    if missing:
        raise FigureInputError(f"{where} lacks key(s) {missing} (expected analyze_rq2 output)")


def int_layers(df: pd.DataFrame, n_layers: int, where: str) -> pd.DataFrame:
    """`df` with an int layer column; FigureInputError unless every layer is an integer in [0, n_layers)."""
    layer = df["layer"].to_numpy(dtype=float)
    ok = np.isfinite(layer) & (layer == np.floor(layer)) & (layer >= 0) & (layer < n_layers)
    if not ok.all():
        raise FigureInputError(f"{where}: layer values {sorted(set(layer[~ok].tolist()))[:5]} are not integers in "
                               f"[0, {n_layers}) (summary n_layers)")
    out = df.copy()
    out["layer"] = layer.astype(int)
    return out


def rq2_flags(partial: bool, limit: Any, n_clusters_min: Any) -> list[str]:
    """Why a model's RQ2 curves are degenerate or incomplete (drawn as a visible note in its panels)."""
    flags = []
    if partial:
        flags.append("partial analyze_rq2 output")
    if limit is not None:
        flags.append(f"analyze_rq2 --limit {limit}")
    try:
        few = int(n_clusters_min) < rq2.MIN_CLUSTERS
    except (TypeError, ValueError):
        few = True
    if few:
        flags.append(f"fewer than {rq2.MIN_CLUSTERS} item_key clusters at some layer: CIs are points")
    return flags


def load_rq2_model(results_root: Path, model: str, spec: FigureSpec) -> RQ2Model | str:
    """The model's analyze_rq2 outputs for `spec`, or the reason it is skipped (files missing)."""
    kinds = (spec.table, *spec.extra_tables)
    paths = rq2_paths(results_root, model, kinds)
    missing = [_display(p) for p in paths.values() if not p.exists()]
    if missing:
        return "no analyze_rq2 output (" + ", ".join(missing) + " not found)"
    where = _display(paths["summary"])
    summary = read_summary(paths["summary"])
    require_keys(summary, RQ2_SUMMARY_KEYS, where)
    require_keys(summary["band"], RQ2_BAND_KEYS, f"{where} (band)")
    require_keys(summary["outcome_counts"], RQ2_COUNT_KEYS, f"{where} (outcome_counts)")
    if summary["model"] != model:
        raise FigureInputError(f"{where} is for model {summary['model']!r}, expected {model!r}")
    n_layers = summary["n_layers"]
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
        raise FigureInputError(f"{where}: n_layers {n_layers!r} is not a positive integer")
    mname = str(summary["manifest_name"])
    frames: dict[str, pd.DataFrame] = {}
    for kind in kinds:
        fw = _display(paths[kind])
        df = read_table(paths[kind], kind)
        for col, want in (("model", model), ("manifest", mname)):
            got = sorted(set(df[col]))
            if got not in ([], [want]):
                raise FigureInputError(f"{fw} holds {col}(s) {got}, but {where} is for {want!r}")
        frames[kind] = int_layers(df, n_layers, fw)
    band = summary["band"]
    if "rq2_band" in frames:
        b = frames["rq2_band"]
        got = sorted(int(x) for x in b.loc[b["in_band"], "layer"])
        if got != sorted(int(x) for x in band["layers"]):
            raise FigureInputError(f"{_display(paths['rq2_band'])} in_band layers {got[:10]} differ from the band "
                                   f"layers {list(band['layers'])[:10]} of {where}")
    notes: list[str] = []
    not_reportable = False
    partial = bool(summary["partial"]) or any(bool(f["partial"].any()) for f in frames.values())
    if partial:
        notes.append(f"{model}: analyze_rq2 output flagged partial (not reportable)")
        not_reportable = True
    if summary["limit"] is not None:
        notes.append(f"{model}: analyze_rq2 ran with --limit {summary['limit']} (not reportable)")
        not_reportable = True
    if mname != RQ2_NAME:
        notes.append(f"{model}: analyze_rq2 ran on manifest {mname!r}, not {RQ2_NAME!r} (SPEC R2.1; not reportable)")
        not_reportable = True
    flags = rq2_flags(partial, summary["limit"], band["n_clusters_min"])
    if band["warning"]:
        notes.append(f"{model}: degenerate band input: {band['warning']}")
    checkpoint = str(summary["model_id"])
    if checkpoint != OUR_CHECKPOINTS.get(model):
        notes.append(f"{model}: rows are for checkpoint {checkpoint!r}, expected {OUR_CHECKPOINTS.get(model)!r}")
    man = summary.get("manifest") if isinstance(summary.get("manifest"), dict) else {}
    manifest_sha = man.get("sha256")
    frozen = PROJECT_ROOT / "manifests" / f"{mname}.csv"
    frozen_sha = _frozen_manifest_sha256(frozen)
    if frozen_sha is not None and manifest_sha != frozen_sha:
        notes.append(f"{model}: summary manifest sha256 differs from {_display(frozen)}")
    files = [InputFile(model, mname, k, p, sha256_file(p)) for k, p in paths.items()]
    return RQ2Model(model=model, manifest=mname, kind=spec.table, table=frames[spec.table], checkpoint=checkpoint,
                    not_reportable=not_reportable, files=files, manifest_sha256=manifest_sha, notes=notes,
                    family=str(summary["family"]), n_layers=n_layers, summary=summary, frames=frames, flags=flags)


def load_rq2_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    out = FigureInputs()
    for m in models:
        res = load_rq2_model(results_root, m, spec)
        if isinstance(res, str):
            out.skipped[m] = res
        else:
            out.tables[m] = res
    found = sorted({t.manifest for t in out.tables.values()})
    if len(found) > 1:
        out.notes.append(f"models come from different manifests {found}: their questions and FP / TP sets differ")
    return out


def read_rq2_matched(path: Path, t: RQ2Model) -> pd.DataFrame:
    """The gap_shift rows of an analyze_rq2_margin_matched CSV for model table `t`, one per layer, columns checked."""
    where = _display(path)
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise FigureInputError(f"{where} is not a readable CSV: {e}") from e
    missing = [c for c in RQ2_MATCHED_COLUMNS if c not in df.columns]
    if missing:
        raise FigureInputError(f"{where} lacks column(s) {missing} (expected analyze_rq2_margin_matched output)")
    for col, want in (("model", t.model), ("manifest", t.manifest)):
        got = sorted(set(df[col].astype(str)))
        if got != [want]:
            raise FigureInputError(f"{where} holds {col}(s) {got}, expected {want!r}")
    df = df[df["metric"].astype(str) == RQ2_MATCHED_METRIC].copy()
    for c in ("n_fp", "n_tp", "fp_mean", "tp_mean", "matched_diff", "matched_ci_lo", "matched_ci_hi"):
        try:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        except (ValueError, TypeError) as e:
            raise FigureInputError(f"{where}: column {c!r} is not numeric ({e})") from e
    df["matched_ci_excludes_0"] = parse_bool_column(df["matched_ci_excludes_0"], where, "matched_ci_excludes_0")
    df = int_layers(df, t.n_layers, where)
    if df["layer"].duplicated().any() or len(df) != t.n_layers:
        raise FigureInputError(f"{where}: expected one {RQ2_MATCHED_METRIC} row per layer 0..{t.n_layers - 1}, "
                               f"found {len(df)} rows")
    return df.sort_values("layer").reset_index(drop=True)


def load_rq2_matched_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    """load_rq2_inputs plus each model's analyze_rq2_margin_matched gap_shift table (frames["rq2_margin_matched"]).
    A model without that output keeps its panel without curves and makes the figure not reportable; so do a matched
    run with --limit and FP / TP counts that differ from analyze_rq2's (they label the same rows)."""
    out = load_rq2_inputs(results_root, models, spec)
    for m, t in _rq2_tables(out).items():
        d = results_root / m / RQ2_EXPERIMENT
        path = d / RQ2_MATCHED_FILE.format(manifest=t.manifest)
        if not path.exists():
            t.notes.append(f"{m}: no analyze_rq2_margin_matched output ({_display(path)} not found; not reportable)")
            t.not_reportable = True
            continue
        df = read_rq2_matched(path, t)
        counts = t.summary["outcome_counts"]
        if set(df["n_fp"]) != {float(counts[RQ2_FP])} or set(df["n_tp"]) != {float(counts[RQ2_TP])}:
            t.notes.append(f"{m}: {_display(path)} FP / TP counts differ from {RQ2_SUMMARY} (not reportable)")
            t.not_reportable = True
        meta_path = d / RQ2_MATCHED_META.format(manifest=t.manifest)
        if meta_path.exists():
            meta = read_summary(meta_path)
            if meta.get("limit") is not None:
                t.notes.append(f"{m}: analyze_rq2_margin_matched ran with --limit {meta['limit']} (not reportable)")
                t.not_reportable = True
            out.extra_files.append(InputFile(m, t.manifest, "rq2_margin_matched_meta", meta_path,
                                             sha256_file(meta_path)))
        t.frames["rq2_margin_matched"] = df
        out.extra_files.append(InputFile(m, t.manifest, "rq2_margin_matched", path, sha256_file(path)))
    return out


def cross_model_checks(cross: Mapping[str, Any], tables: Mapping[str, RQ2Model]) -> list[str]:
    """Ways rq2_cross_model.json does not describe the drawn models' bands (each makes the figure not reportable)."""
    issues = []
    if cross["partial"]:
        issues.append(f"{RQ2_CROSS} flagged partial (not reportable)")
    if cross["limit"] is not None:
        issues.append(f"{RQ2_CROSS} made with --limit {cross['limit']} (not reportable)")
    analysed = [str(m) for m in cross["models_analysed"]]
    extra = [m for m in tables if m not in analysed]
    if extra:
        issues.append(f"{', '.join(extra)} drawn but not analysed in {RQ2_CROSS}: the verdict does not cover "
                      f"{'it' if len(extra) == 1 else 'them'} (not reportable)")
    absent = [m for m in analysed if m not in tables]
    if absent:
        issues.append(f"the {RQ2_CROSS} verdict includes {', '.join(absent)}, not drawn here (not reportable)")
    per_model = cross["per_model"] if isinstance(cross["per_model"], Mapping) else {}
    for m, t in tables.items():
        if m not in analysed:
            continue
        pm = per_model.get(m)
        band, counts = t.summary["band"], t.summary["outcome_counts"]
        # one analyze_rq2 run writes the summaries and the cross-model file (same started_at_utc, same band entry)
        same = (isinstance(pm, Mapping) and pm.get("runs") == band["runs"] and pm.get("n_layers") == t.n_layers
                and pm.get("max_drop") == band["max_drop"] and pm.get("peak_layer") == band.get("peak_layer")
                and pm.get("n_questions") == counts["n"] and pm.get("n_fp") == counts[RQ2_FP]
                and str(cross["manifest_name"]) == t.manifest
                and cross.get("started_at_utc") == t.summary.get("started_at_utc"))
        if not same:
            issues.append(f"{m}: {m}'s {RQ2_SUMMARY} and {RQ2_CROSS} are not from the same analyze_rq2 run (band, "
                          "counts, manifest or started_at_utc differ; not reportable)")
    return issues


def load_rq2_cross_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    """Per-model inputs plus rq2_cross_model.json (its verdict, checked against the drawn models' bands)."""
    out = load_rq2_inputs(results_root, models, spec)
    if not out.tables:
        return out
    path = results_root / RQ2_CROSS
    if not path.exists():
        out.notes.append(f"{_display(path)} not found: no cross-family verdict (not reportable)")
        out.flagged = True
        return out
    where = _display(path)
    cross = read_summary(path)
    require_keys(cross, RQ2_CROSS_KEYS, where)
    require_keys(cross["cross_family"], RQ2_VERDICT_KEYS, f"{where} (cross_family)")
    issues = cross_model_checks(cross, {m: t for m, t in out.tables.items() if isinstance(t, RQ2Model)})
    out.notes += issues
    out.flagged = bool(issues)
    out.cross = cross
    out.extra_files.append(InputFile("cross-model", str(cross["manifest_name"]), "cross_model", path,
                                     sha256_file(path)))
    return out


# --------------------------------------------------------------------------- RQ2 pure helpers and drawing

RQ2_FP, RQ2_TP = rq2.CONTRASTS[0][1], rq2.CONTRASTS[0][2]  # the primary contrast FP_vs_TP (R2.4)
RQ2_PRIMARY = rq2.CONTRASTS[0][0]
TP_COLOR = "#595959"  # neutral grey: TP next to the model-coloured FP curve
FLAG_COLOR = "#D55E00"  # Okabe-Ito vermillion: degenerate / partial notes
FLAG_HEAD = "DEGENERATE / PARTIAL INPUT"
RQ2_GROUP_STYLES: dict[str, dict[str, Any]] = {
    RQ2_FP: {"linestyle": "-", "marker": "o", "open_marker": False, "alpha": 0.25},
    RQ2_TP: {"linestyle": "--", "marker": "s", "open_marker": True, "alpha": 0.18},
}
DROP_LABEL = "knockout drop (nats)\n−mean Δ log p(gt)"
LAYER_LABEL = "LLM layer ℓ with image-token keys masked (0-based)"
DEPTH_LABEL = "relative depth l/L (layer l covers [l/L, (l+1)/L))"
# metric -> (table, value, ci_lo, ci_hi, y label, FP - TP y label, name). The attention y label is short enough to fit
# one panel's height (REVIEW 31: the longer two-line label ran into the stacked panels' labels); the footnote names
# the answer position and the mean over heads.
RQ2_METRICS: dict[str, tuple[str, str, str, str, str, str, str]] = {
    rq2.DROP: ("rq2_knockout", rq2.DROP, "drop_ci_lo", "drop_ci_hi", DROP_LABEL,
               f"{RQ2_FP} − {RQ2_TP} drop (nats)", "knockout drop"),
    rq2.ATTN_IMAGE: ("rq2_attention", "estimate", "ci_lo", "ci_hi", "attention mass\nto image tokens",
                     f"{RQ2_FP} − {RQ2_TP} attention mass",
                     "attention mass from the answer position to the image tokens (mean over heads)"),
}


def runs_text(runs: Sequence[Sequence[int]]) -> str:
    """[[0, 0], [2, 3]] -> '0, 2–3' (inclusive runs of 0-based layers)."""
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs)


def band_label(band: Mapping[str, Any]) -> str:
    """The analyze_rq2 band in words: 'R2.3 band: layers 2–3' or 'no R2.3 band (reason)'."""
    if band["runs"]:
        return f"R2.3 band: layer{'s' if len(band['layers']) > 1 else ''} {runs_text(band['runs'])}"
    return f"no R2.3 band ({band['reason']})"


def verdict_text(cross: Mapping[str, Any] | None) -> str:
    """The rq2_cross_model.json verdict in words (consistent / not consistent / undetermined, with its reason)."""
    if cross is None:
        return f"verdict n/a (no {RQ2_CROSS})"
    c = cross["cross_family"]
    word = "undetermined" if c["consistent"] is None else "consistent" if c["consistent"] else "not consistent"
    return word + (f" ({c['reason']})" if c["reason"] else "")


def all_family_regions(cross: Mapping[str, Any] | None) -> tuple[int, list[tuple[float, float]]]:
    """(number of families analysed, the relative-depth intervals of the rq2_cross_model.json overlap_regions that
    every analysed family covers), both as analyze_rq2 wrote them; (0, []) without the file. Figure 8 marks these apart
    from the >= 2 families regions when at least 3 families were analysed (REVIEW 32)."""
    if cross is None:
        return 0, []
    c = cross["cross_family"]
    n = int(c["n_families_analysed"])
    return n, [(float(r["relative_depth"][0]), float(r["relative_depth"][1])) for r in c["overlap_regions"]
               if len(set(r["families"])) == n]


def flag_text(model: str, n_questions: Any, flags: Sequence[str]) -> str:
    return f"{FLAG_HEAD}, {model} (n = {n_questions} questions): " + "; ".join(flags)


def headroom_factor(n_lines: int, axes_height_in: float) -> float:
    """y-range multiplier that keeps the data below a top note of n_lines text lines (capped at 3)."""
    box_in = n_lines * FOOTNOTE_FONTSIZE * 1.25 / 72 + 0.1
    return min(3.0, axes_height_in / max(axes_height_in - box_in, axes_height_in / 3))


def flag_box(ax: Axes, text: str, width_in: float, axes_height_in: float) -> None:
    """The visible degenerate / partial note at the top left of the panel; the y range grows so that the note sits
    above the data (call after drawing)."""
    chars = max(30, int(width_in * 72 / (FOOTNOTE_FONTSIZE * 0.6)))
    lines = textwrap.wrap(text, chars)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, lo + (hi - lo) * headroom_factor(len(lines), axes_height_in))
    ax.text(0.005, 0.98, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
            fontsize=FOOTNOTE_FONTSIZE, color=FLAG_COLOR, zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": FLAG_COLOR, "linewidth": 0.6,
                  "alpha": 0.92})


def rq2_footnote(lines: Sequence[str], width_in: float) -> list[str]:
    """wrap_footnote with a margin for the wider glyphs of the RQ2 footnotes (Δ, −, ≥)."""
    return wrap_footnote(lines, width_in * 0.86)


def draw_curve(ax: Axes, x: np.ndarray, est: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str, *,
               linestyle: str = "-", marker: str = "o", open_marker: bool = False,
               alpha: float = 0.22) -> tuple[int, int]:
    """Line + markers at the finite estimates and a shaded 95% CI where both bounds are finite; returns (points not
    drawn, points without a CI). A degenerate (point) CI shades nothing."""
    xs = np.asarray(x, dtype=float)
    e, a, b = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    point, bar = ci_masks(e, a, b)
    if bar.any():
        ax.fill_between(xs, np.where(bar, a, 0.0), np.where(bar, b, 0.0), where=bar, color=color, alpha=alpha,
                        linewidth=0, zorder=1)
    if point.any():
        ax.plot(xs, np.where(point, e, np.nan), color=color, linestyle=linestyle, linewidth=1.0, marker=marker,
                markersize=2.8, markerfacecolor="white" if open_marker else color, markeredgecolor=color,
                markeredgewidth=0.6, zorder=3)
    return int((~point).sum()), int((point & ~bar).sum())


def shade_runs(ax: Axes, runs: Sequence[Sequence[int]], color: str, alpha: float = 0.14) -> None:
    for a, b in runs:
        ax.axvspan(a - 0.5, b + 0.5, color=color, alpha=alpha, linewidth=0, zorder=0)


def layer_axis(ax: Axes, n_layers: int) -> None:
    ax.set_xlim(-0.6, n_layers - 0.4)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def layer_values(df: pd.DataFrame, n_layers: int, cols: Sequence[str]) -> dict[str, np.ndarray]:
    """`cols` per layer 0..n_layers-1 (NaN where a layer has no row; FigureInputError if a layer repeats)."""
    return aligned(df, "layer", list(range(n_layers)), cols)


def group_n(df: pd.DataFrame, group: str) -> str:
    return n_range(df.loc[df["group"] == group, "n"])


def _rq2_tables(inputs: FigureInputs) -> dict[str, RQ2Model]:
    return {m: t for m, t in inputs.tables.items() if isinstance(t, RQ2Model)}


def _rq2_title(title: str, inputs: FigureInputs) -> str:
    return title + ("\n[NOT REPORTABLE: partial, --limit, off-manifest or inconsistent analyze_rq2 input; see caption]"
                    if inputs.not_reportable else "")


def _rq2_boot_text(tables: Mapping[str, RQ2Model]) -> tuple[str, str]:
    """(resampling, n_boot) as analyze_rq2 recorded them in the summaries."""
    resampling = ", ".join(sorted({str(t.summary.get("resampling")) for t in tables.values()}))
    return resampling, n_range([t.summary.get("n_boot") for t in tables.values()])


def _rq2_header(t: RQ2Model, sep: str = ", ") -> str:
    c = t.summary["outcome_counts"]
    return (f"{t.model} ({t.family}; {t.checkpoint}){sep}L = {t.n_layers} layers, n = {c['n']} questions "
            f"({RQ2_FP} {c[RQ2_FP]}, {RQ2_TP} {c[RQ2_TP]})")


def _rq2_counts(tables: Mapping[str, RQ2Model]) -> str:
    return "; ".join(f"{m}: L = {t.n_layers}, n = {t.summary['outcome_counts']['n']}, {RQ2_FP} = "
                     f"{t.summary['outcome_counts'][RQ2_FP]}, {RQ2_TP} = {t.summary['outcome_counts'][RQ2_TP]}"
                     for m, t in tables.items())


def _rq2_skipped(inputs: FigureInputs) -> list[str]:
    return [f"Not shown: {m} (no analyze_rq2 output)." for m in inputs.skipped]


def _rq2_curve_notes(m: str, n_missing: int, n_no_ci: int, where: str) -> list[str]:
    notes = []
    if n_missing:
        notes.append(f"{m}: {n_missing} layer value(s) without an estimate in {where} (undefined or absent) are "
                     "not drawn")
    if n_no_ci:
        notes.append(f"{m}: {n_no_ci} layer value(s) have an undefined CI in {where} and are drawn without a band")
    return notes


def _rq2_input(t: RQ2Model, kind: str) -> str:
    return next(_display(f.path) for f in t.files if f.kind == kind)


def _rq2_caption_tail(caption: str, inputs: FigureInputs) -> str:
    tables = _rq2_tables(inputs)
    parts = [caption, rq2.R2_5_STATEMENT,
             "Models: " + ", ".join(f"{m} = {t.checkpoint}" for m, t in tables.items()) + "."]
    flagged = [f"{m}: {'; '.join(t.flags)}" for m, t in tables.items() if t.flags]
    if flagged:
        parts.append("Degenerate / partial inputs: " + " | ".join(flagged) + ".")
    if inputs.skipped:
        parts.append("Not shown (no analyze_rq2 output): " + ", ".join(inputs.skipped) + ".")
    if inputs.not_reportable:
        reasons = [n for t in tables.values() for n in t.notes if "not reportable" in n]
        reasons += [n for n in inputs.notes if "not reportable" in n]
        parts.append("NOT REPORTABLE: " + "; ".join(reasons) + ".")
    return " ".join(parts)


# --------------------------------------------------------------------------- RQ2 figure kinds


def render_rq2_knockout(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 5: per model, the all-question knockout drop per layer with its 95% CI band, the R2.3 band shaded and
    the 10%-of-max threshold drawn (R2.2, R2.3)."""
    tables = _rq2_tables(inputs)
    resampling, n_boot = _rq2_boot_text(tables)
    width = 7.5
    footnote = rq2_footnote([
        "Line: drop = −mean Δ log p(gt) over all analysed questions when the image-token keys are masked at one layer "
        f"(positive = masking hurts the gt answer); shaded: 95% percentile bootstrap CI ({resampling}; "
        f"n_boot={n_boot}). Tinted columns: R2.3 image-access band (CI excludes 0 and drop ≥ 10% of the maximum "
        "mean drop); dashed line: that 10%-of-max threshold. Both as written by analyze_rq2.",
        *_rq2_skipped(inputs)], width)
    fig = new_figure(width, 0.35 + 1.75 * len(tables),
                     _rq2_title("RQ2 attention knockout: drop in log p(gt) per layer, all questions (R2.2, R2.3)",
                                inputs), inputs, footnote)
    axes = fig.subplots(len(tables), 1, squeeze=False)[:, 0]
    notes: list[str] = []
    for ax, (m, t) in zip(axes, tables.items(), strict=True):
        band, color = t.summary["band"], MODEL_COLORS[m]
        layers = np.arange(t.n_layers)
        v = layer_values(t.frames["rq2_band"], t.n_layers, (rq2.DROP, "drop_ci_lo", "drop_ci_hi"))
        shade_runs(ax, band["runs"], color)
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        handles = [Line2D([], [], color=color, marker=MODEL_MARKERS[m], markersize=3, linewidth=1.0,
                          label="mean drop"),
                   Patch(facecolor=color, alpha=0.25, linewidth=0, label="95% CI"),
                   Patch(facecolor=color, alpha=0.14, linewidth=0, label="R2.3 band")]
        if band["threshold"] is not None:
            ax.axhline(float(band["threshold"]), color="0.25", linewidth=0.8, linestyle=(0, (4, 2)), zorder=2)
            handles.append(Line2D([], [], color="0.25", linewidth=0.8, linestyle=(0, (4, 2)),
                                  label="10% of max drop"))
        else:
            notes.append(f"{m}: no 10%-of-max threshold drawn (analyze_rq2 wrote none: {band['reason']})")
        a, b = draw_curve(ax, layers, v[rq2.DROP], v["drop_ci_lo"], v["drop_ci_hi"], color, marker=MODEL_MARKERS[m],
                          alpha=0.25)
        notes += _rq2_curve_notes(m, a, b, _rq2_input(t, "rq2_band"))
        ax.legend(handles=handles, loc="best", fontsize=6, frameon=False, ncols=2)
        ax.set_title(f"{_rq2_header(t)}\n{band_label(band)}", loc="left")
        layer_axis(ax, t.n_layers)
        ax.set_ylabel(DROP_LABEL)
        if t.flags:
            flag_box(ax, flag_text(m, t.summary["outcome_counts"]["n"], t.flags), width * 0.6, 1.2)
    axes[-1].set_xlabel(LAYER_LABEL)
    manifests = ", ".join(sorted({t.manifest for t in tables.values()}))
    caption = (
        "RQ2 attention knockout (SPEC R2.2, R2.3): per model, the drop in log p(gt) when the image-token keys are "
        "masked at one LLM layer (all heads, the answer and later positions), drop = −mean Δ log p(gt) over all "
        f"analysed questions, Δ against the unmasked run; manifest(s) {manifests}. "
        f"Shaded: 95% percentile bootstrap CIs written by analyze_rq2 ({resampling}; n_boot={n_boot}). Tinted "
        "columns: the image-access band (R2.3: layers whose drop CI excludes 0 and whose mean drop is at least 10% "
        "of the maximum mean drop); dashed line: that threshold. Bands per model: "
        + "; ".join(f"{m}: {band_label(t.summary['band'])}" for m, t in tables.items())
        + f". n per model (S3): {_rq2_counts(tables)}.")
    return Rendered(fig, _rq2_caption_tail(caption, inputs), notes)


def render_rq2_groups(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figures 6 and 7: per model, a per-layer RQ2 metric for FP vs TP with CI bands and n per group (R2.4, S3), and
    the FP - TP difference with its unpaired CI (rq2_contrasts_by_layer.csv)."""
    metric = spec.select["metric"]
    kind, value, lo_col, hi_col, ylabel, diff_label, name = RQ2_METRICS[metric]
    tables = _rq2_tables(inputs)
    resampling, n_boot = _rq2_boot_text(tables)
    knockout = metric == rq2.DROP
    width = 7.5
    lines = [f"Left: mean {name} per layer for {RQ2_FP} (model colour, solid) and {RQ2_TP} (grey, dashed) questions; "
             f"shaded: 95% percentile bootstrap CIs ({resampling}; n_boot={n_boot}). Right: {RQ2_FP} − {RQ2_TP} "
             "difference of the means with an unpaired bootstrap 95% CI (clusters resampled within each group). "
             f"Groups from the model's own unmasked prediction ('yes' = positive); n per group in the legends (S3)."]
    if knockout:
        lines.append("Tinted columns: the all-question R2.3 image-access band.")
    else:
        lines.append("Descriptive only: " + rq2.R2_5_STATEMENT)
    footnote = rq2_footnote([*lines, *_rq2_skipped(inputs)], width)
    title = (f"RQ2 knockout drop per layer, {RQ2_FP} vs {RQ2_TP} (primary, R2.2, R2.4)" if knockout else
             f"RQ2 attention mass to image tokens per layer, {RQ2_FP} vs {RQ2_TP} (descriptive, R2.1, R2.5)")
    fig = new_figure(width, 0.35 + 1.8 * len(tables), _rq2_title(title, inputs), inputs, footnote)
    axes = fig.subplots(len(tables), 2, squeeze=False, gridspec_kw={"width_ratios": (1.55, 1.0)})
    notes: list[str] = []
    listing = []
    for (left, right), (m, t) in zip(axes, tables.items(), strict=True):
        color = MODEL_COLORS[m]
        layers = np.arange(t.n_layers)
        d = t.frames[kind]
        if "metric" in d.columns:
            d = d[d["metric"] == metric]
        ct = t.frames["rq2_contrasts"]
        ct = ct[(ct["metric"] == metric) & (ct["contrast"] == RQ2_PRIMARY)]
        where_ct = _rq2_input(t, "rq2_contrasts")
        if ct.empty:
            raise FigureInputError(f"{where_ct} has no {RQ2_PRIMARY} rows for metric {metric!r}")
        got = sorted(set(zip(ct["group_a"], ct["group_b"], strict=True)))
        if got != [(RQ2_FP, RQ2_TP)]:
            raise FigureInputError(f"{where_ct}: {RQ2_PRIMARY} has groups {got}, expected [({RQ2_FP!r}, {RQ2_TP!r})]")
        if knockout:
            for ax in (left, right):
                shade_runs(ax, t.summary["band"]["runs"], color, alpha=0.10)
        flags = list(t.flags)
        handles = []
        ns = {}
        for g in (RQ2_FP, RQ2_TP):
            st = RQ2_GROUP_STYLES[g]
            gc = color if g == RQ2_FP else TP_COLOR
            dg = d[d["group"] == g]
            v = layer_values(dg, t.n_layers, (value, lo_col, hi_col))
            a, b = draw_curve(left, layers, v[value], v[lo_col], v[hi_col], gc, linestyle=st["linestyle"],
                              marker=st["marker"], open_marker=st["open_marker"], alpha=st["alpha"])
            ns[g] = group_n(d, g)
            empty = not np.isfinite(v[value]).any()
            if empty:
                flags.append(f"no {g} questions with a value ({g} n = {ns[g]}): {g} curve not drawn")
            else:
                notes += _rq2_curve_notes(f"{m} {g}", a, b, _rq2_input(t, kind))
            handles.append(Line2D([], [], color=gc, linestyle=st["linestyle"], marker=st["marker"], markersize=3,
                                  markerfacecolor="white" if st["open_marker"] else gc, markeredgecolor=gc,
                                  linewidth=1.0, label=f"{g}, n = {ns[g]}" + (" (not drawn)" if empty else "")))
        listing.append(f"{m}: n_{RQ2_FP} = {ns[RQ2_FP]}, n_{RQ2_TP} = {ns[RQ2_TP]}")
        left.legend(handles=handles, loc="best", fontsize=6, frameon=False)
        left.set_title(_rq2_header(t, "\n"), loc="left")
        left.set_ylabel(ylabel)
        right.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        v = layer_values(ct, t.n_layers, ("diff", "ci_lo", "ci_hi"))
        a, b = draw_curve(right, layers, v["diff"], v["ci_lo"], v["ci_hi"], color, marker="D", alpha=0.25)
        if np.isfinite(v["diff"]).any():
            notes += _rq2_curve_notes(f"{m} {RQ2_FP} - {RQ2_TP}", a, b, where_ct)
        else:
            notes.append(f"{m}: {RQ2_FP} - {RQ2_TP} undefined at every layer in {where_ct} (not drawn)")
            right.text(0.5, 0.5, f"{RQ2_FP} − {RQ2_TP} undefined at every layer\n(needs {RQ2_FP} and {RQ2_TP} "
                       "questions)", transform=right.transAxes, ha="center", va="center",
                       fontsize=FOOTNOTE_FONTSIZE, color="0.35")
        right.set_title(f"{RQ2_FP} − {RQ2_TP}, unpaired 95% CI\n(n_{RQ2_FP} = {n_range(ct['n_a'])}, n_{RQ2_TP} = "
                        f"{n_range(ct['n_b'])})", loc="left")
        right.set_ylabel(diff_label)
        for ax in (left, right):
            layer_axis(ax, t.n_layers)
        if flags:
            flag_box(left, flag_text(m, t.summary["outcome_counts"]["n"], flags), width * 0.55, 1.3)
            t_flags = [f for f in flags if f not in t.flags]
            if t_flags:
                notes.append(f"{m}: {'; '.join(t_flags)}")
    axes[-1][0].set_xlabel(LAYER_LABEL if knockout else "LLM layer ℓ (0-based)")
    axes[-1][1].set_xlabel("LLM layer ℓ (0-based)")
    what = ("the knockout drop (−mean Δ log p(gt) when the image-token keys are masked at one layer)" if knockout
            else "the attention mass from the answer position to the image tokens (mean over heads, eager attention)")
    caption = (
        f"RQ2 {RQ2_FP} vs {RQ2_TP} (primary contrast, SPEC R2.4): per model and LLM layer, {what} for {RQ2_FP} "
        f"(hallucinated 'yes') and {RQ2_TP} questions, groups from the model's own unmasked prediction; manifest(s) "
        f"{', '.join(sorted({t.manifest for t in tables.values()}))}. Shaded: 95% percentile bootstrap CIs written by "
        f"analyze_rq2 ({resampling}; n_boot={n_boot}). Right panels: diff = mean({RQ2_FP}) − mean({RQ2_TP}) per layer "
        "with an unpaired bootstrap 95% CI (rq2_contrasts_by_layer.csv). "
        + ("Tinted columns: the all-question image-access band (R2.3). " if knockout else
           "This figure is descriptive (R2.5): attention mass shows where the answer position attends, not whether "
           "the answer uses it; the knockout carries the causal claim. ")
        + f"n per group and model (S3): {'; '.join(listing)}.")
    return Rendered(fig, _rq2_caption_tail(caption, inputs), notes)


def render_rq2_cross(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 8: every model's all-question drop curve on relative depth l/L, its R2.3 band, the regions where >= 2
    families' bands overlap, apart from them (>= 3 families analysed) the regions where all families' bands overlap,
    and the consistency verdict, all from analyze_rq2 (R2.3)."""
    tables = _rq2_tables(inputs)
    cross = inputs.cross
    resampling, n_boot = _rq2_boot_text(tables)
    width = 7.5
    verdict = verdict_text(cross)
    n_fam, all_regions = all_family_regions(cross)
    mark_all = n_fam >= 3  # with 2 families the >= 2 row already is the all-families row
    all_label = f"all {n_fam} families overlap"
    all_words = (f", and (black row; darker grey columns at the top) where the bands of all {n_fam} families overlap"
                 if mark_all else "")
    footnote = rq2_footnote([
        "Top: drop = −mean Δ log p(gt) over all analysed questions per knocked-out layer, plotted at the centre of "
        f"the layer's relative-depth interval; shaded: 95% percentile bootstrap CIs ({resampling}; n_boot={n_boot}). "
        f"Bottom: each model's R2.3 image-access band and the regions where the bands of ≥ 2 families overlap"
        f"{all_words}, with the verdict, as written by analyze_rq2 ({RQ2_CROSS}).",
        *_rq2_skipped(inputs)], width)
    rows = [*tables, "overlap", *(["all"] if mark_all else [])]
    strip_h = 0.3 + 0.24 * len(rows)
    verdict_line = "\n".join(textwrap.wrap(f"cross-family verdict ({RQ2_CROSS}): {verdict}", 95))
    title = _rq2_title(f"RQ2 image-access band across model families on relative depth (R2.3)\n{verdict_line}",
                       inputs)
    fig = new_figure(width, 2.6 + strip_h, title, inputs, footnote)
    ax, strip = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2.6, strip_h)})
    regions = cross["cross_family"]["overlap_regions"] if cross is not None else []
    for r in regions:
        a, b = r["relative_depth"]
        ax.axvspan(a, b, color="0.9", linewidth=0, zorder=0)
    if mark_all:
        for a, b in all_regions:
            ax.axvspan(a, b, color="0.72", linewidth=0, zorder=0).set_gid(f"{spec.fig_id}|top|all_families")
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    notes: list[str] = []
    flagged = []
    for m, t in tables.items():
        v = layer_values(t.frames["rq2_band"], t.n_layers,
                         ("rel_depth_start", "rel_depth_end", rq2.DROP, "drop_ci_lo", "drop_ci_hi"))
        x = (v["rel_depth_start"] + v["rel_depth_end"]) / 2
        a, b = draw_curve(ax, x, v[rq2.DROP], v["drop_ci_lo"], v["drop_ci_hi"], MODEL_COLORS[m],
                          marker=MODEL_MARKERS[m], alpha=0.2)
        notes += _rq2_curve_notes(m, a, b, _rq2_input(t, "rq2_band"))
        if t.flags:
            flagged.append(f"{m} (n = {t.summary['outcome_counts']['n']} questions): {'; '.join(t.flags)}")
    if flagged:
        flag_box(ax, f"{FLAG_HEAD}: " + " | ".join(flagged), width * 0.7, 2.2)
    ax.set_ylabel(DROP_LABEL)
    for i, (m, t) in enumerate(tables.items()):
        y = len(rows) - 1 - i
        rr = t.summary["band"]["relative_runs"]
        if rr:
            strip.broken_barh([(a, b - a) for a, b in rr], (y - 0.32, 0.64), facecolors=MODEL_COLORS[m],
                              edgecolor="none")
        else:
            strip.text(0.005, y, band_label(t.summary["band"]), va="center", ha="left",
                       fontsize=FOOTNOTE_FONTSIZE, color="0.35")
    y_overlap = 1 if mark_all else 0
    if regions:
        strip.broken_barh([(r["relative_depth"][0], r["relative_depth"][1] - r["relative_depth"][0])
                           for r in regions], (y_overlap - 0.32, 0.64), facecolors="0.35",
                          edgecolor="none").set_gid(f"{spec.fig_id}|strip|overlap")
    else:
        strip.text(0.005, y_overlap, "none" if cross is not None else f"n/a (no {RQ2_CROSS})", va="center",
                   ha="left", fontsize=FOOTNOTE_FONTSIZE, color="0.35")
    if mark_all and all_regions:
        strip.broken_barh([(a, b - a) for a, b in all_regions], (-0.32, 0.64), facecolors="black",
                          edgecolor="none").set_gid(f"{spec.fig_id}|strip|all_families")
    elif mark_all:
        strip.text(0.005, 0, "none", va="center", ha="left", fontsize=FOOTNOTE_FONTSIZE, color="0.35")
    strip.set_yticks(range(len(rows)), [*([all_label] if mark_all else []), "≥ 2 families overlap",
                                        *(f"{m} band" for m in reversed(list(tables)))])
    strip.set_ylim(-0.6, len(rows) - 0.4)
    strip.tick_params(axis="y", length=0)
    strip.spines["left"].set_visible(False)
    strip.set_xlim(0.0, 1.0)
    strip.set_xlabel(DEPTH_LABEL)
    if mark_all:
        all_text = (f" The black row and the darker grey columns mark the regions where the bands of all {n_fam} "
                    f"families overlap (the {RQ2_CROSS} overlap regions that list all {n_fam} families): "
                    + (f"{len(all_regions)} region(s)." if all_regions else "none."))
    else:
        all_text = ""
    caption = (
        "RQ2 image-access band across model families (SPEC R2.3): each model's all-question knockout drop "
        "(−mean Δ log p(gt) when the image-token keys are masked at one LLM layer) on relative depth l/L, points at "
        "the centre of the layer's interval [l/L, (l+1)/L); manifest(s) "
        f"{', '.join(sorted({t.manifest for t in tables.values()}))}. Shaded: 95% percentile bootstrap CIs written by "
        f"analyze_rq2 ({resampling}; n_boot={n_boot}). Bottom strip: each model's band (relative_runs in its "
        f"summary.json) and the overlap regions of ≥ 2 families ({RQ2_CROSS}); grey columns in the top panel mark the "
        f"same regions.{all_text} Verdict: {verdict}. "
        + (f"analyze_rq2 summary: {cross['summary_text']} " if cross is not None else f"No {RQ2_CROSS}: no verdict. ")
        + f"n per model (S3): {_rq2_counts(tables)}.")
    record = {"all_family_overlap": {"n_families_analysed": n_fam, "marked": mark_all,
                                     "relative_depth": [[a, b] for a, b in all_regions]}} if cross is not None else {}
    return Rendered(fig, _rq2_caption_tail(caption, inputs), notes, record)


# --------------------------------------------------------------------------- Phase 3-4 inputs (P5-1)

P34_SOURCES: dict[str, str] = {"bench_baselines": "analyze_bench", "confidence_matched": "analyze_confidence_matched",
                               "detector_final": "train_detector", "rq4_full": "analyze_rq4_full"}
P34_POPE_MANIFESTS: dict[str, str] = {"qwen": FULL_9000, "internvl": ANALYSIS_1500, "llava": ANALYSIS_1500}
POPE_MANIFEST_TEXT = "pope_full_9000 (qwen), pope_analysis_1500 (internvl, llava)"
BENCHMARKS: tuple[str, ...] = ("mme_perception", "hallusionbench", "amber_disc", "amber_gen", "chair_500",
                               "vqav2_1000")
BENCH_MANIFEST_TEXT = ", ".join(BENCHMARKS)
RQ4_MANIFEST_TEXT = f"pope_full_9000 minus pope_tune_500, {BENCH_MANIFEST_TEXT}"
RQ4_MODELS: tuple[str, ...] = ("qwen", "llava")  # the models analyze_rq4_full evaluates
# shared tables (one CSV for every model) under the results root; per-model tables: (<model>/<dir>, file pattern)
P34_SHARED: dict[str, str] = {"bench_baselines": "bench_baselines/bench_baselines.csv",
                              "rq4_full": "rq4_full/rq4_full.csv"}
P34_PER_MODEL: dict[str, tuple[str, str]] = {"confidence_matched": ("rq1", "rq1_confidence_matched_{manifest}.csv"),
                                             "detector_final": ("rq3", "detector_final_{manifest}.csv")}
META_SUFFIX = ".meta.json"
# columns read per table: text (non-empty), optional text (may be empty), numeric (empty = NaN), bool (True/False)
P34_COLUMNS: dict[str, dict[str, tuple[str, ...]]] = {
    "bench_baselines": {"text": ("model", "benchmark", "metric", "status"),
                        "optional": ("scale", "resampling", "model_id", "limit", "note"),
                        "numeric": ("n_manifest", "n_scored", "estimate", "ci_lo", "ci_hi", "n_units", "n_boot"),
                        "bool": ()},
    "confidence_matched": {"text": ("model", "manifest", "counterfactual", "metric", "resampling"), "optional": (),
                           "numeric": ("n_fp", "n_tp", "tp_used", "raw_diff", "raw_ci_lo", "raw_ci_hi",
                                       "matched_diff", "matched_ci_lo", "matched_ci_hi", "n_bins", "n_boot"),
                           "bool": ()},
    "detector_final": {"text": ("model", "manifest", "test_set", "label", "population", "feature_set", "resampling"),
                       "optional": (),
                       "numeric": ("n_features", "extra_passes", "n_test", "n_test_pos", "auroc", "auroc_ci_lo",
                                   "auroc_ci_hi", "n_boot"),
                       "bool": ("small_n",)},
    "rq4_full": {"text": ("section", "model", "benchmark", "scope", "method", "metric", "status"),
                 "optional": ("compared_to", "scale", "basis", "resampling", "threshold", "regression_flag", "note",
                              "limit"),
                 "numeric": ("n", "diff", "diff_ci_lo", "diff_ci_hi", "n_boot"),
                 "bool": ()},
}
NOT_RUN = "not run"
NOT_TESTED = "not tested"


@dataclass
class SourceModel(ModelTable):
    """One model's rows of a Phase 3-4 table and the table's .meta.json."""
    meta: dict[str, Any] = field(default_factory=dict)


def meta_path_of(csv: Path) -> Path:
    """<name>.csv -> <name>.meta.json (the scripts' meta next to their table)."""
    return csv.with_name(csv.stem + META_SUFFIX)


def read_p34_table(path: Path, kind: str) -> pd.DataFrame:
    """A Phase 3-4 CSV read as text (keep_default_na=False: 'n/a', 'None' stay text), its P34_COLUMNS checked;
    numeric columns as float (empty cell = NaN, undefined), bool columns parsed, the rest stripped text."""
    where = _display(path)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise FigureInputError(f"{where} is not a readable CSV: {e}") from e
    cols = P34_COLUMNS[kind]
    missing = [c for group in cols.values() for c in group if c not in df.columns]
    if missing:
        raise FigureInputError(f"{where} lacks column(s) {missing} (expected {P34_SOURCES[kind]} {kind} output)")
    for c in cols["numeric"]:
        s = df[c].astype(str).str.strip()
        try:
            df[c] = pd.to_numeric(s.where(s != "", np.nan), errors="raise").astype(float)
        except (ValueError, TypeError) as e:
            raise FigureInputError(f"{where}: column {c!r} is not numeric ({e})") from e
    for c in (*cols["text"], *cols["optional"]):
        df[c] = df[c].astype(str).str.strip()
    for c in cols["text"]:
        if df[c].eq("").any():
            raise FigureInputError(f"{where}: column {c!r} has empty cells")
    for c in cols["bool"]:
        df[c] = parse_bool_column(df[c], where, c)
    return df


def one_row(df: pd.DataFrame, where: str, **match: str) -> pd.Series | None:
    """The single row of df whose columns equal `match`; None if there is none; FigureInputError if several."""
    hit = np.ones(len(df), dtype=bool)
    for col, value in match.items():
        hit &= df[col].to_numpy() == value
    if hit.sum() > 1:
        raise FigureInputError(f"{where}: {int(hit.sum())} rows with {match} (expected one)")
    return df[hit].iloc[0] if hit.any() else None


def status_label(status: str | None) -> str:
    """The label of a cell without a drawn value: 'not run' (no row, or status missing), 'n/a' (not defined), or
    '<status>: not drawn' (e.g. partial or error)."""
    if status in (None, "", "missing"):
        return NOT_RUN
    if status == "n/a":
        return "n/a"
    return f"{status}: not drawn"


def manifest_sha_notes(manifests: Any, where: str) -> tuple[dict[str, str | None], list[str]]:
    """({name: sha256} of a meta.json 'manifests' mapping, notes for each that differs from manifests/<name>.csv)."""
    shas: dict[str, str | None] = {}
    notes: list[str] = []
    if not isinstance(manifests, Mapping):
        return shas, [f"{where} lists no input manifests"]
    for name, rec in manifests.items():
        sha = rec.get("sha256") if isinstance(rec, Mapping) else None
        shas[str(name)] = sha
        frozen = PROJECT_ROOT / "manifests" / f"{name}.csv"
        frozen_sha = _frozen_manifest_sha256(frozen)
        if frozen_sha is not None and sha != frozen_sha:
            notes.append(f"{where}: manifest {name} sha256 differs from {_display(frozen)}")
    return shas, notes


def load_shared_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    """A table that holds every model's rows (bench_baselines.csv, rq4_full.csv) and its .meta.json, split by the
    model column; both files are figure-level inputs. --limit runs (meta or limit column) are not reportable."""
    out = FigureInputs()
    source = P34_SOURCES[spec.table]
    csv = results_root / P34_SHARED[spec.table]
    meta_path = meta_path_of(csv)
    missing = [_display(p) for p in (csv, meta_path) if not p.exists()]
    if missing:
        for m in models:
            out.skipped[m] = f"no {source} output ({', '.join(missing)} not found)"
        return out
    where = _display(csv)
    table = read_p34_table(csv, spec.table)
    meta = read_summary(meta_path)
    if meta.get("limit") is not None:
        out.notes.append(f"{source} ran with --limit {meta['limit']} ({_display(meta_path)}; not reportable)")
    limits = sorted(set(table["limit"]) - {""})
    if limits:
        out.notes.append(f"{where} has rows made with limit {limits[:3]} (not reportable)")
    out.flagged = bool(out.notes)
    for m in models:
        rows = table[table["model"] == m].reset_index(drop=True)
        if rows.empty:
            out.skipped[m] = f"{where} has no rows for {m}"
            continue
        ids = sorted(set(rows["model_id"]) - {""}) if "model_id" in rows.columns else []
        if len(ids) > 1:
            raise FigureInputError(f"{where}: rows of {m} name checkpoints {ids}, expected one")
        notes = []
        if ids and ids[0] != OUR_CHECKPOINTS.get(m):
            notes.append(f"{m}: rows are for checkpoint {ids[0]!r}, expected {OUR_CHECKPOINTS.get(m)!r}")
        out.tables[m] = SourceModel(model=m, manifest=spec.manifest, kind=spec.table, table=rows,
                                    checkpoint=ids[0] if ids else OUR_CHECKPOINTS.get(m, ""), not_reportable=False,
                                    files=[], notes=notes, pope_manifest=False, meta=meta)
    if out.tables:
        out.extra_files += [InputFile("cross-model", spec.manifest, spec.table, csv, sha256_file(csv)),
                            InputFile("cross-model", spec.manifest, "meta", meta_path, sha256_file(meta_path))]
        shas, notes = manifest_sha_notes(meta.get("manifests"), _display(meta_path))
        out.record["input_manifests_sha256"] = shas
        out.notes += notes
    return out


def load_per_model_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    """Each model's table (<model>/rq1/rq1_confidence_matched_<m>.csv, <model>/rq3/detector_final_<m>.csv; m from
    P34_POPE_MANIFESTS) and its .meta.json, both per-model inputs; manifest and checkpoint checked against the meta."""
    out = FigureInputs()
    source = P34_SOURCES[spec.table]
    sub, pattern = P34_PER_MODEL[spec.table]
    for m in models:
        manifest = P34_POPE_MANIFESTS[m]
        csv = results_root / m / sub / pattern.format(manifest=manifest)
        meta_path = meta_path_of(csv)
        missing = [_display(p) for p in (csv, meta_path) if not p.exists()]
        if missing:
            out.skipped[m] = f"no {source} output ({', '.join(missing)} not found)"
            continue
        where, meta_where = _display(csv), _display(meta_path)
        table = read_p34_table(csv, spec.table)
        meta = read_summary(meta_path)
        manifests = sorted(set(table["manifest"]))
        if manifests not in ([], [manifest]) or meta.get("manifest_name") != manifest:
            raise FigureInputError(f"{where} / {meta_where} are for manifest(s) {manifests} / "
                                   f"{meta.get('manifest_name')!r}, expected {manifest!r}")
        checkpoints = sorted(set(table["model"]))
        if len(checkpoints) > 1 or (checkpoints and meta.get("model") != checkpoints[0]):
            raise FigureInputError(f"{where} model(s) {checkpoints} do not match {meta_where}'s {meta.get('model')!r}")
        if table.empty:
            out.skipped[m] = f"{where} has no rows"
            continue
        notes: list[str] = []
        not_reportable = False
        if meta.get("limit") is not None:
            notes.append(f"{m}: {source} ran with --limit {meta['limit']} (not reportable)")
            not_reportable = True
        if checkpoints[0] != OUR_CHECKPOINTS.get(m):
            notes.append(f"{m}: rows are for checkpoint {checkpoints[0]!r}, expected {OUR_CHECKPOINTS.get(m)!r}")
        man = meta.get("manifest") if isinstance(meta.get("manifest"), dict) else {}
        manifest_sha = man.get("sha256")
        frozen = PROJECT_ROOT / "manifests" / f"{manifest}.csv"
        frozen_sha = _frozen_manifest_sha256(frozen)
        if frozen_sha is not None and manifest_sha != frozen_sha:
            notes.append(f"{m}: {meta_where} manifest sha256 differs from {_display(frozen)}")
        files = [InputFile(m, manifest, spec.table, csv, sha256_file(csv)),
                 InputFile(m, manifest, "meta", meta_path, sha256_file(meta_path))]
        out.tables[m] = SourceModel(model=m, manifest=manifest, kind=spec.table, table=table, checkpoint=checkpoints[0],
                                    not_reportable=not_reportable, files=files, manifest_sha256=manifest_sha,
                                    notes=notes, meta=meta)
    return out


# --------------------------------------------------------------------------- Phase 3-4 drawing


@dataclass(frozen=True)
class PointStyle:
    """Sizes of draw_tagged's markers (pt), bars (pt) and caps (half width, category-axis units)."""
    markersize: float = 4.5
    linewidth: float = 1.1
    dotted_width: float = 0.9
    cap_half_width: float = CAP_HALF_WIDTH
    edge_width: float = 0.5
    open_edge_width: float = 0.9


REPORT_POINTS = PointStyle()  # the report figures (Phase 3-4)


def draw_tagged(ax: Axes, pos: Sequence[float] | np.ndarray, est: Sequence[float] | np.ndarray,
                lo: Sequence[float] | np.ndarray, hi: Sequence[float] | np.ndarray, model: str, gid: str, *,
                offset: float = 0.0, hollow: Sequence[bool] | np.ndarray | None = None,
                horizontal: bool = False, style: PointStyle = REPORT_POINTS) -> tuple[int, int]:
    """draw_points for the Phase 3-4 figures: markers at the estimates and 95% CI bars with caps at pos + offset on
    the category axis (x; y when horizontal, for forest plots); hollow points get an open marker and a dotted bar
    without caps. Artists carry gid '<gid>|marker', '<gid>|ci' (one segment per bar) and '<gid>|cap'. Returns (points
    not drawn, points without a CI bar). style: marker and bar sizes (the slide figures draw larger ones)."""
    p = np.asarray(pos, dtype=float) + offset
    e, a, b = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    point, bar = ci_masks(e, a, b)
    open_ = np.zeros_like(point) if hollow is None else np.asarray(hollow, dtype=bool)
    if open_.shape != point.shape:
        raise ValueError(f"hollow has shape {open_.shape}, expected {point.shape}")
    color = MODEL_COLORS[model]
    seg, cap = (ax.hlines, ax.vlines) if horizontal else (ax.vlines, ax.hlines)
    solid, dotted = bar & ~open_, bar & open_
    half = style.cap_half_width
    if solid.any():
        seg(p[solid], a[solid], b[solid], colors=color, linewidth=style.linewidth, zorder=2).set_gid(f"{gid}|ci")
        for v in (a[solid], b[solid]):
            cap(v, p[solid] - half, p[solid] + half, colors=color, linewidth=style.linewidth,
                zorder=2).set_gid(f"{gid}|cap")
    if dotted.any():
        seg(p[dotted], a[dotted], b[dotted], colors=color, linewidth=style.dotted_width, linestyles=":",
            zorder=2).set_gid(f"{gid}|ci")
    for mask, face, edge, width in ((point & ~open_, color, "white", style.edge_width),
                                    (point & open_, "white", color, style.open_edge_width)):
        if mask.any():
            xs, ys = (e[mask], p[mask]) if horizontal else (p[mask], e[mask])
            (line,) = ax.plot(xs, ys, linestyle="none", marker=MODEL_MARKERS[model], markersize=style.markersize,
                              markerfacecolor=face, markeredgecolor=edge, markeredgewidth=width, color=color,
                              zorder=3)
            line.set_gid(f"{gid}|marker")
    return int((~point).sum()), int((point & ~bar).sum())


def cell_text(ax: Axes, pos: float, text: str, gid: str, *, horizontal: bool = False,
              fontsize: float = FOOTNOTE_FONTSIZE) -> None:
    """A label (e.g. 'not run') where a cell has no drawn value: at x = pos, mid-height, vertical; or (horizontal,
    forest plots) at y = pos, mid-width."""
    if horizontal:
        transform, xy, rotation = blended_transform_factory(ax.transAxes, ax.transData), (0.5, pos), 0
    else:
        transform, xy, rotation = blended_transform_factory(ax.transData, ax.transAxes), (pos, 0.5), 90
    ax.text(*xy, text, transform=transform, ha="center", va="center", rotation=rotation, fontsize=fontsize,
            color="0.35", zorder=4).set_gid(f"{gid}|cell")


def p34_footnote(lines: Sequence[str], width_in: float) -> list[str]:
    """wrap_footnote with a margin for the wider glyphs of the Phase 3-4 footnotes (−, ±)."""
    return wrap_footnote(lines, width_in * 0.9)


def _p34_title(title: str, inputs: FigureInputs) -> str:
    return title + ("\n[NOT REPORTABLE: --limit or inconsistent input; see caption]" if inputs.not_reportable else "")


def _p34_skipped(inputs: FigureInputs, spec: FigureSpec) -> list[str]:
    return [f"Not shown: {m} (no {spec.source} output)." for m in inputs.skipped]


def _p34_where(inputs: FigureInputs, spec: FigureSpec, model: str | None = None) -> str:
    """The display path of the figure's table (shared) or of `model`'s table."""
    files = inputs.extra_files if model is None else inputs.tables[model].files
    return next(_display(f.path) for f in files if f.kind == spec.table)


def _p34_caption_tail(caption: str, inputs: FigureInputs, spec: FigureSpec) -> str:
    parts = [caption, "Models: " + ", ".join(f"{m} = {t.checkpoint}" for m, t in inputs.tables.items()) + "."]
    if inputs.skipped:
        parts.append(f"Not shown (no {spec.source} output): " + ", ".join(inputs.skipped) + ".")
    if inputs.not_reportable:
        reasons = [n for t in inputs.tables.values() for n in t.notes if "not reportable" in n]
        reasons += [n for n in inputs.notes if "not reportable" in n]
        parts.append("NOT REPORTABLE: " + "; ".join(reasons) + ".")
    return " ".join(parts)


def _metas(inputs: FigureInputs) -> list[dict[str, Any]]:
    return [t.meta for t in inputs.tables.values() if isinstance(t, SourceModel)]


def _distinct(values: Iterable[Any]) -> str:
    """Distinct non-empty values joined by ' | ' (in first-seen order)."""
    return " | ".join(dict.fromkeys(str(v) for v in values if v not in (None, "")))


# --------------------------------------------------------------------------- Phase 3-4 figure kinds

# (benchmark, metric, label); lower-is-better metrics are marked in the panel title
BENCH_PANELS: tuple[tuple[str, str, str], ...] = (
    ("mme_perception", "perception_total", "MME perception total"),
    ("hallusionbench", "all_accuracy", "HallusionBench all-question accuracy"),
    ("hallusionbench", "pair_accuracy", "HallusionBench pair accuracy"),
    ("amber_disc", "accuracy", "AMBER disc. accuracy"),
    ("amber_gen", "hal", "AMBER generative Hal"),
    ("chair_500", "chair_s", "CHAIR-500 CHAIR_s"),
    ("vqav2_1000", "accuracy", "VQAv2-1000 accuracy"),
)
LOWER_IS_BETTER: frozenset[tuple[str, str]] = frozenset({("amber_gen", "hal"), ("chair_500", "chair_s")})
CM_PANELS: tuple[tuple[str, str], ...] = (("no_image", "kl"), ("no_image", "flip"), ("shuffle4", "flip"))
CM_COLUMNS: tuple[tuple[str, str, str, str], ...] = (("raw_diff", "raw_ci_lo", "raw_ci_hi", "raw"),
                                                     ("matched_diff", "matched_ci_lo", "matched_ci_hi",
                                                      "margin-matched"))
DET_FEATURE_SETS: tuple[str, ...] = ("confidence", "cheap", "onepass", "full_v2")
DET_TEST_SETS: tuple[tuple[str, str], ...] = (("pope_h3a_test", "test POPE H3a"),
                                              ("amber_disc", "test AMBER discriminative"))
DET_TASKS: tuple[tuple[str, str, str], ...] = (("fp", "all", "task: FP vs all other answers"),
                                               ("error", "all", "any error vs correct"))
CHANCE_AUROC = 0.5
# (benchmark, scope, metric, label)
RQ4_PANELS: tuple[tuple[str, str, str, str], ...] = (
    ("pope", "pooled", "accuracy", "POPE pooled accuracy"),
    ("mme_perception", "all", "perception_total", "MME perception total"),
    ("hallusionbench", "all", "pair_accuracy", "HallusionBench pair accuracy"),
    ("amber_disc", "all", "accuracy", "AMBER discriminative accuracy"),
    ("amber_gen", "all", "hal", "AMBER generative Hal"),
    ("chair_500", "all", "chair_s", "CHAIR-500 CHAIR_s"),
    ("vqav2_1000", "all", "accuracy", "VQAv2-1000 accuracy"),
)
RQ4_METHODS: tuple[str, ...] = ("vcd", "pai")
RQ4_REFERENCE = "greedy"
METHOD_LABELS: dict[str, str] = {"vcd": "VCD", "pai": "PAI"}
BOUND_STYLE: dict[str, Any] = {"color": "0.25", "linewidth": 0.8, "linestyle": (0, (4, 2)), "zorder": 1}
# Display units of figures 11 (bench_baselines) and 13 (rq4_vs_greedy), the units of Tables 15 and 25-27 (REVIEW 21):
# a row's `scale` (as analyze_bench / analyze_rq4_full wrote it) -> factor applied to the values and CI bounds as
# written; fractions are drawn as percent (differences and R4.6 bounds in points), score points (MME perception) as
# written.
DISPLAY_FACTORS: dict[str, int] = {"fraction": 100, "points": 1}
LEVEL_UNITS: dict[str, str] = {"fraction": "percent", "points": "points"}
DIFF_UNITS: dict[str, str] = {"fraction": "points", "points": "points"}
SCALE_NOTES: dict[str, str] = {"fraction": "fraction × 100", "points": "score points as written"}


def panel_scale(scales: Iterable[str], where: str, what: str, *, needed: bool) -> str | None:
    """The one non-empty `scale` of a panel's rows (None if none). FigureInputError if the rows name several scales, a
    scale without a display factor, or none although the panel draws a value (needed)."""
    found = sorted({str(s) for s in scales} - {""})
    if len(found) > 1:
        raise FigureInputError(f"{where}: {what} rows have scales {found}, expected one")
    if found and found[0] not in DISPLAY_FACTORS:
        raise FigureInputError(f"{where}: {what} has scale {found[0]!r}, expected one of {sorted(DISPLAY_FACTORS)}")
    if needed and not found:
        raise FigureInputError(f"{where}: {what} rows name no scale (needed to draw them in display units)")
    return found[0] if found else None


def to_display(values: Iterable[Any], scale: str) -> np.ndarray:
    """Values as written (in `scale`) in display units: x DISPLAY_FACTORS[scale] (fraction -> percent or points)."""
    return np.asarray(list(values), dtype=float) * DISPLAY_FACTORS[scale]


def display_threshold(threshold: str, scale: str) -> str:
    """A regression threshold as written, in display units, exact (decimal; no float noise): ('0.01', 'fraction') ->
    '1', ('20', 'points') -> '20'."""
    return f"{(Decimal(threshold) * DISPLAY_FACTORS[scale]).normalize():f}"


def bound_label(bench: str, metric: str, threshold: str, scale: str | None) -> str:
    """'vqav2_1000 accuracy ±1 points (0.01 × 100)': a regression bound in display units with the value as written."""
    if scale is None:
        return f"{bench} {metric} ±{threshold}"
    shown = f"{bench} {metric} ±{display_threshold(threshold, scale)} {DIFF_UNITS[scale]}"
    return shown + (f" ({threshold} × {DISPLAY_FACTORS[scale]})" if DISPLAY_FACTORS[scale] != 1 else "")


def display_record(scale_of: Mapping[tuple[str, str], str | None]) -> dict[str, dict[str, Any]]:
    """manifest.json 'display_units': per '<benchmark> <metric>' panel its scale as written and the factor drawn."""
    return {f"{b} {mt}": {"scale": s, "factor": DISPLAY_FACTORS[s] if s else None} for (b, mt), s in scale_of.items()}


def units_text(panel_scales: Iterable[tuple[str, str | None]], units: Mapping[str, str]) -> str:
    """'percent (fraction × 100): A, B; points (score points as written): C' for (panel label, scale) pairs, scales
    in first-seen order; panels without a scale are left out."""
    by_scale: dict[str, list[str]] = {}
    for label, scale in panel_scales:
        if scale:
            by_scale.setdefault(scale, []).append(label)
    return "; ".join(f"{units[s]} ({SCALE_NOTES[s]}): {', '.join(labels)}" for s, labels in by_scale.items())


def regression_bounds(table: pd.DataFrame, where: str) -> dict[tuple[str, str], str]:
    """{(benchmark, metric): threshold as written} of the rq4_full.csv regression rows (R4.6); FigureInputError if a
    benchmark's rows disagree or a threshold is not a number."""
    reg = table[(table["section"] == "regression") & (table["threshold"] != "")]
    out: dict[tuple[str, str], str] = {}
    for (bench, metric), d in reg.groupby(["benchmark", "metric"], sort=False):
        values = sorted(set(d["threshold"]))
        if len(values) != 1:
            raise FigureInputError(f"{where}: regression thresholds {values} for {bench} {metric}, expected one")
        try:
            float(values[0])
        except ValueError as e:
            raise FigureInputError(f"{where}: regression threshold {values[0]!r} is not a number") from e
        out[(str(bench), str(metric))] = values[0]
    return out


def _better_text(bench: str, metric: str) -> str:
    return "lower is better" if (bench, metric) in LOWER_IS_BETTER else ""


def _lower_sentence(panels: Iterable[tuple[str, str, str]]) -> str:
    """'Lower is better for AMBER generative Hal, CHAIR-500 CHAIR_s; higher for the others.' for (bench, metric,
    label) panels."""
    low = [label for bench, metric, label in panels if (bench, metric) in LOWER_IS_BETTER]
    return f"Lower is better for {', '.join(low)}; higher for the others." if low else "Higher is better."


def render_bench_baselines(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 9: the greedy headline metric per benchmark (panel) and model (x) with its 95% CI (analyze_bench), in
    display units (fractions as percent, MME perception in points; DISPLAY_FACTORS)."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    where = _p34_where(inputs, spec)
    models = list(tables)
    x = np.arange(len(models), dtype=float)
    ncols = 4
    nrows = -(-len(BENCH_PANELS) // ncols)
    width = 7.5
    rows_all = pd.concat(tables.values())
    panels = {(b, mt) for b, mt, _ in BENCH_PANELS}
    keys = list(zip(rows_all["benchmark"], rows_all["metric"], strict=True))
    used = rows_all[[k in panels for k in keys]]
    complete = used[used["status"] == "complete"]
    units = "; ".join(f"{b}: {_distinct(complete.loc[complete['benchmark'] == b, 'resampling'])}"
                      for b in dict.fromkeys(p[0] for p in BENCH_PANELS) if (complete["benchmark"] == b).any())
    n_boot = n_range(complete["n_boot"])
    cells_of = {(bench, metric): {m: one_row(t, where, benchmark=bench, metric=metric) for m, t in tables.items()}
                for bench, metric, _ in BENCH_PANELS}
    scale_of: dict[tuple[str, str], str | None] = {}
    for (bench, metric), cells_rows in cells_of.items():
        done_rows = [r for r in cells_rows.values() if r is not None and r["status"] == "complete"]
        scale_of[(bench, metric)] = panel_scale([r["scale"] for r in done_rows], where, f"{bench} {metric}",
                                                needed=bool(done_rows))
    unit_line = units_text([(label, scale_of[(b, mt)]) for b, mt, label in BENCH_PANELS], LEVEL_UNITS)
    footnote = [f"Markers: greedy-decoding estimate; bars: 95% percentile bootstrap CIs written by analyze_bench "
                f"(n_boot={n_boot}; resampled units: {units}). Units (y axes): {unit_line}. Panel titles: n scored "
                f"per model. A cell without a complete row is labelled '{NOT_RUN}' (or its status), not drawn.",
                *_p34_skipped(inputs, spec)]
    fig = new_figure(width, 0.3 + 2.0 * nrows,
                     _p34_title("Benchmark baselines: greedy headline metric per benchmark and model", inputs), inputs,
                     p34_footnote(footnote, width))
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    notes: list[str] = []
    undrawn: list[str] = []
    listing: list[str] = []
    for ax, (bench, metric, label) in zip(axes, BENCH_PANELS, strict=False):
        ns: list[float] = []
        cells: list[str] = []
        scale = scale_of[(bench, metric)]
        for i, (m, r) in enumerate(cells_of[(bench, metric)].items()):
            key = f"{spec.fig_id}|{bench}/{metric}|{m}"
            if r is None or r["status"] != "complete":
                status = None if r is None else str(r["status"])
                cell_text(ax, x[i], status_label(status), key)
                undrawn.append(f"{m} {bench} {metric}: {status_label(status)} "
                               f"({'no row' if r is None else f'status {status}'})")
                continue
            assert scale is not None  # panel_scale(needed=True) raised otherwise
            est, lo, hi = (to_display([r[c]], scale) for c in ("estimate", "ci_lo", "ci_hi"))
            a, b = draw_tagged(ax, [x[i]], est, lo, hi, m, key)
            notes += _missing_notes(m, a, b, where)
            ns.append(float(r["n_scored"]))
            cells.append(f"{m} {n_range([r['n_scored']])}")
        sub = "; ".join(s for s in (f"n = {n_range(ns)}", _better_text(bench, metric)) if s)
        ax.set_title(f"{label}\n{sub}", loc="center")
        ax.set_xticks(x, models)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_ylabel(LEVEL_UNITS[scale] if scale else "")
        listing.append(f"{bench} {metric}: " + (", ".join(cells) if cells else "none"))
    for ax in axes[len(BENCH_PANELS):]:
        ax.set_axis_off()
    notes += undrawn
    caption = (
        f"Benchmark baselines (greedy decoding): the headline metric per benchmark and model from {where} "
        "(analyze_bench). Panels: " + "; ".join(f"{label} ({b} {mt})" for b, mt, label in BENCH_PANELS) + ". "
        f"Units: {unit_line}. Error bars: 95% percentile bootstrap CIs written by analyze_bench (n_boot={n_boot}; "
        f"resampled units: {units}). {_lower_sentence(BENCH_PANELS)} n scored per panel and model: "
        + "; ".join(listing) + ".")
    if undrawn:
        caption += " Cells not drawn: " + "; ".join(undrawn) + "."
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes,
                    {**inputs.record, "display_units": display_record(scale_of)})


def render_confidence_matched(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 10: FP - TP per model, raw vs margin-matched, with CIs (analyze_confidence_matched)."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    rows_all = pd.concat(tables.values())
    x = np.arange(len(CM_COLUMNS), dtype=float)
    width = 7.5
    n_bins, n_boot = n_range(rows_all["n_bins"]), n_range(rows_all["n_boot"])
    resampling = _distinct(rows_all["resampling"])
    counts = {m: f"{n_range(t['n_fp'])}/{n_range(t['n_tp'])} (TP used {n_range(t['tp_used'])}; "
                 f"{inputs.tables[m].manifest})" for m, t in tables.items()}
    footnote = [f"Points: mean(FP) − mean(TP) of the per-question metric, outcomes from the original image. raw: all "
                f"FP vs all TP; margin-matched: FP vs TP within {n_bins} quantile bins of the FP original yes−no logit "
                "gap, bins weighted by their FP share. Bars: unpaired bootstrap 95% CIs written by "
                f"analyze_confidence_matched ({resampling}; n_boot={n_boot}). Thin lines join a model's two points.",
                "n_FP/n_TP: " + "; ".join(f"{m} {c}" for m, c in counts.items()) + "."]
    if any(bool(small_group_mask(t["n_fp"], t["n_tp"]).any()) for t in tables.values()):
        footnote.append(SMALL_N_SENTENCE)
    footnote += _p34_skipped(inputs, spec)
    fig = new_figure(width, 2.5, _p34_title("RQ1 FP vs TP, raw vs margin-matched (confidence-confound check)",
                                            inputs), inputs, p34_footnote(footnote, width))
    axes = fig.subplots(1, len(CM_PANELS), squeeze=False)[0]
    notes: list[str] = []
    hollow_cells: dict[str, list[str]] = {}
    for ax, (cf, metric) in zip(axes, CM_PANELS, strict=True):
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        for m, t in tables.items():
            key = f"{spec.fig_id}|{cf}/{metric}|{m}"
            where = _p34_where(inputs, spec, m)
            off = MODEL_OFFSETS[m]
            r = one_row(t, where, counterfactual=cf, metric=metric)
            if r is None:
                cell_text(ax, float(x.mean()) + off, NOT_RUN, key)
                notes.append(f"{m}: no {cf} {metric} row in {where} ({NOT_RUN})")
                continue
            est, lo, hi = (np.array([r[c[k]] for c in CM_COLUMNS], dtype=float) for k in range(3))
            hollow = small_group_mask([r["n_fp"]] * len(x), [r["n_tp"]] * len(x))
            if hollow.any():
                hollow_cells.setdefault(m, []).append(f"{cf} {metric}")
            if np.isfinite(est).all():
                ax.plot(x + off, est, color=MODEL_COLORS[m], linewidth=0.7, alpha=0.5, zorder=1)[0].set_gid(
                    f"{key}|link")
            a, b = draw_tagged(ax, x, est, lo, hi, m, key, offset=off, hollow=hollow)
            notes += _missing_notes(m, a, b, where)
        ax.set_title(f"{cf}: {METRIC_SHORT[metric]}", loc="center")
        ax.set_xticks(x, [c[3] for c in CM_COLUMNS])
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.set_ylabel(f"FP − TP difference\n{METRIC_SHORT[metric]}")
    caption = (
        "RQ1 FP vs TP contrast, raw and margin-matched (confidence-confound check; analyze_confidence_matched): per "
        "model, mean(FP) − mean(TP) of the per-question reliance metric for "
        + ", ".join(f"{cf} {metric}" for cf, metric in CM_PANELS)
        + ". raw: all FP vs all TP (the pooled analyze_rq1 contrast); margin-matched: each FP compared only with TP "
        f"whose original yes−no logit gap falls in the same of {n_bins} quantile bins of the FP gaps (edges fixed from "
        "the full FP sample; TP outside them unused), bins weighted by their FP share. Error bars: unpaired bootstrap "
        f"95% CIs written by analyze_confidence_matched ({resampling}; n_boot={n_boot}); the edges stay fixed across "
        "replicates, so the matched CI ignores their uncertainty. n_FP/n_TP per model (S3): "
        + "; ".join(f"{m} {c}" for m, c in counts.items()) + ".")
    if hollow_cells:
        caption += f" {SMALL_N_SENTENCE} Hollow per model: " + "; ".join(
            f"{m}: {', '.join(c)}" for m, c in hollow_cells.items()) + "."
    record = {"small_n": {"min_group_n": MIN_GROUP_N, "style": SMALL_N_STYLE, "hollow_points": hollow_cells}}
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes, record)


def render_detector_final(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 11: final-detector test AUROC with CI by feature set and model; columns test sets, rows tasks."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    metas = _metas(inputs)
    rows_all = pd.concat(tables.values())
    x = np.arange(len(DET_FEATURE_SETS), dtype=float)
    width = 7.5
    n_boot, resampling = n_range(rows_all["n_boot"]), _distinct(rows_all["resampling"])
    threshold = n_range([mt.get("small_n_threshold") for mt in metas])
    not_tested_why = _distinct(r for mt in metas for r in (mt.get("not_tested_on_amber") or []))
    training = _distinct(mt.get("training_data") for mt in metas)
    footnote = [f"Points: test AUROC of the final detector; bars: 95% cluster bootstrap CIs written by train_detector "
                f"({resampling}; n_boot={n_boot}). Dotted line: chance ({CHANCE_AUROC}). Hollow markers: flagged "
                f"small_n by train_detector (fewer than {threshold} test positives). '{NOT_TESTED}': no row for that "
                f"feature set ({not_tested_why or 'not in the table'}). Titles: positives/n test per model.",
                *_p34_skipped(inputs, spec)]
    fig = new_figure(width, 0.3 + 2.15 * len(DET_TASKS),
                     _p34_title("RQ3 final detector: test AUROC by feature set", inputs), inputs,
                     p34_footnote(footnote, width))
    axes = fig.subplots(len(DET_TASKS), len(DET_TEST_SETS), sharey=True, squeeze=False)
    notes: list[str] = []
    listing: list[str] = []
    hollow_cells: dict[str, list[str]] = {}
    for i, (label, population, task_label) in enumerate(DET_TASKS):
        for j, (test_set, set_label) in enumerate(DET_TEST_SETS):
            ax = axes[i][j]
            ax.axhline(CHANCE_AUROC, color="0.6", linewidth=0.6, linestyle=":", zorder=1)
            panel = f"{label}/{population}/{test_set}"
            absent: dict[int, list[str]] = {}
            header: list[str] = []
            for m, t in tables.items():
                key = f"{spec.fig_id}|{panel}|{m}"
                where = _p34_where(inputs, spec, m)
                d = t[(t["label"] == label) & (t["population"] == population) & (t["test_set"] == test_set)
                      & t["feature_set"].isin(DET_FEATURE_SETS)]
                v = aligned(d, "feature_set", DET_FEATURE_SETS, ("auroc", "auroc_ci_lo", "auroc_ci_hi"))
                flags = dict(zip(d["feature_set"], d["small_n"], strict=True))
                hollow = np.array([bool(flags.get(f, False)) for f in DET_FEATURE_SETS])
                missing = [k for k, f in enumerate(DET_FEATURE_SETS) if f not in flags]
                a, b = draw_tagged(ax, x, v["auroc"], v["auroc_ci_lo"], v["auroc_ci_hi"], m, key,
                                   offset=MODEL_OFFSETS[m], hollow=hollow)
                notes += _missing_notes(m, a - len(missing), b, where)  # absent rows are labelled, not noted twice
                for k in missing:
                    absent.setdefault(k, []).append(m)
                drawn_hollow = [f for f, h, e in zip(DET_FEATURE_SETS, hollow, v["auroc"], strict=True)
                                if h and np.isfinite(e)]
                if drawn_hollow:
                    hollow_cells.setdefault(m, []).append(f"{panel}: {', '.join(drawn_hollow)}")
                if not d.empty:
                    pos = f"{n_range(d['n_test_pos'])}/{n_range(d['n_test'])}"
                    header.append(f"{m} {pos}")
                    listing.append(f"{m} {panel}: {pos}")
            for k, ms in absent.items():
                fs = DET_FEATURE_SETS[k]
                if len(ms) == len(tables):
                    cell_text(ax, x[k], NOT_TESTED, f"{spec.fig_id}|{panel}|{fs}")
                else:
                    for m in ms:
                        cell_text(ax, x[k] + MODEL_OFFSETS[m], NOT_TESTED, f"{spec.fig_id}|{panel}|{fs}|{m}")
                notes.append(f"{', '.join(ms)}: no {panel} row for feature set {fs} ({NOT_TESTED})")
            ax.set_title(f"{set_label}: {task_label}\npositives/n: " + ", ".join(header), loc="center")
            ax.set_xticks(x, list(DET_FEATURE_SETS))
            ax.set_xlim(-0.6, len(x) - 0.4)
            if j == 0:
                ax.set_ylabel(f"test AUROC\n({task_label})")
            if i == len(DET_TASKS) - 1:
                ax.set_xlabel("feature set")
    sets = rows_all[rows_all["feature_set"].isin(DET_FEATURE_SETS)]
    fs_text = ", ".join(
        f"{fs} (n_features {n_range(sets.loc[sets['feature_set'] == fs, 'n_features'])}, "
        f"extra_passes {n_range(sets.loc[sets['feature_set'] == fs, 'extra_passes'])})"
        for fs in DET_FEATURE_SETS if (sets["feature_set"] == fs).any())
    test_sets = _distinct(f"{k}: {v}" for mt in metas for k, v in (mt.get("test_sets") or {}).items())
    hollow_text = "; ".join(f"{m}: {'; '.join(c)}" for m, c in hollow_cells.items()) or "none"
    caption = (
        "RQ3 final hallucination detector (train_detector): test AUROC with 95% cluster bootstrap CIs "
        f"({resampling}; n_boot={n_boot}) by feature set and model. Columns: "
        + "; ".join(lbl for _, lbl in DET_TEST_SETS) + f" ({test_sets}). Rows: "
        + "; ".join(f"{lbl} (label {lab}, population {pop})" for lab, pop, lbl in DET_TASKS)
        + f". Training: {training}. Feature sets: {fs_text}. Positives/n test per panel and model (S3): "
        + "; ".join(listing) + f". Hollow markers: small_n (fewer than {threshold} test positives): {hollow_text}. "
        f"'{NOT_TESTED}': {not_tested_why or 'no row for the feature set'}. Dotted line: chance "
        f"(AUROC {CHANCE_AUROC}).")
    record = {"small_n": {"threshold": threshold, "style": SMALL_N_STYLE, "hollow_points": hollow_cells}}
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes, record)


def render_rq4_vs_greedy(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Figure 12: forest plot of method - greedy (paired CIs) per model and headline metric for VCD and PAI, the R4.6
    regression bounds drawn, cells without a complete row labelled (analyze_rq4_full, section vs_greedy); in display
    units (differences of fractions in points, x 100; MME perception in points; DISPLAY_FACTORS)."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    where = _p34_where(inputs, spec)
    rows_all = pd.concat(tables.values())
    bounds = regression_bounds(rows_all, where)
    models = list(tables)
    ys = {m: float(len(models) - 1 - i) for i, m in enumerate(models)}
    width = 7.5
    vs = rows_all[(rows_all["section"] == "vs_greedy") & (rows_all["compared_to"] == RQ4_REFERENCE)
                  & rows_all["method"].isin(RQ4_METHODS)]
    done = vs[vs["status"] == "complete"]
    n_boot = n_range(done["n_boot"])
    reg_rows = rows_all[rows_all["section"] == "regression"]
    scale_of: dict[tuple[str, str], str | None] = {}
    for bench, scope, metric, _ in RQ4_PANELS:
        cell = vs[(vs["benchmark"] == bench) & (vs["scope"] == scope) & (vs["metric"] == metric)]
        reg = reg_rows[(reg_rows["benchmark"] == bench) & (reg_rows["metric"] == metric)]
        scale_of[(bench, metric)] = panel_scale(
            [*cell["scale"], *reg["scale"]], where, f"{bench} {scope} {metric} (vs_greedy and regression)",
            needed=bool((cell["status"] == "complete").any() or (bench, metric) in bounds))
    drawn_bounds = {k: v for k, v in bounds.items() if k in {(p[0], p[2]) for p in RQ4_PANELS}}
    bound_text = "; ".join(bound_label(b, mt, v, scale_of[(b, mt)]) for (b, mt), v in drawn_bounds.items()) or "none"
    unit_line = units_text([(label, scale_of[(b, mt)]) for b, _, mt, label in RQ4_PANELS], DIFF_UNITS)
    lower = _lower_sentence([(b, mt, label) for b, _, mt, label in RQ4_PANELS])
    footnote = [f"Markers: method − {RQ4_REFERENCE} on the items both have; bars: paired bootstrap 95% CIs written by "
                f"analyze_rq4_full (n_boot={n_boot}). Units (x axes): {unit_line}. Solid grey line: no change. Dashed "
                f"lines: R4.6 regression bounds from rq4_full.csv section regression ({bound_text}). {lower} "
                f"'{NOT_RUN}': no complete vs_greedy row.", *_p34_skipped(inputs, spec)]
    fig = new_figure(width, 0.3 + 0.95 * len(RQ4_PANELS),
                     _p34_title(f"RQ4: VCD and PAI minus {RQ4_REFERENCE} per headline metric (paired; R4.5, R4.6)",
                                inputs), inputs, p34_footnote(footnote, width))
    axes = fig.subplots(len(RQ4_PANELS), len(RQ4_METHODS), sharex="row", sharey=True, squeeze=False)
    notes: list[str] = []
    undrawn: list[str] = []
    listing: list[str] = []
    x_units = "/".join(dict.fromkeys(DIFF_UNITS[s] for s in scale_of.values() if s)) or "metric units"
    for r, (bench, scope, metric, label) in enumerate(RQ4_PANELS):
        bound = bounds.get((bench, metric))
        scale = scale_of[(bench, metric)]
        for c, method in enumerate(RQ4_METHODS):
            ax = axes[r][c]
            panel = f"{bench}/{scope}/{metric}/{method}"
            ax.axvline(0.0, color="0.6", linewidth=0.6, zorder=1)
            if bound is not None:
                assert scale is not None  # panel_scale(needed=True) raised otherwise
                for sign in (-1.0, 1.0):
                    ax.axvline(sign * float(to_display([float(bound)], scale)[0]), **BOUND_STYLE).set_gid(
                        f"{spec.fig_id}|{panel}|bound")
            for m in models:
                key = f"{spec.fig_id}|{panel}|{m}"
                row = one_row(tables[m], where, section="vs_greedy", compared_to=RQ4_REFERENCE, benchmark=bench,
                              scope=scope, metric=metric, method=method)
                if row is None or row["status"] != "complete":
                    status = None if row is None else str(row["status"])
                    cell_text(ax, ys[m], status_label(status), key, horizontal=True)
                    why = "no row" if row is None else f"status {status}" + (f": {row['note']}" if row["note"] else "")
                    undrawn.append(f"{m} {METHOD_LABELS[method]} {bench} {metric}: {status_label(status)} ({why})")
                    continue
                assert scale is not None  # panel_scale(needed=True) raised otherwise
                diff, lo, hi = (to_display([row[col]], scale) for col in ("diff", "diff_ci_lo", "diff_ci_hi"))
                a, b = draw_tagged(ax, [ys[m]], diff, lo, hi, m, key, horizontal=True)
                notes += _missing_notes(m, a, b, where)
                listing.append(f"{m} {METHOD_LABELS[method]} {bench}: {n_range([row['n']])}")
            extra = "; ".join(s for s in (DIFF_UNITS[scale] if scale else "", _better_text(bench, metric)) if s)
            ax.set_title(f"{METHOD_LABELS[method]} − {RQ4_REFERENCE}: {label}" + (f" ({extra})" if extra else ""),
                         loc="left")
            ax.set_yticks(list(ys.values()), list(ys))
            ax.set_ylim(-0.6, len(models) - 0.4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            if r == len(RQ4_PANELS) - 1:
                ax.set_xlabel(f"method − {RQ4_REFERENCE} ({x_units})")
    notes += undrawn
    reg = rows_all[(rows_all["section"] == "regression") & rows_all["method"].isin(RQ4_METHODS)
                   & (rows_all["compared_to"] == RQ4_REFERENCE)]
    flags = "; ".join(f"{x.model} {METHOD_LABELS[x.method]} {x.benchmark} {x.metric}: {x.regression_flag}"
                      for x in reg.itertuples() if x.regression_flag) or "none"
    bases = "; ".join(f"{b} {sc}: {_distinct(done.loc[(done['benchmark'] == b) & (done['scope'] == sc), 'basis'])}"
                      for b, sc, _, _ in RQ4_PANELS if ((done["benchmark"] == b) & (done["scope"] == sc)).any())
    caption = (
        f"RQ4 full evaluation (analyze_rq4_full, {where}, section vs_greedy, status complete): per model and headline "
        f"metric, VCD and PAI minus {RQ4_REFERENCE} on the items both have, with paired bootstrap 95% CIs "
        f"(n_boot={n_boot}). Rows: " + "; ".join(f"{label} ({b} {sc} {mt})" for b, sc, mt, label in RQ4_PANELS)
        + f". Units: {unit_line}. Dashed lines: the R4.6 regression bounds ({bound_text}; rq4_full.csv section "
        "regression). R4.6 "
        f"regression flags (on the point estimate): {flags}. Paired bases: {bases}. n per cell: "
        + "; ".join(listing) + f". {lower} rq4_full.csv names models by key; the checkpoints are the project's.")
    if undrawn:
        caption += " Not drawn: " + "; ".join(undrawn) + "."
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes,
                    {**inputs.record, "display_units": display_record(scale_of)})


# --------------------------------------------------------------------------- slide figures (B7)

# Slide versions of rq4_vs_greedy and rq1_confidence_matched for reports/final/slides.md (16:9 deck of
# scripts/build_slides.py): few panels, no footnote (the caption in manifest.json carries the details), and every text
# >= SLIDE_MIN_FONT_PT at the size build_slides places them. build_slides gives a picture next to a text column a
# SLIDE_BOX_IN box (13.333 x 7.5 in slide, 0.5 in margins, body from 1.4 in to 0.55 in above the bottom, text column
# 40% of the body width, 0.25 in gap); the figures are no larger than that box, so they are placed at a scale >= 1.
SLIDE_BOX_IN: tuple[float, float] = (7.15, 5.55)
SLIDE_MIN_FONT_PT = 14
SLIDE_FONT_PT = 16  # panel titles, axis labels, legend
SLIDE_TICK_PT = 15
SLIDE_STYLE: dict[str, Any] = {
    **STYLE, "font.size": SLIDE_FONT_PT, "axes.titlesize": SLIDE_FONT_PT, "axes.labelsize": SLIDE_FONT_PT,
    "xtick.labelsize": SLIDE_TICK_PT, "ytick.labelsize": SLIDE_TICK_PT, "legend.fontsize": SLIDE_FONT_PT,
    "figure.titlesize": SLIDE_MIN_FONT_PT, "figure.labelsize": SLIDE_FONT_PT, "axes.linewidth": 1.2,
    "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.major.size": 5.0, "ytick.major.size": 5.0,
}
SLIDE_POINTS = PointStyle(markersize=11.0, linewidth=2.6, dotted_width=2.2, cap_half_width=0.07, edge_width=1.0,
                          open_edge_width=2.2)
SLIDE_RQ4_SIZE_IN: tuple[float, float] = (7.1, 5.5)
SLIDE_RQ1_SIZE_IN: tuple[float, float] = (6.2, 5.5)
# (benchmark, scope, metric, label): four of RQ4_PANELS, drawn 2 x 2 in this order
SLIDE_RQ4_PANELS: tuple[tuple[str, str, str, str], ...] = (
    ("pope", "pooled", "accuracy", "POPE accuracy (pooled)"),
    ("chair_500", "all", "chair_s", "CHAIR-500 CHAIR_s"),
    ("hallusionbench", "all", "pair_accuracy", "HallusionBench pair acc."),
    ("vqav2_1000", "all", "accuracy", "VQAv2-1000 accuracy"),
)
SLIDE_RQ4_MANIFEST_TEXT = "pope_full_9000 minus pope_tune_500, " + ", ".join(
    b for b, _, _, _ in SLIDE_RQ4_PANELS if b != "pope")
SLIDE_RQ4_SPREAD = 0.36  # y distance between the models' points within a method row (forest plot)
SLIDE_RQ1_CELL: tuple[str, str] = ("no_image", "kl")  # (counterfactual, metric) of the one panel
NOT_REPORTABLE_HEADER = "NOT REPORTABLE: --limit or inconsistent input; see caption"


def slide_rq4_positions(models: Sequence[str]) -> dict[tuple[str, str], float]:
    """{(method, model): y} of the slide forest plot: one row per method (RQ4_METHODS from the top), the models of
    `models` (the spec's, so a skipped model leaves its place empty) SLIDE_RQ4_SPREAD apart within it, first on top."""
    return {(method, m): float(len(RQ4_METHODS) - 1 - i) + SLIDE_RQ4_SPREAD * ((len(models) - 1) / 2 - j)
            for i, method in enumerate(RQ4_METHODS) for j, m in enumerate(models)}


def slide_record(size_in: tuple[float, float]) -> dict[str, Any]:
    """manifest.json 'slide': the figure size, the build_slides picture box it is made for and the smallest font."""
    return {"figsize_in": list(size_in), "slide_box_in": list(SLIDE_BOX_IN), "min_font_pt": SLIDE_MIN_FONT_PT,
            "placed_scale": min(b / s for b, s in zip(SLIDE_BOX_IN, size_in, strict=True))}


def slide_header(inputs: FigureInputs, spec: FigureSpec) -> str:
    """The lines a slide figure shows above its legend: not-reportable input, models not shown ('' if neither)."""
    return "\n".join(([NOT_REPORTABLE_HEADER] if inputs.not_reportable else []) + (
        [f"Not shown: {', '.join(inputs.skipped)} (no {spec.source} output)"] if inputs.skipped else []))


def slide_legend(fig: Figure, models: Iterable[str], extra: Sequence[Artist] = (), header: str = "",
                 ncols: int | None = None) -> None:
    """The model legend (model keys; checkpoints in the caption) and `extra` entries above the panels, in one row
    (ncols None) or `ncols` columns; `header` (slide_header) as the legend title in FLAG_COLOR, so the constrained
    layout stacks it above the entries."""
    handles = [Line2D([], [], linestyle="none", marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                      markersize=SLIDE_POINTS.markersize, markeredgecolor="white",
                      markeredgewidth=SLIDE_POINTS.edge_width, label=m) for m in models]
    handles += list(extra)
    legend = fig.legend(handles=handles, loc="outside upper center", ncols=ncols or len(handles), frameon=False,
                        handletextpad=0.3, columnspacing=1.2, title=header or None,
                        title_fontsize=SLIDE_MIN_FONT_PT)
    if header:
        legend.get_title().set_color(FLAG_COLOR)


def ci_handle(label: str) -> Line2D:
    return Line2D([], [], color="0.3", linewidth=SLIDE_POINTS.linewidth, label=label)


def render_slide_rq4(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Slide version of rq4_vs_greedy (the RQ4 POPE slide): VCD and PAI minus greedy with paired 95% CIs per model on
    the four SLIDE_RQ4_PANELS (2 x 2 forest plots, one row per method), from rq4_full.csv section vs_greedy as
    written, in display units (differences of fractions in points, x 100; DISPLAY_FACTORS); a cell without a complete
    row is labelled, not drawn. The R4.6 bounds and the other headline metrics stay in rq4_vs_greedy."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    where = _p34_where(inputs, spec)
    rows_all = pd.concat(tables.values())
    vs = rows_all[(rows_all["section"] == "vs_greedy") & (rows_all["compared_to"] == RQ4_REFERENCE)
                  & rows_all["method"].isin(RQ4_METHODS)]
    n_boot = n_range(vs.loc[vs["status"] == "complete", "n_boot"])
    ys = slide_rq4_positions(spec.models)
    scale_of: dict[tuple[str, str], str | None] = {}
    for bench, scope, metric, _ in SLIDE_RQ4_PANELS:
        cell = vs[(vs["benchmark"] == bench) & (vs["scope"] == scope) & (vs["metric"] == metric)]
        scale_of[(bench, metric)] = panel_scale(cell["scale"], where, f"{bench} {scope} {metric} (vs_greedy)",
                                                needed=bool((cell["status"] == "complete").any()))
    unit_line = units_text([(label, scale_of[(b, mt)]) for b, _, mt, label in SLIDE_RQ4_PANELS], DIFF_UNITS)
    x_units = "/".join(dict.fromkeys(DIFF_UNITS[s] for s in scale_of.values() if s)) or "metric units"
    fig = Figure(figsize=SLIDE_RQ4_SIZE_IN, layout="constrained")
    axes = fig.subplots(2, 2, sharey=True, squeeze=False).ravel()
    notes: list[str] = []
    undrawn: list[str] = []
    listing: list[str] = []
    for ax, (bench, scope, metric, label) in zip(axes, SLIDE_RQ4_PANELS, strict=True):
        scale = scale_of[(bench, metric)]
        ax.axvline(0.0, color="0.55", linewidth=1.2, zorder=1)
        for method in RQ4_METHODS:
            for m in tables:
                key = f"{spec.fig_id}|{bench}/{scope}/{metric}/{method}|{m}"
                row = one_row(tables[m], where, section="vs_greedy", compared_to=RQ4_REFERENCE, benchmark=bench,
                              scope=scope, metric=metric, method=method)
                if row is None or row["status"] != "complete":
                    status = None if row is None else str(row["status"])
                    cell_text(ax, ys[(method, m)], f"{m}: {status_label(status)}", key, horizontal=True,
                              fontsize=SLIDE_MIN_FONT_PT)
                    why = "no row" if row is None else f"status {status}" + (f": {row['note']}" if row["note"] else "")
                    undrawn.append(f"{m} {METHOD_LABELS[method]} {bench} {metric}: {status_label(status)} ({why})")
                    continue
                assert scale is not None  # panel_scale(needed=True) raised otherwise
                diff, lo, hi = (to_display([row[col]], scale) for col in ("diff", "diff_ci_lo", "diff_ci_hi"))
                a, b = draw_tagged(ax, [ys[(method, m)]], diff, lo, hi, m, key, horizontal=True, style=SLIDE_POINTS)
                notes += _missing_notes(m, a, b, where)
                listing.append(f"{m} {METHOD_LABELS[method]} {bench}: {n_range([row['n']])}")
        better = "lower is better" if (bench, metric) in LOWER_IS_BETTER else "higher is better"
        ax.set_title(f"{label}\n({better})", loc="center")
        ax.set_yticks([float(len(RQ4_METHODS) - 1 - i) for i in range(len(RQ4_METHODS))],
                      [METHOD_LABELS[x] for x in RQ4_METHODS])
        ax.set_ylim(-0.6, len(RQ4_METHODS) - 0.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.supxlabel(f"method − {RQ4_REFERENCE} ({x_units})")
    slide_legend(fig, tables, [ci_handle("paired 95% CI")], slide_header(inputs, spec))
    notes += undrawn
    caption = (
        f"Slide version of rq4_vs_greedy (analyze_rq4_full, {where}, section vs_greedy, status complete): per model, "
        f"VCD and PAI minus {RQ4_REFERENCE} on the items both have, with paired bootstrap 95% CIs (n_boot={n_boot}), "
        "for " + "; ".join(f"{label} ({b} {sc} {mt})" for b, sc, mt, label in SLIDE_RQ4_PANELS)
        + f". Units: {unit_line}. {_lower_sentence([(b, mt, lb) for b, _, mt, lb in SLIDE_RQ4_PANELS])} Solid grey "
        "line: no change. The R4.6 regression bounds and the other headline metrics are in rq4_vs_greedy. n per "
        "cell: " + "; ".join(listing) + ". rq4_full.csv names models by key; the checkpoints are the project's.")
    if undrawn:
        caption += " Not drawn: " + "; ".join(undrawn) + "."
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes,
                    {**inputs.record, "display_units": display_record(scale_of),
                     "slide": slide_record(SLIDE_RQ4_SIZE_IN)})


def render_slide_rq1(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Slide version of rq1_confidence_matched (the RQ1 matched slide): FP - TP of the SLIDE_RQ1_CELL metric per
    model, raw vs margin-matched, with the CIs analyze_confidence_matched wrote, in one panel; values as written."""
    cf, metric = SLIDE_RQ1_CELL
    tables = {m: t.table for m, t in inputs.tables.items()}
    rows_all = pd.concat(tables.values())
    x = np.arange(len(CM_COLUMNS), dtype=float)
    n_bins, n_boot = n_range(rows_all["n_bins"]), n_range(rows_all["n_boot"])
    resampling = _distinct(rows_all["resampling"])
    fig = Figure(figsize=SLIDE_RQ1_SIZE_IN, layout="constrained")
    ax = fig.subplots()
    ax.axhline(0.0, color="0.55", linewidth=1.2, zorder=1)
    notes: list[str] = []
    counts: list[str] = []
    hollow_models: list[str] = []
    for m, t in tables.items():
        key = f"{spec.fig_id}|{cf}/{metric}|{m}"
        where = _p34_where(inputs, spec, m)
        off = MODEL_OFFSETS[m]
        r = one_row(t, where, counterfactual=cf, metric=metric)
        if r is None:
            cell_text(ax, float(x.mean()) + off, f"{m}: {NOT_RUN}", key, fontsize=SLIDE_MIN_FONT_PT)
            notes.append(f"{m}: no {cf} {metric} row in {where} ({NOT_RUN})")
            continue
        est, lo, hi = (np.array([r[c[k]] for c in CM_COLUMNS], dtype=float) for k in range(3))
        hollow = small_group_mask([r["n_fp"]] * len(x), [r["n_tp"]] * len(x))
        if hollow.any():
            hollow_models.append(m)
        if np.isfinite(est).all():
            ax.plot(x + off, est, color=MODEL_COLORS[m], linewidth=1.6, alpha=0.5, zorder=1)[0].set_gid(f"{key}|link")
        a, b = draw_tagged(ax, x, est, lo, hi, m, key, offset=off, hollow=hollow, style=SLIDE_POINTS)
        notes += _missing_notes(m, a, b, where)
        counts.append(f"{m} {n_range([r['n_fp']])}/{n_range([r['n_tp']])} (TP used {n_range([r['tp_used']])}; "
                      f"{inputs.tables[m].manifest})")
    ax.set_title(f"Image removed ({cf}): FP − TP", loc="center")
    ax.set_xticks(x, [c[3] for c in CM_COLUMNS])
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel(f"FP − TP difference in {METRIC_SHORT[metric]}")
    extra = [ci_handle("95% CI")]
    if hollow_models:
        extra.append(Line2D([], [], linestyle="none", marker="o", markersize=SLIDE_POINTS.markersize,
                            markerfacecolor="white", markeredgecolor="0.3",
                            markeredgewidth=SLIDE_POINTS.open_edge_width, label=f"n < {MIN_GROUP_N}"))
    slide_legend(fig, tables, extra, slide_header(inputs, spec))
    caption = (
        f"Slide version of rq1_confidence_matched (analyze_confidence_matched; its {cf} {metric} panel): per model, "
        f"mean(FP) − mean(TP) of the per-question {METRIC_SHORT[metric]} under {cf}, outcomes from the original "
        "image; raw: all FP vs all TP; margin-matched: each FP compared only with TP whose original yes−no logit gap "
        f"falls in the same of {n_bins} quantile bins of the FP gaps, bins weighted by their FP share. Error bars: "
        f"unpaired bootstrap 95% CIs written by analyze_confidence_matched ({resampling}; n_boot={n_boot}). Thin "
        "lines join a model's two points. n_FP/n_TP per model (S3): " + "; ".join(counts) + ".")
    if hollow_models:
        caption += f" {SMALL_N_SENTENCE} Hollow: {', '.join(hollow_models)}."
    record = {"small_n": {"min_group_n": MIN_GROUP_N, "style": SMALL_N_STYLE,
                          "hollow_points": {m: [f"{cf} {metric}"] for m in hollow_models}},
              "slide": slide_record(SLIDE_RQ1_SIZE_IN)}
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes, record)


# --------------------------------------------------------------------------- slide figures (B9)

# Slide versions of rq2_cross_family, rq2_knockout_fp_vs_tp, bench_baselines and rq3_detector_final for the B9 deck:
# each shows only what its slide claims, under SLIDE_STYLE, no larger than SLIDE_BOX_IN (placed at a scale >= 1).
SLIDE_RQ2_DEPTH_SIZE_IN: tuple[float, float] = (7.1, 5.5)
SLIDE_RQ2_FP_SIZE_IN: tuple[float, float] = (7.1, 5.5)
SLIDE_BENCH_SIZE_IN: tuple[float, float] = (7.1, 5.5)
SLIDE_RQ3_SIZE_IN: tuple[float, float] = (7.1, 5.2)
SLIDE_LINE_WIDTH = 2.4
SLIDE_CURVE_MARKER = 6.0
SLIDE_ALL_FAMILIES_COLOR = "0.78"  # top-panel columns where all families' bands overlap (the strip row is black)
SLIDE_DROP_LABEL = "drop in log p(correct)\n(nats)"
SLIDE_DEPTH_LABEL = "relative depth (layer / number of layers)"
SLIDE_FP_LAYER_LABEL = "LLM layer with the image keys masked (0-based)"
# (benchmark, metric, label): three of BENCH_PANELS, one row each
SLIDE_BENCH_PANELS: tuple[tuple[str, str, str], ...] = (
    ("amber_disc", "accuracy", "AMBER yes/no accuracy"),
    ("amber_gen", "hal", "AMBER caption Hal"),
    ("chair_500", "chair_s", "CHAIR-500 CHAIR_s"),
)
SLIDE_BENCH_MANIFEST_TEXT = ", ".join(dict.fromkeys(b for b, _, _ in SLIDE_BENCH_PANELS))
# test set -> (feature sets drawn, panel title); task FP vs all other answers (DET_TASKS[0])
SLIDE_RQ3_TEST_SETS: dict[str, tuple[tuple[str, ...], str]] = {
    "pope_h3a_test": (DET_FEATURE_SETS, "Held-out POPE images: FP vs all other answers"),
}


def depth_range_text(a: float, b: float) -> str:
    """'0.406–0.417': a relative-depth interval as written, to 3 decimals (the slide label of an overlap region)."""
    return f"{a:.3f}–{b:.3f}"


def slide_curve(ax: Axes, x: np.ndarray, est: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str, gid: str, *,
                linestyle: str = "-", marker: str = "o", open_marker: bool = False,
                alpha: float = 0.22) -> tuple[int, int]:
    """draw_curve with slide line and marker sizes: line + markers at the finite estimates (gid '<gid>|line') and the
    shaded 95% CI where both bounds are finite (gid '<gid>|ci'); returns (points not drawn, points without a CI)."""
    xs = np.asarray(x, dtype=float)
    e, a, b = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    point, bar = ci_masks(e, a, b)
    if bar.any():
        ax.fill_between(xs, np.where(bar, a, 0.0), np.where(bar, b, 0.0), where=bar, color=color, alpha=alpha,
                        linewidth=0, zorder=1).set_gid(f"{gid}|ci")
    if point.any():
        (line,) = ax.plot(xs, np.where(point, e, np.nan), color=color, linestyle=linestyle,
                          linewidth=SLIDE_LINE_WIDTH, marker=marker, markersize=SLIDE_CURVE_MARKER,
                          markerfacecolor="white" if open_marker else color, markeredgecolor=color,
                          markeredgewidth=1.4, zorder=3)
        line.set_gid(f"{gid}|line")
    return int((~point).sum()), int((point & ~bar).sum())


def slide_title_header(fig: Figure, header: str) -> None:
    """slide_header text (not reportable, models not shown) above a slide figure without a legend, in FLAG_COLOR."""
    if header:
        fig.suptitle(header, color=FLAG_COLOR, fontsize=SLIDE_MIN_FONT_PT)


def render_slide_rq2_depth(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Slide version of rq2_cross_family (the RQ2 knockout slide): each model's all-question knockout drop on relative
    depth with its CI band (top), and below it each model's R2.3 band and the regions where all analysed families'
    bands overlap (rq2_cross_model.json overlap_regions listing every family), labelled with their range. The >= 2
    families row and the verdict text stay in rq2_cross_family."""
    tables = _rq2_tables(inputs)
    cross = inputs.cross
    resampling, n_boot = _rq2_boot_text(tables)
    n_fam, all_regions = all_family_regions(cross)
    fig = Figure(figsize=SLIDE_RQ2_DEPTH_SIZE_IN, layout="constrained")
    ax, strip = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2.5, 1.5)})
    for a, b in all_regions:
        ax.axvspan(a, b, color=SLIDE_ALL_FAMILIES_COLOR, linewidth=0, zorder=0).set_gid(
            f"{spec.fig_id}|top|all_families")
    ax.axhline(0.0, color="0.55", linewidth=1.2, zorder=1)
    notes: list[str] = []
    for m, t in tables.items():
        v = layer_values(t.frames["rq2_band"], t.n_layers,
                         ("rel_depth_start", "rel_depth_end", rq2.DROP, "drop_ci_lo", "drop_ci_hi"))
        x = (v["rel_depth_start"] + v["rel_depth_end"]) / 2
        a, b = slide_curve(ax, x, v[rq2.DROP], v["drop_ci_lo"], v["drop_ci_hi"], MODEL_COLORS[m],
                           f"{spec.fig_id}|top|{m}", marker=MODEL_MARKERS[m])
        notes += _rq2_curve_notes(m, a, b, _rq2_input(t, "rq2_band"))
    ax.set_ylabel(SLIDE_DROP_LABEL)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    models = list(tables)
    n_rows = len(models) + 1
    for i, m in enumerate(models):
        y = n_rows - 1 - i
        rr = tables[m].summary["band"]["relative_runs"]
        if rr:
            strip.broken_barh([(a, b - a) for a, b in rr], (y - 0.32, 0.64), facecolors=MODEL_COLORS[m],
                              edgecolor="none").set_gid(f"{spec.fig_id}|strip|{m}")
        else:
            strip.text(0.005, y, "no band", va="center", ha="left", fontsize=SLIDE_MIN_FONT_PT, color="0.35")
    if all_regions:
        strip.broken_barh([(a, b - a) for a, b in all_regions], (-0.32, 0.64), facecolors="black",
                          edgecolor="none").set_gid(f"{spec.fig_id}|strip|all_families")
        last = max(b for _, b in all_regions)
        strip.text(last + 0.015, 0, ", ".join(depth_range_text(a, b) for a, b in all_regions), va="center",
                   ha="left", fontsize=SLIDE_TICK_PT).set_gid(f"{spec.fig_id}|strip|all_families_label")
    else:
        strip.text(0.005, 0, "none" if cross is not None else f"n/a (no {RQ2_CROSS})", va="center", ha="left",
                   fontsize=SLIDE_MIN_FONT_PT, color="0.35")
    all_label = f"all {n_fam} overlap" if cross is not None else "all overlap"
    strip.set_yticks(range(n_rows), [all_label, *(f"{m} band" for m in reversed(models))])
    strip.set_ylim(-0.6, n_rows - 0.4)
    strip.tick_params(axis="y", length=0)
    strip.spines["left"].set_visible(False)
    strip.set_xlim(0.0, 1.0)
    strip.set_xlabel(SLIDE_DEPTH_LABEL)
    extra = [Patch(facecolor=SLIDE_ALL_FAMILIES_COLOR, linewidth=0, label="all bands overlap")] if all_regions else []
    slide_legend(fig, tables, extra, slide_header(inputs, spec))
    caption = (
        "Slide version of rq2_cross_family (analyze_rq2): each model's all-question knockout drop (−mean Δ log p(gt) "
        "when the image-token keys are masked at one LLM layer) on relative depth, points at the centre of the "
        f"layer's interval [l/L, (l+1)/L); shaded: 95% percentile bootstrap CIs ({resampling}; n_boot={n_boot}). "
        "Bottom: each model's R2.3 image-access band (relative_runs in its summary.json) and, in black, the "
        f"{RQ2_CROSS} overlap regions that list all {n_fam} analysed families (grey columns in the top panel), "
        "labelled with their relative-depth range (3 decimals): "
        + (", ".join(depth_range_text(a, b) for a, b in all_regions) or "none") + f". Verdict: {verdict_text(cross)}."
        f" n per model (S3): {_rq2_counts(tables)}.")
    record = {"all_family_overlap": {"n_families_analysed": n_fam, "relative_depth": [[a, b] for a, b in all_regions]},
              "slide": slide_record(SLIDE_RQ2_DEPTH_SIZE_IN)}
    return Rendered(fig, _rq2_caption_tail(caption, inputs), notes, record)


def render_slide_rq2_fp(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """The RQ2 FP slide: per model one panel with the mean yes-no gap shift under knockout per layer for FP (model
    colour, solid) and TP (grey, dashed) "yes" answers, from analyze_rq2_margin_matched (fp_mean, tp_mean as written;
    the file has no per-group CIs), and a marker above each layer where the margin-matched FP - TP gap shift has a
    95% CI excluding 0. The drop curves (log p(gt)) stay in rq2_knockout_fp_vs_tp."""
    tables = _rq2_tables(inputs)
    fig = Figure(figsize=SLIDE_RQ2_FP_SIZE_IN, layout="constrained")
    axes = fig.subplots(len(tables), 1, squeeze=False, sharex=False)[:, 0]
    notes: list[str] = []
    listing: list[str] = []
    boot: set[str] = set()
    for ax, (m, t) in zip(axes, tables.items(), strict=True):
        layers = np.arange(t.n_layers)
        counts = t.summary["outcome_counts"]
        ax.axhline(0.0, color="0.55", linewidth=1.2, zorder=1)
        d = t.frames.get("rq2_margin_matched")
        title = f"{m}: {RQ2_FP} n = {counts[RQ2_FP]}, {RQ2_TP} n = {counts[RQ2_TP]}"
        if d is None:
            notes.append(f"{m}: no margin-matched gap_shift table: curves not drawn")
        else:
            nan = np.full(t.n_layers, np.nan)
            for g, col in ((RQ2_FP, "fp_mean"), (RQ2_TP, "tp_mean")):
                st = RQ2_GROUP_STYLES[g]
                v = d[col].to_numpy(dtype=float)
                a, _ = slide_curve(ax, layers, v, nan, nan, MODEL_COLORS[m] if g == RQ2_FP else TP_COLOR,
                                   f"{spec.fig_id}|{m}|{g}", linestyle=st["linestyle"], marker=st["marker"],
                                   open_marker=st["open_marker"])
                if a:
                    notes.append(f"{m} {g}: {a} layer value(s) without an estimate are not drawn")
            sig = d.loc[d["matched_ci_excludes_0"], "layer"].to_numpy(dtype=float)
            vals = np.concatenate([d["fp_mean"].to_numpy(dtype=float), d["tp_mean"].to_numpy(dtype=float), [0.0]])
            vals = vals[np.isfinite(vals)]
            span = float(vals.max() - vals.min()) or 1.0
            ax.set_ylim(float(vals.min()) - 0.15 * span, float(vals.max()) + 0.35 * span)  # headroom for markers
            if len(sig):
                ax.plot(sig, np.full_like(sig, 0.9), transform=ax.get_xaxis_transform(), linestyle="none",
                        marker="v", markersize=SLIDE_CURVE_MARKER + 1, color="0.1",
                        zorder=4)[0].set_gid(f"{spec.fig_id}|{m}|matched_sig")
            title += f"; {len(sig)}/{t.n_layers} differ"
            boot |= {f"{r}, n_boot={int(n)}, {int(b)} bins" for r, n, b in
                     zip(d["resampling"], d["n_boot"], d["n_bins"], strict=True)}
        listing.append(f"{m}: n_{RQ2_FP} = {counts[RQ2_FP]}, n_{RQ2_TP} = {counts[RQ2_TP]}")
        ax.set_title(title, loc="left")
        layer_axis(ax, t.n_layers)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    fig.supxlabel(SLIDE_FP_LAYER_LABEL)
    fig.supylabel("yes-no gap shift (logits)")
    handles = [Line2D([], [], color="0.15", linewidth=SLIDE_LINE_WIDTH, marker="o",
                      markersize=SLIDE_CURVE_MARKER, label=RQ2_FP),
               Line2D([], [], color=TP_COLOR, linewidth=SLIDE_LINE_WIDTH, linestyle="--", marker="s",
                      markersize=SLIDE_CURVE_MARKER, markerfacecolor="white", label=RQ2_TP),
               Line2D([], [], color="0.1", linestyle="none", marker="v", markersize=SLIDE_CURVE_MARKER + 1,
                      label=f"matched {RQ2_FP} − {RQ2_TP} ≠ 0")]
    legend = fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False,
                        handletextpad=0.4, columnspacing=1.2, title=slide_header(inputs, spec) or None,
                        title_fontsize=SLIDE_MIN_FONT_PT)
    if slide_header(inputs, spec):
        legend.get_title().set_color(FLAG_COLOR)
    caption = (
        "RQ2 FP slide (analyze_rq2_margin_matched): per model and LLM layer, the mean yes-no gap shift (masked minus "
        "unmasked yes-no logit gap when the image-token keys are masked at one layer; negative = toward 'no') for "
        f"{RQ2_FP} (hallucinated 'yes', model colour) and {RQ2_TP} (grey, dashed) questions, groups from the model's "
        "own unmasked prediction, raw group means as written (no per-group CIs). Triangles ('k/L differ' in each panel "
        "title): layers where the "
        f"margin-matched {RQ2_FP} − {RQ2_TP} gap shift (quantile bins of the {RQ2_FP} unmasked gap) has a 95% CI "
        f"excluding 0 ({'; '.join(sorted(boot)) or 'no matched table'}). n per group and model (S3): "
        + "; ".join(listing) + ".")
    return Rendered(fig, _rq2_caption_tail(caption, inputs), notes, {"slide": slide_record(SLIDE_RQ2_FP_SIZE_IN)})


def render_slide_bench(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Slide version of bench_baselines (the benchmark slide): the greedy estimate with its 95% CI per model on the
    three SLIDE_BENCH_PANELS (one row each, models on the y axis), in display units (fraction x 100 = percent), from
    bench_baselines.csv as written; a cell without a complete row is labelled, not drawn."""
    tables = {m: t.table for m, t in inputs.tables.items()}
    where = _p34_where(inputs, spec)
    models = list(spec.models)
    ys = {m: float(len(models) - 1 - i) for i, m in enumerate(models)}
    rows_all = pd.concat(tables.values())
    fig = Figure(figsize=SLIDE_BENCH_SIZE_IN, layout="constrained")
    axes = fig.subplots(len(SLIDE_BENCH_PANELS), 1, squeeze=False)[:, 0]
    notes: list[str] = []
    undrawn: list[str] = []
    listing: list[str] = []
    scale_of: dict[tuple[str, str], str | None] = {}
    for ax, (bench, metric, label) in zip(axes, SLIDE_BENCH_PANELS, strict=True):
        cells = {m: one_row(t, where, benchmark=bench, metric=metric) for m, t in tables.items()}
        done = [r for r in cells.values() if r is not None and r["status"] == "complete"]
        scale = panel_scale([r["scale"] for r in done], where, f"{bench} {metric}", needed=bool(done))
        scale_of[(bench, metric)] = scale
        for m, r in cells.items():
            key = f"{spec.fig_id}|{bench}/{metric}|{m}"
            if r is None or r["status"] != "complete":
                status = None if r is None else str(r["status"])
                cell_text(ax, ys[m], f"{m}: {status_label(status)}", key, horizontal=True,
                          fontsize=SLIDE_MIN_FONT_PT)
                undrawn.append(f"{m} {bench} {metric}: {status_label(status)}")
                continue
            assert scale is not None  # panel_scale(needed=True) raised otherwise
            est, lo, hi = (to_display([r[c]], scale) for c in ("estimate", "ci_lo", "ci_hi"))
            a, b = draw_tagged(ax, [ys[m]], est, lo, hi, m, key, horizontal=True, style=SLIDE_POINTS)
            notes += _missing_notes(m, a, b, where)
            listing.append(f"{m} {bench} {metric}: {n_range([r['n_scored']])}")
        better = "lower is better" if (bench, metric) in LOWER_IS_BETTER else "higher is better"
        unit = LEVEL_UNITS[scale] if scale else ""
        ax.set_title(f"{label}" + (f", {unit}" if unit else "") + f" ({better})", loc="left")
        ax.set_yticks(list(ys.values()), list(ys))
        for tick, m in zip(ax.get_yticklabels(), ys, strict=True):
            tick.set_color(MODEL_COLORS[m])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    slide_title_header(fig, slide_header(inputs, spec))
    notes += undrawn
    complete = rows_all[rows_all["status"] == "complete"]
    n_boot = n_range(complete["n_boot"])
    unit_line = units_text([(label, scale_of[(b, mt)]) for b, mt, label in SLIDE_BENCH_PANELS], LEVEL_UNITS)
    caption = (
        f"Slide version of bench_baselines (analyze_bench, {where}): the greedy estimate per model with the 95% "
        f"percentile bootstrap CI written by analyze_bench (n_boot={n_boot}) for "
        + "; ".join(f"{label} ({b} {mt})" for b, mt, label in SLIDE_BENCH_PANELS)
        + f". Units: {unit_line}. {_lower_sentence(SLIDE_BENCH_PANELS)} n scored per panel and model: "
        + "; ".join(listing) + ". The other headline metrics are in bench_baselines.")
    if undrawn:
        caption += " Not drawn: " + "; ".join(undrawn) + "."
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes,
                    {**inputs.record, "display_units": display_record(scale_of),
                     "slide": slide_record(SLIDE_BENCH_SIZE_IN)})


def render_slide_rq3(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """Slide version of one rq3_detector_final panel (the RQ3 slide): test AUROC with its CI by feature set and model
    for the task FP vs all other answers on the test set spec.select['test_set'] (SLIDE_RQ3_TEST_SETS: POPE H3a with
    four sets), as train_detector wrote it; small_n hollow."""
    test_set = spec.select["test_set"]
    sets, title = SLIDE_RQ3_TEST_SETS[test_set]
    label, population, _ = DET_TASKS[0]
    tables = {m: t.table for m, t in inputs.tables.items()}
    metas = _metas(inputs)
    rows_all = pd.concat(tables.values())
    x = np.arange(len(sets), dtype=float)
    n_boot, resampling = n_range(rows_all["n_boot"]), _distinct(rows_all["resampling"])
    threshold = n_range([mt.get("small_n_threshold") for mt in metas])
    fig = Figure(figsize=SLIDE_RQ3_SIZE_IN, layout="constrained")
    ax = fig.subplots()
    ax.axhline(CHANCE_AUROC, color="0.45", linewidth=1.4, linestyle=":", zorder=1)
    notes: list[str] = []
    listing: list[str] = []
    hollow_models: list[str] = []
    for m, t in tables.items():
        key = f"{spec.fig_id}|{label}/{population}/{test_set}|{m}"
        where = _p34_where(inputs, spec, m)
        d = t[(t["label"] == label) & (t["population"] == population) & (t["test_set"] == test_set)
              & t["feature_set"].isin(sets)]
        v = aligned(d, "feature_set", sets, ("auroc", "auroc_ci_lo", "auroc_ci_hi"))
        flags = dict(zip(d["feature_set"], d["small_n"], strict=True))
        hollow = np.array([bool(flags.get(f, False)) for f in sets])
        missing = [f for f in sets if f not in flags]
        a, b = draw_tagged(ax, x, v["auroc"], v["auroc_ci_lo"], v["auroc_ci_hi"], m, key, offset=MODEL_OFFSETS[m],
                           hollow=hollow, style=SLIDE_POINTS)
        notes += _missing_notes(m, a - len(missing), b, where)
        for k, f in enumerate(sets):
            if f in missing:
                cell_text(ax, x[k] + MODEL_OFFSETS[m], f"{m}: {NOT_TESTED}", f"{key}|{f}",
                          fontsize=SLIDE_MIN_FONT_PT)
                notes.append(f"{m}: no {label}/{population}/{test_set} row for feature set {f} ({NOT_TESTED})")
        if hollow[np.isfinite(v["auroc"])].any():
            hollow_models.append(m)
        if not d.empty:
            listing.append(f"{m} {n_range(d['n_test_pos'])}/{n_range(d['n_test'])}")
    ax.set_title(title, loc="center")
    ax.set_xticks(x, list(sets))
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel("test AUROC")
    ax.set_xlabel("feature set")
    extra = [ci_handle("95% CI"), Line2D([], [], color="0.45", linewidth=1.4, linestyle=":", label="chance")]
    if hollow_models:
        extra.append(Line2D([], [], linestyle="none", marker="o", markersize=SLIDE_POINTS.markersize,
                            markerfacecolor="white", markeredgecolor="0.3",
                            markeredgewidth=SLIDE_POINTS.open_edge_width, label=f"< {threshold} FP"))
    slide_legend(fig, tables, extra, slide_header(inputs, spec), ncols=3)
    caption = (
        f"Slide version of rq3_detector_final (train_detector; its panel test set {test_set}, task FP vs all other "
        f"answers): test AUROC of the final detector by feature set ({', '.join(sets)}) and model with 95% cluster "
        f"bootstrap CIs ({resampling}; n_boot={n_boot}). Hollow markers: flagged small_n by train_detector (fewer than "
        f"{threshold} test positives). Dotted line: chance (AUROC {CHANCE_AUROC}). Positives/n test per model (S3): "
        + "; ".join(listing) + ".")
    record = {"small_n": {"threshold": threshold, "style": SMALL_N_STYLE, "hollow_models": hollow_models},
              "slide": slide_record(SLIDE_RQ3_SIZE_IN)}
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), notes, record)


# --------------------------------------------------------------------------- registry


def rq1_specs() -> tuple[FigureSpec, ...]:
    kinds: tuple[tuple[str, str, str, Callable[[FigureInputs, FigureSpec], Rendered], dict[str, str]], ...] = (
        ("rq1_reliance", "flip rate, KL and gap shift by counterfactual, all questions, per split and pooled (R1.2)",
         "condition_metrics", render_reliance, {"group": "all"}),
        ("rq1_fp_vs_tp", "primary R1.3 contrast FP vs TP by counterfactual with CIs; n_FP / n_TP per column (S3)",
         "contrasts", render_contrast, {"contrast": "FP_vs_TP"}),
        ("rq1_fp_vs_tn", "secondary contrast FP vs TN by counterfactual with CIs and the S2 caveat",
         "contrasts", render_contrast, {"contrast": "FP_vs_TN"}),
        ("pope_baseline", "POPE accuracy and F1 per split and pooled with CIs (H9)",
         "pope_baseline", render_pope_baseline, {}),
    )
    return tuple(FigureSpec(fig_id=f"{kind}_{m}", kind=kind, description=desc, manifest=m, models=MANIFEST_MODELS[m],
                            table=table, load=load_rq1_inputs, render=render, select=select)
                 for kind, desc, table, render, select in kinds for m in (ANALYSIS_1500, FULL_9000))


def rq2_specs() -> tuple[FigureSpec, ...]:
    kinds: tuple[tuple[str, str, str, tuple[str, ...], Callable[[Path, Sequence[str], FigureSpec], FigureInputs],
                       Callable[[FigureInputs, FigureSpec], Rendered], dict[str, str]], ...] = (
        ("rq2_knockout", "per model: knockout drop per layer, all questions, 95% CI band, R2.3 band shaded and the "
         "10%-of-max threshold (R2.2, R2.3)", "rq2_band", (), load_rq2_inputs, render_rq2_knockout, {}),
        ("rq2_knockout_fp_vs_tp", "per model: knockout drop per layer for FP vs TP (primary) with CI bands and n per "
         "group, and FP - TP with its unpaired CI (R2.4, S3)", "rq2_knockout", ("rq2_contrasts", "rq2_band"),
         load_rq2_inputs, render_rq2_groups, {"metric": rq2.DROP}),
        ("rq2_attention_fp_vs_tp", "per model: attention mass to image tokens per layer for FP vs TP and FP - TP; "
         "descriptive (R2.1, R2.5)", "rq2_attention", ("rq2_contrasts",), load_rq2_inputs, render_rq2_groups,
         {"metric": rq2.ATTN_IMAGE}),
        ("rq2_cross_family", "all models: knockout drop on relative depth l/L, each model's band and the "
         "cross-family consistency verdict of rq2_cross_model.json (R2.3)", "rq2_band", (), load_rq2_cross_inputs,
         render_rq2_cross, {}),
    )
    return tuple(FigureSpec(fig_id=kind, kind=kind, description=desc, manifest=RQ2_NAME, models=MODELS, table=table,
                            load=load, render=render, select=select, source="analyze_rq2", extra_tables=extra)
                 for kind, desc, table, extra, load, render, select in kinds)


def p34_specs() -> tuple[FigureSpec, ...]:
    return (
        FigureSpec(fig_id="bench_baselines", kind="bench_baselines",
                   description="greedy headline metric per benchmark x model with 95% CIs (MME perception total, "
                               "HallusionBench all / pair accuracy, AMBER disc accuracy, AMBER gen Hal, CHAIR-500 "
                               "CHAIR_s, VQAv2 accuracy)",
                   manifest=BENCH_MANIFEST_TEXT, models=MODELS, table="bench_baselines", load=load_shared_inputs,
                   render=render_bench_baselines, source=P34_SOURCES["bench_baselines"]),
        FigureSpec(fig_id="rq1_confidence_matched", kind="rq1_confidence_matched",
                   description="FP - TP difference per model, raw vs margin-matched (quantile bins), with CIs, for "
                               "no_image (KL, flip) and shuffle4 (flip)",
                   manifest=POPE_MANIFEST_TEXT, models=MODELS, table="confidence_matched", load=load_per_model_inputs,
                   render=render_confidence_matched, source=P34_SOURCES["confidence_matched"]),
        FigureSpec(fig_id="rq3_detector_final", kind="rq3_detector_final",
                   description="final detector test AUROC with CI by feature set per model: test POPE H3a and test "
                               "AMBER disc; task FP vs all other answers and any error vs correct",
                   manifest=POPE_MANIFEST_TEXT, models=MODELS, table="detector_final", load=load_per_model_inputs,
                   render=render_detector_final, source=P34_SOURCES["detector_final"]),
        FigureSpec(fig_id="rq4_vs_greedy", kind="rq4_vs_greedy",
                   description="forest plot of VCD and PAI minus greedy (paired CIs) per model x headline metric, "
                               "R4.6 regression bounds drawn, cells without a complete row labelled 'not run'",
                   manifest=RQ4_MANIFEST_TEXT, models=RQ4_MODELS, table="rq4_full", load=load_shared_inputs,
                   render=render_rq4_vs_greedy, source=P34_SOURCES["rq4_full"]),
    )


# --------------------------------------------------------------------------- qualitative slide figure (B13)
# One real POPE example for the motivation slide (reports/final/slides.md slide 1): a hallucinated "yes" (FP) and a
# correct "yes" (TP) on the same image, with qwen's p(yes) under the original image and with the image removed. The
# numbers come from results/ (run_rq1 rows); the pixels come from the POPE dataset (lmms-lab/POPE, HF cache) through
# vlmhall.data.pope and the frozen manifest, the only figure input outside results/ (manifest.json records it, D4).

QUAL_MODEL = "qwen"
QUAL_MANIFEST = FULL_9000
QUAL_CF = "no_image"
QUAL_ROWS = "rows.csv"  # <results>/qwen/rq1/rows.csv (scripts/run_rq1.py): one row per question x condition
QUAL_COLUMNS: tuple[str, ...] = ("split", "question_id", "image_id", "condition", "question", "gt_answer",
                                 "pred_answer", "p_yes", "model")
QUAL_RULE = ("qwen on pope_full_9000: the FP (truth 'no', answer 'yes' under the original image) whose original p(yes) "
             "is the lower median of all FP (ties broken by split, then question_id), and the TP on the same image in "
             "the same split with the highest original p(yes) (ties: question_id)")
QUAL_D4_NOTE = ("image pixels from the POPE dataset (lmms-lab/POPE test split, local HF cache) loaded by "
                "vlmhall.data.pope.iter_records through the frozen manifest; every number from results/")
SLIDE_QUAL_SIZE_IN: tuple[float, float] = (7.1, 3.6)
# the picture box build_slides gives a picture on the title slide with a card row (reports/final/slides.md slide 1)
SLIDE_QUAL_BOX_IN: tuple[float, float] = (7.14, 3.65)
QUAL_COLORS: dict[str, str] = {"original": MODEL_COLORS[QUAL_MODEL], QUAL_CF: "#BDBDBD"}
QUAL_LABELS: dict[str, str] = {"original": "with the image", QUAL_CF: "image removed"}
_QUAL_OBJECT_RE = re.compile(r"^\s*is there an? (.+?) in the im", re.I)


@dataclass(frozen=True)
class QualExample:
    role: str  # "FP" | "TP"
    split: str
    question_id: str
    image_id: str
    question: str
    gt_answer: str
    pred_answer: str
    p_yes: float  # under the original image
    p_yes_cf: float  # under QUAL_CF

    def record(self) -> dict[str, Any]:
        return {"role": self.role, "split": self.split, "question_id": self.question_id, "image_id": self.image_id,
                "question": self.question, "gt_answer": self.gt_answer, "pred_answer": self.pred_answer,
                "p_yes_original": self.p_yes, f"p_yes_{QUAL_CF}": self.p_yes_cf}


@dataclass
class QualModel(ModelTable):
    """The selected examples (FP first), their images (PIL, by role) and the pixel provenance record."""
    examples: list[QualExample] = field(default_factory=list)
    images: dict[str, Any] = field(default_factory=dict)
    pixels: dict[str, Any] = field(default_factory=dict)


def question_object(question: str) -> str:
    """'Is there a backpack in the image?' -> 'backpack' (the question itself if it does not have that form)."""
    m = _QUAL_OBJECT_RE.match(question)
    return m.group(1) if m else question


def select_qualitative(rows: pd.DataFrame, cf: str = QUAL_CF, where: str = "rows") -> tuple[QualExample, QualExample]:
    """(FP, TP) by QUAL_RULE from run_rq1 rows (columns QUAL_COLUMNS; p_yes numeric): FP and TP are outcomes under
    the original image; p_yes_cf is the same question's p(yes) under `cf`. FigureInputError without an FP, without a
    TP on the FP's image and split, or without the cf row of a selected question."""
    key = ["split", "question_id"]
    orig = rows[rows["condition"] == "original"]
    cf_rows = rows[rows["condition"] == cf].set_index(key)
    if orig.duplicated(key).any() or cf_rows.index.duplicated().any():
        raise FigureInputError(f"{where}: duplicate (split, question_id) rows")
    fp = orig[(orig["gt_answer"] == "no") & (orig["pred_answer"] == "yes")]
    if fp.empty:
        raise FigureInputError(f"{where}: no FP under the original image")
    fp = fp.sort_values(["p_yes", "split", "question_id"], kind="mergesort").reset_index(drop=True)
    f = fp.iloc[(len(fp) - 1) // 2]
    tp = orig[(orig["gt_answer"] == "yes") & (orig["pred_answer"] == "yes") & (orig["image_id"] == f["image_id"])
              & (orig["split"] == f["split"])]
    if tp.empty:
        raise FigureInputError(f"{where}: no TP on image {f['image_id']} ({f['split']}), the median FP's image")
    t = tp.assign(neg=-tp["p_yes"]).sort_values(["neg", "question_id"], kind="mergesort").iloc[0]
    out = []
    for role, r in (("FP", f), ("TP", t)):
        k = (r["split"], r["question_id"])
        if k not in cf_rows.index:
            raise FigureInputError(f"{where}: no {cf} row for {role} {k}")
        out.append(QualExample(role, str(r["split"]), str(r["question_id"]), str(r["image_id"]), str(r["question"]),
                               str(r["gt_answer"]), str(r["pred_answer"]), float(r["p_yes"]),
                               float(cf_rows.loc[k, "p_yes"])))
    return out[0], out[1]


def pope_images(manifest_csv: Path, keys: Sequence[tuple[str, str]]) -> tuple[dict[tuple[str, str], Any],
                                                                             dict[str, Any]]:
    """{(split, question_id): PIL image} of the frozen manifest's rows for `keys`, loaded from the POPE dataset by
    vlmhall.data.pope.iter_records (which checks each dataset row against the manifest), and the provenance record
    (dataset id, split, revision, row indices). Needs the dataset in the local HF cache (no download in tests: they
    replace this function)."""
    from vlmhall.data import pope  # imported here: the other figures do not need the datasets package

    man = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    want = set(keys)
    sel = man[[(s, q) in want for s, q in zip(man["split"], man["question_id"], strict=True)]]
    if len(sel) != len(want):
        raise FigureInputError(f"{_display(manifest_csv)} has {len(sel)} of the {len(want)} selected questions")
    ds = pope.load_pope_split()
    images = {(r["split"], r["question_id"]): r["image"] for r in pope.iter_records(sel, ds)}
    record = {"dataset": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT, "revision": pope.dataset_revision(ds),
              "loader": "vlmhall.data.pope.iter_records", "manifest": _display(manifest_csv),
              "row_index": {f"{s}/{q}": int(i) for s, q, i in zip(sel["split"], sel["question_id"], sel["row_index"],
                                                                  strict=True)}}
    return images, record


def load_qualitative_inputs(results_root: Path, models: Sequence[str], spec: FigureSpec) -> FigureInputs:
    """QUAL_MODEL's run_rq1 rows (<results>/<model>/rq1/rows.csv and rows.meta.json, manifest QUAL_MANIFEST), the
    examples by QUAL_RULE and their images (pope_images, through the frozen manifest)."""
    out = FigureInputs()
    m = QUAL_MODEL
    if m not in models:
        return out
    csv = results_root / m / "rq1" / QUAL_ROWS
    meta_path = csv.with_suffix(".meta.json")
    missing = [_display(p) for p in (csv, meta_path) if not p.exists()]
    if missing:
        out.skipped[m] = f"no run_rq1 output ({', '.join(missing)} not found)"
        return out
    where = _display(csv)
    try:
        rows = pd.read_csv(csv, dtype=str, keep_default_na=False, usecols=list(QUAL_COLUMNS))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as e:
        raise FigureInputError(f"{where} is not a readable run_rq1 rows CSV: {e}") from e
    try:
        rows["p_yes"] = pd.to_numeric(rows["p_yes"], errors="raise").astype(float)
    except (ValueError, TypeError) as e:
        raise FigureInputError(f"{where}: column 'p_yes' is not numeric ({e})") from e
    meta = read_summary(meta_path)
    man = meta.get("manifest") if isinstance(meta.get("manifest"), dict) else {}
    if man.get("name") != QUAL_MANIFEST:
        raise FigureInputError(f"{_display(meta_path)} is for manifest {man.get('name')!r}, expected {QUAL_MANIFEST!r}")
    checkpoints = sorted(set(rows["model"]))
    notes: list[str] = []
    not_reportable = meta.get("limit") is not None
    if not_reportable:
        notes.append(f"{m}: run_rq1 ran with --limit {meta['limit']} (not reportable)")
    if checkpoints != [OUR_CHECKPOINTS[m]]:
        notes.append(f"{m}: rows are for checkpoint(s) {checkpoints}, expected {OUR_CHECKPOINTS[m]!r}")
    frozen = PROJECT_ROOT / "manifests" / f"{QUAL_MANIFEST}.csv"
    frozen_sha = _frozen_manifest_sha256(frozen)
    if frozen_sha is None:
        raise FigureInputError(f"{_display(frozen)} not found (the images are loaded through it)")
    if man.get("sha256") != frozen_sha:
        notes.append(f"{m}: {_display(meta_path)} manifest sha256 differs from {_display(frozen)}")
    fp, tp = select_qualitative(rows, QUAL_CF, where)
    images, pixels = pope_images(frozen, [(e.split, e.question_id) for e in (fp, tp)])
    files = [InputFile(m, QUAL_MANIFEST, "run_rq1_rows", csv, sha256_file(csv)),
             InputFile(m, QUAL_MANIFEST, "meta", meta_path, sha256_file(meta_path)),
             InputFile(m, QUAL_MANIFEST, "pope_manifest", frozen, frozen_sha)]
    table = pd.DataFrame([e.record() for e in (fp, tp)])
    out.tables[m] = QualModel(model=m, manifest=QUAL_MANIFEST, kind="run_rq1_rows", table=table,
                              checkpoint=checkpoints[0] if checkpoints else "", not_reportable=not_reportable,
                              files=files, manifest_sha256=man.get("sha256"), notes=notes, examples=[fp, tp],
                              images={e.role: images[(e.split, e.question_id)] for e in (fp, tp)}, pixels=pixels)
    return out


def render_slide_qualitative(inputs: FigureInputs, spec: FigureSpec) -> Rendered:
    """The motivation example (QUAL_RULE): the POPE image (left) and qwen's p(yes) for the FP and the TP question on
    it, under the original image and with the image removed (bars, values as written to 3 decimals; dashed line:
    the yes/no boundary p(yes) = 0.5). Artists carry gid '<fig>|<role>|<model>|<condition>' and '<fig>|image'."""
    (t,) = inputs.tables.values()
    assert isinstance(t, QualModel)
    fp, tp = t.examples
    fig = Figure(figsize=SLIDE_QUAL_SIZE_IN, layout="constrained")
    ax_img, ax = fig.subplots(1, 2, width_ratios=[1.0, 1.0])
    ax_img.imshow(np.asarray(t.images["FP"].convert("RGB"))).set_gid(f"{spec.fig_id}|image")
    ax_img.set_axis_off()
    height = 0.36
    conds = ("original", QUAL_CF)
    for i, e in enumerate((fp, tp)):  # FP on top; one horizontal bar per condition, its value at the bar's end
        for j, cond in enumerate(conds):
            v = e.p_yes if cond == "original" else e.p_yes_cf
            y = (1 - i) + (0.5 - j) * height
            bar = ax.barh([y], [v], height=height * 0.92, color=QUAL_COLORS[cond], edgecolor="0.25", linewidth=1.0)
            bar.patches[0].set_gid(f"{spec.fig_id}|{e.role}|{t.model}|{cond}")
            ax.text(v + 0.02, y, f"{v:.3f}", ha="left", va="center", fontsize=SLIDE_MIN_FONT_PT, zorder=3,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0}).set_gid(
                f"{spec.fig_id}|{e.role}|{t.model}|{cond}|label")
    ax.axvline(0.5, color="0.35", linewidth=1.2, linestyle="--", zorder=0).set_gid(f"{spec.fig_id}|boundary")
    ax.set_xlim(0.0, 1.32)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel(f"{t.model} p(yes)")
    ax.set_yticks([1, 0], [f"{question_object(e.question)}?\n{'absent' if e.role == 'FP' else 'present'}: {e.role}"
                           for e in (fp, tp)])
    ax.set_ylim(-0.55, 1.55)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=QUAL_COLORS[c], edgecolor="0.25", label=QUAL_LABELS[c]) for c in conds]
    legend = fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False,
                        title=slide_header(inputs, spec) or None, title_fontsize=SLIDE_MIN_FONT_PT)
    if inputs.not_reportable or inputs.skipped:
        legend.get_title().set_color(FLAG_COLOR)
    vals = "; ".join(f"{e.role} {e.split} question_id {e.question_id} '{e.question}' (truth {e.gt_answer}, answer "
                     f"{e.pred_answer}): p(yes) {e.p_yes!r} original, {e.p_yes_cf!r} {QUAL_CF}" for e in (fp, tp))
    caption = (f"Qualitative example for the motivation slide, chosen by rule, not by hand: {QUAL_RULE}. Image "
               f"{fp.image_id}. Bars: {t.model} p(yes) at the first answer position (logit scoring) with the original "
               f"image and with the image removed ({QUAL_CF}); labels to 3 decimals; dashed line p(yes) = 0.5. "
               f"Values as written in {_input_name(t)}: {vals}. One example illustrates the raw FP vs TP contrast; "
               "after margin matching only a small reliance gap remains (rq1_confidence_matched). Pixels: "
               f"{QUAL_D4_NOTE}.")
    record = {"selection_rule": QUAL_RULE, "examples": [e.record() for e in (fp, tp)], "pixels": t.pixels,
              "d4_note": QUAL_D4_NOTE,
              "slide": {"figsize_in": list(SLIDE_QUAL_SIZE_IN), "slide_box_in": list(SLIDE_QUAL_BOX_IN),
                        "min_font_pt": SLIDE_MIN_FONT_PT,
                        "placed_scale": min(b / s for b, s in zip(SLIDE_QUAL_BOX_IN, SLIDE_QUAL_SIZE_IN,
                                                                  strict=True))}}
    return Rendered(fig, _p34_caption_tail(caption, inputs, spec), [], record)


def slide_specs() -> tuple[FigureSpec, ...]:
    """The slide versions (B7), rendered under SLIDE_STYLE; same loaders and inputs as their report figures."""
    return (
        FigureSpec(fig_id="slide_rq4", kind="slide_rq4",
                   description="slide version of rq4_vs_greedy: VCD and PAI minus greedy (paired CIs, points) per "
                               "model on POPE pooled accuracy, CHAIR-500 CHAIR_s, HallusionBench pair accuracy and "
                               "VQAv2 accuracy",
                   manifest=SLIDE_RQ4_MANIFEST_TEXT, models=RQ4_MODELS, table="rq4_full", load=load_shared_inputs,
                   render=render_slide_rq4, source=P34_SOURCES["rq4_full"], style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_rq1", kind="slide_rq1",
                   description="slide version of rq1_confidence_matched: FP - TP no_image KL per model, raw vs "
                               "margin-matched, with CIs, one panel",
                   manifest=POPE_MANIFEST_TEXT, models=MODELS, table="confidence_matched", load=load_per_model_inputs,
                   render=render_slide_rq1, source=P34_SOURCES["confidence_matched"], style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_rq2_depth", kind="slide_rq2_depth",
                   description="slide version of rq2_cross_family: knockout drop per model on relative depth with CIs, "
                               "each model's band and the regions where all families' bands overlap",
                   manifest=RQ2_NAME, models=MODELS, table="rq2_band", load=load_rq2_cross_inputs,
                   render=render_slide_rq2_depth, source="analyze_rq2", style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_rq2_fp", kind="slide_rq2_fp",
                   description="RQ2 FP slide: mean yes-no gap shift under knockout per layer for FP vs TP, with the "
                               "layers where the margin-matched FP - TP difference excludes 0, one panel per model",
                   manifest=RQ2_NAME, models=MODELS, table="rq2_knockout", load=load_rq2_matched_inputs,
                   render=render_slide_rq2_fp, source="analyze_rq2", select={"metric": rq2.DROP}, style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_bench", kind="slide_bench",
                   description="slide version of bench_baselines: greedy AMBER discriminative accuracy, AMBER "
                               "generative Hal and CHAIR-500 CHAIR_s per model with 95% CIs, in percent",
                   manifest=SLIDE_BENCH_MANIFEST_TEXT, models=MODELS, table="bench_baselines",
                   load=load_shared_inputs, render=render_slide_bench, source=P34_SOURCES["bench_baselines"],
                   style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_rq3_pope", kind="slide_rq3_pope",
                   description="slide version of rq3_detector_final: test POPE H3a AUROC, FP vs all, by feature set "
                               "(confidence, cheap, onepass, full_v2) per model with CIs",
                   manifest=POPE_MANIFEST_TEXT, models=MODELS, table="detector_final", load=load_per_model_inputs,
                   render=render_slide_rq3, select={"test_set": "pope_h3a_test"},
                   source=P34_SOURCES["detector_final"], style=SLIDE_STYLE),
        FigureSpec(fig_id="slide_qualitative", kind="slide_qualitative",
                   description="qualitative example (B13, motivation slide): a POPE image with qwen's p(yes) for a "
                               "hallucinated 'yes' (FP) and a correct 'yes' (TP) on it, original vs image removed; "
                               "selected by rule: " + QUAL_RULE + "; pixels: " + QUAL_D4_NOTE,
                   manifest=QUAL_MANIFEST, models=(QUAL_MODEL,), table="run_rq1_rows",
                   load=load_qualitative_inputs, render=render_slide_qualitative, source="run_rq1",
                   style=SLIDE_STYLE),
    )


FIGURES: tuple[FigureSpec, ...] = (*rq1_specs(), *rq2_specs(), *p34_specs(), *slide_specs())
if len({s.fig_id for s in FIGURES}) != len(FIGURES):
    raise RuntimeError("figure ids in FIGURES must be unique")


# --------------------------------------------------------------------------- output


def save_figure(fig: Figure, out_dir: Path, fig_id: str) -> dict[str, dict[str, str]]:
    """<fig_id>.png (DPI) and <fig_id>.pdf, each written atomically (tmp + fsync + replace)."""
    files = {}
    for fmt in FORMATS:
        path = out_dir / f"{fig_id}.{fmt}"
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            fig.savefig(f, format=fmt, dpi=DPI, metadata=SAVE_METADATA[fmt])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        files[fmt] = {"name": path.name, "sha256": sha256_file(path)}
    return files


def stale_files(out_dir: Path, rendered: Iterable[str]) -> list[str]:
    """Registry figure files in out_dir that this run did not write (left from an earlier run)."""
    done = set(rendered)
    return sorted(p.name for s in FIGURES if s.fig_id not in done
                  for p in (out_dir / f"{s.fig_id}.{fmt}" for fmt in FORMATS) if p.exists())


# --------------------------------------------------------------------------- CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="figures", help="output folder (default figures/)")
    p.add_argument("--limit", type=int, default=None, help="render only the first K registry figures")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="models to include")
    p.add_argument("--results", "--results-root", dest="results", default="results",
                   help="results root holding <model>/rq1/ (analyze_rq1), <model>/rq2/ and rq2_cross_model.json "
                        "(analyze_rq2), bench_baselines/, <model>/rq1/rq1_confidence_matched_*, "
                        "<model>/rq3/detector_final_* and rq4_full/ outputs (default results/)")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    args.models = [m for m in MODELS if m in set(args.models)]
    return args


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()  # at start, not when the manifest is written
    out_dir = _resolve(args.out)
    results_root = _resolve(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / LOG_NAME)
    try:
        command = shlex.join(cmd)
        log.info("command: %s", command)
        reportable_root = results_root.resolve() == (PROJECT_ROOT / "results").resolve()
        if not reportable_root:
            log.warning("inputs from %s, not the project's results/: these figures are not reportable (SPEC D4)",
                        _display(results_root))
        if not results_root.exists():
            log.warning("results root %s does not exist", _display(results_root))
        specs = FIGURES[: args.limit] if args.limit is not None else FIGURES
        log.info("registry: %d figure(s); rendering %d (limit %s); models %s", len(FIGURES), len(specs), args.limit,
                 args.models)
        records: list[dict[str, Any]] = []
        pope_manifests: dict[str, str | None] = {}
        for spec in specs:
            models = [m for m in spec.models if m in args.models]
            rec: dict[str, Any] = {"id": spec.fig_id, "kind": spec.kind, "description": spec.description,
                                   "manifest": spec.manifest, "models_expected": list(spec.models),
                                   "models_not_selected": [m for m in spec.models if m not in args.models]}
            try:
                inputs = spec.load(results_root, models, spec)
            except FigureInputError as e:
                log.error("%s: %s", spec.fig_id, e)
                return 1
            for m, why in inputs.skipped.items():
                log.info("%s: %s skipped: %s", spec.fig_id, m, why)
            rec["models_skipped"] = dict(inputs.skipped)
            if not inputs.tables:
                reason = ("no selected model is expected for this figure" if not models else
                          f"no {spec.source} output for any selected model")
                rec.update(status="skipped", reason=reason)
                log.info("%s: skipped (%s)", spec.fig_id, reason)
                records.append(rec)
                continue
            with matplotlib.rc_context(spec.rc):
                try:
                    rendered = spec.render(inputs, spec)
                except FigureInputError as e:
                    log.error("%s: %s", spec.fig_id, e)
                    return 1
                files = save_figure(rendered.fig, out_dir, spec.fig_id)
            notes = [n for t in inputs.tables.values() for n in t.notes] + inputs.notes + rendered.notes
            for t in inputs.tables.values():
                if t.pope_manifest:
                    pope_manifests[f"{t.model}/{t.manifest}"] = t.manifest_sha256
            rec.update(status="rendered", models=list(inputs.tables),
                       manifests_found=sorted({t.manifest for t in inputs.tables.values()}), files=files,
                       inputs=[f.record() for f in inputs.files],
                       not_reportable=bool(inputs.not_reportable or not reportable_root),
                       caption=rendered.caption, notes=notes, command=command, git=dict(git))
            rec.update(rendered.record)
            records.append(rec)
            log.info("%s: rendered %s (models %s)", spec.fig_id, ", ".join(f["name"] for f in files.values()),
                     list(inputs.tables))
            for n in notes:
                log.warning("%s: %s", spec.fig_id, n)
        done = [r["id"] for r in records if r["status"] == "rendered"]
        stale = stale_files(out_dir, done)
        if stale:
            log.warning("files in %s not written by this run (stale, not described by %s): %s", _display(out_dir),
                        MANIFEST_NAME, stale)
        meta = {
            "script": SCRIPT,
            "device": "cpu (figures only; no model loaded)",
            "dtype": None,
            "results_root": _display(results_root),
            "reportable_inputs": reportable_root,
            "out": _display(out_dir),
            "limit": args.limit,
            "models_selected": list(args.models),
            "registry": [s.fig_id for s in FIGURES],
            "n_rendered": len(done),
            "n_skipped": len(records) - len(done),
            "figures": records,
            "stale_files": stale,
            "min_group_n": MIN_GROUP_N,
            "pope_manifests_sha256": pope_manifests,
            "style": {"palette": "Okabe-Ito", "model_colors": MODEL_COLORS, "model_markers": MODEL_MARKERS,
                      "dpi": DPI, "formats": list(FORMATS), "condition_order": list(CONDITION_ORDER),
                      "scope_order": list(SCOPE_ORDER),
                      "rq2_groups": {RQ2_FP: "model colour, solid line, filled markers",
                                     RQ2_TP: f"{TP_COLOR}, dashed line, open markers"},
                      "flag_color": FLAG_COLOR,
                      "small_n": f"contrast points with n < {MIN_GROUP_N} in a group: {SMALL_N_STYLE}"},
            "versions": {"matplotlib": matplotlib.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        }
        write_meta(out_dir / MANIFEST_NAME, meta, device="cpu", env=env_info("cpu"), argv=cmd, started_at=started,
                   git=git)
        if not done:
            log.warning("no figure rendered: no analyze_rq1 / analyze_rq2 outputs under %s for models %s (nothing to "
                        "plot)", _display(results_root), args.models)
        log.info("rendered %d of %d figure(s); wrote %s", len(done), len(records), _display(out_dir / MANIFEST_NAME))
        return 0
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
