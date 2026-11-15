"""H9 baseline table: our POPE accuracy and F1 next to published / lmms-eval numbers (SPEC H9).

Inputs (read only):
- results/<model>/rq1/pope_baseline_<manifest>.csv + summary_<manifest>.json written by scripts/analyze_rq1.py,
  for qwen (pope_analysis_1500, pope_full_9000), internvl and llava (pope_analysis_1500). A missing pair is listed
  as pending, never dropped.
- external/published_pope.csv: published values with citations. Only `found` accuracy / F1 rows are compared;
  `not found` rows are listed in the .md. The protocol differences in PROTOCOL_* below come from
  external/README.md ("Protocol differences that matter for H9"); its sha256 goes into the meta.

Outputs in --out (default results/baselines/):
- pope_vs_published.csv: one row per (model, our manifest) x published accuracy / F1 value. Our value with its
  95% CI and n, the published value and its source, gap = ours - published (points), the |gap| <= 3 flag, whether
  the published value lies inside our CI, the matched definition and the protocol differences.
- pope_vs_published.md: the same rows per model; our values formatted to 1 decimal for display.
- pope_vs_published.meta.json (command, environment, input and manifest sha256) and pope_vs_published.log.

Match definitions (stated on every row):
- per_split: our split value vs the published value for that split (LLaVA-1.5 paper per-split F1).
- mean_of_splits: mean of our 3 per-split values, computed here from analyze_rq1's per-split rows (InternVL3
  "POPE (avg)", LLaVA-1.5 "85.9"). Its CI is analyze_rq1's joint bootstrap from the summary's
  'pope_mean_of_splits' block (cluster_item_key_joint across splits; the block's estimate and n per split must
  match the per-split rows). Summaries written before that block fall back to the mean of the 3 per-split CI
  bounds, labelled as such in our_ci_method.
- pooled: analyze_rq1's 'pooled' row, one confusion matrix over all questions (lmms-eval, VLMEvalKit/OpenCompass).
Our values are analyze_rq1's fractions x 100 by an exact decimal shift of the digits it wrote (no rounding);
the mean of splits is computed in float64 and written unrounded. Gaps and flags use exact decimal arithmetic.

--limit K processes only the first K models (qwen, internvl, llava order). Exit codes: 0 done (also when every
model is pending); 1 bad input (unreadable published CSV, malformed analyze_rq1 output).

Other greedy rows (optional; without it the outputs are as above): --greedy-rows MODEL=ROWS (repeatable) takes that
model's values from a POPE rows file (e.g. results/llava/rq4/greedy/rows.csv, condition --greedy-condition) instead
of its analyze_rq1 outputs, on --greedy-manifest MODEL=MANIFEST (default manifests/pope_full_9000.csv). The values
come from analyze_rq1's own functions (vlmhall.rq1.prepare, pope_baseline, pope_mean_of_splits; --n-boot, --seed),
so a rows file and its analyze_rq1 outputs give the same table (baseline_from_rows). Rows covering only part of the
manifest are compared with status partial; a missing rows file is pending.

    .venv/Scripts/python scripts/baseline_table.py --out results/baselines/
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from vlmhall import rq1  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.manifests import POPE_SPLITS, load_manifest  # noqa: E402
from vlmhall.stats import MIN_N_BOOT, N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.baseline_table")

SCRIPT = "scripts/baseline_table.py"
MODELS: tuple[str, ...] = ("qwen", "internvl", "llava")
OUR_CHECKPOINTS: dict[str, str] = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl": "OpenGVLab/InternVL3-2B-hf",
                                   "llava": "llava-hf/llava-1.5-7b-hf"}
EXPECTED_MANIFESTS: dict[str, tuple[str, ...]] = {"qwen": ("pope_analysis_1500", "pope_full_9000"),
                                                  "internvl": ("pope_analysis_1500",),
                                                  "llava": ("pope_analysis_1500",)}
CANVAS: dict[str, str] = {"qwen": "448x448", "internvl": "448x448", "llava": "336x336"}
COMPARED_METRICS: tuple[str, ...] = ("accuracy", "f1")
TOLERANCE_PTS = Decimal(3)
AVERAGE = "average"
POOLED_SCOPE = "pooled"
OUTPUT_STEM = "pope_vs_published"
MEAN_BLOCK = "pope_mean_of_splits"  # analyze_rq1 summary block with the joint mean-of-splits CI
README_REF = "external/README.md, 'Protocol differences that matter for H9', items 2-6"

# definitions
PER_SPLIT, MEAN_OF_SPLITS, POOLED, UNMATCHED = "per_split", "mean_of_splits", "pooled", "unmatched"
DEFINITION_LEGEND: dict[str, str] = {
    PER_SPLIT: "our value for the split vs the published value for the same split",
    MEAN_OF_SPLITS: "mean of our 3 per-split values (adversarial, popular, random), computed by this script",
    POOLED: "analyze_rq1 'pooled' row: one confusion matrix over all questions of the 3 splits",
    UNMATCHED: "published row not classified by this script; not compared",
}
# row status
OK, PARTIAL, PENDING, INCOMPLETE, NOT_MATCHED = "ok", "partial", "pending", "incomplete", "unmatched"
STATUS_LEGEND: dict[str, str] = {
    OK: "compared on complete analyze_rq1 output",
    PARTIAL: "compared, but the analyze_rq1 output is partial or was made with --limit (not reportable)",
    PENDING: "no analyze_rq1 output yet",
    INCOMPLETE: "analyze_rq1 output lacks the split or value this definition needs",
    NOT_MATCHED: "no matched definition for the published row",
}

# source families (external/README.md "Protocol differences")
LLAVA_OFFICIAL, LMMS_EVAL, VLMEVALKIT, INTERNVL3_REPORT, UNKNOWN = (
    "llava_official", "lmms_eval", "vlmevalkit", "internvl3_report", "unknown")
FAMILY_LABEL: dict[str, str] = {LLAVA_OFFICIAL: "LLaVA official eval", LMMS_EVAL: "lmms-eval",
                                VLMEVALKIT: "VLMEvalKit / OpenCompass", INTERNVL3_REPORT: "InternVL3 report",
                                UNKNOWN: "unclassified source"}
_OURS_ANSWER = "ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No)"
_OURS_PROMPT = "ours appends '\\nAnswer the question using a single word.'"
PROTOCOL_ANSWER: dict[str, str] = {
    LLAVA_OFFICIAL: f"answer: {_OURS_ANSWER}; theirs = LLaVA eval_pope.py on the generated text (first sentence; "
                    "no 'No'/'not'/'no' counts as yes)",
    LMMS_EVAL: f"answer: {_OURS_ANSWER}; theirs = exact match on the lower-cased, stripped generated text "
               "('Yes.' counts as wrong)",
    VLMEVALKIT: f"answer: {_OURS_ANSWER}; theirs = yes/no word matching on the generated text, optional LLM judge",
    INTERNVL3_REPORT: f"answer: {_OURS_ANSWER}; theirs = generated text (the report names VLMEvalKit for most "
                      "benchmarks, not for POPE specifically)",
}
PROTOCOL_PROMPT: dict[str, str] = {
    LLAVA_OFFICIAL: "prompt: theirs ends '\\nAnswer the question using a single word or phrase.'; ours drops "
                    "'or phrase'",
    LMMS_EVAL: "prompt: theirs ends '\\nAnswer the question using a single word or phrase.'; ours drops 'or phrase'",
    VLMEVALKIT: "prompt: theirs is the raw question with no format suffix{system}; " + _OURS_PROMPT,
    INTERNVL3_REPORT: "prompt: not stated in the report (VLMEvalKit gives InternVL3 no POPE suffix); " + _OURS_PROMPT,
}
_INTERNVL_TILES = ("dynamic tiling, up to 6 448x448 tiles plus a thumbnail; ours one 448x448 letterbox canvas "
                   "(far fewer visual tokens)")
_LLAVA_PAD = ("theirs pad to a 336 square with the CLIP mean colour; ours a 336x336 letterbox (close; check the "
              "fill colour)")
PROTOCOL_IMAGE: dict[tuple[str, str], str] = {
    ("qwen", VLMEVALKIT): "image (largest mismatch): theirs native dynamic resolution, min_pixels=1280*28*28, "
                          "max_pixels=16384*28*28 (many more visual tokens); ours one 448x448 letterbox canvas",
    ("internvl", VLMEVALKIT): "image (largest mismatch): theirs " + _INTERNVL_TILES,
    ("internvl", INTERNVL3_REPORT): "image (largest mismatch): theirs (VLMEvalKit setup) " + _INTERNVL_TILES,
    ("llava", LLAVA_OFFICIAL): "image: " + _LLAVA_PAD,
    ("llava", VLMEVALKIT): "image: " + _LLAVA_PAD,
    ("llava", LMMS_EVAL): "image: lmms-eval preprocessing not documented in external/README.md; ours a 336x336 "
                          "letterbox",
}
PROTOCOL_QUESTIONS: dict[str, str] = {
    LLAVA_OFFICIAL: "questions: theirs the POPE GitHub files at e3e39262 (random 2,910, popular 3,000, "
                    "adversarial 3,000)",
    LMMS_EVAL: "questions: theirs 9,000 (3,000 per split, lmms-lab/POPE)",
    VLMEVALKIT: "questions: theirs about 8,910",
    INTERNVL3_REPORT: "questions: theirs not stated (the InternVL2 docs print 2,910 random samples)",
}
PROTOCOL_CHECKPOINT_EXTRA: dict[str, str] = {
    "llava": " (theirs in the original LLaVA code, conv-mode vicuna_v1; ours the HF conversion)",
    "internvl": " (same weights, different code path)",
}

PUBLISHED_COLUMNS: tuple[str, ...] = ("model", "checkpoint", "split", "metric", "value", "scale", "source_type",
                                      "source_title", "url", "location", "protocol_notes", "eval_tool",
                                      "retrieved_utc", "status")
BASELINE_COLUMNS: tuple[str, ...] = ("model", "manifest", "split", "n", "accuracy", "accuracy_ci_lo",
                                     "accuracy_ci_hi", "f1", "f1_ci_lo", "f1_ci_hi", "resampling", "n_boot",
                                     "partial")
OUTPUT_COLUMNS: tuple[str, ...] = (
    "model", "our_checkpoint", "our_manifest", "status", "metric", "published_split", "definition",
    "definition_text", "our_value_pct", "our_ci_lo_pct", "our_ci_hi_pct", "our_ci_method", "our_n",
    "published_value", "gap_pts", "abs_gap_le_3pts", "published_in_our_ci", "protocol_differences",
    "published_row", "published_checkpoint", "published_source_type", "published_source_title",
    "published_eval_tool", "published_location", "published_url", "our_source_files", "notes")


class BaselineInputError(ValueError):
    """A published CSV or an analyze_rq1 output is malformed (the message names the file)."""


# --------------------------------------------------------------------------- numbers

def parse_decimal(value: str, what: str) -> Decimal:
    try:
        d = Decimal(value.strip())
    except (InvalidOperation, AttributeError) as e:
        raise BaselineInputError(f"{what}: {value!r} is not a number") from e
    if not d.is_finite():
        raise BaselineInputError(f"{what}: {value!r} is not finite")
    return d


def _cell(row: Mapping[str, str], col: str) -> str | None:
    """The written value, or None when analyze_rq1 left it empty (undefined)."""
    v = (row.get(col) or "").strip()
    return None if v.lower() in ("", "nan", "none", "null") else v


def to_percent(value: str | None) -> str | None:
    """Fraction as written -> percent by an exact decimal shift (no rounding): '0.873' -> '87.3', '1.0' -> '100'."""
    if value is None:
        return None
    return format(parse_decimal(value, "value").scaleb(2), "f")


def mean_fraction(values: Sequence[str]) -> str:
    """Unrounded float64 mean (repr) of fractions as written."""
    return repr(math.fsum(float(parse_decimal(v, "value")) for v in values) / len(values))


def compare(our_pct: str | None, ci_lo: str | None, ci_hi: str | None, published: str) -> dict[str, str]:
    """gap = ours - published in points, |gap| <= 3 flag, published inside [ci_lo, ci_hi]; '' when not computable."""
    if our_pct is None:
        return {"gap_pts": "", "abs_gap_le_3pts": "", "published_in_our_ci": ""}
    pub = parse_decimal(published, "published value")
    gap = Decimal(our_pct) - pub
    in_ci = "" if ci_lo is None or ci_hi is None else str(Decimal(ci_lo) <= pub <= Decimal(ci_hi))
    return {"gap_pts": format(gap, "f"), "abs_gap_le_3pts": str(abs(gap) <= TOLERANCE_PTS),
            "published_in_our_ci": in_ci}


# --------------------------------------------------------------------------- published rows

def load_published(path: Path) -> list[dict[str, str]]:
    """Rows of external/published_pope.csv (stripped strings) plus 'row' = 1-based data row number."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in PUBLISHED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise BaselineInputError(f"{_display(path)} lacks column(s) {missing}")
        rows = []
        for i, r in enumerate(reader, start=1):
            rec = {k: (v or "").strip() for k, v in r.items() if k is not None}
            rec["row"] = str(i)
            if rec["status"] == "found":
                if rec["scale"] != "percent":
                    raise BaselineInputError(f"{_display(path)} row {i}: scale {rec['scale']!r}, expected 'percent'")
                parse_decimal(rec["value"], f"{_display(path)} row {i} value")
            rows.append(rec)
    return rows


def source_family(pub: Mapping[str, str]) -> str:
    st, tool = pub.get("source_type", ""), pub.get("eval_tool", "")
    if st == "leaderboard" and tool == "VLMEvalKit":
        return VLMEVALKIT
    if tool == "lmms-eval":
        return LMMS_EVAL
    if tool.startswith("LLaVA official"):
        return LLAVA_OFFICIAL
    if pub.get("model") == "internvl" and st in ("tech_report", "model_card") and tool.startswith("VLMEvalKit"):
        return INTERNVL3_REPORT
    return UNKNOWN


def match_definition(pub: Mapping[str, str]) -> str:
    """per_split for a split row; for 'average' rows: pooled (lmms-eval, VLMEvalKit), mean_of_splits (InternVL3
    report 'POPE (avg)', LLaVA-1.5 combined value); unmatched otherwise."""
    split = pub.get("split", "")
    if split in POPE_SPLITS:
        return PER_SPLIT
    if split != AVERAGE:
        return UNMATCHED
    return {VLMEVALKIT: POOLED, LMMS_EVAL: POOLED, LLAVA_OFFICIAL: MEAN_OF_SPLITS,
            INTERNVL3_REPORT: MEAN_OF_SPLITS}.get(source_family(pub), UNMATCHED)


def definition_text(definition: str, metric: str, split: str, family: str) -> str:
    m = "F1" if metric == "f1" else metric
    if definition == PER_SPLIT:
        return f"per-split {m}: our '{split}' split vs the published '{split}' value"
    if definition == MEAN_OF_SPLITS:
        text = (f"mean of our 3 per-split {m} values (adversarial, popular, random), computed by this script from "
                "analyze_rq1's per-split rows")
        if family == INTERNVL3_REPORT:
            return text + "; InternVL3 'POPE (avg)' = mean of the 3 split F1s (InternVL2.5 report definition)"
        if family == LLAVA_OFFICIAL:
            return text + "; the LLaVA-1.5 combined value is undefined in its sources, presumed the 3-split mean"
        return text
    if definition == POOLED:
        text = f"{m} pooled over all questions of the 3 splits (one confusion matrix; analyze_rq1 'pooled' row)"
        if family == VLMEVALKIT:
            return text + ("; VLMEvalKit POPE_rating pools ~9k questions (the leaderboard text says 'average F1 "
                           "across the three types')")
        if family == LMMS_EVAL:
            return text + "; lmms-eval pools its 9,000 questions into one confusion matrix"
        return text
    return DEFINITION_LEGEND[UNMATCHED]


# --------------------------------------------------------------------------- our analyze_rq1 outputs

@dataclass
class OurBaseline:
    """One model x manifest: analyze_rq1's pope_baseline rows (strings, keyed by split / 'pooled') or pending."""
    model: str
    manifest: str
    status: str
    checkpoint: str
    scopes: dict[str, dict[str, str]] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    sha256: dict[str, str] = field(default_factory=dict)
    manifest_sha256: str | None = None
    frozen_manifest_sha256: str | None = None
    notes: list[str] = field(default_factory=list)
    # summary 'pope_mean_of_splits' records keyed by metric; None when the summary predates that block
    mean_of_splits: dict[str, dict[str, Any]] | None = None
    source: str = "analyze_rq1"  # ANALYZE_RQ1_SOURCE | ROWS_SOURCE (baseline_from_rows)


def baseline_paths(results_root: Path, model: str, manifest: str) -> dict[str, Path]:
    d = results_root / model / "rq1"
    return {"pope_baseline": d / f"pope_baseline_{manifest}.csv", "summary": d / f"summary_{manifest}.json"}


def read_baseline_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in BASELINE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise BaselineInputError(f"{_display(path)} lacks column(s) {missing} (expected analyze_rq1 output)")
        scopes: dict[str, dict[str, str]] = {}
        for r in reader:
            rec = {k: (v or "").strip() for k, v in r.items() if k is not None}
            if rec["split"] in scopes:
                raise BaselineInputError(f"{_display(path)} repeats split {rec['split']!r}")
            scopes[rec["split"]] = rec
    return scopes


def parse_mean_of_splits(summary: Mapping[str, Any], where: str) -> dict[str, dict[str, Any]] | None:
    """The summary's 'pope_mean_of_splits' records keyed by metric; None when absent (older summary)."""
    block = summary.get(MEAN_BLOCK)
    if block is None:
        return None
    need = ("metric", "estimate", "ci_lo", "ci_hi", "n_boot", "n_item_keys", "resampling",
            *[f"n_{s}" for s in POPE_SPLITS])
    if not isinstance(block, list) or not all(isinstance(r, dict) for r in block):
        raise BaselineInputError(f"{where}: '{MEAN_BLOCK}' is not a list of records")
    out: dict[str, dict[str, Any]] = {}
    for r in block:
        missing = [k for k in need if k not in r]
        if missing:
            raise BaselineInputError(f"{where}: a '{MEAN_BLOCK}' record lacks {missing}")
        if r["metric"] in out:
            raise BaselineInputError(f"{where}: '{MEAN_BLOCK}' repeats metric {r['metric']!r}")
        out[str(r["metric"])] = r
    return out


def load_our_baseline(results_root: Path, model: str, manifest: str,
                      manifests_dir: Path | None = None) -> OurBaseline:
    """Read analyze_rq1's pope_baseline CSV + summary JSON; status pending when either file is missing."""
    paths = baseline_paths(results_root, model, manifest)
    base = OurBaseline(model=model, manifest=manifest, status=PENDING, checkpoint=OUR_CHECKPOINTS.get(model, ""),
                       files={k: _display(p) for k, p in paths.items()})
    missing = [_display(p) for p in paths.values() if not p.exists()]
    if missing:
        base.notes.append("pending: no analyze_rq1 output (" + ", ".join(missing) + " not found)")
        return base
    scopes = read_baseline_csv(paths["pope_baseline"])
    try:
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise BaselineInputError(f"{_display(paths['summary'])} is not valid JSON: {e}") from e
    if not isinstance(summary, dict):
        raise BaselineInputError(f"{_display(paths['summary'])} is not a JSON object")
    if not scopes:
        raise BaselineInputError(f"{_display(paths['pope_baseline'])} has no rows")
    csv_models = sorted({r["model"] for r in scopes.values()})
    csv_manifests = sorted({r["manifest"] for r in scopes.values()})
    if csv_manifests != [manifest] or summary.get("manifest_name") != manifest:
        raise BaselineInputError(f"{_display(paths['pope_baseline'])} / summary are for manifest(s) "
                                 f"{csv_manifests} / {summary.get('manifest_name')!r}, expected {manifest!r}")
    if len(csv_models) != 1 or summary.get("model") != csv_models[0]:
        raise BaselineInputError(f"{_display(paths['pope_baseline'])} model(s) {csv_models} do not match the "
                                 f"summary's {summary.get('model')!r}")
    base.scopes = scopes
    base.mean_of_splits = parse_mean_of_splits(summary, _display(paths["summary"]))
    base.checkpoint = csv_models[0]
    base.sha256 = {k: sha256_file(p) for k, p in paths.items()}
    if base.checkpoint != OUR_CHECKPOINTS.get(model):
        base.notes.append(f"rows are for checkpoint {base.checkpoint!r}, expected {OUR_CHECKPOINTS.get(model)!r}")
    reasons = []
    if any(r["partial"] == "True" for r in scopes.values()) or summary.get("partial"):
        reasons.append("analyze_rq1 output flagged partial")
    if summary.get("limit") is not None:
        reasons.append(f"analyze_rq1 ran with --limit {summary.get('limit')}")
    base.status = PARTIAL if reasons else OK
    base.notes.extend(reasons)
    man = summary.get("manifest") if isinstance(summary.get("manifest"), dict) else {}
    base.manifest_sha256 = man.get("sha256")
    frozen = (manifests_dir or PROJECT_ROOT / "manifests") / f"{manifest}.csv"
    if frozen.exists():
        base.frozen_manifest_sha256 = sha256_file(frozen)
        if base.manifest_sha256 != base.frozen_manifest_sha256:
            base.notes.append(f"summary manifest sha256 differs from {_display(frozen)}")
    return base


ANALYZE_RQ1_SOURCE, ROWS_SOURCE = "analyze_rq1", "greedy rows"
DEFAULT_ROWS_MANIFEST = "pope_full_9000"
ROWS_NOTE = ("values computed by this script from the greedy rows {rows} (condition {condition}) on {manifest} with "
             "analyze_rq1's functions (vlmhall.rq1.prepare, pope_baseline, pope_mean_of_splits; n_boot={n_boot}, "
             "seed={seed}); 'analyze_rq1' in the CI labels names those functions")


def _csv_records(df: pd.DataFrame) -> list[dict[str, str]]:
    """The rows as analyze_rq1 writes them (to_csv) and read_baseline_csv reads them back (stripped strings)."""
    text = df.to_csv(index=False, lineterminator="\n")
    return [{k: (v or "").strip() for k, v in r.items() if k is not None} for r in csv.DictReader(io.StringIO(text))]


def baseline_from_rows(model: str, rows_path: Path, manifest_path: Path, *, condition: str = rq1.ORIGINAL,
                       n_boot: int = N_BOOT, seed: int = 0, limit: int | None = None,
                       manifests_dir: Path | None = None) -> OurBaseline:
    """One model's OurBaseline from a POPE rows file: the condition's rows on the manifest (its first `limit`
    questions), scored with analyze_rq1's functions, so the cells equal what analyze_rq1 would write for them.
    pending when the rows file or the condition's rows are missing; partial when the rows cover only part of the
    manifest or `limit` is set. Raises BaselineInputError on malformed rows (e.g. gt differs from the manifest)."""
    rows_path, manifest_path = Path(rows_path), Path(manifest_path)
    manifest = manifest_path.stem
    base = OurBaseline(model=model, manifest=manifest, status=PENDING, checkpoint=OUR_CHECKPOINTS.get(model, ""),
                       files={"rows": _display(rows_path), "manifest": _display(manifest_path)}, source=ROWS_SOURCE)
    if not rows_path.is_file():
        base.notes.append(f"pending: greedy rows {_display(rows_path)} not found")
        return base
    if not manifest_path.is_file():
        raise BaselineInputError(f"manifest {_display(manifest_path)} not found")
    rows = read_results(rows_path)
    if "condition" not in rows.columns:
        raise BaselineInputError(f"{_display(rows_path)} has no condition column")
    if condition != rq1.ORIGINAL:  # prepare scores the condition named original
        rows = rows[rows["condition"] == condition].assign(condition=rq1.ORIGINAL)
    try:
        data = rq1.prepare(rows, load_manifest(manifest_path), conditions=[rq1.ORIGINAL], allow_partial=True,
                           limit=limit)
    except rq1.MissingDataError as e:
        base.notes.append(f"pending: {_display(rows_path)} condition {condition!r}: {e}")
        return base
    except ValueError as e:
        raise BaselineInputError(f"{_display(rows_path)}: {e}") from e
    allow_small = limit is not None
    pb = rq1.pope_baseline(data.base, n_boot=n_boot, seed=seed, allow_small=allow_small)
    pm = rq1.pope_mean_of_splits(data.base, n_boot=n_boot, seed=seed, allow_small=allow_small)
    pb = pb.assign(model=data.model, manifest=manifest, partial=data.partial)
    base.scopes = {r["split"]: r for r in _csv_records(pb)}
    where = f"{_display(rows_path)} (pope_mean_of_splits)"
    base.mean_of_splits = parse_mean_of_splits(
        {MEAN_BLOCK: json.loads(json.dumps(rq1.json_clean(pm.to_dict(orient="records"))))}, where)
    base.checkpoint = data.model
    base.sha256 = {"rows": sha256_file(rows_path), "manifest": sha256_file(manifest_path)}
    base.notes.append(ROWS_NOTE.format(rows=_display(rows_path), condition=condition, manifest=manifest,
                                       n_boot=n_boot, seed=seed))
    if base.checkpoint != OUR_CHECKPOINTS.get(model):
        base.notes.append(f"rows are for checkpoint {base.checkpoint!r}, expected {OUR_CHECKPOINTS.get(model)!r}")
    cov = data.coverage
    reasons = []
    if data.partial:
        reasons.append(f"greedy rows cover {cov['n_keys_analysed']} of {cov['n_expected_keys']} {manifest} "
                       "questions")
    if limit is not None:
        reasons.append(f"first {limit} manifest questions only (--limit)")
    base.status = PARTIAL if reasons else OK
    base.notes.extend(reasons)
    base.manifest_sha256 = base.sha256["manifest"]
    frozen = (manifests_dir or PROJECT_ROOT / "manifests") / f"{manifest}.csv"
    if frozen.exists():
        base.frozen_manifest_sha256 = sha256_file(frozen)
        if base.manifest_sha256 != base.frozen_manifest_sha256:
            base.notes.append(f"manifest {_display(manifest_path)} differs from {_display(frozen)}")
    return base


@dataclass(frozen=True)
class OurValue:
    """Our value, CI bounds (percent strings) and n for one published row; problem says why value is None."""
    value: str | None = None
    ci_lo: str | None = None
    ci_hi: str | None = None
    ci_method: str = ""
    n: int | None = None
    problem: str = ""


MEAN_CI_FALLBACK = ("fallback, approximate: mean of the 3 per-split 95% CI bounds (exact if the split estimates were "
                    "perfectly correlated, otherwise at least as wide as a joint bootstrap); {reason}")
MEAN_CI_METHOD = MEAN_CI_FALLBACK.format(reason=f"this analyze_rq1 summary predates its '{MEAN_BLOCK}' joint CI")
JOINT_CI_METHOD = ("analyze_rq1 summary '" + MEAN_BLOCK + "': joint cluster bootstrap {resampling} (95% percentile, "
                   "n_boot={n_boot}): each replicate resamples the union of item_keys (n_item_keys={n_item_keys}) "
                   "with replacement, every drawn key bringing its rows in every split; metric per split, averaged "
                   "over the 3; n per split {n_per_split}")


def _json_number(v: Any, what: str) -> str | None:
    """A summary JSON number as written (repr of the parsed float); None for null (undefined)."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise BaselineInputError(f"{what}: {v!r} is not a finite number")
    return repr(v)


def _joint_ci(rec: Mapping[str, Any], metric: str, mean: str,
              scopes: Mapping[str, Mapping[str, str]]) -> tuple[str | None, str | None, str]:
    """(ci_lo %, ci_hi %, method) from a 'pope_mean_of_splits' record, checked against the per-split rows."""
    what = f"summary '{MEAN_BLOCK}' {metric}"
    est = _json_number(rec.get("estimate"), f"{what} estimate")
    if est is None or abs(float(est) - float(mean)) > 1e-12:
        raise BaselineInputError(f"{what} estimate {est} != {mean}, the mean of the per-split rows")
    for s in POPE_SPLITS:
        if _int_or_none(str(rec.get(f"n_{s}"))) != _int_or_none(scopes[s].get("n")):
            raise BaselineInputError(f"{what}: n_{s} {rec.get(f'n_{s}')!r} != the '{s}' row's n "
                                     f"{scopes[s].get('n')!r}")
    lo, hi = (_json_number(rec.get(k), f"{what} {k}") for k in ("ci_lo", "ci_hi"))
    n_per_split = ", ".join(f"{s} {rec[f'n_{s}']}" for s in POPE_SPLITS)
    method = JOINT_CI_METHOD.format(resampling=rec.get("resampling"), n_boot=rec.get("n_boot"),
                                    n_item_keys=rec.get("n_item_keys"), n_per_split=n_per_split)
    return to_percent(lo), to_percent(hi), method


def _int_or_none(v: str | None) -> int | None:
    try:
        return int(float(v)) if v not in (None, "") else None
    except ValueError:
        return None


def _direct(row: Mapping[str, str], metric: str, method: str) -> OurValue:
    v = _cell(row, metric)
    if v is None:
        return OurValue(problem=f"analyze_rq1 wrote no {metric} for '{row.get('split')}' (undefined)")
    return OurValue(to_percent(v), to_percent(_cell(row, f"{metric}_ci_lo")), to_percent(_cell(row, f"{metric}_ci_hi")),
                    method, _int_or_none(row.get("n")))


def our_value(scopes: Mapping[str, Mapping[str, str]], metric: str, definition: str, split: str,
              mean_of_splits: Mapping[str, Mapping[str, Any]] | None = None) -> OurValue:
    """Our value under `definition` from analyze_rq1's pope_baseline rows (keyed by split and 'pooled').

    mean_of_splits: the summary's 'pope_mean_of_splits' records by metric (joint CI); None -> labelled fallback.
    """
    if definition == PER_SPLIT:
        r = scopes.get(split)
        if r is None:
            return OurValue(problem=f"analyze_rq1 output has no '{split}' row")
        return _direct(r, metric, f"analyze_rq1 '{split}' row: 95% percentile bootstrap, questions resampled iid "
                                  f"(n_boot={r.get('n_boot')})")
    if definition == POOLED:
        absent = [s for s in POPE_SPLITS if s not in scopes]
        if absent:
            return OurValue(problem=f"analyze_rq1 output lacks split(s) {absent}, so its pooled row does not cover "
                                    "the 3 splits")
        r = scopes.get(POOLED_SCOPE)
        if r is None:
            return OurValue(problem="analyze_rq1 output has no 'pooled' row")
        return _direct(r, metric, f"analyze_rq1 'pooled' row: 95% percentile bootstrap over item_key clusters "
                                  f"(n_boot={r.get('n_boot')})")
    if definition == MEAN_OF_SPLITS:
        absent = [s for s in POPE_SPLITS if s not in scopes]
        if absent:
            return OurValue(problem=f"analyze_rq1 output lacks split(s) {absent} for the mean of splits")
        rows = [scopes[s] for s in POPE_SPLITS]
        values = [v for v in (_cell(r, metric) for r in rows) if v is not None]
        if len(values) != len(rows):
            return OurValue(problem=f"analyze_rq1 wrote no {metric} for some split (undefined)")
        mean = mean_fraction(values)
        ns = [n for n in (_int_or_none(r.get("n")) for r in rows) if n is not None]
        n_total = sum(ns) if len(ns) == len(rows) else None
        rec = None if mean_of_splits is None else mean_of_splits.get(metric)
        if rec is not None:
            lo, hi, method = _joint_ci(rec, metric, mean, scopes)
            return OurValue(to_percent(mean), lo, hi, method, n_total)
        bounds: list[str | None] = []
        for col in (f"{metric}_ci_lo", f"{metric}_ci_hi"):
            b = [v for v in (_cell(r, col) for r in rows) if v is not None]
            bounds.append(to_percent(mean_fraction(b)) if len(b) == len(rows) else None)
        method = MEAN_CI_METHOD if mean_of_splits is None else MEAN_CI_FALLBACK.format(
            reason=f"the summary's '{MEAN_BLOCK}' block has no {metric} record")
        return OurValue(to_percent(mean), bounds[0], bounds[1], method, n_total)
    return OurValue(problem="no matched definition for this published row; not compared")


# --------------------------------------------------------------------------- protocol differences

def our_questions(base: OurBaseline) -> str:
    if base.status == PENDING or not base.scopes:
        return f"ours {base.manifest} (pending)"
    parts = [f"{s} {base.scopes[s].get('n', '?')}" for s in POPE_SPLITS if s in base.scopes]
    if POOLED_SCOPE in base.scopes:
        parts.append(f"pooled {base.scopes[POOLED_SCOPE].get('n', '?')}")
    return f"ours {base.manifest}: " + ", ".join(parts)


def protocol_differences(model: str, pub: Mapping[str, str], base: OurBaseline) -> str:
    """Protocol differences between our run and the published row's source (from external/README.md)."""
    family = source_family(pub)
    if family == UNKNOWN:
        return ("source not classified by scripts/baseline_table.py; see this row's protocol_notes in "
                "external/published_pope.csv and external/README.md 'Protocol differences'")
    image = PROTOCOL_IMAGE.get((model, family),
                               f"image: ours a {CANVAS.get(model, '?')} letterbox; theirs not documented in "
                               "external/README.md")
    prompt = PROTOCOL_PROMPT[family].format(system=" plus the LLaVA system prompt" if model == "llava" else "")
    theirs, ours = pub.get("checkpoint", ""), OUR_CHECKPOINTS.get(model, base.checkpoint)
    checkpoint = (f"checkpoint: same id ({ours})" if theirs == ours else
                  f"checkpoint: theirs {theirs}, ours {ours}" + PROTOCOL_CHECKPOINT_EXTRA.get(model, ""))
    parts = [image, prompt, PROTOCOL_ANSWER[family], f"{PROTOCOL_QUESTIONS[family]}; {our_questions(base)}",
             checkpoint]
    return "; ".join(parts) + f" ({README_REF})"


# --------------------------------------------------------------------------- table

def build_rows(published: Sequence[Mapping[str, str]], bases: Sequence[OurBaseline]) -> list[dict[str, Any]]:
    """One output row per (model, manifest) x found accuracy / F1 published row of that model."""
    out: list[dict[str, Any]] = []
    for base in bases:
        pubs = [p for p in published if p.get("model") == base.model and p.get("status") == "found"
                and p.get("metric") in COMPARED_METRICS]
        for pub in pubs:
            definition = match_definition(pub)
            family = source_family(pub)
            notes = list(base.notes)
            if base.status == PENDING:
                ours, status = OurValue(), PENDING
            elif definition == UNMATCHED:
                ours = OurValue(problem="no matched definition for this published row; not compared")
                status = NOT_MATCHED
            else:
                ours = our_value(base.scopes, pub["metric"], definition, pub["split"], base.mean_of_splits)
                status = INCOMPLETE if ours.value is None else base.status
            if ours.problem:
                notes.append(ours.problem)
            out.append({
                "model": base.model, "our_checkpoint": base.checkpoint, "our_manifest": base.manifest,
                "status": status, "metric": pub["metric"], "published_split": pub["split"],
                "definition": definition, "definition_text": definition_text(definition, pub["metric"], pub["split"],
                                                                             family),
                "our_value_pct": ours.value or "", "our_ci_lo_pct": ours.ci_lo or "", "our_ci_hi_pct": ours.ci_hi or "",
                "our_ci_method": ours.ci_method, "our_n": "" if ours.n is None else ours.n,
                "published_value": pub["value"],
                **compare(ours.value, ours.ci_lo, ours.ci_hi, pub["value"]),
                "protocol_differences": protocol_differences(base.model, pub, base),
                "published_row": pub.get("row", ""), "published_checkpoint": pub.get("checkpoint", ""),
                "published_source_type": pub.get("source_type", ""),
                "published_source_title": pub.get("source_title", ""),
                "published_eval_tool": pub.get("eval_tool", ""), "published_location": pub.get("location", ""),
                "published_url": pub.get("url", ""),
                "our_source_files": "; ".join(base.files.values()), "notes": "; ".join(notes),
            })
    return out


def count_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    compared = [r for r in rows if r["gap_pts"] != ""]
    return {"rows": len(rows), "compared": len(compared),
            "compared_ok": sum(r["status"] == OK for r in compared),
            "compared_partial": sum(r["status"] == PARTIAL for r in compared),
            "abs_gap_le_3": sum(r["abs_gap_le_3pts"] == "True" for r in compared),
            "abs_gap_gt_3": sum(r["abs_gap_le_3pts"] == "False" for r in compared),
            **{s: sum(r["status"] == s for r in rows) for s in (PENDING, INCOMPLETE, NOT_MATCHED)}}


# --------------------------------------------------------------------------- markdown

def fmt1(value: str | None, signed: bool = False) -> str:
    """Display only: 1 decimal, round half to even ('' stays '')."""
    if value is None or value == "":
        return ""
    q = Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN)
    if q == 0:
        q = abs(q)
    return ("+" if signed and q > 0 else "") + format(q, "f")


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _ours_cell(r: Mapping[str, Any]) -> str:
    if r["our_value_pct"] == "":
        return r["status"]
    ci = (f" [{fmt1(r['our_ci_lo_pct'])}, {fmt1(r['our_ci_hi_pct'])}]"
          if r["our_ci_lo_pct"] != "" and r["our_ci_hi_pct"] != "" else " [CI n/a]")
    return fmt1(r["our_value_pct"]) + ci + (" (partial)" if r["status"] == PARTIAL else "")


def render_markdown(rows: Sequence[Mapping[str, Any]], bases: Sequence[OurBaseline],
                    published: Sequence[Mapping[str, str]], info: Mapping[str, Any]) -> str:
    counts = count_rows(rows)
    lines = [
        "# H9: our POPE accuracy and F1 vs published numbers",
        "",
        f"Written by `{info.get('script', SCRIPT)}` at {info['written_at']} (UTC). Command: `{info['command']}`.",
        f"Published values: `{info['published']}` (sha256 {info['published_sha256'][:12]}). They are external "
        "numbers copied from their sources, not project results; cite the source row (S<n> below) when quoting one.",
        f"Protocol differences: `{info['readme']}`.",
        "",
        "**Formatting.** Our values are percent (analyze_rq1 fraction x 100). In this file they are formatted to "
        "1 decimal (round half to even) for display only. `pope_vs_published.csv` holds the unrounded values, and "
        "the gap and both flags are computed from those. Published values are shown as printed in their sources. "
        "Gap = ours - published, in percentage points.",
        "",
        "**Definitions** (the CSV states the full definition on every row):",
        *[f"- `{k}`: {v}" for k, v in DEFINITION_LEGEND.items()],
        "",
        "**Status:**",
        *[f"- `{k}`: {v}" for k, v in STATUS_LEGEND.items()],
        "",
        f"**Counts.** {counts['rows']} rows; {counts['compared']} compared ({counts['compared_ok']} ok, "
        f"{counts['compared_partial']} partial); |gap| <= 3: {counts['abs_gap_le_3']}; |gap| > 3: "
        f"{counts['abs_gap_gt_3']}; pending: {counts[PENDING]}; incomplete: {counts[INCOMPLETE]}; unmatched: "
        f"{counts[NOT_MATCHED]}.",
    ]
    if info.get("limit") is not None:
        lines += ["", f"**Dry run:** `--limit {info['limit']}` (first {info['limit']} model(s) only)."]
    pub_by_row = {p.get("row"): p for p in published}
    for model in dict.fromkeys(b.model for b in bases):
        lines += ["", f"## {model} (ours: {OUR_CHECKPOINTS.get(model, '?')})"]
        for base in (b for b in bases if b.model == model):
            sec = [r for r in rows if r["model"] == model and r["our_manifest"] == base.manifest]
            lines += ["", f"### {base.manifest}: {base.status}", ""]
            if base.notes:
                lines += [f"- {_md(n)}" for n in base.notes] + [""]
            if not sec:
                lines += ["No published accuracy / F1 value with a number for this model.", ""]
                continue
            protocols = list(dict.fromkeys(r["protocol_differences"] for r in sec))
            lines += ["| # | metric | split | definition | ours, % [95% CI] | n | published [source] | gap, pts | "
                      "abs gap <= 3 | published in our CI | protocol |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for i, r in enumerate(sec, start=1):
                p_id = f"P{protocols.index(r['protocol_differences']) + 1}"
                lines.append(f"| {i} | {r['metric']} | {r['published_split']} | {r['definition']} | "
                             f"{_md(_ours_cell(r))} | {r['our_n']} | {r['published_value']} [S{r['published_row']}] | "
                             f"{fmt1(r['gap_pts'], signed=True)} | {r['abs_gap_le_3pts']} | "
                             f"{r['published_in_our_ci']} | {p_id} |")
            big = [(i, r) for i, r in enumerate(sec, start=1) if r["abs_gap_le_3pts"] == "False"]
            if big:
                lines += ["", "Gaps over 3 points (explain each in the results registry, docs/pipeline/RESULTS.md):"]
                for i, r in big:
                    p_id = f"P{protocols.index(r['protocol_differences']) + 1}"
                    lines.append(f"- row {i} ({r['metric']}, {r['published_split']}, {r['definition']}): gap "
                                 f"{fmt1(r['gap_pts'], signed=True)} pts; protocol differences {p_id} apply.")
            other = [(i, r) for i, r in enumerate(sec, start=1) if r["notes"] and r["status"] in (INCOMPLETE,
                                                                                                 NOT_MATCHED)]
            if other:
                lines += ["", "Not compared:"] + [f"- row {i}: {_md(r['notes'])}" for i, r in other]
            lines += ["", "Protocol differences:"]
            for k, text in enumerate(protocols, start=1):
                fam = {FAMILY_LABEL[source_family(pub_by_row.get(r['published_row'], {}))] for r in sec
                       if r["protocol_differences"] == text}
                lines.append(f"- P{k} ({', '.join(sorted(fam))}): {_md(text)}")
            lines += ["", "Sources (external/published_pope.csv data row):"]
            for row_id in dict.fromkeys(r["published_row"] for r in sec):
                p = pub_by_row.get(row_id, {})
                lines.append(f"- S{row_id}: {_md(p.get('source_title', ''))}; {_md(p.get('location', ''))}; "
                             f"{p.get('url', '')}")
    models = {b.model for b in bases}
    missing = [p for p in published if p.get("model") in models and p.get("status") != "found"]
    skipped = [p for p in published if p.get("model") in models and p.get("status") == "found"
               and p.get("metric") not in COMPARED_METRICS]
    lines += ["", "## Published values not found (external/published_pope.csv)", ""]
    lines += [f"- S{p['row']}: {p['model']}, {p['split']}, {p['metric']}: {_md(p['source_title'])}"
              for p in missing] or ["- none"]
    lines += ["", f"Published rows with a value for metrics other than accuracy / F1 (not compared; H9 covers "
                  f"accuracy and F1): {len(skipped)}."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def parse_assignments(specs: Sequence[str], flag: str) -> dict[str, Path]:
    """MODEL=PATH values -> {model: path} (order kept; a model may appear once)."""
    out: dict[str, Path] = {}
    for s in specs:
        model, sep, path = s.partition("=")
        model, path = model.strip(), path.strip()
        if not sep or not model or not path:
            raise ValueError(f"{flag} wants MODEL=PATH, got {s!r}")
        if model in out:
            raise ValueError(f"{flag} given twice for model {model!r}")
        out[model] = Path(path)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="results/baselines", help="output directory")
    p.add_argument("--limit", type=int, default=None, help="only the first K models (qwen, internvl, llava order)")
    p.add_argument("--results", default="results", help="results root holding <model>/rq1/ analyze_rq1 outputs")
    p.add_argument("--published", default="external/published_pope.csv", help="published values CSV")
    p.add_argument("--readme", default="external/README.md", help="protocol notes source (hashed into the meta)")
    p.add_argument("--greedy-rows", action="append", default=[], metavar="MODEL=ROWS",
                   help="take MODEL's values from these POPE rows instead of its analyze_rq1 outputs (repeatable)")
    p.add_argument("--greedy-manifest", action="append", default=[], metavar="MODEL=MANIFEST",
                   help=f"manifest of MODEL's --greedy-rows (default manifests/{DEFAULT_ROWS_MANIFEST}.csv)")
    p.add_argument("--greedy-condition", default=rq1.ORIGINAL, help="condition of the --greedy-rows")
    p.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap replicates for --greedy-rows")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed for --greedy-rows")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.n_boot < MIN_N_BOOT:
        p.error(f"--n-boot below {MIN_N_BOOT} is not allowed (SPEC H7)")
    try:
        args.greedy_rows_by_model = parse_assignments(args.greedy_rows, "--greedy-rows")
        args.greedy_manifest_by_model = parse_assignments(args.greedy_manifest, "--greedy-manifest")
    except ValueError as e:
        p.error(str(e))
    unknown = sorted(set(args.greedy_rows_by_model) - set(MODELS))
    if unknown:
        p.error(f"--greedy-rows for unknown model(s) {unknown}; choose from {list(MODELS)}")
    stray = sorted(set(args.greedy_manifest_by_model) - set(args.greedy_rows_by_model))
    if stray:
        p.error(f"--greedy-manifest for model(s) {stray} without --greedy-rows")
    return args


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def output_paths(out_dir: Path) -> dict[str, Path]:
    return {k: out_dir / f"{OUTPUT_STEM}{ext}" for k, ext in
            (("csv", ".csv"), ("md", ".md"), ("meta", ".meta.json"), ("log", ".log"))}


def _write_atomic(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rows_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def baseline_meta(b: OurBaseline) -> dict[str, Any]:
    """One model x manifest's entry in the meta's inputs.our_baselines."""
    rec: dict[str, Any] = {"model": b.model, "manifest": b.manifest, "status": b.status, "checkpoint": b.checkpoint,
                           "files": b.files, "sha256": b.sha256 or None, "notes": b.notes}
    if b.status == PENDING:
        rec["mean_of_splits_ci"] = None
    elif b.mean_of_splits is None:
        rec["mean_of_splits_ci"] = "fallback: mean of the per-split CI bounds"
    elif b.source == ROWS_SOURCE:
        rec["mean_of_splits_ci"] = "joint bootstrap (vlmhall.rq1.pope_mean_of_splits on the greedy rows)"
    else:
        rec["mean_of_splits_ci"] = f"joint bootstrap (summary '{MEAN_BLOCK}')"
    if b.source != ANALYZE_RQ1_SOURCE:
        rec["source"] = b.source
    return rec


def write_outputs(paths: Mapping[str, Path], published: Sequence[Mapping[str, str]], bases: Sequence[OurBaseline],
                  rows: Sequence[Mapping[str, Any]], *, published_path: Path, readme_path: Path, cmd: Sequence[str],
                  started: str, git: Mapping[str, Any], limit: int | None, models: Sequence[str],
                  extra_meta: Mapping[str, Any] | None = None, script: str = SCRIPT) -> dict[str, int]:
    """Log the rows, then write paths["csv"], paths["md"] and paths["meta"] (the meta's outputs list every path
    given; `script` names the writer in the .md and the meta, extra_meta adds keys). Returns count_rows(rows)."""
    for b in bases:
        log.info("%s %s: %s%s", b.model, b.manifest, b.status, f" ({'; '.join(b.notes)})" if b.notes else "")
    for r in rows:
        log.info("%s %s %s %s %s: ours=%s published=%s gap=%s |gap|<=3=%s in_ci=%s [%s]", r["model"],
                 r["our_manifest"], r["metric"], r["published_split"], r["definition"], r["our_value_pct"] or "-",
                 r["published_value"], r["gap_pts"] or "-", r["abs_gap_le_3pts"] or "-",
                 r["published_in_our_ci"] or "-", r["status"])
    written_at = utc_now()
    info = {"written_at": written_at, "command": shlex.join(cmd), "published": _display(published_path),
            "published_sha256": sha256_file(published_path), "readme": _display(readme_path), "limit": limit,
            "script": script}
    _write_atomic(rows_to_csv(rows), paths["csv"])
    _write_atomic(render_markdown(rows, bases, published, info), paths["md"])
    counts = count_rows(rows)
    meta = {
        "script": script,
        "device": "cpu (analysis only; no model loaded)",
        "dtype": None,
        "limit": limit,
        "models": list(models),
        "inputs": {
            "published": {"path": _display(published_path), "sha256": info["published_sha256"]},
            "readme": {"path": _display(readme_path),
                       "sha256": sha256_file(readme_path) if readme_path.exists() else None},
            "our_baselines": [baseline_meta(b) for b in bases],
        },
        "manifests": {f"{b.model}/{b.manifest}": {"name": b.manifest, "sha256_in_summary": b.manifest_sha256,
                                                  "sha256_frozen_file": b.frozen_manifest_sha256,
                                                  "match": (None if b.manifest_sha256 is None
                                                            or b.frozen_manifest_sha256 is None
                                                            else b.manifest_sha256 == b.frozen_manifest_sha256)}
                      for b in bases},
        "tolerance_pts": str(TOLERANCE_PTS),
        "compared_metrics": list(COMPARED_METRICS),
        "definitions": DEFINITION_LEGEND,
        "status_legend": STATUS_LEGEND,
        "counts": counts,
        "outputs": {k: _display(p) for k, p in paths.items()},
        **dict(extra_meta or {}),
    }
    write_meta(paths["meta"], meta, device="cpu", env=env_info("cpu"), argv=list(cmd), started_at=started, git=git)
    log.info("counts: %s", counts)
    log.info("wrote %s", ", ".join(_display(p) for k, p in paths.items() if k != "log"))
    return counts


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()  # at start, not when the meta is written
    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(out_dir)
    logger = setup_logging(paths["log"])
    try:
        log.info("command: %s", shlex.join(cmd))
        published_path, readme_path, results_root = (_resolve(args.published), _resolve(args.readme),
                                                     _resolve(args.results))
        if not published_path.exists():
            log.error("published values %s not found", _display(published_path))
            return 1
        if not readme_path.exists():
            log.warning("protocol notes %s not found; its sha256 is not recorded", _display(readme_path))
        models = MODELS[: args.limit] if args.limit is not None else MODELS
        greedy = getattr(args, "greedy_rows_by_model", {})
        manifests = getattr(args, "greedy_manifest_by_model", {})
        default_manifest = Path("manifests") / f"{DEFAULT_ROWS_MANIFEST}.csv"
        try:
            published = load_published(published_path)
            bases = []
            for m in models:
                if m in greedy:
                    mpath = _resolve(manifests.get(m, default_manifest))
                    bases.append(baseline_from_rows(m, _resolve(greedy[m]), mpath, condition=args.greedy_condition,
                                                    n_boot=args.n_boot, seed=args.seed))
                else:
                    bases += [load_our_baseline(results_root, m, man) for man in EXPECTED_MANIFESTS[m]]
            rows = build_rows(published, bases)
        except BaselineInputError as e:
            log.error("%s", e)
            return 1
        write_outputs(paths, published, bases, rows, published_path=published_path, readme_path=readme_path,
                      cmd=cmd, started=started, git=git, limit=args.limit, models=models)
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
