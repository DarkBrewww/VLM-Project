"""RQ2 analysis (SPEC R2.1-R2.5; S3; H7): per-layer knockout drop and attention mass with CIs, split by outcome; the
image-access band per model and its consistency across model families.

For each model in --models, reads its RQ2 rows (scripts/run_rq2.py; default results/<model>/rq2/rows.csv), selects
the manifest's keys (joined on (split, question_id); item_key from the manifest) and groups each question by the
model's own rq2_unmasked outcome (TP / FP / TN / FN; correct = TP + TN, incorrect = FP + FN), cross-checked against
its RQ1 original-condition rows (default results/<model>/rq1/rows.csv, skipped if missing) and the manifest's
outcome_<model> column (pope_rq2_300). Statistics: vlmhall.rq2 (95% percentile bootstrap, whole item_key clusters).

Sign convention: delta_logp_gt = log p_2way(gt | image keys masked at layer l) - log p_2way(gt | unmasked);
drop = -mean(delta_logp_gt), positive when masking hurts the gt answer.

Outputs, per model in <out>/<model>/rq2/ (default <out> = results):
- rq2_knockout_by_layer.csv: per layer x group (all, TP, FP, TN, FN, correct, incorrect): mean delta and drop with
  95% CIs, n, n_clusters, n_fp, relative depth.
- rq2_attention_by_layer.csv: per layer x group: mean attention mass from the answer position to the image tokens
  with 95% CI, n, n_clusters, n_fp.
- rq2_contrasts_by_layer.csv: per layer, drop and attention mass: FP vs TP (primary), correct vs incorrect;
  diff = mean_a - mean_b, unpaired 95% CI, n_a, n_b, n_fp.
- rq2_band.csv: per layer of the all-question curve, the R2.3 flags (CI excludes 0, >= 10% of the max drop, in band).
- summary.json: coverage, outcome counts and cross-checks, the band (contiguous runs, relative depth), the group
  bands (secondary), the rules, sign convention and R2.5 statement, command, environment, manifest + input sha256.
And in <out>: rq2_cross_model.json (per-model bands in relative depth, pairwise overlaps, `consistent` under the
stated rule; null with fewer than 2 families) and rq2_cross_model.log.

Missing keys or knockout layers stop the script with an error naming them (exit 1); --allow-partial analyses what is
there and flags every output as partial (a missing rows file then skips that model). Exit codes: 0 done; 1 missing
data or bad input.

    .venv/Scripts/python scripts/analyze_rq2.py --models qwen,internvl,llava --manifest pope_rq2_300
    .venv/Scripts/python scripts/analyze_rq2.py --models internvl --manifest pope_analysis_1500 --allow-partial \\
        --rows internvl=checks/internvl_rq2_1_cpu32/rows.csv --rq1-rows internvl=checks/internvl_rq1cpu32_1/rows.csv \\
        --out checks/rq2_analysis_1
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from vlmhall import manifests as M  # noqa: E402
from vlmhall import models, rq2  # noqa: E402
from vlmhall.device import env_info  # noqa: E402
from vlmhall.io import git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402
from vlmhall.rq1 import json_clean  # noqa: E402
from vlmhall.stats import MIN_N_BOOT, N_BOOT  # noqa: E402

log = logging.getLogger("vlmhall.analyze_rq2")

SCRIPT = "scripts/analyze_rq2.py"
EXPERIMENT = "rq2"
RQ1_EXPERIMENT = "rq1"
ROWS_NAME = "rows.csv"
DEFAULT_OUT = "results"
DEFINITIONS = {
    "groups": rq2.GROUP_DEFINITIONS,
    "sign_convention": rq2.SIGN_CONVENTION,
    "drop": "-mean(delta_logp_gt) over the group's questions at one knocked-out layer",
    "attn_image_mass": "attention of the answer query on the image-token keys at one layer, mean over heads "
                       "(scripts/run_rq2.py, eager attention), averaged over the group's questions",
    "ci": "95% percentile bootstrap interval (np.percentile 2.5 / 97.5), whole item_key clusters resampled",
    "contrast_diff": "mean(group_a) - mean(group_b); unpaired bootstrap, clusters resampled within each group",
    "band_rule": rq2.BAND_RULE,
    "group_bands": "the band rule applied to one group's curve; secondary and descriptive of that group (R2.4); "
                   "the image-access band of R2.3 is the all-question band",
    "relative_depth": rq2.RELATIVE_DEPTH,
    "n": "questions in the cell; n_clusters: distinct item_keys; n_fp: FP questions among the cell's layer rows (S3)",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", default=",".join(M.RQ2_MODELS),
                   help=f"comma-separated registry names (default {','.join(M.RQ2_MODELS)})")
    p.add_argument("--rows", action="append", default=[], metavar="MODEL=PATH",
                   help=f"RQ2 rows of one model (repeatable; default results/<model>/{EXPERIMENT}/{ROWS_NAME})")
    p.add_argument("--rq1-rows", action="append", default=[], metavar="MODEL=PATH",
                   help=f"RQ1 rows for the outcome cross-check (repeatable; default results/<model>/{RQ1_EXPERIMENT}/"
                        f"{ROWS_NAME}, skipped if missing)")
    p.add_argument("--manifest", default=M.RQ2_NAME, help=f"manifest name or CSV (default {M.RQ2_NAME})")
    p.add_argument("--out", default=DEFAULT_OUT, help="output root: <out>/<model>/rq2/ per model and "
                                                      "<out>/rq2_cross_model.json (default results)")
    p.add_argument("--limit", type=int, default=None, help="only the first K manifest keys (manifest order)")
    p.add_argument("--allow-partial", action="store_true",
                   help="analyse missing keys/layers as absent instead of stopping; outputs are flagged partial")
    p.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples (>= 1000, SPEC H7)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (every statistic uses default_rng(seed))")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    if args.n_boot < MIN_N_BOOT:
        p.error(f"--n-boot must be >= {MIN_N_BOOT} (SPEC H7), got {args.n_boot}")
    try:
        args.model_list = parse_models(args.models)
        args.rows_paths = parse_model_paths(args.rows, args.model_list, "--rows")
        args.rq1_paths = parse_model_paths(args.rq1_rows, args.model_list, "--rq1-rows")
    except ValueError as e:
        p.error(str(e))
    return args


def parse_models(value: str) -> list[str]:
    names = [m.strip() for m in value.split(",") if m.strip()]
    if not names:
        raise ValueError("--models is empty")
    unknown = [m for m in names if m not in models.MODEL_IDS]
    if unknown:
        raise ValueError(f"unknown model(s) {unknown}; known: {', '.join(models.KNOWN_MODELS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"--models repeats a model: {names}")
    return names


def parse_model_paths(values: Sequence[str], model_list: Sequence[str], flag: str) -> dict[str, Path]:
    """MODEL=PATH arguments as {model: path}; the model must be in --models and given once."""
    out: dict[str, Path] = {}
    for v in values:
        name, sep, path = v.partition("=")
        name = name.strip()
        if not sep or not name or not path:
            raise ValueError(f"{flag} takes MODEL=PATH, got {v!r}")
        if name not in model_list:
            raise ValueError(f"{flag} {v!r}: {name} is not in --models {list(model_list)}")
        if name in out:
            raise ValueError(f"{flag} given twice for {name}")
        out[name] = Path(path)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def model_output_paths(out_root: Path, model: str) -> dict[str, Path]:
    d = out_root / model / EXPERIMENT
    return {"summary": d / "summary.json", "knockout": d / "rq2_knockout_by_layer.csv",
            "attention": d / "rq2_attention_by_layer.csv", "contrasts": d / "rq2_contrasts_by_layer.csv",
            "band": d / "rq2_band.csv"}


def cross_output_paths(out_root: Path) -> dict[str, Path]:
    return {"cross": out_root / "rq2_cross_model.json", "log": out_root / "rq2_cross_model.log"}


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _tag(df: pd.DataFrame, model: str, manifest_name: str, partial: bool) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "manifest", manifest_name)
    out.insert(0, "model", model)
    out["partial"] = partial
    return out


def band_table(band: Mapping[str, Any]) -> pd.DataFrame:
    """rq2_band.csv: one row per layer of the all-question curve with the R2.3 flags and n."""
    cols = ["layer", rq2.DROP, "drop_ci_lo", "drop_ci_hi", "n", "n_clusters", "n_fp", "ci_excludes_0",
            "at_least_fraction_of_max", "in_band"]
    df = pd.DataFrame([{c: r[c] for c in cols} for r in band["per_layer"]], columns=cols)
    df.insert(1, "rel_depth_start", [x / band["n_layers"] for x in df["layer"]])
    df.insert(2, "rel_depth_end", [(x + 1) / band["n_layers"] for x in df["layer"]])
    df["max_drop"] = band["max_drop"]
    df["threshold"] = band["threshold"]
    df["fraction"] = band["fraction"]
    return df


class InputError(Exception):
    """A model's input cannot be analysed (the message says why); exit 1."""


def analyze_model(name: str, rows_path: Path, rq1_path: Path, manifest: pd.DataFrame, manifest_file: Path,
                  args: argparse.Namespace, cmd: list[str], started: str, git: Mapping[str, Any],
                  out_root: Path) -> dict[str, Any]:
    """Analyse one model's RQ2 rows, write its outputs; returns its entry for the cross-model summary."""
    model_id = models.model_id(name)
    rows = read_results(rows_path)
    log.info("%s: read %d rows from %s", name, len(rows), _display(rows_path))
    if "model" in rows.columns and len(rows):
        found = sorted(set(rows["model"].astype(str)))
        if found != [model_id]:
            raise InputError(f"{name}: {_display(rows_path)} holds model(s) {found}, expected {model_id}")
    try:
        data = rq2.prepare(rows, manifest, allow_partial=args.allow_partial, limit=args.limit,
                           outcome_column=M.outcome_column(name))
    except ValueError as e:
        raise InputError(f"{name}: {e}") from e
    cov = data.coverage
    if data.partial:
        log.warning("%s: PARTIAL data (--allow-partial): %d of %d keys analysed, %d complete", name,
                    cov["n_keys_analysed"], cov["n_expected_keys"], cov["n_keys_complete"])
    if cov["nan_rows"]["n"]:
        log.warning("%s: %d invalid row(s) excluded: %s", name, cov["nan_rows"]["n"], cov["nan_rows"]["rows"])

    rq1_check: dict[str, Any] = {"path": _display(rq1_path), "exists": rq1_path.exists(), "sha256": None}
    if rq1_path.exists():
        rq1_check["sha256"] = sha256_file(rq1_path)
        try:
            ref = rq2.rq1_outcomes(read_results(rq1_path), model_id)
        except ValueError as e:
            raise InputError(f"{name}: RQ1 rows {_display(rq1_path)}: {e}") from e
        rq1_check.update(rq2.crosscheck_outcomes(data.questions, ref, f"RQ1 {rq2.ORIGINAL} rows"))
        if rq1_check["n_disagree"]:
            log.warning("%s: %d of %d outcomes differ from RQ1 (eager vs sdpa): %s", name, rq1_check["n_disagree"],
                        rq1_check["n_compared"], rq1_check["disagreements"][:5])
    else:
        log.info("%s: no RQ1 rows at %s; outcome cross-check skipped", name, _display(rq1_path))
    man_check = cov.get("manifest_outcome_check")
    if man_check and man_check["n_disagree"]:
        log.warning("%s: %d of %d outcomes differ from the manifest's %s", name, man_check["n_disagree"],
                    man_check["n_compared"], M.outcome_column(name))

    kc = rq2.knockout_curves(data, n_boot=args.n_boot, seed=args.seed)
    ac = rq2.attention_curves(data, n_boot=args.n_boot, seed=args.seed)
    ct = rq2.layer_contrasts(data, n_boot=args.n_boot, seed=args.seed)
    band = rq2.band_from_curves(kc, data.n_layers)
    group_bands = {g: {k: v for k, v in rq2.band_from_curves(kc, data.n_layers, group=g).items()
                       if k not in ("rule", "per_layer")}
                   for g in rq2.GROUPS if g != rq2.BAND_GROUP}
    bt = band_table(band)
    paths = model_output_paths(out_root, name)
    mname = manifest_file.stem
    for key, df in (("knockout", kc), ("attention", ac), ("contrasts", ct), ("band", bt)):
        write_csv_atomic(_tag(df, name, mname, data.partial), paths[key])

    counts = rq2.outcome_counts(data.questions)
    text = rq2.band_text(name, band, counts["n"])
    rows_dtypes = sorted(set(rows["dtype"].astype(str))) if "dtype" in rows.columns and len(rows) else []
    summary: dict[str, Any] = {
        "script": SCRIPT,
        "model": name,
        "model_id": model_id,
        "family": rq2.FAMILIES.get(name, name),
        "manifest_name": mname,
        "input": {"rows": _display(rows_path), "sha256": sha256_file(rows_path), "n_rows_read": int(len(rows)),
                  "dtypes_in_rows": rows_dtypes},
        "n_layers": data.n_layers,
        "limit": args.limit,
        "allow_partial": bool(args.allow_partial),
        "partial": data.partial,
        "device": "cpu (analysis only; no model loaded)",
        "dtype": None,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "resampling": rq2.RESAMPLING,
        "sign_convention": rq2.SIGN_CONVENTION,
        "interpretation": rq2.R2_5_STATEMENT,
        "summary_text": text,
        "definitions": DEFINITIONS,
        "coverage": cov,
        "outcome_counts": counts,
        "fp_count": counts["FP"],
        "outcome_crosscheck": {"rq1": rq1_check, "manifest": man_check},
        "band": band,
        "group_bands": group_bands,
        "outputs": {k: _display(v) for k, v in paths.items()},
    }
    write_meta(paths["summary"], json_clean(summary), manifest=manifest_file, device="cpu", env=env_info("cpu"),
               argv=cmd, started_at=started, git=git)
    log.info("%s: %d questions (%s), %d layers, FP %d / TP %d / correct %d / incorrect %d", name, counts["n"],
             "PARTIAL" if data.partial else "complete", data.n_layers, counts["FP"], counts["TP"], counts["correct"],
             counts["incorrect"])
    log.info("%s", text)
    log.info("%s: wrote %s", name, ", ".join(_display(p) for p in paths.values()))
    return {"model": name, "model_id": model_id, "family": summary["family"], "n_layers": data.n_layers,
            "runs": band["runs"], "relative_runs": band["relative_runs"], "layers": band["layers"],
            "max_drop": band["max_drop"], "peak_layer": band["peak_layer"], "reason": band["reason"],
            "n_questions": counts["n"], "n_fp": counts["FP"], "partial": data.partial,
            "summary": _display(paths["summary"])}


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()  # at start, not when the summaries are written
    out_root = _resolve(args.out)
    manifest_file = M.manifest_path(args.manifest)
    if not manifest_file.is_absolute():
        manifest_file = _resolve(manifest_file)
    cpaths = cross_output_paths(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cpaths["log"])
    try:
        log.info("command: %s", shlex.join(cmd))
        if not manifest_file.exists():
            log.error("manifest %s not found", _display(manifest_file))
            return 1
        manifest = M.load_manifest(manifest_file)
        log.info("manifest %s: %d keys (limit %s); models %s", manifest_file.stem, len(manifest), args.limit,
                 args.model_list)
        entries: dict[str, dict[str, Any]] = {}
        missing: list[dict[str, str]] = []
        for name in args.model_list:
            rows_path = _resolve(args.rows_paths.get(name, Path(DEFAULT_OUT) / name / EXPERIMENT / ROWS_NAME))
            rq1_path = _resolve(args.rq1_paths.get(name, Path(DEFAULT_OUT) / name / RQ1_EXPERIMENT / ROWS_NAME))
            if not rows_path.exists():
                if not args.allow_partial:
                    log.error("%s: rows file %s not found (--allow-partial skips the model)", name,
                              _display(rows_path))
                    return 1
                log.warning("%s: rows file %s not found; skipped (--allow-partial)", name, _display(rows_path))
                missing.append({"model": name, "rows": _display(rows_path)})
                continue
            try:
                entries[name] = analyze_model(name, rows_path, rq1_path, manifest, manifest_file, args, cmd,
                                              started, git, out_root)
            except InputError as e:
                log.error("%s", e)
                return 1
        cross = rq2.cross_family_consistency(entries)
        partial = bool(missing) or any(e["partial"] for e in entries.values())
        out: dict[str, Any] = {
            "script": SCRIPT,
            "manifest_name": manifest_file.stem,
            "models_requested": args.model_list,
            "models_analysed": list(entries),
            "models_missing": missing,
            "limit": args.limit,
            "allow_partial": bool(args.allow_partial),
            "partial": partial,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "band_rule": rq2.BAND_RULE,
            "sign_convention": rq2.SIGN_CONVENTION,
            "interpretation": rq2.R2_5_STATEMENT,
            "summary_text": rq2.cross_family_text(cross),
            "per_model": entries,
            "cross_family": cross,
            "outputs": {k: _display(v) for k, v in cpaths.items()},
        }
        write_meta(cpaths["cross"], json_clean(out), manifest=manifest_file, device="cpu", env=env_info("cpu"),
                   argv=cmd, started_at=started, git=git)
        log.info("%s", out["summary_text"])
        log.info("wrote %s", _display(cpaths["cross"]))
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
