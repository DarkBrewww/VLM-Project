"""D2 demo: ask qwen, internvl or llava a yes/no question about an image and see its answer, how much the answer
relies on the image, the final hallucination detector's FP score and what VCD / PAI answer (SPEC D2, H5).

The logic lives in vlmhall/demo.py (see its docstring for exactly what is computed); demo/README.md explains the
output. An item is a POPE question (--pope <split>:<question_id>, looked up in manifests/pope_full_9000.csv, image
from the POPE data cache) or any image with a yes/no question (--image, --question).

    .venv/Scripts/python demo/demo.py --model qwen --pope adversarial:556 --method all --out checks/p5_2_demo
    .venv/Scripts/python demo/demo.py --model internvl --image photo.jpg --question "Is there a dog in the image?"

Outputs in --out (default checks/demo; relative paths are taken from the project root):
- rows.csv: one row per (item, condition or method), appended with flush + fsync (vlmhall.io.ResumableCSV). A rerun
  skips rows already there and loads no model when nothing is missing; rows with another seed or other method
  settings are refused (see the settings in demo.meta.json).
- demo.json: the full report per item (answer, p_yes, reliance table, detector score and source, method answers,
  the comparison with the frozen results of a POPE item). demo.txt: the printed report.
- demo.meta.json (vlmhall.io.write_meta: command, environment, manifest sha256, device, dtype and the fp16 probe,
  GPU name and VRAM, seconds per forward, settings) and demo.log.

Before scoring: a VRAM guard on CUDA (--min-free-gb, default 9 GiB) and the fp16 finiteness probe on the first
item's conditions (falling back to --fallback-dtype on NaN/inf). An item whose later forwards give NaN/inf is
re-scored in --fallback-dtype, then the primary dtype is reloaded. --method pai needs float16 or float32.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from vlmhall import demo as D  # noqa: E402
from vlmhall import manifests as M  # noqa: E402
from vlmhall import models  # noqa: E402
from vlmhall.conditions import RandomImagePool, condition_params, parse_conditions  # noqa: E402
from vlmhall.data import pope  # noqa: E402
from vlmhall.decoding import pai, vcd  # noqa: E402
from vlmhall.device import (  # noqa: E402
    DEVICES,
    DTYPES,
    MIN_FREE_VRAM_GB,
    TimingGate,
    check_free_vram,
    env_info,
    finite_probe,
    resolve_device,
    resolve_dtype,
)
from vlmhall.io import ResumableCSV, git_state, read_results, setup_logging, sha256_file, utc_now, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.demo")

SCRIPT = "demo/demo.py"
DEFAULT_OUT = "checks/demo"
NO_DEVICE_MAP = "none"
GiB = float(2**30)
Loader = Callable[..., Any]  # loader(name, device, dtype, image_mode=..[, device_map=..]) -> bundle


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=list(models.KNOWN_MODELS))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pope", nargs="+", metavar="SPLIT:QID",
                     help="POPE item(s) of pope_full_9000, e.g. adversarial:556 (image from the POPE data cache)")
    src.add_argument("--image", type=Path, help="any image file (use with --question)")
    p.add_argument("--question", help="the yes/no question about --image, e.g. 'Is there a dog in the image?'")
    p.add_argument("--method", default=D.GREEDY,
                   help=f"comma-separated {list(D.METHODS)} or 'all' (default {D.GREEDY}: plain logit scoring)")
    p.add_argument("--conditions", default="rq1",
                   help="RQ1 conditions to score (comma-separated, or the preset rq1 = all seven; original is always "
                        "scored)")
    p.add_argument("--seed", type=int, default=0, help="base seed of shuffle4 / random_image / VCD noise (0 = the "
                                                       "frozen runs')")
    p.add_argument("--limit", type=int, default=None, help="only the first K --pope items")
    p.add_argument("--out", default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--device-map", default=NO_DEVICE_MAP, choices=[NO_DEVICE_MAP, *models.DEVICE_MAPS],
                   help="auto: spread the model over all visible GPUs (CUDA only; e.g. llava-1.5-7b in float16, which "
                        "does not fit one 12 GB GPU)")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES], help="auto = float16 on cuda/mps, bfloat16 "
                                                                              "on cpu")
    p.add_argument("--fallback-dtype", default="float32", choices=list(DTYPES), help="used if --dtype gives NaN/inf")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"abort if less VRAM (GiB) is free at start; default {MIN_FREE_VRAM_GB:g} on CUDA, 0 disables")
    a = p.parse_args(argv)
    if a.image is not None and not a.question:
        p.error("--image needs --question")
    if a.pope is not None and a.question:
        p.error("--question goes with --image; a --pope item has its own question")
    if a.limit is not None and a.limit < 1:
        p.error(f"--limit must be >= 1, got {a.limit}")
    if a.seed < 0:
        p.error(f"--seed must be >= 0, got {a.seed}")
    try:
        a.methods = D.parse_methods(a.method)
        a.condition_list = D.demo_conditions(parse_conditions(a.conditions))
        a.pope_refs = [D.parse_pope_ref(r) for r in a.pope] if a.pope else None
    except ValueError as e:
        p.error(str(e))
    return a


def _abs(p: str | Path, root: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else root / p


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def row_settings(model: str, seed: int) -> dict[str, Any]:
    """What every row of an --out directory depends on besides its item and condition (checked on resume)."""
    return {"model_id": models.model_id(model), "seed": int(seed), "image_mode": "letterbox",
            "prompt_suffix": models.PROMPT_SUFFIX, "vcd": vcd.POPE.settings(), "pai": pai.POPE.settings()}


def gpu_info(device: str) -> dict[str, Any]:
    if device != "cuda" or not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info(0)
    return {"name": torch.cuda.get_device_name(0), "vram_total_gib": total / GiB, "vram_free_gib": free / GiB}


def main(argv: Sequence[str] | None = None, *, loader: Loader | None = None, dataset: Any | None = None,
         manifest: str | Path | None = None, results_dir: str | Path | None = None,
         root: Path = PROJECT_ROOT) -> int:
    """The demo (module docstring). Injection points for tests: loader (models.load_model), dataset (the POPE
    split), manifest (default manifests/pope_full_9000.csv: the items and the random_image pool), results_dir."""
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parse_args(argv)
    started, git = utc_now(), git_state()
    out = _abs(a.out, root)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "demo.log")
    cmd = [SCRIPT, *argv]
    log.info("command: %s", shlex.join(cmd))
    loader = loader or models.load_model
    results = _abs(results_dir, root) if results_dir is not None else root / "results"
    device = resolve_device(a.device)
    dtype, fallback = resolve_dtype(a.dtype, device), resolve_dtype(a.fallback_dtype, device)
    device_map = None if a.device_map == NO_DEVICE_MAP else a.device_map
    if device_map is not None:
        models.hf_device_map(device, device_map)
    params: dict[str, Any] = {"vcd": vcd.POPE, "pai": pai.POPE}
    msettings = {m: D.method_settings(m, params.get(m), a.seed) for m in a.methods}
    settings = row_settings(a.model, a.seed)
    meta_path = out / "demo.meta.json"
    prev_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if prev_meta:
        prev = prev_meta.get("row_settings")
        if prev is not None and prev != settings:
            log.error("%s holds rows made with other settings %s, not %s; use another --out", out.as_posix(), prev,
                      settings)
            return 1

    # items
    man_path = Path(manifest) if manifest is not None else M.manifest_path(D.POPE_MANIFEST)
    man_df: pd.DataFrame | None = None
    dataset_info: dict[str, Any] | None = None
    ds = dataset

    def pope_ds() -> Any:
        nonlocal ds, dataset_info
        if ds is None:
            ds = pope.load_pope_split()
            dataset_info = {"dataset_id": pope.DATASET_ID, "hf_split": pope.DATASET_SPLIT,
                            "revision": pope.dataset_revision(ds), "n_rows": len(ds)}
        elif dataset_info is None:
            dataset_info = {"dataset_id": "injected", "n_rows": len(ds)}
        return ds

    if a.pope_refs is not None:
        refs = a.pope_refs[: a.limit] if a.limit is not None else a.pope_refs
        man_df = M.load_manifest(man_path)
        records = list(pope.iter_records(D.select_pope_rows(man_df, refs), pope_ds()))
    else:
        path = _abs(a.image, Path.cwd())
        if not path.is_file():
            log.error("no image file %s", path.as_posix())
            return 1
        with Image.open(path) as img:
            image = img.convert("RGB")
        records = [D.custom_record(image, a.question, path.name)]
    pool, provider, pool_info = None, None, None
    if "random_image" in a.condition_list:
        man_df = M.load_manifest(man_path) if man_df is None else man_df
        pool = RandomImagePool.from_manifest(man_df, source=man_path.stem)
        provider = D.image_provider(pope_ds(), man_df)
        pool_info = {**pool.describe(), "pool_manifest_sha256": sha256_file(man_path)}
    for r in records:
        log.info("item %s %s/%s (image %s): %s", r["benchmark"], r["split"], r["question_id"], r["image_id"],
                 r["question"])

    writer = ResumableCSV(out / "rows.csv", D.ROW_COLUMNS, key_cols=D.KEY_COLUMNS,
                          row_ok=lambda row: math.isfinite(float(row["p_yes"])))
    expected = D.expected_conditions(a.condition_list, a.methods)
    todo = []
    for r in records:
        done = [c for c in expected if (r["benchmark"], r["split"], r["question_id"], c) in writer.done_keys]
        if len(done) < len(expected):
            todo.append((r, done))
    log.info("%d of %d item(s) need scoring", len(todo), len(records))

    env_start = env_info(device)
    gpu_start = gpu_info(device)
    if gpu_start:
        log.info("GPU %s: %.2f GiB free of %.2f GiB at start", gpu_start["name"], gpu_start["vram_free_gib"],
                 gpu_start["vram_total_gib"])
    gate = TimingGate(device)
    loads: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    model_info: dict[str, Any] | None = None
    probe_dtype: str | None = None
    n_written = 0
    bundle: Any = None
    if todo:
        if "pai" in a.methods and "bfloat16" in (dtype, fallback):
            writer.close()
            log.error("--method pai modifies eager attention, which this project never runs in bfloat16 (dtype %s, "
                      "fallback %s); pass --dtype float16 or float32", dtype, fallback)
            return 1
        min_free = a.min_free_gb if a.min_free_gb is not None else (MIN_FREE_VRAM_GB if device == "cuda" else 0.0)
        if device == "cuda":
            try:
                n_gpus = torch.cuda.device_count() if device_map is not None else 1
                for i in range(max(n_gpus, 1)):
                    if min_free > 0:
                        check_free_vram(min_free, i)
                    torch.cuda.reset_peak_memory_stats(i)
            except RuntimeError as e:
                writer.close()
                log.error("%s", e)
                return 1

        def load(dt: str) -> Any:
            nonlocal bundle
            if bundle is not None:
                bundle.unload()
                bundle = None
            t0 = time.perf_counter()
            kw: dict[str, Any] = {"image_mode": "letterbox"}
            if device_map is not None:
                kw["device_map"] = device_map
            b = loader(a.model, device, dt, **kw)
            loads.append({"dtype": dt, "load_s": time.perf_counter() - t0})
            log.info("loaded %s in %s in %.1f s", a.model, dt, loads[-1]["load_s"])
            return b

        first = todo[0][0]

        def probe(dt: str) -> list[torch.Tensor]:
            """Warm-up forwards on the first item's conditions, doubling as the fp16 finiteness probe."""
            nonlocal bundle
            if bundle is None or bundle.dtype != dt:
                bundle = load(dt)
            ctx = D.make_context(bundle, a.seed, provider, pool)
            return [bundle.next_token_logits(bundle.build_inputs(first["question"], D.shown_image(first, c, ctx)))
                    for c in a.condition_list]

        try:
            probe_dtype = finite_probe(probe, list(dict.fromkeys([dtype, fallback])))
            for i, (r, done) in enumerate(todo):
                ctx = D.make_context(bundle, a.seed, provider, pool)
                rows, ok = D.score_item(bundle, r, a.condition_list, a.methods, params, a.seed, ctx, gate.measure,
                                        greedy=True, skip=done)
                if not ok:
                    if bundle.dtype == fallback:
                        raise RuntimeError(f"non-finite logits for {r['split']}/{r['question_id']} in {fallback}")
                    log.warning("NaN/inf logits for %s/%s in %s: re-scoring the item in %s", r["split"],
                                r["question_id"], bundle.dtype, fallback)
                    primary = bundle.dtype
                    bundle = load(fallback)
                    ctx = D.make_context(bundle, a.seed, provider, pool)
                    rows, ok = D.score_item(bundle, r, a.condition_list, a.methods, params, a.seed, ctx,
                                            gate.measure, greedy=True, skip=done)
                    if not ok:
                        raise RuntimeError(f"non-finite logits for {r['split']}/{r['question_id']} in {fallback} too")
                    fallbacks.append({"split": r["split"], "question_id": r["question_id"], "from": primary,
                                      "to": fallback})
                    if i + 1 < len(todo):
                        bundle = load(primary)
                n_written += writer.write_rows(rows)
            model_info = bundle.info()
        finally:
            writer.close()
            if bundle is not None:
                bundle.unload()
                bundle = None
            models.free_memory(device)
        gate.log_summary()
    else:
        writer.close()
        log.info("every row is already in %s; no model loaded", (out / "rows.csv").as_posix())
    timing = gate.summary()
    peak = (torch.cuda.max_memory_allocated() / GiB if device == "cuda" and loads and torch.cuda.is_available()
            else None)

    # the final detector (CPU)
    detector, detector_error = None, None
    try:
        detector = D.refit_final_detector(results / a.model / "rq3", root)
        log.info("detector: %s/%s %s, C %g, %d training rows; refit matches the saved coefficients (max |diff| %.2g)",
                 detector.label, detector.population, detector.feature_set, detector.C,
                 detector.source["n_train"], detector.source["max_abs_coef_diff_vs_saved"])
    except (FileNotFoundError, ValueError, KeyError) as e:
        detector_error = f"{type(e).__name__}: {e}"
        log.warning("detector unavailable: %s", detector_error)

    # summaries from the rows on disk (fresh or resumed)
    all_rows = read_results(out / "rows.csv", D.ROW_COLUMNS, key_cols=D.KEY_COLUMNS)
    summaries, texts, row_dtypes = [], [], []
    for r in records:
        sel = all_rows[(all_rows["benchmark"] == r["benchmark"]) & (all_rows["split"] == r["split"])
                       & (all_rows["question_id"] == r["question_id"]) & all_rows["condition"].isin(expected)]
        row_dtypes += list(sel["dtype"])
        s = D.item_summary(r, sel.to_dict("records"), a.condition_list, a.methods, detector, detector_error)
        if r["benchmark"] == M.BENCHMARK:
            stored = D.stored_values(results, a.model, r["split"], r["question_id"], a.condition_list,
                                     [m for m in a.methods if m != D.GREEDY],
                                     detector.describe() if detector is not None else None)
            s["stored_comparison"] = D.compare_stored(s, stored, a.seed, msettings)
        summaries.append(s)
        texts.append(D.format_summary(s))

    info_source = "this run" if model_info is not None else None
    if model_info is None and prev_meta.get("model_info") is not None:
        model_info, info_source = prev_meta["model_info"], "an earlier run (this run loaded no model)"
    gpu = {**gpu_start, "max_memory_allocated_gib_end": peak} if gpu_start else None
    this_run = {"started_at_utc": started, "command": shlex.join(cmd), "git_commit": git.get("git_commit"),
                "device": device, "dtype": probe_dtype, "gpu": gpu, "model_loads": loads, "fallbacks": fallbacks,
                "s_per_forward": timing, "n_rows_written": n_written}
    prov = D.rows_provenance(this_run, bool(loads), model_info, row_dtypes, D.previous_provenance(prev_meta))
    if prov["source"] != D.THIS_RUN:
        log.info("this run loaded no model (device %s); the rows were computed on %s in %s (%s)", device,
                 prov["device"], prov["dtype"], D.EARLIER_RUN)
    report = "\n\n".join([D.format_header(a.model, models.model_id(a.model), prov, device), *texts]) + "\n"
    print(report)
    (out / "demo.txt").write_text(report, encoding="utf-8", newline="\n")
    outputs = {"rows": out / "rows.csv", "report_json": out / "demo.json", "report_text": out / "demo.txt",
               "meta": meta_path, "log": out / "demo.log"}
    payload = {"model": a.model, "model_id": models.model_id(a.model), "methods": a.methods,
               "conditions": a.condition_list, "seed": a.seed, "items": summaries}
    (out / "demo.json").write_text(json.dumps(D.json_clean(payload), indent=2) + "\n", encoding="utf-8",
                                   newline="\n")

    greedy_checks = [v for s in summaries
                     for v in [s["greedy_agrees"], *(m["greedy_agrees"] for m in s["methods"]
                                                      if m["method"] != D.GREEDY)]
                     if v is not None]
    n_layers = None if model_info is None else model_info.get("n_layers")
    meta = {
        "script": SCRIPT, "model": a.model, "model_id": models.model_id(a.model),
        "items": [{"benchmark": r["benchmark"], "split": r["split"], "question_id": r["question_id"],
                   "image_id": r["image_id"], "question": r["question"]} for r in records],
        "limit": a.limit, "conditions": a.condition_list, "methods": a.methods, "seed": a.seed,
        "row_settings": settings, "method_settings": {m: s for m, s in msettings.items() if s is not None},
        "method_params": {m: (vcd.describe(params[m]) if m == "vcd" else pai.describe(params[m], n_layers))
                          for m in a.methods if m != D.GREEDY},
        "condition_params": (condition_params(a.condition_list, model_info["image_side"], model_info["pad_fill"])
                             if model_info is not None else None),
        "random_image_pool": pool_info,
        # device / dtype / gpu / s_per_forward: of the run that computed the reported rows (rows_provenance)
        "device": prov["device"], "dtype": prov["dtype"], "gpu": prov["gpu"], "s_per_forward": prov["s_per_forward"],
        "device_source": prov["source"], "rows_provenance": prov,
        "device_this_run": device, "dtype_this_run": probe_dtype, "gpu_this_run": gpu, "s_per_forward_this_run": timing,
        "device_map": device_map, "dtype_requested": a.dtype, "fallback_dtype": fallback, "fallbacks": fallbacks,
        "model_loads": loads, "model_info": model_info, "model_info_source": info_source,
        "greedy_check": {"n": len(greedy_checks), "agree": int(sum(greedy_checks)),
                                                  "rule": "the first word of the greedy decoding (vlmhall.scoring."
                                                          "first_word) equals the logit answer"},
        "detector": detector.describe() if detector is not None else {"error": detector_error},
        "dataset": dataset_info, "n_rows_written_this_run": n_written,
        "outputs": {k: _rel(v, root) for k, v in outputs.items()},
        "runs": [*prev_meta.get("runs", []), this_run],
    }
    uses_manifest = a.pope_refs is not None or pool is not None
    write_meta(meta_path, meta, manifest=man_path if uses_manifest else None, device=device, env=env_start, argv=cmd,
               started_at=started, git=git)
    log.info("wrote %s, %s and %s", _rel(out / "demo.json", root), _rel(out / "demo.txt", root),
             _rel(meta_path, root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
