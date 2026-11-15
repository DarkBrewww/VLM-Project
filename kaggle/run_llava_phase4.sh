#!/usr/bin/env bash
# llava Phase 4 on Kaggle (run R20, task P4-3; see kaggle/README.md, section 8): install the pinned libraries, print
# the environment and the GPUs, run the JOB's commands one after another (resumable; fp16, never bf16), then zip
# /kaggle/working/results into results.zip.
#
# Kaggle notebook cell (Accelerator "GPU T4 x2", Internet on, the phase4 bundle attached as a dataset; for the AMBER
# benchmarks and for JOB=features also the AMBER image dataset):
#   !JOB=greedy9000 bash "$(find /kaggle/input -path '*kaggle/run_llava_phase4.sh' | head -1)"
#
# Environment:
#   JOB=<job>          required, one of:
#                        greedy9000  scripts/run_pope.py --method greedy, condition original, on pope_full_9000
#                                    -> results/llava/rq4/greedy/
#                        bench_vcd   scripts/run_bench.py --method vcd --decode-cache on (rows only), one run per
#                                    BENCHMARK entry -> results/llava/bench/<benchmark>_vcd/
#                        bench_pai   the same with --method pai -> results/llava/bench/<benchmark>_pai/
#                        features    scripts/run_rq3_features.py (eager attention) on pope_analysis_1500, then
#                                    amber_disc -> results/llava/rq3_features/<manifest>/
#   BENCHMARK=<list>   bench_vcd / bench_pai only: one or more of mme_perception, hallusionbench, amber_disc,
#                      amber_gen, chair_500, vqav2_1000 (comma- or space-separated), or all (default)
#   LIMIT=5            check run: only the first LIMIT items of each run, written under
#                      /kaggle/working/results_check/ only (<experiment>_limit5/...; never into results/), zipped
#                      into results_check.zip; no resume
#   AMBER_IMAGES=<dir> the folder holding AMBER_1.jpg .. AMBER_1004.jpg; default: searched under /kaggle/input
#                      (needed for amber_disc, amber_gen and JOB=features)
#   RESUME_FROM=<dir>  an earlier session's output: a directory holding results/llava/<folder>/rows.csv or
#                      <last folder name>/rows.csv (a single run: also rows.csv itself); default: searched under
#                      /kaggle/input for every run that has no rows in this session yet
#   MAX_HOURS=11       the session's budget, counted from this script's start: the running command is stopped
#                      cleanly (SIGINT, rows already fsynced) when it is used up and no further command starts
#   MIN_FREE_GB=9      VRAM guard (GiB): with --device-map auto it is checked on every visible GPU
#   DRY_RUN=1          print the plan (one PLAN and one CMD line per run) and exit before anything is copied,
#                      installed, run or written
#
# Exit status: the status of the command that stopped the sequence (1 error before scoring, 3 stopped by the memory
# guard: rows kept, rerun to resume, anything else a crash), 124 stopped at MAX_HOURS (resume in a new session),
# else 2 if a run finished with its greedy check below 9/10 (H5; the next runs still start), else 0. 1 is also
# returned, before anything runs, for a bad JOB / BENCHMARK / LIMIT / MAX_HOURS, missing AMBER images or a wrong
# bundle. Once the runs have started, results.zip (results_check.zip for LIMIT) is written in every case.
set -euo pipefail

WORK="${WORK:-/kaggle/working}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="${TMPDIR:-/tmp}/vlmhall_kaggle_phase4"  # outside /kaggle/working: the code copy is not part of the output
export VLMHALL_DATA_CACHE="${VLMHALL_DATA_CACHE:-${TMPDIR:-/tmp}/vlmhall_data_cache}"  # COCO images, AMBER json
MAX_HOURS="${MAX_HOURS:-11}"
MIN_FREE_GB="${MIN_FREE_GB:-9}"
ALL_JOBS="greedy9000, bench_vcd, bench_pai, features"
ALL_BENCHMARKS=(mme_perception hallusionbench amber_disc amber_gen chair_500 vqav2_1000)
FEATURE_MANIFESTS=(pope_analysis_1500 amber_disc)

# 0. Arguments: the job, its runs, the check-run limit, the session budget and the AMBER images.
JOB="${JOB:-}"
case "$JOB" in
  greedy9000|bench_vcd|bench_pai|features) ;;
  "") echo "ERROR: set JOB to one of $ALL_JOBS, e.g. JOB=greedy9000"; exit 1;;
  *) echo "ERROR: unknown JOB '$JOB'; choose from $ALL_JOBS"; exit 1;;
esac
if [ -n "${LIMIT:-}" ] && ! [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: LIMIT=$LIMIT is not a positive integer"; exit 1
fi
MAX_S="$(awk -v h="$MAX_HOURS" 'BEGIN { if (h + 0 > 0) printf "%d", h * 3600; else print "bad" }')"
[ "$MAX_S" != bad ] || { echo "ERROR: MAX_HOURS=$MAX_HOURS is not a positive number"; exit 1; }
if [ -n "${LIMIT:-}" ]; then
  RESULTS_NAME=results_check
  SUFFIX="_limit${LIMIT}"
else
  RESULTS_NAME=results
  SUFFIX=""
fi
RESULTS_DIR="$WORK/$RESULTS_NAME"  # every output of this run goes below here (LIMIT: results_check only)

# The job's runs: UNITS (benchmark or manifest name) and RELS (the run folder below results/llava/ of a full run).
UNITS=()
RELS=()
METHOD=""
case "$JOB" in
  greedy9000)
    [ -z "${BENCHMARK:-}" ] || { echo "ERROR: BENCHMARK is for JOB=bench_vcd / bench_pai only"; exit 1; }
    UNITS=(pope_full_9000); RELS=(rq4/greedy);;
  bench_vcd|bench_pai)
    METHOD="${JOB#bench_}"
    BENCH_SPEC="${BENCHMARK:-all}"
    read -r -a BENCHES <<< "${BENCH_SPEC//,/ }"
    if [ "${#BENCHES[@]}" -eq 1 ] && [ "${BENCHES[0]}" = all ]; then BENCHES=("${ALL_BENCHMARKS[@]}"); fi
    if [ "${#BENCHES[@]}" -eq 0 ]; then
      echo "ERROR: set BENCHMARK to all or to one or more of ${ALL_BENCHMARKS[*]}"; exit 1
    fi
    for b in "${BENCHES[@]}"; do
      case " ${ALL_BENCHMARKS[*]} " in
        *" $b "*) ;;
        *) echo "ERROR: unknown BENCHMARK entry '$b'; choose from ${ALL_BENCHMARKS[*]} or all"; exit 1;;
      esac
    done
    DUPS="$(printf '%s\n' "${BENCHES[@]}" | sort | uniq -d)"
    [ -z "$DUPS" ] || { echo "ERROR: BENCHMARK lists $DUPS more than once"; exit 1; }
    for b in "${BENCHES[@]}"; do UNITS+=("$b"); RELS+=("bench/${b}_$METHOD"); done;;
  features)
    [ -z "${BENCHMARK:-}" ] || { echo "ERROR: BENCHMARK is for JOB=bench_vcd / bench_pai only"; exit 1; }
    for m in "${FEATURE_MANIFESTS[@]}"; do UNITS+=("$m"); RELS+=("rq3_features/$m"); done;;
esac

out_for() {  # the rows.csv of full-run folder $1 in this run: <experiment>[_limit<LIMIT>]/<rest> below RESULTS_DIR
  echo "$RESULTS_DIR/llava/${1%%/*}$SUFFIX/${1#*/}/rows.csv"
}
OUTS=()
for rel in "${RELS[@]}"; do OUTS+=("$(out_for "$rel")"); done
for out in "${OUTS[@]}"; do  # a LIMIT run never writes into results/ (and a full run never into results_check/)
  case "$out" in
    "$RESULTS_DIR"/llava/*) ;;
    *) echo "ERROR: internal: $out is not below $RESULTS_DIR/llava/"; exit 1;;
  esac
done

NEED_AMBER=0
for u in "${UNITS[@]}"; do case "$u" in amber_*) NEED_AMBER=1;; esac; done
AMBER_DIR=""
if [ "$NEED_AMBER" -eq 1 ]; then
  if [ -n "${AMBER_IMAGES:-}" ]; then
    AMBER_DIR="$AMBER_IMAGES"
  else
    FIRST="$(find /kaggle/input -name AMBER_1.jpg 2> /dev/null | sort | head -1)"
    [ -z "$FIRST" ] || AMBER_DIR="$(dirname "$FIRST")"
  fi
  if [ -z "$AMBER_DIR" ] || [ ! -f "$AMBER_DIR/AMBER_1.jpg" ]; then
    echo "ERROR: no AMBER images (AMBER_1.jpg) found; attach the AMBER image dataset or set AMBER_IMAGES"; exit 1
  fi
  N_AMBER="$(find "$AMBER_DIR" -maxdepth 1 -name 'AMBER_*.jpg' | wc -l)"
  echo "== AMBER images: $AMBER_DIR ($N_AMBER files)"
fi

unit_cmd() {  # the command of run $1 (benchmark or manifest name) writing rows.csv $2 -> RUN
  case "$JOB" in
    greedy9000)
      RUN=(python scripts/run_pope.py --model llava --manifest "$1" --method greedy --conditions original --device cuda --device-map auto --dtype float16 --out "$2");;
    bench_vcd|bench_pai)  # run_bench.py writes <out>/<benchmark>_<method>/rows.csv: --out is the bench root
      RUN=(python scripts/run_bench.py --model llava --benchmark "$1" --method "$METHOD" --decode-cache on --device cuda --device-map auto --dtype float16 --no-score --out "$(dirname "$(dirname "$2")")");;
    features)  # no results/ in the bundle: the eager vs sdpa p_yes comparison is done on the laptop
      RUN=(python scripts/run_rq3_features.py --model llava --manifest "$1" --device cuda --device-map auto --dtype float16 --ref-rows none --out "$2");;
  esac
  RUN+=(--min-free-gb "$MIN_FREE_GB")
  case "$1" in amber_*) RUN+=(--amber-images "$AMBER_DIR");; esac
  if [ -n "${LIMIT:-}" ]; then RUN+=(--limit "$LIMIT"); fi
}

echo "== JOB=$JOB: ${UNITS[*]}${LIMIT:+ (check run, LIMIT=$LIMIT)}; MAX_HOURS=$MAX_HOURS; output below $RESULTS_DIR"
if [ -n "${DRY_RUN:-}" ]; then
  for i in "${!UNITS[@]}"; do
    unit_cmd "${UNITS[$i]}" "${OUTS[$i]}"
    printf 'PLAN\t%s\t%s\n' "${UNITS[$i]}" "${OUTS[$i]}"
    printf 'CMD\t%s\n' "$(printf '%q ' "${RUN[@]}")"
  done
  echo "== DRY_RUN: nothing copied, installed, run or written"
  exit 0
fi

# 1. Copy the bundle somewhere writable (/kaggle/input is read-only).
echo "== bundle: $SRC -> $CODE"
for d in vlmhall scripts manifests kaggle; do
  [ -d "$SRC/$d" ] || { echo "ERROR: $SRC/$d not found; is this the unzipped kaggle_llava_phase4 bundle?"; exit 1; }
done
for f in scripts/run_pope.py scripts/run_bench.py scripts/run_rq3_features.py vlmhall/bench.py vlmhall/rq3_features.py vlmhall/decoding/vcd.py vlmhall/decoding/pai.py; do
  [ -f "$SRC/$f" ] || { echo "ERROR: $SRC/$f not found; is this the kaggle_llava_phase4 bundle?"; exit 1; }
done
for u in "${UNITS[@]}"; do
  [ -f "$SRC/manifests/$u.csv" ] || { echo "ERROR: $SRC/manifests/$u.csv not found; is this the kaggle_llava_phase4 bundle?"; exit 1; }
done
if [ "$SRC" != "$CODE" ]; then
  if [ -e "$CODE" ] && [ ! -f "$CODE/kaggle/run_llava_phase4.sh" ]; then
    echo "ERROR: $CODE exists and is not a copy of this bundle; remove it or set TMPDIR"; exit 1
  fi
  rm -rf "$CODE"
  mkdir -p "$CODE"
  cp -r "$SRC/vlmhall" "$SRC/scripts" "$SRC/manifests" "$SRC/kaggle" "$CODE/"
fi
cd "$CODE"
python -m compileall -q vlmhall scripts > /dev/null || {
  echo "ERROR: the bundle does not compile with $(python --version 2>&1); the harness is written for Python 3.12"
  exit 1
}

# 2. Install the pinned libraries (Kaggle's own torch, numpy, pandas and Pillow stay).
echo "== pip install -r kaggle/requirements-kaggle.txt"
python -m pip install -q -r kaggle/requirements-kaggle.txt

# 3. Environment and GPUs: versions, compute capability, free VRAM, and a tiny fp16 matmul on every GPU
#    (fails with "no kernel image is available" if Kaggle's torch build lacks kernels for the T4's sm_75).
echo "== environment"
command -v nvidia-smi > /dev/null && nvidia-smi || echo "nvidia-smi not found"
python - "$MIN_FREE_GB" <<'EOF' 2>&1 | tee "$WORK/kaggle_env.txt"
import platform
import sys
from importlib import metadata

import torch

min_free = float(sys.argv[1])
print("python", platform.python_version(), "|", platform.platform())
for pkg in ("torch", "transformers", "accelerate", "datasets", "huggingface-hub", "hf-xet", "tokenizers",
            "safetensors", "numpy", "pandas", "pillow"):
    try:
        print(f"{pkg}=={metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"{pkg}: not installed")
print("torch CUDA", torch.version.cuda, "| compiled for", torch.cuda.get_arch_list())
if not torch.cuda.is_available():
    sys.exit("ERROR: no CUDA GPU visible; set the notebook's Accelerator to 'GPU T4 x2'")
n = torch.cuda.device_count()
for i in range(n):
    major, minor = torch.cuda.get_device_capability(i)
    free, total = torch.cuda.mem_get_info(i)
    x = torch.ones(64, 64, device=f"cuda:{i}", dtype=torch.float16)
    ok = float((x @ x)[0, 0]) == 64.0
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}, sm_{major}{minor}, {free / 2**30:.2f} GiB free of "
          f"{total / 2**30:.2f} GiB, fp16 matmul {'ok' if ok else 'WRONG'}")
    if not ok:
        sys.exit(f"ERROR: fp16 matmul gave a wrong result on GPU {i}")
    if free / 2**30 < min_free:
        print(f"WARNING: GPU {i} has less than {min_free:g} GiB free; the run scripts will refuse to start")
if n < 2:
    print(f"WARNING: {n} GPU visible; llava-1.5-7b in fp16 (~13 GiB of weights) is meant for 'GPU T4 x2'")
EOF

# 4. Resume (full runs only; a LIMIT run starts fresh in results_check/): bring in an earlier session's rows for every
#    run that has none in this session yet.
if [ -z "${LIMIT:-}" ]; then
  N_NEED=0
  N_FOUND=0
  for i in "${!UNITS[@]}"; do
    rel="${RELS[$i]}"
    OUT="${OUTS[$i]}"
    [ ! -f "$OUT" ] || continue
    N_NEED=$((N_NEED + 1))
    PREV=""
    if [ -n "${RESUME_FROM:-}" ]; then
      CANDS=("$RESUME_FROM/results/llava/$rel" "$RESUME_FROM/$(basename "$rel")")
      if [ "${#UNITS[@]}" -eq 1 ]; then CANDS+=("$RESUME_FROM"); fi
      for cand in "${CANDS[@]}"; do
        if [ -z "$PREV" ] && [ -f "$cand/rows.csv" ]; then PREV="$cand"; fi
      done
    else
      mapfile -t FOUND < <(find /kaggle/input -path "*results/llava/$rel/rows.csv" 2> /dev/null | sort)
      if [ "${#FOUND[@]}" -gt 1 ]; then
        printf 'ERROR: several earlier %s rows.csv under /kaggle/input:\n' "$rel"; printf '  %s\n' "${FOUND[@]}"
        echo "Set RESUME_FROM to the one to continue."; exit 1
      fi
      if [ "${#FOUND[@]}" -eq 1 ]; then PREV="$(dirname "${FOUND[0]}")"; fi
    fi
    if [ -n "$PREV" ]; then
      N_FOUND=$((N_FOUND + 1))
      echo "== $rel: resuming from $PREV ($(($(wc -l < "$PREV/rows.csv") - 1)) lines after the header)"
      mkdir -p "$(dirname "$OUT")"
      for f in rows.csv rows.meta.json rows.log; do
        if [ -f "$PREV/$f" ]; then cp "$PREV/$f" "$(dirname "$OUT")/$f"; fi
      done
    elif [ -n "${RESUME_FROM:-}" ]; then
      echo "== $rel: no earlier rows in RESUME_FROM=$RESUME_FROM; it starts from the first item"
    fi
  done
  if [ -n "${RESUME_FROM:-}" ] && [ "$N_NEED" -gt 0 ] && [ "$N_FOUND" -eq 0 ]; then
    echo "ERROR: no rows.csv for ${RELS[*]} in RESUME_FROM=$RESUME_FROM"; exit 1
  fi
fi

# 5. Run each command in turn (resumable: done keys are skipped; rows are fsynced per item). After status 0 or 2
#    (greedy check below 9/10; rows complete) the next run starts; any other status stops the sequence.
FINAL=0
SUMMARY=()
for i in "${!UNITS[@]}"; do
  u="${UNITS[$i]}"
  OUT="${OUTS[$i]}"
  unit_cmd "$u" "$OUT"
  LEFT=$((MAX_S - SECONDS))
  if [ "$LEFT" -le 0 ]; then
    echo "== $u not started: MAX_HOURS=$MAX_HOURS h is used up"
    SUMMARY+=("$u: not started (MAX_HOURS used up)")
    FINAL=124
    break
  fi
  mkdir -p "$(dirname "$OUT")"
  echo "== [$u] ${RUN[*]} (session time left: ${LEFT} s)"
  set +e
  timeout --signal=INT --kill-after=10m "${LEFT}s" "${RUN[@]}"
  STATUS=$?
  set -e
  SUMMARY+=("$u: status $STATUS ($(dirname "$OUT"))")
  if [ "$STATUS" -eq 0 ]; then continue; fi
  if [ "$STATUS" -eq 2 ]; then FINAL=2; continue; fi
  FINAL=$STATUS
  break
done

# 6. Zip the results (and the environment printout) for download.
python - "$WORK" "$RESULTS_NAME" "${OUTS[@]}" <<'EOF'
import json
import sys
import zipfile
from pathlib import Path

work, name, outs = Path(sys.argv[1]), sys.argv[2], [Path(a) for a in sys.argv[3:]]
archive = work / f"{name}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((work / name).rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(work).as_posix())
    env = work / "kaggle_env.txt"
    if env.is_file():
        z.write(env, env.name)
print(f"== wrote {archive} ({archive.stat().st_size / 1e6:.2f} MB)")
for out in outs:
    meta = out.with_name("rows.meta.json")
    if not meta.is_file():
        print(f"{out.parent.name}: no {meta} yet (not run, or stopped before writing its meta)")
        continue
    m = json.loads(meta.read_text(encoding="utf-8"))
    c, g = m.get("counts", {}), m.get("greedy_check") or {}
    want = c.get("n_expected_rows", c.get("n_selected", c.get("n_selected_questions")))
    greedy = f"greedy {g.get('agree')}/{g.get('n')} ({'PASS' if g.get('passed') else 'FAIL'})" if g else "no greedy check"
    speed = (m.get("latency") or {}).get("s_per_forward", m.get("s_per_forward"))
    print(f"{out.parent.name}: {m.get('script')} --method {m.get('method', 'n/a')} (decode_cache "
          f"{m.get('decode_cache', 'n/a')}); rows {c.get('n_rows_done')} of {want} (complete: {c.get('complete')}); "
          f"{greedy}; dtype {m.get('dtype')}, {len(m.get('fallbacks') or [])} fallback(s); s per forward {speed}")
EOF

printf '   %s\n' "${SUMMARY[@]}"
case "$FINAL" in
  0) echo "== done";;
  2) echo "== finished, but a greedy check is below 9/10 (H5); report it before using those rows";;
  124) echo "== stopped after MAX_HOURS=$MAX_HOURS h; resume in a new session (kaggle/README.md, section 8.3)";;
  3) echo "== stopped by the memory guard (rows kept); rerun the same cell to resume";;
  *) echo "== the run exited with status $FINAL; see its rows.log";;
esac
exit "$FINAL"
