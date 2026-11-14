#!/usr/bin/env bash
# llava benchmark baselines on Kaggle (task P3-3; see kaggle/README.md, section 7): install the pinned libraries,
# print the environment and the GPUs, run scripts/run_bench.py (greedy, rows only) for each BENCHMARK in turn
# (resumable; fp16), then zip /kaggle/working/results into results.zip. Scoring happens on the laptop after the import.
#
# Kaggle notebook cell (Accelerator "GPU T4 x2", Internet on, the bench bundle and the AMBER images attached as
# datasets):
#   !bash "$(find /kaggle/input -path '*kaggle/run_llava_bench.sh' | head -1)"
#
# Environment:
#   BENCHMARK=<list>   one or more of mme_perception, hallusionbench, amber_disc, amber_gen, chair_500, vqav2_1000
#                      (comma- or space-separated), or all (default). They run in this order in one session, each
#                      into its own folder results/llava/bench/<benchmark>/
#   LIMIT=5            check run: only the first LIMIT items of each benchmark, written to
#                      /kaggle/working/results_check/llava/bench_limit5/<benchmark>/ (never into a full run's rows)
#   AMBER_IMAGES=<dir> the folder holding AMBER_1.jpg .. AMBER_1004.jpg; default: searched under /kaggle/input
#                      (needed only for amber_disc and amber_gen)
#   RESUME_FROM=<dir>  an earlier session's output: a directory holding results/llava/bench/<benchmark>/rows.csv or
#                      <benchmark>/rows.csv (with a single BENCHMARK also rows.csv itself); default: searched under
#                      /kaggle/input for every benchmark that has no rows in this session yet
#   MAX_HOURS=11       the session's budget, counted from this script's start: the running benchmark is stopped
#                      cleanly (SIGINT, rows already fsynced) when it is used up and no further benchmark starts
#   MIN_FREE_GB=9      VRAM guard (GiB): with --device-map auto it is checked on every visible GPU
#
# Exit status: the run_bench.py status that stopped the sequence (1 error before scoring, 3 stopped by the memory
# guard: rows kept, rerun to resume, anything else a crash), 124 stopped at MAX_HOURS (resume in a new session),
# else 2 if a yes/no benchmark finished with its greedy check below 9/10 (H5; the next benchmarks still run), else 0.
# 1 is also returned, before anything runs, for a bad BENCHMARK / LIMIT / MAX_HOURS, missing AMBER images or a
# wrong bundle. Once the benchmarks have been run, results.zip is written in every case.
set -euo pipefail

WORK="${WORK:-/kaggle/working}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="${TMPDIR:-/tmp}/vlmhall_kaggle_bench"  # outside /kaggle/working: the code copy is not part of the output
export VLMHALL_DATA_CACHE="${VLMHALL_DATA_CACHE:-${TMPDIR:-/tmp}/vlmhall_data_cache}"  # COCO images, AMBER json
MAX_HOURS="${MAX_HOURS:-11}"
MIN_FREE_GB="${MIN_FREE_GB:-9}"
ALL_BENCHMARKS=(mme_perception hallusionbench amber_disc amber_gen chair_500 vqav2_1000)
if [ -n "${LIMIT:-}" ]; then
  RESULTS_NAME=results_check
  OUT_ROOT="$WORK/$RESULTS_NAME/llava/bench_limit${LIMIT}"
else
  RESULTS_NAME=results
  OUT_ROOT="$WORK/results/llava/bench"
fi

# 0. Arguments: the benchmarks, the check-run limit, the session budget and the AMBER images.
BENCH_SPEC="${BENCHMARK:-all}"
read -r -a BENCHES <<< "${BENCH_SPEC//,/ }"
if [ "${#BENCHES[@]}" -eq 1 ] && [ "${BENCHES[0]}" = all ]; then BENCHES=("${ALL_BENCHMARKS[@]}"); fi
if [ "${#BENCHES[@]}" -eq 0 ]; then
  echo "ERROR: set BENCHMARK to all or to one or more of ${ALL_BENCHMARKS[*]}"; exit 1
fi
NEED_AMBER=0
for b in "${BENCHES[@]}"; do
  case "$b" in
    mme_perception|hallusionbench|chair_500|vqav2_1000) ;;
    amber_disc|amber_gen) NEED_AMBER=1;;
    *) echo "ERROR: unknown BENCHMARK entry '$b'; choose from ${ALL_BENCHMARKS[*]} or all"; exit 1;;
  esac
done
DUPS="$(printf '%s\n' "${BENCHES[@]}" | sort | uniq -d)"
[ -z "$DUPS" ] || { echo "ERROR: BENCHMARK lists $DUPS more than once"; exit 1; }
if [ -n "${LIMIT:-}" ] && ! [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: LIMIT=$LIMIT is not a positive integer"; exit 1
fi
MAX_S="$(awk -v h="$MAX_HOURS" 'BEGIN { if (h + 0 > 0) printf "%d", h * 3600; else print "bad" }')"
[ "$MAX_S" != bad ] || { echo "ERROR: MAX_HOURS=$MAX_HOURS is not a positive number"; exit 1; }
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

out_for() {  # the rows.csv of BENCHMARK entry $1
  echo "$OUT_ROOT/$1/rows.csv"
}

echo "== benchmarks: ${BENCHES[*]}${LIMIT:+ (check run, LIMIT=$LIMIT)}; MAX_HOURS=$MAX_HOURS"

# 1. Copy the bundle somewhere writable (/kaggle/input is read-only).
echo "== bundle: $SRC -> $CODE"
for d in vlmhall scripts manifests kaggle; do
  [ -d "$SRC/$d" ] || { echo "ERROR: $SRC/$d not found; is this the unzipped kaggle_llava_bench bundle?"; exit 1; }
done
for f in scripts/run_bench.py vlmhall/bench.py "${ALL_BENCHMARKS[@]/#/manifests/}"; do
  case "$f" in manifests/*) f="$f.csv";; esac
  [ -f "$SRC/$f" ] || { echo "ERROR: $SRC/$f not found; is this the kaggle_llava_bench bundle?"; exit 1; }
done
if [ "$SRC" != "$CODE" ]; then
  if [ -e "$CODE" ] && [ ! -f "$CODE/kaggle/run_llava_bench.sh" ]; then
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
        print(f"WARNING: GPU {i} has less than {min_free:g} GiB free; run_bench.py will refuse to start")
if n < 2:
    print(f"WARNING: {n} GPU visible; llava-1.5-7b in fp16 (~13 GiB of weights) is meant for 'GPU T4 x2'")
EOF

# 4. Resume: bring in an earlier session's rows for every benchmark that has none in this session yet.
if [ -z "${LIMIT:-}" ]; then
  N_NEED=0
  N_FOUND=0
  for b in "${BENCHES[@]}"; do
    OUT="$(out_for "$b")"
    [ ! -f "$OUT" ] || continue
    N_NEED=$((N_NEED + 1))
    PREV=""
    if [ -n "${RESUME_FROM:-}" ]; then
      CANDS=("$RESUME_FROM/results/llava/bench/$b" "$RESUME_FROM/$b")
      if [ "${#BENCHES[@]}" -eq 1 ]; then CANDS+=("$RESUME_FROM"); fi
      for cand in "${CANDS[@]}"; do
        if [ -z "$PREV" ] && [ -f "$cand/rows.csv" ]; then PREV="$cand"; fi
      done
    else
      mapfile -t FOUND < <(find /kaggle/input -path "*results/llava/bench/$b/rows.csv" 2> /dev/null | sort)
      if [ "${#FOUND[@]}" -gt 1 ]; then
        printf 'ERROR: several earlier %s rows.csv under /kaggle/input:\n' "$b"; printf '  %s\n' "${FOUND[@]}"
        echo "Set RESUME_FROM to the one to continue."; exit 1
      fi
      if [ "${#FOUND[@]}" -eq 1 ]; then PREV="$(dirname "${FOUND[0]}")"; fi
    fi
    if [ -n "$PREV" ]; then
      N_FOUND=$((N_FOUND + 1))
      echo "== $b: resuming from $PREV ($(($(wc -l < "$PREV/rows.csv") - 1)) lines after the header)"
      mkdir -p "$(dirname "$OUT")"
      for f in rows.csv rows.meta.json rows.log; do
        if [ -f "$PREV/$f" ]; then cp "$PREV/$f" "$(dirname "$OUT")/$f"; fi
      done
    elif [ -n "${RESUME_FROM:-}" ]; then
      echo "== $b: no earlier rows in RESUME_FROM=$RESUME_FROM; $b starts from the first item"
    fi
  done
  if [ -n "${RESUME_FROM:-}" ] && [ "$N_NEED" -gt 0 ] && [ "$N_FOUND" -eq 0 ]; then
    echo "ERROR: no rows.csv for ${BENCHES[*]} in RESUME_FROM=$RESUME_FROM"; exit 1
  fi
fi

# 5. Run each benchmark in turn (resumable: done keys are skipped; rows are fsynced per item). After status 0 or 2
#    (greedy check below 9/10; rows complete) the next benchmark starts; any other status stops the sequence.
OUTS=()
for b in "${BENCHES[@]}"; do OUTS+=("$(out_for "$b")"); done
FINAL=0
SUMMARY=()
for b in "${BENCHES[@]}"; do
  OUT="$(out_for "$b")"
  RUN=(python scripts/run_bench.py --model llava --benchmark "$b" --device cuda --device-map auto --dtype float16 --no-score --out "$OUT_ROOT")
  RUN+=(--min-free-gb "$MIN_FREE_GB")
  case "$b" in amber_*) RUN+=(--amber-images "$AMBER_DIR");; esac
  if [ -n "${LIMIT:-}" ]; then RUN+=(--limit "$LIMIT"); fi
  LEFT=$((MAX_S - SECONDS))
  if [ "$LEFT" -le 0 ]; then
    echo "== $b not started: MAX_HOURS=$MAX_HOURS h is used up"
    SUMMARY+=("$b: not started (MAX_HOURS used up)")
    FINAL=124
    break
  fi
  mkdir -p "$(dirname "$OUT")"
  echo "== [$b] ${RUN[*]} (session time left: ${LEFT} s)"
  set +e
  timeout --signal=INT --kill-after=10m "${LEFT}s" "${RUN[@]}"
  STATUS=$?
  set -e
  SUMMARY+=("$b: status $STATUS ($(dirname "$OUT"))")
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
    c, g, lat = m.get("counts", {}), m.get("greedy_check") or {}, m.get("latency", {})
    greedy = f"greedy {g.get('agree')}/{g.get('n')} ({'PASS' if g.get('passed') else 'FAIL'})" if g else "no greedy check"
    print(f"{out.parent.name}: --method {m.get('method')}; rows {c.get('n_rows_done')} of {c.get('n_selected')} "
          f"(complete: {c.get('complete')}); {greedy}; dtype {m.get('dtype')}, {len(m.get('fallbacks') or [])} "
          f"fallback(s); s per sample {lat.get('mean_s_per_sample')}, s per forward {lat.get('s_per_forward')}")
EOF

printf '   %s\n' "${SUMMARY[@]}"
case "$FINAL" in
  0) echo "== done";;
  2) echo "== finished, but a yes/no benchmark's greedy check is below 9/10 (H5); report it before using its rows";;
  124) echo "== stopped after MAX_HOURS=$MAX_HOURS h; resume in a new session (kaggle/README.md, section 7.3)";;
  3) echo "== stopped by the memory guard (rows kept); rerun the same cell to resume";;
  *) echo "== run_bench.py exited with status $FINAL; see that benchmark's rows.log";;
esac
exit "$FINAL"
