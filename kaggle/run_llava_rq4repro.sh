#!/usr/bin/env bash
# llava POPE with VCD and PAI on Kaggle (runs R15, R16; see kaggle/README.md, section 6): install the pinned
# libraries, print the environment and the GPUs, run scripts/run_pope.py --method ... on pope_full_9000 for each
# METHOD in turn (resumable; fp16, never bf16), then zip /kaggle/working/results into results.zip.
#
# Kaggle notebook cell (Accelerator "GPU T4 x2", Internet on, the rq4repro bundle attached as a dataset):
#   !METHOD=vcd bash "$(find /kaggle/input -path '*kaggle/run_llava_rq4repro.sh' | head -1)"
#
# Environment:
#   METHOD=<list>      required: one or more of vcd, pai, pai_always (comma- or space-separated). They run in this
#                      order in one session, each into its own folder results/llava/rq4/<method>/:
#                        vcd         run_pope.py --method vcd (R15; rows vcd and vcd_sample)
#                        pai         run_pope.py --method pai --pai-first-token official (R16; the published code)
#                        pai_always  run_pope.py --method pai --pai-first-token always (R16 ablation; its own
#                                    folder, so its rows never mix with the official pai rows)
#   LIMIT=1            check run: only the first question of each method, written to
#                      /kaggle/working/results_check/llava/rq4_limit1/<method>/ (never into a full run's rows)
#   RESUME_FROM=<dir>  an earlier session's output: a directory holding results/llava/rq4/<method>/rows.csv or
#                      <method>/rows.csv (with a single METHOD also rows.csv itself); default: searched under
#                      /kaggle/input for every method that has no rows in this session yet
#   MAX_HOURS=11       the session's budget, counted from this script's start: the running method is stopped
#                      cleanly (SIGINT, rows already fsynced) when it is used up and no further method starts, so the
#                      results are zipped before Kaggle's 12 h session limit
#   MIN_FREE_GB=9      VRAM guard (GiB): with --device-map auto it is checked on every visible GPU
#
# Exit status: the run_pope.py status that stopped the sequence (1 error before scoring, 3 stopped by the memory
# guard: rows kept, rerun to resume, anything else a crash), 124 stopped at MAX_HOURS (resume in a new session),
# else 2 if a method finished with its greedy check below 9/10 (H5; the next methods still run), else 0. 1 is also
# returned, before anything runs, for a bad METHOD / LIMIT / MAX_HOURS or a wrong bundle. Once the methods have
# been run, results.zip is written in every case.
set -euo pipefail

WORK="${WORK:-/kaggle/working}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="${TMPDIR:-/tmp}/vlmhall_kaggle_rq4repro"  # outside /kaggle/working: the code copy is not part of the output
MAX_HOURS="${MAX_HOURS:-11}"
MIN_FREE_GB="${MIN_FREE_GB:-9}"
if [ -n "${LIMIT:-}" ]; then
  RESULTS_NAME=results_check
else
  RESULTS_NAME=results
fi

# 0. Arguments: the methods, the check-run limit and the session budget.
METHOD_SPEC="${METHOD:-}"
read -r -a METHODS <<< "${METHOD_SPEC//,/ }"
if [ "${#METHODS[@]}" -eq 0 ]; then
  echo "ERROR: set METHOD to one or more of vcd, pai, pai_always, e.g. METHOD=vcd or METHOD=pai,pai_always"; exit 1
fi
for m in "${METHODS[@]}"; do
  case "$m" in
    vcd|pai|pai_always) ;;
    *) echo "ERROR: unknown METHOD entry '$m'; choose from vcd, pai, pai_always"; exit 1;;
  esac
done
DUPS="$(printf '%s\n' "${METHODS[@]}" | sort | uniq -d)"
[ -z "$DUPS" ] || { echo "ERROR: METHOD lists $DUPS more than once"; exit 1; }
if [ -n "${LIMIT:-}" ] && ! [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: LIMIT=$LIMIT is not a positive integer"; exit 1
fi
MAX_S="$(awk -v h="$MAX_HOURS" 'BEGIN { if (h + 0 > 0) printf "%d", h * 3600; else print "bad" }')"
[ "$MAX_S" != bad ] || { echo "ERROR: MAX_HOURS=$MAX_HOURS is not a positive number"; exit 1; }

method_args() {  # run_pope.py's method flags for METHOD entry $1 -> MARGS
  case "$1" in
    vcd) MARGS=(--method vcd);;
    pai) MARGS=(--method pai --pai-first-token official);;
    pai_always) MARGS=(--method pai --pai-first-token always);;
  esac
}

out_for() {  # the rows.csv of METHOD entry $1
  if [ -n "${LIMIT:-}" ]; then
    echo "$WORK/$RESULTS_NAME/llava/rq4_limit${LIMIT}/$1/rows.csv"
  else
    echo "$WORK/results/llava/rq4/$1/rows.csv"
  fi
}

echo "== methods: ${METHODS[*]}${LIMIT:+ (check run, LIMIT=$LIMIT)}; MAX_HOURS=$MAX_HOURS"

# 1. Copy the bundle somewhere writable (/kaggle/input is read-only).
echo "== bundle: $SRC -> $CODE"
for d in vlmhall scripts manifests kaggle; do
  [ -d "$SRC/$d" ] || { echo "ERROR: $SRC/$d not found; is this the unzipped kaggle_llava_rq4repro bundle?"; exit 1; }
done
for f in scripts/run_pope.py vlmhall/decoding/vcd.py vlmhall/decoding/pai.py manifests/pope_full_9000.csv; do
  [ -f "$SRC/$f" ] || { echo "ERROR: $SRC/$f not found; is this the kaggle_llava_rq4repro bundle?"; exit 1; }
done
if [ "$SRC" != "$CODE" ]; then
  if [ -e "$CODE" ] && [ ! -f "$CODE/kaggle/run_llava_rq4repro.sh" ]; then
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
        print(f"WARNING: GPU {i} has less than {min_free:g} GiB free; run_pope.py will refuse to start")
if n < 2:
    print(f"WARNING: {n} GPU visible; llava-1.5-7b in fp16 (~13 GiB of weights) is meant for 'GPU T4 x2'")
EOF

# 4. Resume: bring in an earlier session's rows for every method that has none in this session yet.
if [ -z "${LIMIT:-}" ]; then
  N_NEED=0
  N_FOUND=0
  for m in "${METHODS[@]}"; do
    OUT="$(out_for "$m")"
    [ ! -f "$OUT" ] || continue
    N_NEED=$((N_NEED + 1))
    PREV=""
    if [ -n "${RESUME_FROM:-}" ]; then
      CANDS=("$RESUME_FROM/results/llava/rq4/$m" "$RESUME_FROM/$m")
      if [ "${#METHODS[@]}" -eq 1 ]; then CANDS+=("$RESUME_FROM"); fi
      for cand in "${CANDS[@]}"; do
        if [ -z "$PREV" ] && [ -f "$cand/rows.csv" ]; then PREV="$cand"; fi
      done
    else
      mapfile -t FOUND < <(find /kaggle/input -path "*results/llava/rq4/$m/rows.csv" 2> /dev/null | sort)
      if [ "${#FOUND[@]}" -gt 1 ]; then
        printf 'ERROR: several earlier %s rows.csv under /kaggle/input:\n' "$m"; printf '  %s\n' "${FOUND[@]}"
        echo "Set RESUME_FROM to the one to continue."; exit 1
      fi
      if [ "${#FOUND[@]}" -eq 1 ]; then PREV="$(dirname "${FOUND[0]}")"; fi
    fi
    if [ -n "$PREV" ]; then
      N_FOUND=$((N_FOUND + 1))
      echo "== $m: resuming from $PREV ($(($(wc -l < "$PREV/rows.csv") - 1)) lines after the header)"
      mkdir -p "$(dirname "$OUT")"
      for f in rows.csv rows.meta.json rows.log; do
        if [ -f "$PREV/$f" ]; then cp "$PREV/$f" "$(dirname "$OUT")/$f"; fi
      done
    elif [ -n "${RESUME_FROM:-}" ]; then
      echo "== $m: no earlier rows in RESUME_FROM=$RESUME_FROM; $m starts from the first question"
    fi
  done
  if [ -n "${RESUME_FROM:-}" ] && [ "$N_NEED" -gt 0 ] && [ "$N_FOUND" -eq 0 ]; then
    echo "ERROR: no rows.csv for ${METHODS[*]} in RESUME_FROM=$RESUME_FROM"; exit 1
  fi
fi

# 5. Run each method in turn (resumable: done keys are skipped; rows are fsynced per question). After status 0 or
#    2 (greedy check below 9/10; rows complete) the next method starts; any other status stops the sequence.
OUTS=()
for m in "${METHODS[@]}"; do OUTS+=("$(out_for "$m")"); done
FINAL=0
SUMMARY=()
for m in "${METHODS[@]}"; do
  OUT="$(out_for "$m")"
  method_args "$m"
  RUN=(python scripts/run_pope.py --model llava --manifest pope_full_9000 "${MARGS[@]}" --device cuda --device-map auto --dtype float16 --out "$OUT")
  RUN+=(--min-free-gb "$MIN_FREE_GB")
  if [ -n "${LIMIT:-}" ]; then RUN+=(--limit "$LIMIT"); fi
  LEFT=$((MAX_S - SECONDS))
  if [ "$LEFT" -le 0 ]; then
    echo "== $m not started: MAX_HOURS=$MAX_HOURS h is used up"
    SUMMARY+=("$m: not started (MAX_HOURS used up)")
    FINAL=124
    break
  fi
  mkdir -p "$(dirname "$OUT")"
  echo "== [$m] ${RUN[*]} (session time left: ${LEFT} s)"
  set +e
  timeout --signal=INT --kill-after=10m "${LEFT}s" "${RUN[@]}"
  STATUS=$?
  set -e
  SUMMARY+=("$m: status $STATUS ($(dirname "$OUT"))")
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
    c, g = m.get("counts", {}), m.get("greedy_check", {})
    st = m.get("method_settings") or {}
    print(f"{out.parent.name}: --method {m.get('method')} (first_token {st.get('first_token', 'n/a')}); rows "
          f"{c.get('n_rows_done')} of {c.get('n_expected_rows')} (complete: {c.get('complete')}); greedy "
          f"{g.get('agree')}/{g.get('n')} ({'PASS' if g.get('passed') else 'FAIL'}); dtype {m.get('dtype')}, "
          f"{len(m.get('fallbacks') or [])} fallback(s)")
    for cond, s in (m.get("method_summary") or {}).items():
        print(f"  {cond}: {s.get('n_rows')} rows, yes ratio {s.get('yes_ratio')}, {s.get('n_two_way_fallback')} "
              f"two-way fallback(s), s per forward {s.get('s_per_forward')}, s per row {s.get('mean_s_per_row')}")
EOF

printf '   %s\n' "${SUMMARY[@]}"
case "$FINAL" in
  0) echo "== done";;
  2) echo "== finished, but a method's greedy check is below 9/10 (H5); report it before using its rows";;
  124) echo "== stopped after MAX_HOURS=$MAX_HOURS h; resume in a new session (kaggle/README.md, section 6.3)";;
  3) echo "== stopped by the memory guard (rows kept); rerun the same cell to resume";;
  *) echo "== run_pope.py exited with status $FINAL; see that method's rows.log";;
esac
exit "$FINAL"
