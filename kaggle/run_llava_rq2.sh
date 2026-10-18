#!/usr/bin/env bash
# llava RQ2 on Kaggle (run R10; see kaggle/README.md, section 5): install the pinned libraries, print the
# environment and the GPUs, run scripts/run_rq2.py (resumable; eager attention, fp16, never bf16), then zip
# /kaggle/working/results into results.zip.
#
# Kaggle notebook cell (Accelerator "GPU T4 x2", Internet on, the rq2 bundle attached as a dataset):
#   !bash "$(find /kaggle/input -path '*kaggle/run_llava_rq2.sh' | head -1)"
#
# Optional environment overrides:
#   LIMIT=1            check run: only the first question (1 + n_layers forwards), written to
#                      /kaggle/working/results_check/ (never into the full run's rows.csv)
#   RESUME_FROM=<dir>  an earlier session's output: a directory holding rows.csv, or one holding
#                      results/llava/rq2/rows.csv (default: searched under /kaggle/input when the run has no rows)
#   MAX_HOURS=11       stop the run cleanly (SIGINT, rows already fsynced) after this many hours, so the
#                      results are zipped before Kaggle's 12 h session limit
#   MIN_FREE_GB=9      VRAM guard (GiB): with --device-map auto it is checked on every visible GPU
#
# Exit status: run_rq2.py's (0 done, 1 error before scoring, 3 stopped by the memory guard: rows kept, rerun to
# resume), 124 stopped at MAX_HOURS (resume in a new session), anything else a crash. results.zip is written in
# every case.
set -euo pipefail

WORK="${WORK:-/kaggle/working}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="${TMPDIR:-/tmp}/vlmhall_kaggle_rq2"  # outside /kaggle/working: the code copy is not part of the output
MAX_HOURS="${MAX_HOURS:-11}"
MIN_FREE_GB="${MIN_FREE_GB:-9}"
if [ -n "${LIMIT:-}" ]; then
  RESULTS_NAME=results_check
  OUT="$WORK/$RESULTS_NAME/llava/rq2_limit${LIMIT}/rows.csv"
else
  RESULTS_NAME=results
  OUT="$WORK/results/llava/rq2/rows.csv"
fi
OUT_DIR="$(dirname "$OUT")"

RUN=(python scripts/run_rq2.py --model llava --manifest pope_rq2_300 --device cuda --device-map auto --dtype float16 --out "$OUT")
RUN+=(--min-free-gb "$MIN_FREE_GB")
if [ -n "${LIMIT:-}" ]; then RUN+=(--limit "$LIMIT"); fi

# 1. Copy the bundle somewhere writable (/kaggle/input is read-only).
echo "== bundle: $SRC -> $CODE"
for d in vlmhall scripts manifests kaggle; do
  [ -d "$SRC/$d" ] || { echo "ERROR: $SRC/$d not found; is this the unzipped kaggle_llava_rq2 bundle?"; exit 1; }
done
for f in scripts/run_rq2.py manifests/pope_rq2_300.csv; do
  [ -f "$SRC/$f" ] || { echo "ERROR: $SRC/$f not found; is this the kaggle_llava_rq2 bundle (not rq1)?"; exit 1; }
done
if [ "$SRC" != "$CODE" ]; then
  if [ -e "$CODE" ] && [ ! -f "$CODE/kaggle/run_llava_rq2.sh" ]; then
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
        print(f"WARNING: GPU {i} has less than {min_free:g} GiB free; run_rq2.py will refuse to start")
if n < 2:
    print(f"WARNING: {n} GPU visible; llava-1.5-7b in fp16 (~13 GiB of weights) is meant for 'GPU T4 x2'")
EOF

# 4. Resume: bring in an earlier session's rows if this session has none.
if [ ! -f "$OUT" ] && [ -z "${LIMIT:-}" ]; then
  PREV=""
  if [ -n "${RESUME_FROM:-}" ]; then
    for cand in "$RESUME_FROM" "$RESUME_FROM/results/llava/rq2"; do
      if [ -z "$PREV" ] && [ -f "$cand/rows.csv" ]; then PREV="$cand"; fi
    done
    [ -n "$PREV" ] || { echo "ERROR: no rows.csv in RESUME_FROM=$RESUME_FROM"; exit 1; }
  else
    mapfile -t FOUND < <(find /kaggle/input -path '*results/llava/rq2/rows.csv' 2> /dev/null | sort)
    if [ "${#FOUND[@]}" -gt 1 ]; then
      printf 'ERROR: several earlier rows.csv under /kaggle/input:\n'; printf '  %s\n' "${FOUND[@]}"
      echo "Set RESUME_FROM to the one to continue."; exit 1
    fi
    if [ "${#FOUND[@]}" -eq 1 ]; then PREV="$(dirname "${FOUND[0]}")"; fi
  fi
  if [ -n "$PREV" ]; then
    echo "== resuming from $PREV ($(($(wc -l < "$PREV/rows.csv") - 1)) rows)"
    mkdir -p "$OUT_DIR"
    for f in rows.csv rows.meta.json rows.log; do
      if [ -f "$PREV/$f" ]; then cp "$PREV/$f" "$OUT_DIR/$f"; fi
    done
  fi
fi

# 5. Run (resumable: done keys are skipped; rows are fsynced per question).
echo "== ${RUN[*]}"
set +e
timeout --signal=INT --kill-after=10m "${MAX_HOURS}h" "${RUN[@]}"
STATUS=$?
set -e

# 6. Zip the results (and the environment printout) for download.
python - "$WORK" "$RESULTS_NAME" "$OUT" <<'EOF'
import json
import sys
import zipfile
from pathlib import Path

work, name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
archive = work / f"{name}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((work / name).rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(work).as_posix())
    env = work / "kaggle_env.txt"
    if env.is_file():
        z.write(env, env.name)
print(f"== wrote {archive} ({archive.stat().st_size / 1e6:.2f} MB)")
meta = out.with_name("rows.meta.json")
if meta.is_file():
    m = json.loads(meta.read_text(encoding="utf-8"))
    c, s = m.get("counts", {}), m.get("s_per_forward", {})
    print(f"rows {c.get('n_rows_done')} of {c.get('n_expected_rows')} (complete: {c.get('complete')}); questions "
          f"complete {c.get('n_questions_complete')} of {c.get('n_selected_questions')}; dtype {m.get('dtype')}, "
          f"{len(m.get('fallbacks') or [])} fallback(s); s per forward {s.get('unmasked')} unmasked, "
          f"{s.get('knockout')} knockout; s per question {s.get('per_question')}")
else:
    print(f"no {meta} yet (the run stopped before writing its meta)")
EOF

case "$STATUS" in
  0) echo "== done";;
  124) echo "== stopped after MAX_HOURS=$MAX_HOURS h; resume in a new session (kaggle/README.md, section 5)";;
  3) echo "== stopped by the memory guard (rows kept); rerun the same cell to resume";;
  *) echo "== run_rq2.py exited with status $STATUS; see $OUT_DIR/rows.log";;
esac
exit "$STATUS"
