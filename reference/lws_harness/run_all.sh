#!/bin/bash
# One command for the Mac runs. Usage:
#   ./run_all.sh check      # setup + tests + 50-question check against the smoke test (~15 min)
#   ./run_all.sh baseline   # POPE baselines, Qwen + InternVL
#   ./run_all.sh rq1        # RQ1 conditions, Qwen + InternVL
#   ./run_all.sh all        # everything above, in order
# Safe to stop (Ctrl-C) and rerun: finished questions are skipped.
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${1:-check}"
MODELS="qwen2.5-vl-3b internvl3-2b"

if [ ! -d .venv ]; then
  PY=""
  for c in python3.13 python3.12; do command -v "$c" >/dev/null && PY="$c" && break; done
  [ -z "$PY" ] && { echo "Need Python 3.12 or 3.13 (e.g. brew install python@3.13)"; exit 1; }
  "$PY" -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt

if [ "$STAGE" = check ] || [ "$STAGE" = all ]; then
  pytest -q tests
  caffeinate -i python run_pope.py --model qwen2.5-vl-3b --splits adversarial --conditions smoke \
      --limit 50 --out-dir results/check
  python analyze.py --results-dir results/check --out-dir results/check_analysis \
      --compare-smoke reference/smoke_results/smoke_qwen25vl3b.csv
fi
if [ "$STAGE" = baseline ] || [ "$STAGE" = all ]; then
  for m in $MODELS; do caffeinate -i python run_pope.py --model "$m" --conditions baseline; done
  python analyze.py
fi
if [ "$STAGE" = rq1 ] || [ "$STAGE" = all ]; then
  for m in $MODELS; do caffeinate -i python run_pope.py --model "$m" --conditions rq1; done
  python analyze.py
fi
echo "Done: $STAGE"
