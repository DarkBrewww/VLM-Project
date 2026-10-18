#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
LOG=diag_log.txt; : > "$LOG"
for s in mps processor cpu cpu_then_mps direct_mps datasets_then_mps; do
  echo "===== $s" | tee -a "$LOG"
  python -X faulthandler diagnose.py "$s" 2>&1 | tee -a "$LOG"
  echo "exit code: ${PIPESTATUS[0]}" | tee -a "$LOG"
done
echo "Diagnose finished. You can close this window."
