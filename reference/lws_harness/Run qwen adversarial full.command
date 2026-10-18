#!/bin/bash
# Qwen2.5-VL-3B on all 3,000 POPE adversarial questions, all seven conditions, float32.
# About 5-6 hours. Run it after "Run qwen fp32.command" has finished. Safe to stop and rerun.
cd "$(dirname "$0")"
source .venv/bin/activate
{
  caffeinate -i python run_pope.py --model qwen2.5-vl-3b --splits adversarial --n all --conditions rq1 \
      --dtype float32 --out-dir results/pope_adv_full \
  && python analyze.py --results-dir results/pope_adv_full --out-dir results/analysis_adv_full
} 2>&1 | tee qwen_adv_full_log.txt
echo "Finished. You can close this window."
