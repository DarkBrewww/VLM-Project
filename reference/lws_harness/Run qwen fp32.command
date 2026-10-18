#!/bin/bash
# Re-scores Qwen's float16 rows in float32 so every Qwen row (with_image and all six
# counterfactuals) uses the same precision. About 30-35 minutes. Safe to stop and rerun.
cd "$(dirname "$0")"
source .venv/bin/activate
{
  CSV=results/pope/qwen2.5-vl-3b.csv
  [ -f results/pope/qwen2.5-vl-3b.fp16-backup.csv ] || cp "$CSV" results/pope/qwen2.5-vl-3b.fp16-backup.csv
  python - "$CSV" <<'PY'
import sys, pandas as pd
p = sys.argv[1]
df = pd.read_csv(p, dtype=str, keep_default_na=False)
keep = df[df["dtype"] != "float16"]
print(f"removing {len(df) - len(keep)} float16 rows; {len(keep)} float32 rows kept")
keep.to_csv(p, index=False, lineterminator="\n")
PY
  caffeinate -i python run_pope.py --model qwen2.5-vl-3b --conditions rq1 --dtype float32 && python analyze.py
} 2>&1 | tee qwen_fp32_log.txt
echo "Finished. You can close this window."
