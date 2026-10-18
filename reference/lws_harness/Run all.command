#!/bin/bash
cd "$(dirname "$0")"
bash run_all.sh all 2>&1 | tee all_log.txt
echo; echo "Finished. Output saved to all_log.txt. You can close this window."
