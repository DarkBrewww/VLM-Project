#!/bin/bash
cd "$(dirname "$0")"
bash run_all.sh check 2>&1 | tee check_log.txt
echo; echo "Finished. Output saved to check_log.txt. You can close this window."
