# RUNS: Phase 0
Phase 0 has no full experiment runs. These are the long (> 10 min possible), network-bound setup steps plus one optional human check.
Run logs: docs/pipeline/logs/<ID>.log. Commands are for Git Bash from the project root.

---
## R0: Create venv and install the approved packages
- Command: `mkdir -p docs/pipeline/logs && { py -3.12 -m venv .venv && .venv/Scripts/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130 && .venv/Scripts/python -m pip install -r smoke_test/requirements.txt && .venv/Scripts/python -m pip install pytest ruff scikit-learn matplotlib && .venv/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"; } > docs/pipeline/logs/R0.log 2>&1`
- Machine: Manush laptop
- Manifest: n/a
- Output: .venv/, docs/pipeline/logs/R0.log
- Est. time: 10–20 min (≈ 3 GB torch wheel, network-bound; 0 GPU-h)
- Depends on: "go" (given Oct 17)
- Started: 2026-10-17T23:46:14Z (lead, background; authorised by the second "Go")
- Finished: 2026-10-17T23:48Z (exit 0; torch 2.14.1+cu130, CUDA True, RTX 5070 Ti Laptop, 11.56 of 12.82 GB free)
- Status: DONE

## R1: Prefetch the qwen weights and POPE into the default HF cache
- Command: `.venv/Scripts/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct')); from datasets import load_dataset; ds = load_dataset('lmms-lab/POPE', split='test'); print(len(ds), ds.column_names)" > docs/pipeline/logs/R1.log 2>&1`
- Machine: Manush laptop. Writes ≈ 9 GB to C:\Users\Manush\.cache\huggingface (outside the project root).
- Manifest: n/a
- Output: HF cache; docs/pipeline/logs/R1.log (expect "9000")
- Est. time: 5–20 min (network-bound; 0 GPU-h)
- Depends on: R0 (DONE)
- Started: 2026-10-18T00:11:24Z (lead, background; user granted full approval for project work in this session)
- Finished: 2026-10-18T00:14Z (exit 0; POPE test 9000 rows, expected columns; HF cache 8.7 GB)
- Status: DONE

## R2: Speed and regression check on Adwait's laptop (HUMAN, optional)
- Command (Adwait, after copying the project without .venv/ and results/): `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original,no_image --limit 20 --out results/qwen/regression20_adwait/rows.csv && .venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20_adwait/rows.csv --limit 20 --out results/qwen/regression20_adwait/regression.json`
- Machine: Adwait laptop (HUMAN). Set *Prefer No Sysmem Fallback* first; send back results/qwen/regression20_adwait/.
- Manifest: pope_analysis_1500 (first 20 adversarial)
- Output: results/qwen/regression20_adwait/
- Est. time: ≈ 5 min after the model download
- Depends on: T7
- Purpose: decides whether qwen full runs (Phase 1) go to Adwait's laptop or stay on Manush's (PLAN rerouting rule).
- Status: DEFERRED to Phase 1 by the user (2026-10-17); qwen and internvl full runs go to Manush laptop (0.119 s per image forward, H10 pass)
