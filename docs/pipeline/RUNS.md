# RUNS: Phase 4 (reduced scope)
Earlier runs: docs/pipeline/archive/phase0_RUNS.md, phase1_2_RUNS.md (R0-R10), phase3_RUNS.md (R11-R16 DONE, R17 DEFERRED).
Run logs: docs/pipeline/logs/<ID>*.log. Commands for Git Bash from the project root. The lead commits before each full run. Every full run needs the user's "run <ID>".
Totals (lead estimates; LIMIT checks set the real numbers):
- Laptop GPU about 13-16 h (R18, R19, R21). The laptop runs one job at a time, and the user's gaming blocks it.
- Kaggle T4 x2 about 22-25 h (R20) of the 30 GPU-h weekly quota. Kaggle allows 2 batch sessions at once of up to 12 h each, so R20 needs at least 2 sessions.

## R18: qwen POPE with VCD and PAI (R4.5; laptop)
- Command: `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_full_9000 --method vcd --out results/qwen/rq4/vcd > docs/pipeline/logs/R18_vcd.log 2>&1; .venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_full_9000 --method pai --out results/qwen/rq4/pai > docs/pipeline/logs/R18_pai.log 2>&1`
- Machine: Manush laptop GPU · Manifest: pope_full_9000 (the analysis drops pope_tune_500) · Output: results/qwen/rq4/{vcd,pai}/ · Est.: 2-3 h
  - vcd: logit scoring with 2 forwards, plus vcd_sample's short sampled answers.
  - pai: eager attention plus CFG.
- Depends on: none (P3-4 code; settings as llava's: VCD alpha 1, beta 0.2, noise 500; PAI alpha 0.2, gamma 1.1, layers 2..36)
- Check before the full run: `--limit 5` on each method, read s per item.
- 2026-11-15 (user: "Run r18"). Builder P4-1 is editing vlmhall/decoding at the same time, so R18 runs from a clean export of commit 0f28ab1 (`git archive 0f28ab1 | tar -x -C checks/r18_src_0f28ab1`, git-ignored; SNAPSHOT_COMMIT file inside).
  - The scripts put their own folder first on sys.path, so the snapshot's vlmhall is used.
  - `VLMHALL_DATA_CACHE` points at the main checks/data_cache, and `--out` points at the main results/ folder.
  - Without a .git folder, rows.meta.json records git_commit None (as with the Kaggle bundles); the commit is recorded here.
  - Builder P4-1 was told to stay off the GPU until R18 ends.
- LIMIT check, 5 questions each (checks/r18_limit/): vcd 0.68 s per question (vcd 0.215 + vcd_sample 0.434 s per forward), greedy check 5/5 PASS; pai 0.30 s per question, greedy check 5/5 PASS; 7.02 GiB allocated, 3.64 GiB free. Projected about 1.7 h + 0.75 h.
- Started in the background (start time in docs/pipeline/logs/R18.start), vcd then pai; logs R18_vcd.log, R18_pai.log.
- Status: RUNNING

## R19: qwen benchmarks with VCD and PAI (R4.5; laptop)
- Command: `.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method vcd --out results/qwen/bench > docs/pipeline/logs/R19_vcd.log 2>&1; .venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method pai --out results/qwen/bench > docs/pipeline/logs/R19_pai.log 2>&1` (writes results/qwen/bench/<benchmark>_<method>/)
- Machine: Manush laptop GPU · Manifests: the six frozen benchmark manifests · Est.: 8-10 h with P4-1's cache (about 30 h without)
  - yes/no items: about 17,500 x 2 methods.
  - CHAIR-500 and AMBER generative captions (qwen mean 151 tokens).
- Depends on: P4-1
- Status: QUEUED

## R20: llava Phase 4 on Kaggle (R4.5, R3 final, H9; lead via Chrome)
- Command: bundle `.venv/Scripts/python scripts/make_kaggle_bundle.py --job phase4` (P4-3); on Kaggle `JOB=<job> bash kaggle/run_llava_phase4.sh`. Jobs and estimates:
  - greedy9000: about 1.5 h;
  - features: about 4-5 h (pope_analysis_1500 + amber_disc, eager attention);
  - bench_pai: about 8-9 h;
  - bench_vcd: about 9-10 h.
- Machine: Kaggle GPU T4 x2 · Output, via import_kaggle_results.py: results/llava/rq4/greedy/, results/llava/rq3_features/, results/llava/bench/<benchmark>_<method>/ · Est.: 22-25 h in total
- Depends on: P4-3
- Quota check before committing: the lead reads the remaining weekly GPU hours on Kaggle. If they are below the job sizes, the fallback is decision 1 in the plan: drop AMBER discriminative and generative from llava's VCD/PAI, which saves about 14 h.
- Status: QUEUED

## R21: qwen and internvl RQ3 one-pass features (R3 final; laptop)
- Command: `.venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest pope_full_9000 --out results/qwen/rq3_features/pope_full_9000 > docs/pipeline/logs/R21_qwen_pope.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest amber_disc --out results/qwen/rq3_features/amber_disc > docs/pipeline/logs/R21_qwen_amber.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest pope_analysis_1500 --out results/internvl/rq3_features/pope_analysis_1500 > docs/pipeline/logs/R21_internvl_pope.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest amber_disc --out results/internvl/rq3_features/amber_disc > docs/pipeline/logs/R21_internvl_amber.log 2>&1`
- Machine: Manush laptop GPU · Est.: about 2.5 h (qwen 9,000 + 14,216 eager passes; internvl 1,500 + 14,216)
- Depends on: P4-2
- Status: QUEUED
