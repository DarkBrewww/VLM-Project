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
- Finished: vcd exit 0 at 16:07:17Z (0.58 s per question), pai exit 0 at 16:35:52Z (0.19 s per question); 1 h 56 min in total.
- Lead validation (pandas, keep_default_na=False):
  - vcd 18,000 rows = 9,000 vcd + 9,000 vcd_sample; pai 9,000 rows; each condition's (split, question_id) set equals pope_full_9000's, no duplicates, 0 numeric NaN.
  - Greedy check 10/10 PASS on both.
  - Check table (analyze_rq4_full --model qwen --model llava --out checks/p4_4_r18): qwen POPE n 8,500 for every method. Lead spot-check: qwen vcd pooled on the 8,500, recomputed independently, acc 0.862588 / F1 0.850830 = the table.
  - The registered rows come from the final results/rq4_full table after R19/R20.
- Status: DONE (2026-11-15)

## R19: qwen benchmarks with VCD and PAI (R4.5; laptop)
- Command: `.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method vcd --out results/qwen/bench > docs/pipeline/logs/R19_vcd.log 2>&1; .venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method pai --out results/qwen/bench > docs/pipeline/logs/R19_pai.log 2>&1` (writes results/qwen/bench/<benchmark>_<method>/)
- Machine: Manush laptop GPU · Manifests: the six frozen benchmark manifests · Est.: 8-10 h with P4-1's cache (about 30 h without)
  - yes/no items: about 17,500 x 2 methods.
  - CHAIR-500 and AMBER generative captions (qwen mean 151 tokens).
- Depends on: P4-1
- Estimate recomputed 2026-11-15 from the P4-1 check and R18 rates, about 9-10 h:
  - yes/no items (mme_perception 2,114, hallusionbench 1,129, amber_disc 14,216): vcd about 1.5-2.8 h, pai about 0.9 h;
  - chair_500 (64 tokens): vcd 3.3 s per item, about 0.5 h; pai 4.5 s per item, about 0.6 h;
  - amber_gen (1,004 items, greedy mean 151 tokens, cap 2048): vcd 0.052 s per token, about 2.2 h; pai 0.070 s per token, about 3 h;
  - vqav2_1000 (16-token cap): a few minutes.
  - Main uncertainty: description length under VCD sampling (greedy already hit the 2,048 cap once).
- Check before the full run: `--limit 5` per method into checks/r19_limit/, read s per item and mean new tokens on amber_gen.
- 2026-11-15, user: "Run whatever you want i am not using my laptop for now" (taken as the go for R19, R20 and R21).
- Runs from a clean export of a265d89, as R18: checks/r19r21_src_a265d89, made with `git -c core.autocrlf=false archive a265d89 | tar -x`. A first export without that flag gave CRLF text files, and the CHAIR scorer refused external/chair_synonyms.txt on its sha256. After the re-export, all 615 files are byte-identical to the a265d89 blobs. VLMHALL_DATA_CACHE = main checks/data_cache; `--out` = main results/qwen/bench.
- LIMIT check, 5 items per benchmark (checks/r19_limit/), greedy check 5/5 PASS on the three yes/no benchmarks for both methods:
  - s per item, vcd / pai: yes/no 0.21-0.22 / 0.14-0.15; vqav2 0.34 / 0.27; chair_500 3.5 / 4.6; amber_gen 16.3 / 14.0.
  - amber_gen new tokens on these 5 items: vcd 231, 552, 517, 91, 310; pai 99, 304, 369, 82, 109; greedy 84, 347, 288, 121, 582. These 5 items run longer than the greedy mean (151).
  - chair_500 scoring failed on the first export (above); rescored with --score-only after the re-export: exit 0.
  - Projection: vcd about 4-5 h, pai about 3-4 h.
- Started in the background after R21 in the same chain (checks/r21_r19_chain.sh; start time in docs/pipeline/logs/R19.start; logs R19_vcd.log, R19_pai.log). Between steps the chain waits while Valorant is running.
- 2026-11-15 21:32Z: PAUSED on the user's "Stop" (Valorant running). The lead stopped the chain and killed the run_bench processes at amber_disc 8,500/14,216 of the vcd step (MME and HallusionBench vcd complete; log END exit 127). Resume = restart the chain's R19 steps from the same snapshot; ResumableCSV skips written rows. Check the last amber_disc_vcd row is intact on resume.
- 2026-11-15 23:51Z: resumed on the user's "resume" with checks/r19_resume.sh (same snapshot and env; logs append to R19_vcd.log / R19_pai.log). The partial rows parsed cleanly before the restart (mme 2,114, hallusionbench 1,129, amber_disc 8,515; no malformed rows); the run logged "resuming: 8515 rows already" and continued with the remaining 5,701 amber_disc items.
- 2026-11-16 03:20Z, user: "we will complete till 12:30 and not run laptop overnight". The vcd step (amber_gen 650/1,004 at 03:16Z; then chair_500, vqav2_1000) finishes as planned, about 05:30Z (12:30 AM EST); pai is held until the user says to run it. The lead killed only the chain bash (PID 46468, `taskkill /F` without /T) so it cannot start pai. The vcd python (69484 launcher, 69444 interpreter) keeps running, and a background watcher reports when it exits. To run pai later: `step R19_pai` from checks/r19_resume.sh alone (same snapshot and env, log appends). The *_pai rows.csv files are header-only after the 23:53Z OOM, so it starts from 0 rows. Estimate about 5.5 h.
- 2026-11-16 04:36Z: the vcd python crashed (OSError 1455 on the float32 reload for chair_500 q477671; incident log). amber_gen_vcd was complete. Resumed 04:40Z with checks/r19_vcd_resume2.sh (vcd only; hard stop 05:45Z; stops if Valorant starts).
- 2026-11-16 04:38Z: resume2 failed at once (the fp16 probe ran on chair_500 q477671 and the fp32 load hit OSError 1455). 04:40-04:47Z resume3 (checks/r19_vcd_resume3.sh, `--benchmark vqav2_1000,chair_500`): fp16 probe finite on vqav2; vqav2_1000_vcd done, 1,000 rows, keys equal the manifest, 0 duplicates, the all-empty columns equal greedy's, no partially empty column; then the per-item fp32 reload for chair_500 q477671 hit OSError 1455 again (exit 1, 04:47:21Z). No python left; laptop idle per the user.
- vcd state: mme_perception 2,114, hallusionbench 1,129, amber_disc 14,216, amber_gen 1,004, vqav2_1000 1,000 complete; chair_500 73 of 500 (same checks pass). Not yet scored (`--score-only` later, CPU).
- Next (when the user allows the laptop again): free memory first (a restart clears the ~8 GB of unattributed commit), then `--benchmark chair_500 --method vcd` resume. Its probe runs on q477671 (non-finite in fp16), so either pass a probe-safe order or check the fp32-for-all consequence first; about 30 min. Then pai (about 5.5 h) on the user's go.
- 2026-11-17 22:50Z, user: "go" (laptop restarted 22:47Z; commit free 15.4 of 32.8 GB). checks/r19_finish.sh (same snapshot and env; logs append; stops the chain if Valorant starts) runs, in order:
  1. vcd chair_500 q477671 alone: `--benchmark chair_500 --method vcd --dtype float32 --limit 74`. The first 73 rows exist, so manifest position 73 (q477671) is the only item; a fresh process loads fp32 once, which is the per-item fallback dtype. No probe on that item in fp16, so no in-process reload.
  2. vcd chair_500 rest: `--benchmark chair_500 --method vcd` (fp16 probe on positions 74+; per-item fallback as usual).
  3. pai chair_500 first 73 (`--limit 73`), then position 73 with auto dtype (`--limit 74`); only if that ends with OSError 1455, q477671 alone with `--dtype float32 --limit 74`.
  4. pai rest: `--benchmark all --method pai` (its probe runs on mme_perception; chair_500 resumes at position 74).
  Rows carry a dtype column, and rows.meta.json appends each run to its "runs" list, so q477671's fp32 row stays traceable. Not a protocol change: the per-item fallback rule is applied in a separate process.
- Step 1 result (22:51-22:55Z): fp32 loaded in 16.3 s; probe finite in fp32; q477671 written (chair_500_vcd now 74 rows: 73 float16 + 1 float32, as greedy's q477671 row is float32). Two image forwards took about 56 s each (fp32 weights, 14.0 GiB, spill past the 11.94 GiB GPU into system RAM); 118 s for the item. The memory guard then saw 0.00 GiB free and stopped the run with exit 3 after its only item ("74 of 74 rows done"; rows.meta.json records the run and the abort). The chain counted exit 3 as a failure and stopped; continued at 22:56Z with checks/r19_finish2.sh (steps 2-4; a guard stop after the last item of a --limit 74 run counts as done).
- Step 2 (22:56-23:23Z): chair_500 vcd rest, fp16 probe finite, 426 rows at 3.78 s per item, no further fallback; exit 0. vcd DONE.
- vcd checks (lead): all six rows files have every manifest key, 0 missing, 0 extra, 0 duplicates; dtypes float16 except chair_500 q477671 (float32, as greedy's). Columns empty only for greedy are the vcd plausibility columns (yes_plausible, no_plausible, two_way_fallback); hallusionbench leaves them empty on exactly its 178 no-image items (method_applied 0); greedy_text is filled on the 10 greedy-check items.
- Scored on CPU: `run_bench.py --model qwen --benchmark all --method vcd --score-only` (log R19_vcd_score.log), exit 0. The five rows folders whose runs were stopped or crashed had no rows.meta.json (it is written when a run ends). The analysis reads it for the machine type. A zero-item rerun of the same command (`--benchmark mme_perception,hallusionbench,amber_disc,amber_gen,vqav2_1000 --method vcd`, CUDA visible, no model loaded, 0 rows written; logged in R19_vcd.log) wrote them, with greedy check 10/10 PASS on the three yes/no benchmarks and the same scores. The producing runs are in R19_vcd.log; all ran on the laptop RTX 5070 Ti Laptop GPU.
- Step 3 (pai chair_500): first 73 (23:23-23:30Z, fp16 probe finite, 4.75 s per item, exit 0); q477671 (`--limit 74`, auto dtype): fp16 probe non-finite, in-process fp32 reload succeeded after the reboot, row written (74 of 74), then the memory guard exit 3 (counted as done). Step 4 `--benchmark all --method pai` started 23:30:57Z; projected about 5.6 h (amber_gen about 3.9 h), so about 05:05Z.
- Analysis plumbing check while pai runs (CPU): `analyze_rq4_full.py --model qwen --model llava --limit 200 --n-boot 200 --out checks/p4_final_limit`, exit 0 in 41 s, 644 rows; inputs listed with status and machine (qwen pai partial or missing as expected mid-run; llava amber vcd/pai missing as planned); latency rows computed. POPE random/popular are missing only because the limit keeps the first 200 manifest questions (adversarial).
- Paused 2026-11-18 01:47Z (user: "stop and save everythign"): chain bash and run_bench python killed (bash first). pai rows saved: mme_perception 2,114/2,114, hallusionbench 1,129/1,129, amber_disc 14,216/14,216 (all float16), amber_gen 368/1,004, chair_500 74/500, vqav2_1000 0/1,000. Left: about 2.2 h amber_gen (12.7 s per item), 35 min chair_500 (4.9 s), 5 min vqav2. No rows.meta.json yet for the five folders the stopped run wrote (written when a run ends; same zero-item rerun as for vcd after the last item).
- Resume: a fresh `--benchmark all --method pai` (ResumableCSV skips the written rows; its fp16 probe runs on amber_gen's next items, not q477671, which is already written), with the same Valorant stop as checks/r19_finish2.sh.
- 2026-11-18 (user: "go"): resumed with checks/r19_resume_pai.sh (`--benchmark all --method pai`; stops on a Valorant start, exit 4, or if the fp16 probe falls back to float32, exit 5). Log R19_pai.log ("START R19_pai_resume 2026-11-18T03:24:53Z"). Resumed at amber_gen 368, chair_500 74, vqav2_1000 0; fp16 probe finite. Projected end about 06:20Z (amber_gen about 2.2 h, chair_500 35 min, vqav2 5 min).
- Paused 2026-11-18 03:49Z (user: "Stop"): resume bash and run_bench python killed (bash first). pai rows: amber_gen 481/1,004, chair_500 74/500, vqav2_1000 0/1,000; the other three complete. Left: about 1.8 h amber_gen, 35 min chair_500, 5 min vqav2. Resume: rerun checks/r19_resume_pai.sh (resumes from the written rows).
- Status: PAUSED (pai: 3 of 6 complete, amber_gen 481/1,004; vcd DONE)

## R20: llava Phase 4 on Kaggle (R4.5, R3 final, H9; lead via Chrome)
- Command: bundle `.venv/Scripts/python scripts/make_kaggle_bundle.py --job phase4` (P4-3); on Kaggle `JOB=<job> bash kaggle/run_llava_phase4.sh`. Jobs and estimates:
  - greedy9000: about 1.5 h;
  - features: about 4-5 h (pope_analysis_1500 + amber_disc, eager attention);
  - bench_pai: about 8-9 h;
  - bench_vcd: about 9-10 h.
- Machine: Kaggle GPU T4 x2 · Output, via import_kaggle_results.py: results/llava/rq4/greedy/, results/llava/rq3_features/, results/llava/bench/<benchmark>_<method>/ · Est.: 22-25 h in total
- Depends on: P4-3
- Quota check before committing: the lead reads the remaining weekly GPU hours on Kaggle. If they are below the job sizes, the fallback is decision 1 in the plan: drop AMBER discriminative and generative from llava's VCD/PAI, which saves about 14 h.
- 2026-11-15 quota check (kaggle.com/settings, lead via Chrome): Kaggle GPU 14:03 of 30 h used, about 16 h left this week. That is below 22-25 h, so the fallback applies: bench_vcd and bench_pai run BENCHMARK=mme_perception,hallusionbench,chair_500,vqav2_1000 (no AMBER). Planned about 11 h: greedy9000 (1.5 h) + features (4-5 h, keeps amber_disc for the R3 AMBER test) in one session, bench_vcd + bench_pai in a second. AMBER for llava's VCD/PAI is added only if quota resets before the freeze.
- User go: "Run whatever you want i am not using my laptop for now" (2026-11-15).
- Bundle: dist/kaggle_llava_phase4.zip, 72 files, 0.855 MB, sha256 2f7fe8f652ae22bf0f9eeb564245aa2e21bdfdeb91f2c4ed2218943306efb5b9, commit 02b4bd7, git_dirty false. Uploaded by the lead via Chrome as the private dataset manushpatel08/vlmhall-kaggle-llava-phase4 (Kaggle shows 72 files).
- Two committed versions (Save & Run All, GPU T4 x2, Internet on), each a %%bash cell that runs the LIMIT=5 checks first and starts the full runs only if both checks exit 0:
  - A, about 17:5x UTC: manushpatel08/notebook1f2595afdb Version 2 "R20 A: greedy9000 + features (LIMIT then full)" (inputs: phase4, AMBER parts, llava-bench). Cell: join the AMBER parts and check sha256 b4b95686...489c, unzip to /tmp/amber; `LIMIT=5 JOB=greedy9000` && `LIMIT=5 JOB=features AMBER_IMAGES=/tmp/amber/image`; then `JOB=greedy9000`; `JOB=features AMBER_IMAGES=/tmp/amber/image`. Kaggle: Running at once.
  - B: manushpatel08/notebookcb32997497 Version 2 "R20 B: bench vcd + pai, no AMBER (LIMIT then full)" (inputs: phase4, rq4repro). Cell: B=mme_perception,hallusionbench,chair_500,vqav2_1000; `LIMIT=5 JOB=bench_vcd BENCHMARK=$B` && `LIMIT=5 JOB=bench_pai BENCHMARK=$B`; then `JOB=bench_vcd BENCHMARK=$B`; `JOB=bench_pai BENCHMARK=$B`. Kaggle: Queued at submission and still Queued after 38 min (as R15 Version 1 in Phase 3). The lead stopped it (never ran; "Cancelled") and saved Version 3 "R20 B resubmit: bench vcd + pai, no AMBER" (same cell, same inputs, GPU T4 x2) at about 18:30 UTC; Kaggle showed "Running: just now".
  - The %%bash cell's output does not appear in Kaggle's live log; progress is read from the log after the version ends. A was still Running after 41 min, so its two LIMIT checks did not fail (a failure exits the cell).
- Projection from R14-R16 Kaggle rates: A about 1.3 h + 3 h; B about 2.5 h + 2.3 h.
- Finished: A Version 2 "Successfully ran in 15476.7s" (4.3 h; output 37.28 MB); B Version 3 "Successfully ran in 19035.7s" (5.3 h; output 5.61 MB). Downloaded results.zip by the lead via Chrome: dist/kaggle_out_R20A/results.zip (10,350,322 bytes), dist/kaggle_out_R20B/results.zip (612,993 bytes).
- Import (lead, 2026-11-15/16): `import_kaggle_results.py --zip <A|B> --model llava ... --dry-run`, then the same without --dry-run, for 11 sets: rq4 greedy pope_full_9000 (9,000 rows); rq3_features pope_analysis_1500 (1,500) and amber_disc (14,216); bench vcd and pai for mme_perception (2,114), hallusionbench (1,129), chair_500 (500), vqav2_1000 (1,000). All 11: missing 0, extra 0, duplicate 0, non-finite 0, wrong visual tokens 0; greedy 10/10 PASS where the meta has a greedy check (chair_500 and vqav2_1000: n/a).
- P4-3 follow-up (llava p_yes vs results/llava/rq1, condition original, same 1,500 questions): rq3_features max |dp| 0.0109, mean 6.5e-4, 0 answer flips; rq4 greedy max |dp| 0.0098, 0 flips. llava AMBER accuracy from the features rows 0.809, equal to the R14 category accuracies weighted by n.
- Not run (quota fallback): llava VCD/PAI on amber_disc and amber_gen.
- Status: DONE

## R21: qwen and internvl RQ3 one-pass features (R3 final; laptop)
- Command: `.venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest pope_full_9000 --out results/qwen/rq3_features/pope_full_9000 > docs/pipeline/logs/R21_qwen_pope.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest amber_disc --out results/qwen/rq3_features/amber_disc > docs/pipeline/logs/R21_qwen_amber.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest pope_analysis_1500 --out results/internvl/rq3_features/pope_analysis_1500 > docs/pipeline/logs/R21_internvl_pope.log 2>&1; .venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest amber_disc --out results/internvl/rq3_features/amber_disc > docs/pipeline/logs/R21_internvl_amber.log 2>&1`
- Machine: Manush laptop GPU · Est.: about 2.5 h (qwen 9,000 + 14,216 eager passes; internvl 1,500 + 14,216)
  - From the P4-2 check rates: qwen 0.12 s per forward + 0.05 s per lens, 23,216 questions, about 1.1 h; internvl (float32 fallback) 0.18 + 0.067 s, 15,716 questions, about 1.1 h.
- Depends on: P4-2
- 2026-11-15 (user: "Run whatever you want i am not using my laptop for now"). Same snapshot and chain as R19 (checks/r19r21_src_a265d89, checks/r21_r19_chain.sh); R21 runs first because P4-5 needs its rows. The LIMIT check is P4-2's GPU check (same commands, --limit 5). Start time in docs/pipeline/logs/R21.start; logs R21_<model>_<manifest>.log.
- Finished (END exit 0 in each log): qwen pope 17:45:52Z, qwen amber 18:47:47Z, internvl pope 18:56:40Z, internvl amber 20:33:03Z; 3 h 23 min in all (internvl AMBER in float32 took 1 h 36 min of it).
- Checks (lead, 2026-11-15): rows 9,000 / 14,216 / 1,500 / 14,216, keys equal to the manifests, no duplicates; no NaN in any numeric column (item_key is empty on AMBER by design; greedy_text is filled only on the 10 greedy-check rows). Greedy check 10/10 in all four. Eager vs reference sdpa p_yes, max |diff|: qwen pope 0.0074, qwen amber 0.0177, internvl pope 0.0147, internvl amber 0.0277 (4 of 14,216 over 0.02; float32 eager vs the fp16 sdpa reference). qwen AMBER accuracy 0.8840, equal to the R12 baseline (88.4).
- Status: DONE
