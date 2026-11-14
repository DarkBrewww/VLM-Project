# RUNS: Phase 1 and Phase 2 (all DONE; nothing queued or running as of 2026-10-20)
Phase 0 runs: docs/pipeline/archive/phase0_RUNS.md (R0, R1 DONE; R2 deferred, optional, Adwait).
Run logs: docs/pipeline/logs/<ID>.log. Commands for Git Bash from the project root. The lead commits to git before each full run.
GPU total, Manush laptop: about 3 h (R4 ≈ 2 h, R6 ≈ 0.5 h, R5 ≈ 0.1 h, quick checks ≈ 0.3 h). Kaggle T4: about 2 h (R7). Network: R3.

---
## R3: Prefetch internvl and llava weights into the HF cache
- Command: `.venv/Scripts/python -c "from huggingface_hub import snapshot_download as s; print(s('OpenGVLab/InternVL3-2B-hf')); print(s('llava-hf/llava-1.5-7b-hf'))" > docs/pipeline/logs/R3.log 2>&1`
- Machine: Manush laptop (≈ 18 GB to C:\Users\Manush\.cache\huggingface; 100 GB free)
- Output: HF cache · Est. time: 5–20 min (network; 0 GPU-h)
- Depends on: none
- Started: 2026-10-18T01:10:05Z (lead, background)
- Finished: 2026-10-18T01:17Z (exit 0; internvl 4.0 GB, llava 14 GB in the HF cache)
- Status: DONE

## R4: qwen RQ1 on pope_full_9000 (all seven conditions)
- Command: `.venv/Scripts/python scripts/run_rq1.py --model qwen --manifest pope_full_9000 --out results/qwen/rq1/rows.csv > docs/pipeline/logs/R4.log 2>&1`
- Machine: Manush laptop (close Chrome/games; guard 9 GiB)
- Manifest: pope_full_9000 (its pope_analysis_1500 subset is used for the 3-model comparison)
- Output: results/qwen/rq1/ (63,000 rows) · Est. time: ≈ 2 h (9,000 × (6 × 0.119 s + 0.026 s) plus image prep)
- Depends on: P1-1, P1-2
- Started: 2026-10-18T01:40:50Z (lead, background, commit 8b759a8; GPU 2.1 GiB used by apps at start)
- Progress 21:41 local: 1.22 s per question over the first 25 (ETA 182 min incl. warm-up/greedy check; CPU shared with P1-4 llava CPU check). Greedy check logged 1 disagreement (adversarial q1 shuffle4, p_yes 0.525, borderline).
- Paused 2026-10-17 21:54:28 local by the lead (user asked to stop for the day): 6,258 rows = 894 of 9,000 questions x 7 conditions, all complete, 0 NaN, 0 duplicate keys. No rows.meta.json yet (meta is written at the end of a run); these rows were produced by commit 8b759a8.
- Resume: rerun the same command (done keys are skipped). Before resuming, if vlmhall/models.py or scripts/run_pope.py changed since 8b759a8, rescore 10 questions into checks/ and confirm they equal the first 10 in results/qwen/rq1/rows.csv bit-exactly.
- Resume check 2026-10-18: models.py changed 8b759a8 -> 741a527 (llava branch); lead rescored the first 10 questions of pope_full_9000 into checks/qwen_resume10/: 70/70 rows bit-identical to R4 (p_yes, yes/no logits, answers, n_visual_tokens).
- Resumed: 2026-10-18T14:07:15Z (lead, background, commit 741a527, log docs/pipeline/logs/R4_resume.log)
- Stopped by the lead 2026-10-18 10:26 local: from ~10:21 every image forward took ~1.7 s (170 SLOW CUDA warnings) with VRAM at 11.7/12.2 GB. After the stop VRAM fell to 1.4 GB, so the R4 process itself had grown from ~7.4 GB (~200 questions into the segment) to ~10.3 GB (~800): a GPU memory leak in the runner, then Windows sysmem spill (S1). Rows at stop: 11,830 = 1,690 questions x 7, all complete, 0 NaN, 0 dup keys. Rows are deterministic (resume check), so the slow rows are valid.
- Resume after P1-9 (leak fix) with the same command, then re-check that the first 10 questions stay bit-identical.
- Cause found by P1-9: not a leak; a sticky fp16->fp32 fallback after a NaN on q1658 loaded fp32 (~14 GiB) on the 12 GiB GPU. Rows q1658-q1690 (33 questions, 231 rows) are fp32 and labelled in the dtype column; kept (lead decision, see incident log).
- Resume check 2 (commit 1573004): 10 questions rescored into checks/qwen_resume10b/: 70/70 bit-identical; memory 7.02/7.10 GiB after warm-up.
- Resumed again: 2026-10-18T14:59:05Z (lead, background, commit 1573004; working tree dirty only in vlmhall/manifests.py from P2-3a, which R4 does not use for scoring; log docs/pipeline/logs/R4_resume2.log)
- Finished 2026-10-18 12:49 local (exit 0). Validated by the lead: 63,000 rows = 9,000 questions x 7 conditions, every pope_full_9000 key present, 0 extra, 0 NaN p_yes/logits, 0 duplicate keys; dtype fp16 62,720 / fp32 280 (40 questions: q1658-q1690 from the old sticky fallback + 7 per-question NaN rescorings); greedy 69/70 PASS; mean s per forward (last segment) image 0.137, text 0.030.
- Provenance: segment 1 commit 8b759a8 (894 questions), segment 2 commit 741a527 (796), segment 3 commit 1573004 (7,310; the only one in rows.meta.json runs[] because the first two were stopped before meta was written). Bit-exact 10-question checks before segments 2 and 3 passed (checks/qwen_resume10, checks/qwen_resume10b).
- Status: DONE

## R5: qwen R1.5 native resolution, 300 questions
- Command: `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original --image-mode native --limit-per-split 100 --out results/qwen/rq1_native300/rows.csv > docs/pipeline/logs/R5.log 2>&1`
- Machine: Manush laptop · Manifest: first 100 per split of pope_analysis_1500 (manifest order)
- Output: results/qwen/rq1_native300/ (300 rows) · Est. time: ≈ 5 min
- Depends on: P1-2 (DONE); run before R4 because the GPU was free (user: small tasks first)
- Started: 2026-10-18T01:30:56Z (lead, background, commit f9dfc0c)
- Finished: 2026-10-18T01:32Z local 21:32 (exit 0; 300/300 rows, 100 per split, 0 NaN, 0 dup keys, greedy 10/10, 0.163 s/forward, tokens 198-529, git f9dfc0c clean)
- Status: DONE (analysis with analyze_resolution.py after R4)

## R6: internvl RQ1 on pope_analysis_1500 (all seven conditions)
- Command: `.venv/Scripts/python scripts/run_rq1.py --model internvl --manifest pope_analysis_1500 --out results/internvl/rq1/rows.csv > docs/pipeline/logs/R6.log 2>&1`
- Machine: Manush laptop · Output: results/internvl/rq1/ (10,500 rows) · Est. time: ≈ 0.5 h (PLAN 0.7 h)
- Depends on: P1-3, R4 finished (GPU)
- Started: 2026-10-18T16:50:38Z (lead, background, commit 5e81959)
- Finished 2026-10-18 13:01 local (exit 0). Validated: 10,500 rows = 1,500 x 7, all keys, 0 NaN, 0 dup, all fp16, 256 visual tokens, greedy 70/70, image 0.053 s / text 0.023 s per forward, git 5e81959 clean. Lead cross-check vs lws Mac run: 99.87% answer agreement on 1,500 originals.
- Status: DONE

## R7: llava RQ1 on pope_analysis_1500 (Kaggle T4, HUMAN)
- Command (Kaggle notebook cell): `!bash <bundle dir>/kaggle/run_llava_rq1.sh` (exact steps in kaggle/README.md, built by P1-4)
- Machine: Kaggle GPU T4 x2 (HUMAN: upload dist/kaggle_llava_rq1.zip as a dataset, run, download the results zip)
- Output: results/llava/rq1/ (10,500 rows) · Est. time: ≈ 1.5–2.5 h
- Depends on: P1-4 (DONE), P1-9 (the memory-leak fix also applies to llava), then a bundle rebuild from a clean commit
- Bundle: dist/kaggle_llava_rq1.zip, 28 files, 291,858 B, sha256 36bc375aa48c671a39d390f69791c49b9bc47f286e1a7c0f1008b4a9844b09e9, built 2026-10-18 11:06 from a git archive of commit dca44da (zip comment shows git None because the export dir is not a repo). Includes P1-9 (per-question fallback) and P1-8.
- Progress 2026-10-19 (lead via Chrome, user's Windows browser, user's approval): private Kaggle dataset https://www.kaggle.com/datasets/manushpatel08/vlmhall-kaggle-llava-rq1 created from dist/kaggle_llava_rq1.zip (sha256 36bc375a...); notebook https://www.kaggle.com/code/manushpatel08/notebooka58d48ea84 created with the dataset as input. BLOCKED: GPU T4 x2 is greyed out until the user phone-verifies the Kaggle account (the lead cannot do phone verification).
- 2026-10-19 ~12:05 local: user phone-verified the Kaggle account; notebook set to GPU T4 x2 + Internet on.
- Interactive check (LIMIT=5, output /kaggle/working/results_check, not reportable): Kaggle torch 2.11.0+cu128 has sm_75; both T4 pass the fp16 matmul check (14.46 GiB free each); llava fp16 split over cuda:0/cuda:1 (about 6.5 GiB each), 576 visual tokens, 35/35 rows complete, greedy 35/35 PASS, 0.46 s per image forward, 0.077 s per text forward.
- Started 2026-10-19 ~12:15 local: committed run 'Version 1' (Save & Run All, GPU T4 x2) of notebook manushpatel08/notebooka58d48ea84, cell: `!bash "$(find /kaggle/input -path '*kaggle/run_llava_rq1.sh' | head -1)"`. Bundle = dataset vlmhall-kaggle-llava-rq1 (zip sha256 36bc375a...). Expected about 75-85 min (1,500 x (6 x 0.46 + 0.077) s plus downloads). Interactive session stopped.
- Progress 16:20 UTC (Kaggle log): llava fp16 on cuda:0/cuda:1 (18/20 layers), 576 tokens, finite probe, [50/1500] 4.20 s per question, ETA about 101 min; GPU memory flat (6.5/6.7 GiB alloc).
- Finished 2026-10-19 17:48 UTC (Kaggle 'Successfully ran in 5675.7s'): 10,500/10,500 rows, greedy 70/70, 0.575 s per image forward, 0.080 s text. results.zip (406,646 B, sha256 1852cb85...) downloaded via Chrome, copied to checks/kaggle_out/r7_llava_rq1_results.zip, imported with scripts/import_kaggle_results.py (0 missing/extra/dup/non-finite/wrong-token rows; results/llava/rq1/import.json). Lead cross-check vs lws Linux run: gray/no_image identical up to fp16 (max dp 0.001/0.008), original 99.1% answer agreement (median dp 0.0024; pad fill 122 vs 123), random_image differs by design.
- Status: DONE

---
# PHASE 2 runs (after the Phase 1 runs; one GPU job at a time)
## R8: qwen RQ2 on pope_rq2_300
- Command: `.venv/Scripts/python scripts/run_rq2.py --model qwen --manifest pope_rq2_300 --out results/qwen/rq2/rows.csv > docs/pipeline/logs/R8.log 2>&1`
- Machine: Manush laptop · Output: results/qwen/rq2/ (300 x 37 rows) · Est. time: about 0.6-1 h (PLAN about 1 h; eager attention)
- Depends on: P2-2, P2-3b
- Started 2026-10-19T17:57:10Z (git 9b03347, clean). Finished 18:22 UTC (R8 EXIT 0): 11,100/11,100 rows, 37 per question for all 300, 0 NaN p_yes / delta, 0 duplicates, fp16 throughout, eager attention; eager vs RQ1 sdpa p_yes max |diff| 0.0047 (0 of 300 over 0.01); 0.144 s per unmasked forward, 0.132 s per knockout forward, 4.90 s per question.
- Status: DONE

## R9: internvl RQ2 on pope_rq2_300
- Command: `.venv/Scripts/python scripts/run_rq2.py --model internvl --manifest pope_rq2_300 --out results/internvl/rq2/rows.csv > docs/pipeline/logs/R9.log 2>&1`
- Machine: Manush laptop · Output: results/internvl/rq2/ (300 x 29 rows) · Est. time: about 0.2-0.7 h (PLAN 0.7 h)
- Depends on: P2-2, P2-3b
- Started 2026-10-19T18:22:44Z (git 4fdfd89, clean) with `--rq1-rows results/internvl/rq1/rows.csv`. The fp16 probe gave NaN/inf logits under eager attention, so the run fell back to float32 for the whole model (RQ1 internvl was fp16 sdpa). fp32 is a precision increase, not quantization (I6); recorded as a deviation: R8 and R10 are fp16, R9 is fp32. About 5.9 s per question, ETA about 30 min.
- Finished 2026-10-19 14:55 local (R9 EXIT 0): 8,700/8,700 rows, 29 per question for all 300, 0 NaN p_yes / delta, 0 duplicates, float32 throughout, eager; eager fp32 vs RQ1 sdpa fp16 p_yes max |diff| 0.0097 (0 of 300 over 0.01); 0.227 s per unmasked forward, 0.219 s per knockout forward, 6.36 s per question. Analysed with analyze_rq2 --models qwen,internvl (docs/pipeline/logs/A_rq2_qwen_internvl.log); lead spot-check: internvl layer-15 drop recomputed from rows = 0.0015 (matches).
- Status: DONE

## R10: llava RQ2 on pope_rq2_300 (Kaggle T4, HUMAN)
- Command: after P2-3b, build with `.venv/Scripts/python scripts/make_kaggle_bundle.py --job rq2` (P2-7); on Kaggle run kaggle/run_llava_rq2.sh, which runs `python scripts/run_rq2.py --model llava --manifest pope_rq2_300 --device cuda --device-map auto --out /kaggle/working/results/llava/rq2/rows.csv`
- Machine: Kaggle GPU T4 x2 (HUMAN) · Output: results/llava/rq2/ (300 x 33 rows) · Est. time: about 1.6 h (PLAN)
- Depends on: P2-2, P2-3b
- Bundle: dist/kaggle_llava_rq2.zip (34 files, 0.225 MB, sha256 3a82db998320a7d71cc2f98f11ca9887de175b5b8d78671da3491cae5603ba12), built from a git archive of 9b03347 (includes pope_rq2_300). Private dataset manushpatel08/vlmhall-kaggle-llava-rq2; notebook manushpatel08/notebooke74e5dbee8 (GPU T4 x2, Internet on).
- Interactive LIMIT=1 check (2026-10-19 18:06 UTC, results_check, not reportable): 33/33 rows (1 + 32 layers), attention capture over both GPUs OK, fp16, 0 fallbacks, 0.476 s per forward (about 80-85 min for 300 questions). Note: for that confident question the knockout deltas are at fp16 logit resolution (steps of about 4.3e-4); for qwen R8 the deltas are mostly well above it (2.4% exact zeros).
- Committed 'Version 1' (Save & Run All, GPU T4 x2) with cells [LIMIT=1 check, full run]; queued on Kaggle 2026-10-19 ~14:10 local; interactive session stopped.
- Queue: still Queued... (0 B output) at 15:44 local, about 95 min after submission; no interactive session open (editor shows Draft Session off). R7 this morning started within minutes.
- Retry (user request 2026-10-19 ~15:45 local): Version 1 cancelled after about 95 min in Queued (GPU quota 1:46 of 30 h, so not quota); Version 2 (Save & Run All, GPU T4 x2, same cells, same dataset version) got a GPU at once and started 19:46:45 UTC; environment check passed (2x Tesla T4, torch 2.11.0+cu128, transformers 5.17.0, fp16 matmul ok).
- Finished: Version 2 'Successfully ran in 6159.4s' (19:46-21:29 UTC; 19.7 s per question). results.zip (575,211 B, sha256 7be6390ddc84d763d77bd84234c1c508924a3a1b12ae5ec584d46ebe1b50d83e) downloaded via Chrome, copied to checks/kaggle_out/r10_llava_rq2_results.zip, imported with scripts/import_kaggle_results.py (dry run first): 9,900/9,900 rows, 0 missing/extra/dup/non-finite/wrong-token rows (results/llava/rq2/import.json). fp16 throughout, eager, 0 fallbacks. git_commit None in meta (bundle is a git archive of 9b03347, not a repo). The run had no --rq1-rows; lead check vs results/llava/rq1 original rows: max |dp_yes| 0.0039, 0 over 0.01, 0 answer changes. 30.5% of knockout deltas are exactly 0 (FP 34.7%, TN 30.6%, TP 28.9%; per layer 2-54%): fp16 logit resolution, as seen in the LIMIT=1 check; qwen fp16 had 2.4%, internvl fp32. Analysed with analyze_rq2 --models qwen,internvl,llava (docs/pipeline/logs/A_rq2_all.log); qwen/internvl outputs byte-identical to the 2-model run; lead spot-check: llava layer-13 drop recomputed 0.00434 (matches).
- Status: DONE
