# RUNS: Phase 3
Phases 0-2 runs: docs/pipeline/archive/phase0_RUNS.md, archive/phase1_2_RUNS.md (R0-R10 DONE).
Run logs: docs/pipeline/logs/<ID>.log. Commands for Git Bash from the project root. The lead commits before each full run.
Estimates from PLAN's compute budget and measured speeds (qwen 0.12-0.14 s, internvl about 0.22 s, llava on T4 x2 about 0.6 s per image pass).
Totals: laptop GPU about 5 h (R12, R13); Kaggle T4 x2 about 11-14 h (R14-R16) of the 30 GPU-h weekly quota; network about 1 h (R11); API about $5-20 (R17, optional).

## R11: Prefetch benchmark data (network)
- Command: `.venv/Scripts/python scripts/build_bench_manifests.py --prefetch --out manifests > docs/pipeline/logs/R11.log 2>&1` (identical manifests are left untouched; exit 1 if any rebuilt manifest differs, which also re-checks the frozen files; exit 3 if images are missing)
- Machine: Manush laptop (network; no GPU) · Output: HF cache + data cache; manifests/{mme_perception,hallusionbench,amber_disc,amber_gen,chair_500,vqav2_1000}.csv · Est.: 0.5-1 h
- Depends on: P3-1 (DONE) and P3-2 (spacy/nltk data); HUMAN step first: download AMBER's images from Google Drive (https://drive.google.com/file/d/1MaCHgtupcZUjf007anNl4_MV0o4DjXvl/view) and extract them so checks/data_cache/amber/image/AMBER_1.jpg exists (--prefetch exits 3 until then; the other five benchmarks prefetch without it). DONE 2026-11-13 by the user: AMBER.zip (415,095,542 bytes, sha256 b4b95686f4f562eab09d449c2e6483df4071e312e73394a2741d5f76f851489c) extracted by the lead to checks/data_cache/amber/image/ (1,004 images, all readable; loader image_status 1,004/1,004 for amber_disc and amber_gen); the zip is kept at checks/data_cache/amber/AMBER.zip (git-ignored); its sha256 goes into external/benchmarks.md with the next builder touching that file
- Started 2026-11-14T00:43:30Z (user: "start with next tasks"), background, log docs/pipeline/logs/R11.log
- Finished 2026-11-14T00:44Z (R11 EXIT 0, about 40 s): 1,458 COCO val2014 images downloaded (10 already cached), 0 failed; AMBER 1,004/1,004 images present for amber_disc and amber_gen; MME and HallusionBench read from the HF cache; all six frozen manifests rebuilt byte-identical (unchanged). Data cache: amber 807 MB, coco 469 MB, vqav2 14 MB (checks/data_cache, git-ignored).
- Status: DONE

## R12: qwen greedy baselines on all six benchmarks
- Command: `.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --out results/qwen/bench > docs/pipeline/logs/R12.log 2>&1`
- Machine: Manush laptop GPU · Output: results/qwen/bench/ · Est.: 2.5-3 h (MME 2,374 + HallusionBench about 1,100 + AMBER-d about 14,000 logit passes; AMBER-g 1,004 + CHAIR 500 captions + VQAv2 1,000 short answers)
- Depends on: P3-3, R11
- Status: QUEUED

## R13: internvl greedy baselines on all six benchmarks
- Command: `.venv/Scripts/python scripts/run_bench.py --model internvl --benchmark all --out results/internvl/bench > docs/pipeline/logs/R13.log 2>&1`
- Machine: Manush laptop GPU · Output: results/internvl/bench/ · Est.: about 2 h
- Depends on: P3-3, R11
- Status: QUEUED

## R14: llava greedy baselines on all six benchmarks (Kaggle, HUMAN)
- Command: bundle `.venv/Scripts/python scripts/make_kaggle_bundle.py --job bench` (P3-3); on Kaggle kaggle/run_llava_bench.sh
- Machine: Kaggle GPU T4 x2 · Output: results/llava/bench/ (via import_kaggle_results.py) · Est.: 6-8 h (may need two sessions; the runner resumes)
- Depends on: P3-3, R11
- Status: QUEUED

## R15: llava POPE with VCD (R4.1; Kaggle, HUMAN)
- Command: bundle `.venv/Scripts/python scripts/make_kaggle_bundle.py --job rq4repro` (P3-5); on Kaggle `METHOD=vcd bash kaggle/run_llava_rq4repro.sh` -> run_pope.py --model llava --manifest pope_full_9000 --method vcd
- Machine: Kaggle GPU T4 x2 · Output: results/llava/rq4/ (method vcd) · Est.: about 3-3.5 h (2 passes x 9,000; more if the published protocol samples)
- Depends on: P3-4, P3-5
- Bundle: dist/kaggle_llava_rq4repro.zip (51 files, sha256 922aff00315e624aed5c594b88c05b49d5ddbce4b47dd4e383875bb5c8fd2053, commit ff3c68f, clean); steps in kaggle/README.md section 6 (LIMIT=1 check of all three methods first, then METHOD=vcd -> results/llava/rq4/vcd/ (rows vcd and vcd_sample))
- Status: READY

## R16: llava POPE with PAI (R4.2; Kaggle, HUMAN)
- Command: as R15 with METHOD=pai (official: first answer token not boosted), then METHOD=pai_always (ablation, --pai-first-token always)
- Machine: Kaggle GPU T4 x2 · Output: results/llava/rq4/ (method pai) and results/llava/rq4/pai_always/ · Est.: about 3-4 h for both
- Depends on: P3-4, P3-5
- Bundle: dist/kaggle_llava_rq4repro.zip (51 files, sha256 922aff00315e624aed5c594b88c05b49d5ddbce4b47dd4e383875bb5c8fd2053, commit ff3c68f, clean); steps in kaggle/README.md section 6 (LIMIT=1 check of all three methods first, then METHOD=pai,pai_always -> results/llava/rq4/pai/ and results/llava/rq4/pai_always/)
- Status: READY

## R17 (optional): A1 API reference on api_500 (HUMAN key)
- Command: `.venv/Scripts/python scripts/run_api_reference.py --manifest api_500 --out results/api/a1` (P3-8)
- Machine: laptop, network only · Output: results/api/a1/ · Est.: < 1 h, cost < $50 (expected $5-20)
- Depends on: P3-8 and the user's decision
- Status: QUEUED (needs decision)
