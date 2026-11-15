# TASKS: Phase 1 (Three-model harness + RQ1) and Phase 2 (RQ2 + midterm): BOTH COMPLETE
Phase 0 tasks: docs/pipeline/archive/phase0_TASKS.md.
Order: {P1-1, P1-2} → R4 (qwen full RQ1, GPU ≈ 2 h) while {P1-5, P1-3 (CPU check)} → P1-4 (CPU check) → R5, R6 (GPU) · R7 (Kaggle, HUMAN) → P1-6.
Max 2 builders in parallel. One GPU job at a time; while R4 runs, quick checks use CPU.
User (2026-10-17): GPU is free; finish the small tasks first. So P1-3 runs its quick check on the GPU before R4 starts.

## STATE 2026-11-14: PHASES 1-2 COMPLETE, PHASE 3 NOT STARTED (read this first on /lead RESUME)
- Phase 1 and Phase 2: every task DONE (P1-1..P1-10, P2-1..P2-8 incl. P2-6a..P2-6e); every run DONE (R3..R10, see RUNS.md). Nothing is queued or running.
- HANDOFF.md sections "2026-10-19: Phase 2 complete" and "2026-10-20: session wrap-up" hold the Phase 1-2 results, incidents and limitations.
- Midterm: submitted as a 4-page report (course limit 3-4 pages, professor's template), a 5-slide deck and a 5-7 minute video; graded 98/100. Only feedback: the final slides must be less text-heavy, with qualitative examples (image + question + answer). The 27-page reports/midterm/report.pdf in this repo is Manush's long draft, not the submitted version.
- Git: main = 4547e47 on ManushPatel08/VLM-Project. No attribution trailers in commits (.claude/settings.json).
- 2026-10-29: PR #1 (Adwait Mali; reviewed and re-run by the lead, all outputs reproduced) merged into main (ff64e94): scripts/analyze_confidence_matched.py (confidence-matched FP vs TP contrasts, 5 bins and a 10-bin sensitivity check) and scripts/check_random_image_swaps.py (random_image swaps containing the queried object: 4.2-4.3%; contrasts on clean swaps). Outputs in results/<model>/rq1/, rows in RESULTS.md; pytest 650 passed, 1 skipped; ruff clean. The submitted midterm report (Table 2) and slides cite these numbers. Known issue: tests/test_layout.py expects the git-ignored checks/ folder, so it fails on a fresh clone (small fix task later).
- 2026-11-13: PR #2 (Adwait Mali, "Rq3 detector rebalance", 2 commits, based on e61b82c; merged into main on 2026-11-13 as 4547e47) reviewed by the lead: vlmhall/features.py, detector.py, rebalance.py, scripts/train_detector.py, rebalance_control.py, tests, results/<model>/rq3 and rq4, 48 RESULTS.md rows (append-only). pytest 662 passed, 1 skipped; ruff clean. Re-run on this laptop: rebalance outputs byte-identical; detector outputs identical for internvl and llava; qwen identical except the error/all/full model at C=100 (near-collinear features: AUROC same to 1e-5, P@90R 0.262 vs 0.264, coefficients differ up to 0.38; Adwait ran on Linux). Lead spot-check: qwen FP-vs-TP confidence-only AUROC recomputed from raw rows without the PR's code = 0.883262 (registry 0.883262); 0 images shared between train and test. Findings to report (I5): on FP vs TP among yes answers, confidence alone reaches AUROC 0.883 / 0.805 / 0.825 (qwen / internvl / llava) and the 6 counterfactual passes add nothing significant (qwen full 0.874, diff -0.009 [-0.046, +0.025]); the fp-vs-all gain of cheap over confidence (+0.10) comes from the answer itself (every FP is a yes). Rebalancing to a 50% yes ratio alone raises pooled F1 by +2.2 (qwen), +1.2 (internvl, CI includes 0), +2.7 points (llava). Partial vs SPEC: R3.1 (31 features; no attention or logit-lens), R3.2 (no AMBER test), R4.3 (method-matched comparison waits for VCD/PAI); internvl/llava tests have 8-10 FPs (small_n).
- RQ3 detector v1 is therefore DONE as far as it goes (R3.1-R3.4 partial): do not re-plan features.py, detector.py, train_detector.py, rebalance.py or rebalance_control.py; extend them. Outputs in results/<model>/rq3 and rq4.
- Settled by the user (2026-10-27 to 2026-11-14; these replace the old waiting list):
  1. Midterm page limit, authors, slides and the margin question are closed (see above; margin control = PR #1, confidence-matched contrasts).
  2. Dates: RQ4 scope check Sun Nov 15, experiment freeze Sat Nov 21 (as in the proposal), final presentation and report Thu Dec 10; slides go on Brightspace by Tue Dec 8 (48 h before the talk). Final report: 6-8 pages, CVPR/NeurIPS format, submitted as .docx.
  3. Scope cuts (approved 2026-11-14, recorded in PLAN "Revision 2026-11-14"): HallusionBench, CHAIR-500 captions, AMBER generative, the logit-lens feature and the A1 API reference are dropped. Say so in the final report (I5); do not plan tasks for them.
- Waiting on the user (do not decide these yourself):
  1. R4.7 at the scope check (Nov 15): VCD/PAI have not run yet, so R4.1 cannot pass by Nov 15. Either apply R4.7 now (drop R4.4 layer-targeted PAI; the RQ2 band is thin and built on drops of a few thousandths of a nat) or move the scope check to a date the user names.
  2. Which machine/Kaggle account runs each RQ4 job.
- NEXT for /lead: post the 5-line update. On the user's go for Phase 3: move CONTEXT/TASKS/RUNS of Phases 1-2 to docs/pipeline/archive/phase1_2_*.md (as done for Phase 0), then plan from PLAN "Revision 2026-11-14" (it supersedes the old Phase 3-5 dates and requirement lists). RESULTS.md stays (append only).

---
## P1-1: Git repository + run provenance
- Type: BUILD
- Goal: put the project under local git so scripts are committed (I1) and run meta records the commit and dirty state (H4).
- Files: .gitignore, .gitattributes, vlmhall/io.py, tests/test_io.py
- Refs: docs/SPEC.md I1, I2, H4; docs/pipeline/CONTEXT.md Conventions
- Approved deps: `git init`, `git add`, `git commit` (local only; no remote, no push; use the existing global git identity, do not change git config).
- Details:
  - .gitignore: .venv/, lws_harness.zip, checks/, dist/, __pycache__/, *.pyc, .pytest_cache/, .ruff_cache/.
  - .gitattributes: `*.csv -text`, `*.json -text`, `manifests/** -text`, `results/** -text`, `smoke_test/results/** -text` (no line-ending conversion, so sha256s stay valid).
  - io.write_meta also records git_dirty (bool) and git_dirty_paths (count of modified tracked files outside results/ and docs/pipeline/), via `git status --porcelain`; both None when not a repo.
  - First commit: everything else in the tree. Message "Phase 0 harness, manifests and results" followed by these two lines exactly:
    Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_015PGGv2YmAdgcWvio4Uwvi5
- Quick check: `git status --short | head -5 && git log --oneline -1 && git check-attr text manifests/pope_full_9000.csv && .venv/Scripts/python scripts/build_manifests.py --out manifests && .venv/Scripts/python -m pytest -q && .venv/Scripts/python -m ruff check vlmhall scripts tests`
- Acceptance: (1) one commit; .venv/, lws_harness.zip and checks/ untracked; (2) manifests unchanged (build_manifests reports unchanged); (3) check-attr shows text unset for CSVs; (4) tests show write_meta records a 40-hex commit and git_dirty inside a temp git repo, and None outside one; (5) pytest + ruff pass.
- Dependencies: none
- Status: DONE (2026-10-17; commit f4882b3, 164 files, 35.2 MB; manifests unchanged; -text attrs; REQS I1, H4)

---
## P1-2: RQ1 conditions + run_rq1.py + native-resolution mode
- Type: BUILD
- Goal: implement the five stub conditions, the `rq1` preset, the RQ1 runner and qwen native-resolution input (R1.5).
- Files: vlmhall/conditions.py, tests/test_conditions.py, scripts/run_pope.py, tests/test_run_pope_cli.py, scripts/run_rq1.py, vlmhall/models.py (qwen native-resolution input only), tests/test_models_offline.py
- Refs: docs/SPEC.md R1.1, R1.5, §0 S4 and "Harness rules"; docs/pipeline/CONTEXT.md Conventions; reference/lws_harness/lws/conditions.py (secondary)
- Approved deps: none
- Details:
  - gray: flat canvas in the bundle's normalization-mean colour (the same fill as the letterbox pad).
  - blur_low / blur_high: PIL GaussianBlur on the letterboxed canvas, radius = side/112 and side/28 (4 and 16 px at 448; 3 and 12 at 336). Constants in code and in meta.
  - shuffle4: 4×4 grid of the letterboxed canvas (tiles side/4: 112 px at 448, aligned with 28-px tokens), permuted with an rng seeded by a stable hash of (split, question_id, "shuffle4"); never the identity permutation.
  - random_image: a different POPE image from the pope_full_9000 image pool (independent of the manifest being run), rng seeded by a stable hash of (split, question_id, "random_image"); excludes the record's own image and, best-effort, every image with a POPE "yes" question for the same object; then letterboxed like original. Record the pool size and exclusion rule in meta.
  - parse_conditions("rq1") = the seven names in R1.1 order. Conditions get the bundle's fill/side and an image provider (callable image_id → PIL image).
  - run_pope.py: pass the image provider; record condition parameters in meta; add --image-mode letterbox|native (native = the model processor's own resolution, no letterbox; qwen only; only with condition original; n_visual_tokens recorded); add --limit-per-split K (first K manifest rows of each selected split).
  - scripts/run_rq1.py: thin wrapper over run_pope with --conditions rq1 and default --out results/<model>/rq1/rows.csv; same CLI otherwise.
- Quick check (GPU, about 3 min): (a) `.venv/Scripts/python scripts/run_rq1.py --model qwen --manifest pope_analysis_1500 --limit 10 --out checks/qwen_rq1_10/rows.csv`; (b) `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original --image-mode native --limit 5 --out checks/qwen_native5/rows.csv`; (c) a one-off pandas comparison showing that original and no_image p_yes in (a) equal results/qwen/regression20/rows.csv for the 10 shared questions.
- Acceptance: (1) unit tests per condition: output size and mode, determinism by key, independence from manifest and order, shuffle never identity and tiles aligned, blur radii, gray colour = bundle fill, random_image ≠ own image and excludes known positives; (2) (a) writes 70 finite rows, greedy ≥ 9/10; (3) (c) max |dp_yes| = 0 for original and no_image; (4) (b) writes 5 rows with n_visual_tokens ≠ 256 recorded; (5) meta has condition parameters; pytest + ruff pass.
- Dependencies: none (Phase 0 DONE)
- Status: DONE (2026-10-17; 70/70 finite rows, greedy 70/70, original/no_image = regression20 exactly; ~0.12 s/image forward all conditions; native 345-529 tokens; lead spot-checked flips; REQS R1.1, R1.5 input mode, S4)

---
## P1-3: internvl branch in models.py
- Type: BUILD
- Goal: H1 bundle for OpenGVLab/InternVL3-2B-hf.
- Files: vlmhall/models.py, tests/test_models_offline.py
- Refs: docs/SPEC.md H1, H5, H6, I6, §0 S4; docs/PLAN.md Risks (InternVL3 HF-native class); reference/lws_harness/lws/models.py (secondary)
- Approved deps: none (the weights come from run R3)
- Details: HF-native InternVL class in transformers 5.17. If the -hf checkpoint fails to load, fall back to trust_remote_code on OpenGVLab/InternVL3-2B with a pinned revision and report it. Single 448 tile (no dynamic tiling) → 256 image tokens; processor chat template; same question + "Answer the question using a single word."; letterbox fill = processor image_mean; single-token yes/no ids via vlmhall.scoring; n_layers = LLM layers; image-token positions; sdpa; fp16 on CUDA, bf16 on CPU.
- Quick check (CPU, because R4 may hold the GPU): `.venv/Scripts/python scripts/run_pope.py --model internvl --manifest pope_analysis_1500 --conditions original,no_image --limit 10 --device cpu --out checks/internvl_cpu10/rows.csv` (≤ 10 min; lower --limit if slow and say so).
- Acceptance: (1) offline tests with fake classes; (2) 256 visual tokens; (3) finite p_yes, mean yes_no_mass reported; (4) greedy ≥ 9/10 (or agree count on the items scored); pytest + ruff pass.
- Dependencies: P1-2 (models.py), R3
- Status: DONE (2026-10-17; reassignment 1 fixed the stale test; 293 passed; 256 tokens, greedy 20/20 + 21/21, fp16, 0.049 s/image forward, peak 4.11 GiB; lead cross-check vs lws Mac: 40/40 answers agree; REQS H1 internvl, H5, H6, I6, S4)

---
## P1-4: llava branch in models.py + Kaggle bundle
- Type: BUILD
- Goal: H1 bundle for llava-hf/llava-1.5-7b-hf and a self-contained Kaggle bundle for the llava RQ1 run (R7, HUMAN).
- Files: vlmhall/models.py, tests/test_models_offline.py, scripts/run_pope.py, tests/test_run_pope_cli.py (added 2026-10-18 for --device-map), scripts/make_kaggle_bundle.py, tests/test_kaggle_bundle.py, kaggle/README.md, kaggle/run_llava_rq1.sh, kaggle/requirements-kaggle.txt (output: dist/kaggle_llava_rq1.zip, git-ignored)
- Refs: docs/SPEC.md H1, H5, I6; docs/PLAN.md Compute budget + Backup runner; reference/lws_harness/README.md (Kaggle section) and requirements-kaggle.txt (secondary)
- Approved deps: none (weights from run R3)
- Details: 336 canvas, 576 image tokens, LLaVA-1.5 chat template via the processor, fill = CLIP image_mean, fp16, `--device-map auto` support (accelerate) for T4 x2. No quantization. Bundle = vlmhall/, scripts/, manifests/ (pope_analysis_1500 + pope_full_9000 with metas), kaggle/ files; requirements keep Kaggle's own torch/numpy/pandas and pin transformers 5.17.0, accelerate 1.15.0, datasets 5.0.1, huggingface-hub 1.33.0, hf-xet 1.6.0, tokenizers 0.23.2, safetensors 0.8.0. run_llava_rq1.sh: install, print env + GPU, run `python scripts/run_rq1.py --model llava --manifest pope_analysis_1500 --device cuda --device-map auto --out /kaggle/working/results/llava/rq1/rows.csv` (resumable across sessions), then zip /kaggle/working/results. README: exact upload steps (dataset upload, Internet on, GPU T4 x2), expected time, how to resume after the 12 h limit, and how to copy the results back into results/llava/rq1/.
- Quick check (no GPU needed; ≤ 10 min): load llava on CPU (bf16) or with `--device-map auto` and CPU offload, score 2 questions × original,no_image into checks/llava_2/; build the bundle; unzip it into checks/kaggle_unzip/ and run `python scripts/run_rq1.py --help` from there.
- Acceptance: (1) offline tests; (2) 576 visual tokens and finite p_yes on the 2 questions; (3) the bundle has only the listed files and is < 50 MB; (4) pytest + ruff pass.
- Dependencies: P1-3 (models.py), R3
- Status: DONE (2026-10-18; llava bf16 CPU: 576 tokens, finite p_yes, greedy 4/4, 7.38 s/image forward on CPU; lead cross-check vs lws Linux CUDA run: 4/4 answers agree, p_yes close; bundle 26 files 274 KB, .sh LF-only; 360 tests; REQS H1 llava, H5, I6). Bundle must be rebuilt after P1-9 is committed.

---
## P1-5: RQ1 analysis (unpaired bootstrap, analyze_rq1.py, analyze_resolution.py)
- Type: ANALYZE
- Goal: turn RQ1 rows into R1.2/R1.3 metrics with CIs and FP counts, POPE baselines per split, and the R1.5 resolution comparison.
- Files: vlmhall/stats.py (add unpaired_bootstrap_diff(a, b, n_boot=1000, seed=0, groups_a=None, groups_b=None)), tests/test_stats.py, vlmhall/rq1.py, tests/test_rq1.py, scripts/analyze_rq1.py, scripts/analyze_resolution.py, tests/test_analyze_rq1.py
- Refs: docs/SPEC.md R1.2, R1.3, R1.4, R1.5, H7, §0 S2, S3, S4; docs/pipeline/CONTEXT.md
- Approved deps: none
- Details:
  - analyze_rq1.py --rows results/<model>/rq1/rows.csv --manifest <name> --out results/<model>/rq1/ [--limit]: selects the manifest's keys (qwen uses pope_full_9000 and pope_analysis_1500 from the same rows).
  - Outcome labels from original: TP, FP, TN, FN. Per counterfactual c: flip, KL(original ‖ c) on the 2-way softmax of yes/no logits, gap shift (gap_c − gap_original).
  - R1.3 per model × split × counterfactual: FP vs TP (primary), FP vs TN (flag the S2 caveat in the output), correct vs incorrect: means per group, difference, unpaired bootstrap 95% CI, n per group. Pooled over splits with cluster resampling by item_key.
  - POPE baseline per split and pooled (original): acc, precision, recall, F1, yes_ratio with bootstrap CIs (pooled: cluster by item_key).
  - Outputs: summary.json (+ manifest name/sha, input sha256, command), pope_baseline.csv, rq1_condition_metrics.csv, rq1_contrasts.csv, all suffixed by manifest name.
  - analyze_resolution.py --native results/qwen/rq1_native300/rows.csv --canvas results/qwen/rq1/rows.csv --out results/qwen/rq1_native300/resolution.json: recall and accuracy at native vs 448 on the same keys; paired bootstrap CI of the difference; McNemar (p_exact) on yes questions; n.
  - Missing conditions or keys → explicit error that names them (no silent drops); NaN rows reported.
- Quick check: tests on fixtures, then `.venv/Scripts/python scripts/analyze_rq1.py --rows checks/qwen_rq1_10/rows.csv --manifest pope_analysis_1500 --out checks/rq1_10/ --allow-partial` (partial data is allowed only with --allow-partial and is flagged in the output).
- Acceptance: (1) tests: KL known values, flip, contrast sign and CI, cluster bootstrap by item_key, unpaired diff deterministic under seed, error on missing conditions, FP counts present; (2) quick check writes the outputs; (3) pytest + ruff pass.
- Dependencies: P1-1 (stats/io untouched by P1-2; can start once P1-1 is DONE)
- Status: DONE (2026-10-17; 32 new tests, 287 total; lead recomputed no_image flip 0.65 on regression20 rows; REQS R1.2, R1.3, R1.4 FP counts, R1.5, H7, S2-S4)

---
## P1-6: H9 baseline table (published numbers + comparison script)
- Type: ANALYZE
- Goal: compare our POPE accuracy/F1 per split with published or lmms-eval numbers and flag gaps over 3 points.
- Files: external/published_pope.csv, external/README.md (step 1, research agent), scripts/baseline_table.py, tests/test_baseline_table.py (step 2, builder); outputs results/baselines/pope_vs_published.csv and .md
- Refs: docs/SPEC.md H9; docs/PLAN.md Phase 1 deliverables
- Approved deps: none
- Details: step 1 records only numbers stated in a source: model, split, metric, value, source, url, location (table/page), protocol notes (prompt, decoding, preprocessing), retrieved date; "not found" rows when absent. Step 2 reads results/<model>/rq1/summary.json (pope_analysis_1500 baseline) and the CSV; writes ours vs published, gap in points, |gap| ≤ 3 flag, protocol-difference column. Missing models are listed as pending, not dropped. Match definitions: per-split F1 vs per-split; 'average' = mean of the 3 split F1s for the InternVL3 report / LLaVA paper rows; pooled F1 over all questions for lmms-eval and VLMEvalKit rows (state the definition used per row). Report our 95% CI next to each value and whether the published value lies inside it. qwen also gets a pope_full_9000 comparison (all questions) once R4 is done.
- Quick check: tests on fixtures; then `.venv/Scripts/python scripts/baseline_table.py --out results/baselines/` on whatever summaries exist.
- Acceptance: table produced from files only; every gap > 3 points has a protocol note; pytest + ruff pass.
- Dependencies: P1-5; final table after R4, R6, R7
- Status: step 1 DONE; step 2 code DONE (2026-10-17; 29 tests, 322 total; all models pending). Final table after R4, R6, R7. Note: mean-of-splits CI is approximated by the mean of per-split bounds (labelled, conservative); a joint bootstrap would be better for the midterm.

---
## P1-7: Joint bootstrap CI for mean-of-splits POPE metrics (fix task)
- Type: ANALYZE
- Goal: give the mean of the three per-split F1/accuracy values a proper bootstrap CI, so H9 rows with the 'mean_of_splits' definition get a real interval instead of the mean of per-split bounds.
- Files: vlmhall/rq1.py, scripts/analyze_rq1.py, tests/test_rq1.py, tests/test_analyze_rq1.py, scripts/baseline_table.py, tests/test_baseline_table.py
- Refs: docs/SPEC.md H7, H9; docs/pipeline/CONTEXT.md; P1-6 note
- Approved deps: none
- Details: in analyze_rq1's POPE baseline, add a 'mean_of_splits' row per metric (accuracy, F1, precision, recall): each bootstrap replicate resamples each split independently (same seed scheme, n_boot = 1000), computes the metric per split and averages the three; report point estimate, 95% CI, n per split. baseline_table.py uses this CI for mean_of_splits rows and labels our_ci_method accordingly; keep the fallback for older summaries but label it. No change to existing outputs' other fields.
- Quick check: tests on fixtures; `.venv/Scripts/python scripts/analyze_rq1.py --rows checks/qwen_rq1_10/rows.csv --manifest pope_analysis_1500 --out checks/rq1_10b/ --allow-partial`; `.venv/Scripts/python scripts/baseline_table.py --out checks/baselines_b/`
- Acceptance: (1) a test where the joint CI is narrower than the mean-of-bounds interval on a fixture and contains the point estimate; deterministic under seed; (2) pytest + ruff pass; no GPU.
- Dependencies: P1-5 (DONE), P1-6 step 2 (DONE)
- Status: DONE (2026-10-17; reassignment 1: joint cluster bootstrap by item_key across splits, NaN + reason for empty splits; 333 passed)

---
## P1-8: Record git state at run start (provenance fix, H4)
- Type: BUILD
- Goal: run meta must record the commit and dirty state of the code that ran, captured when the run starts, not when meta is written at the end.
- Files: vlmhall/io.py, tests/test_io.py, scripts/run_pope.py, tests/test_run_pope_cli.py, scripts/check_regression.py, scripts/analyze_rq1.py, scripts/analyze_resolution.py, scripts/baseline_table.py, scripts/build_manifests.py (only where they call write_meta)
- Refs: docs/SPEC.md H4, I1; incident P1-8 below
- Approved deps: none
- Details: add io.git_state() -> {"git_commit", "git_dirty", "git_dirty_paths"}; write_meta(..., git=None) uses the passed snapshot when given (else captures now, as today). run_pope captures git_state() at start, stores it per run in runs[] and at top level (a resumed run keeps each segment's commit in runs[]). Other scripts capture at start too. Keep META_RESERVED semantics. Do not change any other meta field.
- Quick check: tests only (a test that commits in a temp repo between start and write and shows the start commit is recorded). CPU only, CUDA_VISIBLE_DEVICES=-1.
- Acceptance: tests pass; pytest + ruff pass; no change to rows.csv outputs.
- Dependencies: none
- Status: DONE (2026-10-18; io.git_state + write_meta(git=); run_pope captures at start, per segment in runs[]; analysis scripts too; 356 passed; REQS H4, I1). make_kaggle_bundle.py still captures at write time (instant, acceptable).

---
## P1-9: GPU memory growth in long run_pope runs (fix task)
- Type: BUILD
- Goal: find and fix the GPU memory growth that made R4 slow down (~7.4 GB at ~200 questions → ~10.3 GB at ~800, then sysmem spill at 1.7 s per forward), and add memory logging so it can't hide again.
- Files: scripts/run_pope.py, tests/test_run_pope_cli.py, vlmhall/models.py, tests/test_models_offline.py, vlmhall/device.py, tests/test_device.py
- Refs: docs/SPEC.md H6, §0 S1; docs/pipeline/RUNS.md R4 (stop note); docs/PLAN.md "Backup runner" (VRAM guard)
- Approved deps: none
- Details: (1) Reproduce: qwen rq1 on pope_full_9000 questions not yet in results/qwen/rq1 (use `--manifest pope_full_9000` with an --out under checks/ and enough --limit to show growth; ≤ 10 min, e.g. --limit 300), logging torch.cuda.memory_allocated / memory_reserved / max_memory_allocated every 25 questions. (2) Find the cause (candidates: forward outside torch.inference_mode/no_grad, outputs or past_key_values kept alive, tensors stored across iterations by the timing/greedy/probe code, use_cache, allocator fragmentation from varying lengths). (3) Fix it at the cause; torch.cuda.empty_cache() alone is not a fix unless fragmentation is shown to be the cause. (4) Permanent: progress lines log allocated/reserved GiB; TimingGate or the runner warns once if reserved grows > 1 GiB above the post-warm-up level, and aborts cleanly (resume-safe) if free VRAM < 0.5 GiB, with a clear message.
- Quick check (GPU; the GPU is free; R4 is stopped): the reproduction command before and after the fix (same --limit, separate checks/ outputs); then a one-off pandas comparison of p_yes/logits between before and after outputs (must be bit-identical).
- Acceptance: (1) after the fix, memory_allocated is flat (within 0.1 GiB) from question 50 to the end of the quick check and reserved is bounded; (2) s/question stable; (3) outputs bit-identical to the pre-fix outputs for the same keys; (4) tests for the memory warning/abort logic (simulated); pytest + ruff pass.
- Dependencies: none
- Status: DONE (2026-10-18; root cause: not a leak. fp16 NaN on adversarial q1658 (shuffle4) made the runner switch to fp32 for the rest of the run, ~14 GiB on a 12 GiB GPU -> sysmem spill. Fix: per-question fp32 rescoring then fp16 reload; MemoryGuard (warn at +1 GiB reserved, clean abort exit 3 below 0.5 GiB free); memory logged in progress lines. Quick check 300 q x 7: 7.02/7.10 GiB flat, 0.134 s/image forward, 2,100/2,100 rows bit-identical (lead recomputed); REQS H6, S1, VRAM guard)

---
## P1-10: scripts/import_kaggle_results.py (validated import of Kaggle outputs, I2)
- Type: BUILD
- Goal: bring Kaggle run outputs (R7 llava RQ1, later R10 llava RQ2) into results/ through a script, never by hand, with validation and provenance.
- Files: scripts/import_kaggle_results.py, tests/test_import_kaggle_results.py
- Refs: docs/SPEC.md I1, I2, I3, H4, H5; kaggle/README.md section 4 (copy-back); docs/pipeline/RUNS.md R7, R10
- Approved deps: none
- Details: --zip <results.zip> (or --dir <unzipped folder>) --model llava --experiment rq1|rq2 --manifest pope_analysis_1500|pope_rq2_300 --out results/ [--limit]. Finds results/<model>/<experiment>/{rows.csv,rows.meta.json,rows.log} inside the zip (any leading path, e.g. results/ or kaggle/working/results/). Validates: every manifest key present exactly once per expected condition (rq1: the seven R1.1 conditions; rq2: rq2_unmasked + knockout_L00..L{n_layers-1}), no extra keys, 0 NaN in p_yes/yes_logit/no_logit, 0 duplicate keys, n_visual_tokens = 576 for llava image rows and 0 for no_image, meta greedy_check passed, meta model id matches. Refuses if the destination folder already has a rows.csv (exit 1, names it); no --force. Copies the three files byte-exact (verify sha256 after copy) and writes results/<model>/<experiment>/import.json: source zip name + sha256, per-file sha256, Kaggle notebook/version (from --source-note), validation summary, command, git state at start, UTC time. Prints a one-line summary.
- Quick check: tests on a synthetic zip in tmp_path (valid case, missing key, NaN row, duplicate, wrong token count, greedy fail, destination exists); then a dry run against the LIMIT=5 style layout using a fixture. No GPU, no network.
- Acceptance: tests pass; pytest + ruff pass; refuses to overwrite.
- Dependencies: none
- Status: DONE (2026-10-19; validates keys/NaN/dups/576-0 tokens/model id/manifest sha/greedy (rq1), byte-exact copy with sha256, import.json, refuses overwrite, --dry-run, --source-note required; 33 tests, 576 passed; REQS I1, I2, I3, H4, H5)

---
# PHASE 2 (RQ2 + midterm), started early 2026-10-18 on the user's approval (overlaps Phase 1, as PLAN allows)
Requirements: R2.1, R2.2, R2.3, R2.4, R2.5, D1, D3, D4. Decision (user, 2026-10-18): pope_rq2_300 = one shared manifest, union of all three models' FPs on pope_analysis_1500 (at most 100) + TP/TN fill to 300, seed 0.
Order: {P2-1, P2-3a} now (CPU) -> P2-2 -> P2-3b (after R4, R6, R7) -> R8, R9 (GPU) and R10 (Kaggle, HUMAN) -> P2-4 -> P2-5 -> P2-6 (from Oct 24).

---
## P2-1: vlmhall/attention.py (attention capture + image-key knockout)
- Type: BUILD
- Goal: per-layer attention mass from the answer position to the image tokens, and knockout of image-token keys at a single layer, for qwen, internvl and llava.
- Files: vlmhall/attention.py, tests/test_attention.py
- Refs: docs/SPEC.md R2.1, R2.2, I6; docs/PLAN.md Phase 2 (unit-test acceptance); vlmhall/models.py (ModelBundle: image_token_positions, n_layers)
- Approved deps: none
- Details: work on the language-model decoder layers of each family (Qwen2.5-VL text model; InternVL3's Qwen2 LLM; LLaVA's Llama), found through the bundle, not by hard-coded attribute paths where avoidable. Eager attention for R2 passes (switch the attention implementation for these passes only and record it). capture: for each layer, attention weights of the answer (last) query position, mean over heads, summed over image-token key positions -> mass per layer (also text-token mass for reference). knockout(l): at layer l only, all heads, the answer query (and any later positions) cannot attend to image-token keys (additive -inf on those mask entries); other layers unchanged. Context-manager API so nothing leaks into later forwards; no weights modified. No quantization.
- Quick check: tests only, with tiny randomly initialised models built from small configs of each family's text backbone (no downloads): (1) masking layer l changes the final logits only when image keys exist; (2) masking with zero image tokens is a no-op (bit-identical logits); (3) hooks are removed after the context (logits equal the unhooked model); (4) attention mass per layer sums with text mass to 1 (within 1e-4) under eager; (5) knockout at l leaves the hidden states of layers < l unchanged.
- Acceptance: tests (1)-(5) pass for at least the Qwen2 and Llama backbones (the three models use these); pytest + ruff pass; CPU only (CUDA_VISIBLE_DEVICES=-1).
- Dependencies: none
- Status: DONE (2026-10-18; get_decoder().layers, eager switch on the LLM only, forward hook capture, pre-hook knockout from the answer query on; 53 tests incl. tiny Qwen2.5-VL/InternVL/LLaVA; 424 passed; REQS R2.1, R2.2 mechanism, I6)

---
## P2-2: scripts/run_rq2.py (RQ2 runner)
- Type: BUILD
- Goal: for each question in pope_rq2_300: one unmasked eager forward with attention capture, then one knockout forward per layer; resume-safe rows.
- Files: scripts/run_rq2.py, tests/test_run_rq2.py, vlmhall/attention.py + tests/test_attention.py (added 2026-10-18, reassignment 1)
- Refs: docs/SPEC.md R2.1, R2.2, R2.4, H4, H6, I3, I6; scripts/run_pope.py (reuse its loading, manifest, writer, meta, VRAM guard, memory logging)
- Approved deps: none
- Details: rows keyed (benchmark, split, question_id, condition) with condition = "rq2_unmasked" or "knockout_L{l:02d}"; columns include layer, yes/no logits, p_yes, log p_2way(gt) and its delta vs unmasked, attention mass to image/text per layer (for unmasked rows: one row per layer or a JSON column; pick one and document it), n_visual_tokens, attn_implementation. Output results/<model>/rq2/rows.csv + meta. --device-map auto supported (llava on Kaggle). For the unmasked pass also record |p_yes(eager) - p_yes(RQ1 sdpa original)| for the same key when results/<model>/rq1/rows.csv exists.
- Quick check: tests on a fake bundle; GPU check `--model qwen --manifest pope_analysis_1500 --limit 2 --out checks/qwen_rq2_2/rows.csv` only when the GPU is free (not during R4/R6), else CPU with internvl --limit 1.
- Acceptance: (1) 1 + n_layers rows per question; (2) resume adds 0 rows; (3) unmasked p_yes within 1e-2 of RQ1 sdpa for the same keys (eager vs sdpa); (4) pytest + ruff pass.
- Dependencies: P2-1, P1-9 (run_pope changes)
- Status: DONE (2026-10-18; lead GPU check: qwen fp16, 2 questions x 37 rows = 74, 0 NaN; eager vs RQ1 sdpa max |dp_yes| 0.00036 (< 1e-2); 4.2 s per question (0.12 s per forward); REQS R2.1, R2.2, R2.4, H4, H6, I3, I6)

---
## P2-3a: pope_rq2_300 builder (shared union of FPs), code only
- Type: BUILD
- Goal: deterministic builder for the shared RQ2 manifest from the three models' RQ1 rows.
- Files: vlmhall/manifests.py (build_rq2_manifest), tests/test_manifests.py, scripts/build_rq2_manifest.py
- Refs: docs/SPEC.md R2.4, H3, I3; user decision 2026-10-18 (Phase 2 header above)
- Approved deps: none
- Details: inputs results/{qwen,internvl,llava}/rq1/rows.csv restricted to pope_analysis_1500, condition original. FP union = questions that are FP for at least one model; if more than 100, take 100 seeded, stratified so each model keeps as many of its own FPs as possible (document the rule). Fill to 300 with questions correct for all three models: half TP (gt yes), half TN (gt no), seeded, stratified by split. Columns as other manifests + per-model outcome (TP/FP/TN/FN) columns + an is_fp_any flag. meta.json: rule, seed, per-model FP counts included/available, sha256 of the three inputs. Refuses to run if any model's rows are incomplete for pope_analysis_1500 (names the missing model) unless --allow-missing-models (fixtures/dry runs only; output must then go to checks/).
- Quick check: fixture tests; dry run with --allow-missing-models on the rows that exist into checks/rq2_manifest_dry/.
- Acceptance: deterministic; union and fill rules tested; pytest + ruff pass.
- Dependencies: none
- Status: DONE (2026-10-18; three-model build_rq2_manifest with greedy water-filling FP union, TP/TN fill by split, MissingModelsError, CLI refuses incomplete models; 434 passed; deterministic sha on a snapshot; REQS R2.4, H3 builder, I3)

---
## P2-3b: freeze pope_rq2_300
- Type: BUILD
- Goal: run build_rq2_manifest.py on the complete RQ1 rows of all three models and freeze manifests/pope_rq2_300.csv + meta.
- Files: manifests/pope_rq2_300.csv, manifests/pope_rq2_300.meta.json, manifests/README.md
- Refs: as P2-3a
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/build_rq2_manifest.py --out manifests`
- Acceptance: 300 rows; per-model FP counts reported; README updated; pytest + ruff pass.
- Dependencies: P2-3a, R4, R6, R7
- Status: DONE (2026-10-19; manifests/pope_rq2_300.csv sha256 b5648aaa...: 300 rows, FP union 70 (qwen 23/23, internvl 47/47, llava 44/44 included; multiplicity 1:38, 2:20, 3:12), fill 230 TP/TN correct for all models; outcomes qwen TP115/FP23/TN162, internvl TP115/FP47/TN138, llava TP115/FP44/TN141; 264 item_keys; lead re-verified llava FPs 44/44)

---
## P2-4: RQ2 analysis (vlmhall/rq2.py, scripts/analyze_rq2.py)
- Type: ANALYZE
- Goal: attention mass and knockout curves per layer with CIs, split by correct vs hallucinated; the image-access band per model (R2.3) and cross-family consistency.
- Files: vlmhall/rq2.py, tests/test_rq2.py, scripts/analyze_rq2.py, tests/test_analyze_rq2.py
- Refs: docs/SPEC.md R2.1-R2.5, H7, S3; docs/pipeline/CONTEXT.md
- Approved deps: none
- Details: per model and layer: mean delta log p(gt) with bootstrap CI (cluster by item_key), for all questions and per group (FP vs TP primary; correct vs incorrect); attention mass per layer with CI by group. Band = layers whose all-question drop CI excludes 0 and whose mean drop is at least 10% of the maximum mean drop; report contiguous runs. Cross-family: compare bands in relative depth l/L; consistent if the bands of at least 2 families overlap in relative depth (state the rule in the output). n per group next to every statistic. The summary text must keep R2.5 (attention descriptive, knockout causal). Outputs results/<model>/rq2/summary.json + CSVs, results/rq2_cross_model.json.
- Quick check: fixture tests; run on checks/qwen_rq2_2 output with --allow-partial.
- Acceptance: tests (band rule, CI, groups, cross-family rule); pytest + ruff pass.
- Dependencies: P2-2
- Status: DONE (2026-10-18; vlmhall/rq2.py + analyze_rq2.py, 41 tests, 515 passed; drop = -mean delta log p(gt); band + cross-family rule + R2.5 text; lead recomputed max drop 0.002820 at L00 on the 1-question CPU fp32 check; REQS R2.1-R2.5 analysis side, S3, H7)

---
## P2-5: scripts/make_figures.py (RQ1 + RQ2 figures, D4); split 2026-10-18: P2-5a = RQ1 figures now, P2-5b = RQ2 figures after P2-4
- Type: ANALYZE
- Goal: every figure generated from results/ only.
- Files: scripts/make_figures.py, tests/test_make_figures.py (outputs figures/*.png and figures/*.pdf, script-written)
- Refs: docs/SPEC.md D4, R1.2, R1.3, R2.1-R2.3
- Approved deps: none
- Details: RQ1: flip/KL/gap shift by condition per model; FP vs TP contrast with CIs and n. RQ2: knockout delta log p(gt) per layer with CI bands and the band shaded; attention mass per layer by group. Colour-blind-safe palette, consistent model colours, labelled axes and n in captions; each figure lists its input files in figures/manifest.json.
- Quick check: fixture tests (figures render from synthetic summaries); run on whatever real summaries exist.
- Acceptance: figures render; manifest.json lists inputs; pytest + ruff pass.
- Dependencies: P1-5 (DONE), P2-4
- Status: DONE (2026-10-18). P2-5a: 8 RQ1 specs. P2-5b: 4 RQ2 figures (knockout drop with CI + band + 10% line, FP vs TP, attention mass by group captioned descriptive, cross-family relative depth), --results-root, degenerate/partial notes, runs on manifests other than pope_rq2_300 flagged not reportable; RQ1 outputs byte-identical (16/16); 539 passed; REQS D4, R2.1-R2.5, S3.

---
## P2-6: Midterm report + slides (D1). User decision 2026-10-19: Markdown -> PDF report + PPTX slides. Split into P2-6a (tooling) and P2-6b (draft); final numbers after R7-R10.
- Approved deps (user, 2026-10-19, under the standing project approval): `.venv/Scripts/python -m pip install python-pptx markdown-pdf` (installed: python-pptx 1.0.2, markdown-pdf 1.13.3, pymupdf 2.0).

## P2-6a: report tooling (build_report.py, build_slides.py, check_report_numbers.py)
- Type: BUILD
- Goal: reproducible build of reports/midterm/report.pdf and reports/midterm/slides.pptx from Markdown sources plus figures/, and an automatic check that every number in the sources is registered in docs/pipeline/RESULTS.md.
- Files: scripts/build_report.py, scripts/build_slides.py, scripts/check_report_numbers.py, tests/test_build_report.py, tests/test_check_report_numbers.py, requirements.txt (add the two new pins)
- Refs: docs/SPEC.md D1, D3, D4, I1; CONTEXT.md
- Approved deps: python-pptx 1.0.2, markdown-pdf 1.13.3 (already installed)
- Details: build_report.py --src reports/midterm/report.md --out reports/midterm/report.pdf (markdown-pdf; relative image paths to figures/ resolved; page numbers; a footer with the git commit). build_slides.py --src reports/midterm/slides.md --out reports/midterm/slides.pptx: slides separated by '---', '# ' = slide title, bullets, '![](figures/x.png)' = picture scaled to fit, speaker notes after a 'Notes:' line; 16:9; plain readable style. check_report_numbers.py --src <md files> --results docs/pipeline/RESULTS.md: extracts every numeric token from the sources (ignoring section numbers, years, figure/table numbers, requirement IDs like R1.3, model names like 2B/7B/3B, and anything inside `code`), and checks each appears in RESULTS.md as written or as a rounding of a registered value to the shown precision (e.g. 0.8599 -> 0.86 or 86.0); prints unmatched tokens with file:line; exit 1 if any. Placeholders like [PENDING: ...] are allowed and listed.
- Quick check: tests on fixtures; build a tiny sample deck + PDF into checks/report_sample/.
- Acceptance: PDF and PPTX build from fixtures; checker catches an unregistered number and accepts a correctly rounded one; pytest + ruff pass.
- Dependencies: none
- Status: DONE (2026-10-19; build_report.py (markdown-pdf, commit footer, D4 image check), build_slides.py (16:9, notes), check_report_numbers.py (as-written or rounded match, PENDING listed, exit 1 on unmatched); 642 passed; REQS D1 tooling, D3, D4, I1). Note: pymupdf is imported directly; it comes with markdown-pdf but is not pinned in requirements.txt.

## P2-6b: midterm draft text (report.md + slides.md)
- Type: WRITE
- Goal: draft the midterm report and slide text; every number comes from docs/pipeline/RESULTS.md; missing results are explicit placeholders.
- Files: reports/midterm/report.md, reports/midterm/slides.md
- Refs: docs/SPEC.md D1, I1, I5, R1.1-R1.5, R2.1-R2.5, S2, S3, S4, section 0 harness rules (text-only prompt keeps "in the image"); docs/CSE590_Project_Proposal.pdf (motivation and related work only); external/README.md (published-number protocols); docs/pipeline/RESULTS.md; figures/ (existing RQ1 figures)
- Details: report sections: Abstract; 1 Introduction (object hallucination, visual reliance; RQ1/RQ2 questions); 2 Related work (brief; from the proposal); 3 Setup (models with exact checkpoints, POPE manifests and sampling, logit scoring, 448/336 letterbox canvas, conditions with parameters, metrics, statistics incl. item_key cluster bootstrap, hardware); 4 RQ1 results (baselines + H9 comparison; reliance by condition; FP vs TP primary with n; FP vs TN with the S2 caveat; R1.5 resolution null result); 5 RQ2 (method now; results as [PENDING: R8-R10]); 6 Limitations (shared yes items across splits, fp16 cross-GPU differences, protocol gaps vs published numbers, small FP counts per split, lws Mac results not used); 7 Next steps. Slides: about 10-12, one message per slide, figures from figures/. Write [PENDING: llava R7] wherever llava numbers go. State negative/null results plainly (I5). No number that is not in RESULTS.md.
- Quick check: `.venv/Scripts/python scripts/check_report_numbers.py --src reports/midterm/report.md reports/midterm/slides.md --results docs/pipeline/RESULTS.md` once P2-6a exists (otherwise list every number with its RESULTS.md line in the report).
- Acceptance: every number traces to RESULTS.md (checker exit 0 or a full manual list); placeholders listed; S2 caveat present; R2.5 wording present.
- Dependencies: none (draft); final pass after R7-R10 and P2-6a
- Status: DRAFT DONE (2026-10-19). slides.md written by the builder (12 slides). report.md: the Write tool refused the subagent ('subagents should return findings as text'); the user approved the lead saving the returned draft verbatim to reports/midterm/report.md (exception to the lead's docs/pipeline-only edit rule, for reports/midterm/). Checker on both files: 572 numeric tokens, 0 unmatched, 35 placeholders; lead spot-checked 7 claims against rq1_contrasts CSVs (all match). Open: llava (R7), RQ2 (R8-R10), registering per-condition reliance, per-split and FP-vs-TN/correct-vs-incorrect contrasts, pope_rq2_300 composition; related-work citations were written without the proposal and must be verified before submission; margin confound flagged.

---
## P2-6c: midterm text, RQ1 fill (llava R7 + registered RQ1 rows + related work)
- Type: WRITE
- Goal: replace every RQ1 placeholder in the midterm draft with numbers from docs/pipeline/RESULTS.md now that llava RQ1 (R7) and the remaining RQ1 rows are registered; align related work with the proposal. RQ2 results stay [PENDING: R8-R10] (a later task fills them).
- Files: reports/midterm/report.md, reports/midterm/slides.md
- Refs: docs/SPEC.md D1, I1, I5, R1.1-R1.5, H9, S2, S3, S4; docs/pipeline/RESULTS.md (llava rows from about line 900; H9 gap explanations near the end; pope_rq2_300 composition rows at the end); results/llava/rq1/ (only to locate rows; every number must be in RESULTS.md); docs/CSE590_Project_Proposal.pdf (related-work section only); external/README.md; figures/manifest.json (llava RQ1 figures exist)
- Details: (1) fill every [PENDING: llava R7]: model table (Kaggle T4 x2, fp16), baselines table row, H9 comparison row (with the gap explanation: the gap sits in recall, not precision), llava reliance and FP vs TP contrasts, runtime; (2) fill the registration placeholders (per-condition reliance for all questions, per-split contrasts, FP vs TN with the S2 caveat, correct vs incorrect) for all three models, compactly (one table per family of numbers is fine; do not paste every row); small-n splits (n_FP < 10) are named, not interpreted; (3) RQ2 Setup: add the pope_rq2_300 composition (registered rows); keep the RQ2 Results bullets as [PENDING: R8-R10]; (4) related work: align with the proposal's related-work section; cite only works the proposal cites, or mark [CHECK CITATION]; (5) update the draft-status line and Next steps (R7 done); (6) slides: same updates, still about 12 slides; (7) state nulls and contradictions plainly (I5); keep the margin-confound note (FPs sit nearer p_yes 0.5, so flips are easier).
- Writing the report: try the Edit tool on reports/midterm/report.md. If the harness blocks it, do not route around it: return the edits as exact old -> new text pairs (old text must be unique in the file) and the lead applies them.
- Quick check: `.venv/Scripts/python scripts/check_report_numbers.py --src reports/midterm/report.md reports/midterm/slides.md --results docs/pipeline/RESULTS.md` (on the lead-applied file if the edits are returned as pairs, report what you expect it to print)
- Acceptance: no [PENDING: llava R7] and no registration placeholders left; checker exit 0 (0 unmatched); S2 caveat and R2.5 wording still present; related-work citations either from the proposal or marked [CHECK CITATION]; every remaining placeholder listed in the report.
- Approved deps: none
- Dependencies: P2-6b, R7
- Status: DONE (2026-10-19; builder edited report.md/slides.md directly (Edit allowed). All llava R7 and registration placeholders filled; checker 1382 tokens, 0 unmatched, 11 placeholders (R8-R10 only); pytest 642 passed, ruff clean. Related work: reassignment 1 with the proposal's reference list (lead read Section 8): cites proposal works [1]-[11], [14], AMBER [12] in Limitations; OPERA and Neo dropped; one added reference not in the proposal: Geva et al. 2023 (origin of attention knockout). Lead spot-check: llava pooled flip/KL (no_image 0.492, gray KL 1.529, random_image KL 1.206, shuffle4 flip 0.091) match rq1_condition_metrics. Builder note: llava no_image flips for TN (0.426) and FP (0.523) weaken the S2 premise for llava; said in 4.4. Lead fixed the RESULTS.md llava timing label (T4 x2, not the laptop).)

---
## P2-6d: midterm text, RQ2 results for qwen and internvl (llava after R10)
- Type: WRITE
- Goal: replace the RQ2 placeholders for qwen (R8) and internvl (R9) with registered numbers and the four RQ2 figures; llava stays [PENDING: R10], and the three-model cross-family verdict stays [PENDING: R10].
- Files: reports/midterm/report.md, reports/midterm/slides.md
- Refs: docs/SPEC.md R2.1-R2.5, S3, I1, I5, D1; docs/pipeline/RESULTS.md (RQ2 rows from line ~1231: band, band rule inputs, most negative drop, knockout drop per layer and group, attention mass per layer and group, FP vs TP and correct vs incorrect contrasts per layer, run facts; interim cross-family row for qwen,internvl at the end); figures/rq2_knockout.png, rq2_knockout_fp_vs_tp.png, rq2_attention_fp_vs_tp.png, rq2_cross_family.png (currently qwen + internvl; re-rendered after R10 with the same names); docs/pipeline/RUNS.md R8/R9 (run facts); docs/pipeline/TASKS.md 'RQ2 analysis notes' (caveats)
- Details: Section 5 Results, compact (about 1 page): (1) per model: image-access band (layers and relative depth), max all-question drop and its layer, and how small the drops are in nats; (2) cross-family: the R2.3 rule gives 'consistent' for qwen and internvl, but the overlap is thin (relative depth 0.393-0.417 and 0.607-0.611) and built on drops of a few thousandths of a nat; say so plainly; three-model verdict [PENDING: R10]; (3) FP vs TP (primary, R2.4): FP drops are much larger in magnitude and change sign with depth: positive at earlier layers (qwen 8/12/14/26, internvl 1/11: image access there supports the correct 'no') and strongly negative at mid-to-late layers (internvl 16/18/20/21, qwen 19/24/25/27: masking the image there raises log p(gt), so image access there pushes toward the hallucinated 'yes'); use the registered FP-group drops and FP vs TP diffs with CIs and n; (4) caveats: margin confound (TP sit at p(gt) near 1 where log p saturates; FP nearer 0.5; margin explains magnitude; the layer-dependent sign is shared by TN and opposite for TP, i.e. a yes/no direction effect of the layer, not specific to FP (P2-6d)); attention mass is descriptive only (R2.5) and FP vs TP attention differences are small; groups come from the eager unmasked prediction (qwen popular/436 TN -> FP, so qwen FP 24 vs 23 in the manifest); internvl ran in fp32 (eager fp16 gave NaN on the probe), qwen and llava fp16; knockout is single-layer, image keys for the answer query only; 300 questions enriched for FPs, so 'all' is not POPE-representative. (5) Add the four figures with captions. (6) Update the abstract, the draft-status line, Limitations, Next steps (R10), and the slides (one or two RQ2 slides, still about 12-13 total). No number that is not in RESULTS.md; nulls and contradictions stated plainly (I5).
- Quick check: `.venv/Scripts/python scripts/check_report_numbers.py --src reports/midterm/report.md reports/midterm/slides.md --results docs/pipeline/RESULTS.md`
- Acceptance: checker exit 0, 0 unmatched; no [PENDING: R8] / [PENDING: R9] left; llava RQ2 and the three-model verdict are [PENDING: R10]; R2.5 wording and the margin caveat present; figures referenced exist in figures/.
- Approved deps: none
- Dependencies: P2-4, P2-5, R8, R9, P2-6c
- Status: DONE for qwen + internvl (2026-10-19; Section 5.1-5.6, Tables 12-13, Figures 6-9; slides 13; checker 1838 tokens, 0 unmatched, 9 placeholders all R10; pytest 642 passed, ruff clean). Builder correction to the lead's brief, verified by the lead: at the Table 13 layers TN drops share the FP sign and TP drops are opposite, so a knocked-out layer shifts every answer the same yes/no way and FP move most (margin); the layer-dependent sign is a yes/no direction effect, not specific to hallucinations. Lead spot-check: TN 0.0101 at qwen layer 8 and -0.0091 at internvl layer 16 match rq2_knockout_by_layer. Final pass after R10.

---
## P2-6e: midterm final pass (llava RQ2 + three-model verdict) and build
- Type: WRITE
- Goal: fill every remaining [PENDING: R10] with registered numbers, state the three-model cross-family result, and build the final PDF and PPTX.
- Files: reports/midterm/report.md, reports/midterm/slides.md, reports/midterm/report.pdf, reports/midterm/slides.pptx (+ their .meta.json written by the builders)
- Refs: docs/SPEC.md R2.1-R2.5, S3, I1, I5, D1, D4; docs/pipeline/RESULTS.md (llava RQ2 rows from line ~2268: band, band rule inputs, most negative drop, knockout/attention/contrast rows, run facts incl. the eager-vs-RQ1 check computed from RQ1 rows and the exact-zero share; the three-model cross-family row 'models qwen,internvl,llava'; exact-zero shares for qwen and internvl at the end); figures/ (re-rendered with all three models, same names); docs/pipeline/RUNS.md R10; docs/pipeline/TASKS.md RQ2 analysis notes
- Details: (1) llava in Section 5: run facts (Kaggle T4 x2, fp16, 19.7 s per question, eager vs RQ1 check), image-access band (layers 2, 13, 15, 25, 27, 29-30), max all-question drop and its layer, FP vs TP at the layers you name (use registered rows; include TN to show the shared yes/no direction, as for qwen and internvl), and llava's most negative FP layer; add llava rows to Tables 12 and 13. (2) Cross-family (R2.3): the rule gives 'consistent' for all three; all three bands overlap only in relative depth 0.406-0.417 (qwen 14, internvl 11, llava 13) and pairs elsewhere; say plainly that the overlaps are thin and the all-question drops are a few thousandths of a nat, so 'consistent' is a weak, rule-based statement. Replace the interim two-model sentence by the three-model row (cite the three-model registry row). (3) Limitation, new: llava knockout deltas are often below fp16 logit resolution (share of exact-zero deltas: llava vs qwen vs internvl, registered), so llava's small per-layer effects are partly invisible; internvl ran in fp32. (4) Remove every [PENDING]; update abstract, draft-status line (say it is the midterm version), Limitations, Next steps (Phase 3), slides (llava in the RQ2 slides; about 13 slides). Keep the length roughly as is; do not cut sections (the user has not set a page limit yet). (5) Build: `.venv/Scripts/python scripts/build_report.py --src reports/midterm/report.md --out reports/midterm/report.pdf` and `.venv/Scripts/python scripts/build_slides.py --src reports/midterm/slides.md --out reports/midterm/slides.pptx`.
- Quick check: `.venv/Scripts/python scripts/check_report_numbers.py --src reports/midterm/report.md reports/midterm/slides.md --results docs/pipeline/RESULTS.md`, then both builds
- Acceptance: checker exit 0, 0 unmatched, 0 placeholders; R2.5 wording, S2 caveat, margin caveat and fp16-resolution caveat present; PDF and PPTX built with all images found; every figure referenced exists.
- Approved deps: none
- Dependencies: P2-6d, R10
- Status: DONE (2026-10-19; 0 placeholders; checker 2142 tokens, 0 unmatched; lead spot-checks: llava layer-14 TP drop 0.0348 and layer-31 FP 0.0195 / TN -0.0033 match rq2_knockout_by_layer; lead committed the sources and rebuilt so the footers show a clean commit (6b38ffe): report.pdf 27 pages, 9 images; slides.pptx 13 slides, 7 images)

---
## P2-7: Kaggle bundle for llava RQ2 (R10)
- Type: BUILD
- Goal: extend the Kaggle bundle tooling so the llava RQ2 run (R10) can be shipped the moment pope_rq2_300 is frozen.
- Files: scripts/make_kaggle_bundle.py, tests/test_kaggle_bundle.py, kaggle/run_llava_rq2.sh, kaggle/README.md (add an RQ2 section)
- Refs: docs/SPEC.md R2.1, R2.2, I6; docs/pipeline/RUNS.md R10; kaggle/README.md (R7 flow); CONTEXT.md (RQ2 never bf16)
- Approved deps: none
- Details: make_kaggle_bundle.py --job rq1|rq2 (default rq1, unchanged output for rq1). rq2 bundle = vlmhall/, scripts/, manifests/pope_rq2_300.csv + meta (and pope_full_9000 + pope_analysis_1500 if needed by loaders), kaggle/run_llava_rq2.sh, kaggle/requirements-kaggle.txt, kaggle/README.md; refuses to build if manifests/pope_rq2_300.csv is missing (clear message). run_llava_rq2.sh mirrors run_llava_rq1.sh (install pins, env + sm_75 check, resume from /kaggle/input, MAX_HOURS stop, zip results) and runs `python scripts/run_rq2.py --model llava --manifest pope_rq2_300 --device cuda --device-map auto --dtype float16 --out /kaggle/working/results/llava/rq2/rows.csv`. LF-only .sh (existing check). README: RQ2 section (upload as a new dataset or new version, expected time about 1.6 h, copy-back to results/llava/rq2/).
- Quick check: tests with a fixture pope_rq2_300 in tmp_path; `bash -n kaggle/run_llava_rq2.sh`; a build with --job rq2 into checks/ must refuse now (no frozen manifest) with the clear message; --job rq1 output must match the current dist/kaggle_llava_rq1.zip contents when built from the same sources (compare file lists + sha256 per file).
- Acceptance: tests pass; rq1 bundle unchanged; pytest + ruff pass.
- Dependencies: P2-2 (code DONE)
- Status: DONE (2026-10-18; --job rq1|rq2, rq2 refuses until pope_rq2_300 is frozen; run_llava_rq2.sh LF, fp16; README section 5; rq1 rebuilt from dca44da is byte-identical (zip sha 36bc375a...); 530 passed). Note: the llava eager-vs-sdpa comparison is done locally after R7 + R10 return.

---
## P2-8: Flag small-n contrasts in the RQ1 figures (fix task)
- Type: ANALYZE
- Goal: contrasts whose FP group is small (n_FP < 10; e.g. qwen random split, n_FP = 1) must not look precise in the figures.
- Files: scripts/make_figures.py, tests/test_make_figures.py
- Refs: docs/SPEC.md S3, R1.3, D4; figures/rq1_fp_vs_tp_pope_analysis_1500.png (qwen random column: n_FP = 1, collapsed CIs)
- Approved deps: none
- Details: in every contrast figure (FP vs TP, FP vs TN), points where either group has n < 10 are drawn hollow and without CI caps (or with a hatched CI), with a caption sentence: "Hollow markers: n < 10 in a group; the bootstrap CI is not meaningful." Threshold as a module constant (MIN_GROUP_N = 10) and recorded in figures/manifest.json. No change to analysis outputs or to other figures' bytes except these contrast figures.
- Quick check: fixture test with n_FP = 1 and n_FP = 40 groups; `.venv/Scripts/python scripts/make_figures.py --out checks/figures_p28/` and report which points became hollow.
- Acceptance: tests pass; pytest + ruff pass.
- Dependencies: P2-5 (DONE)
- Status: DONE (2026-10-18; MIN_GROUP_N = 10, hollow markers + dotted CI + caption; hollow on pope_analysis_1500: qwen popular (n_FP 6) and random (1), internvl random (9); none on pope_full_9000; only the 2 affected figures changed bytes; 543 passed; REQS S3, R1.3, D4). Lead regenerated figures/.

---
## Carry-over to Phase 2
- pope_rq2_300: per-model vs shared manifest (I3) decision; build_rq2_manifest fills non-FP rows TP/TN (confirm against R2.4).
- RQ2 analysis notes (lead, 2026-10-19, qwen R8): (a) groups come from the model's own eager unmasked prediction; qwen popular/436 is TN in RQ1 (sdpa) but FP in RQ2 (eager), so qwen RQ2 has FP 24 vs 23 in the manifest (analyze_rq2 warns; report it). (b) Margin confound, as in RQ1: TP questions sit at p(gt) near 1, where log p(gt) saturates, so their knockout deltas are tiny; FP questions sit nearer 0.5, so any perturbation moves log p(gt) more, in both directions (qwen FP drop is positive at layers 8/12/14/26 and negative at 19/24/25/27). The FP vs TP knockout contrast must be read with this caveat; a margin-matched comparison or a logit-difference metric is a Phase 3 option (protocol change: needs the user). (c) R9 internvl runs in fp32 (eager fp16 probe NaN); R8/R10 fp16.

## Incident log
(task | cause | action)
- P2-6b | harness blocked the subagent from writing reports/midterm/report.md (report-file guard) | not routed around; user approved the lead saving the returned draft verbatim; checker passes
- lead | twice (11:3x) the lead put backticks inside a double-quoted inline python -c; bash ran them as commands. 1st: python/bash not found, nothing ran. 2nd: make_kaggle_bundle --job rq2 refused (nothing written) and kaggle/run_llava_rq2.sh ran locally but exited at its first check (manifests/pope_rq2_300.csv missing) before copying or pip; /tmp/vlmhall_kaggle_rq2 absent, system Python unchanged | lead now writes every edit script to the scratchpad and runs it with py -3.12 <file>
- P2-2/P2-1 | AttentionCapture.image_mass stacks per-layer tensors that live on different GPUs under --device-map auto (llava on Kaggle); runner read a private field instead | reassignment 1 of P2-2 with attention.py added: move to CPU before stacking, public API only, test
- P2-2 | eager attention in bf16 shifts p_yes by ~0.019 vs sdpa (fp32: 7e-08) | not a code bug; rule: RQ2 never in bf16 (fp16 on CUDA, fp32 on CPU); fp16 GPU check after R4
- P1-4 | core.autocrlf would turn kaggle/run_llava_rq1.sh into CRLF, which breaks bash on Kaggle | .gitattributes eol=lf for *.sh; bundle writes .sh with LF; test added
- R4 | VRAM filled and Windows spilled to RAM (1.7 s/forward, 170 warnings); P1-9 found the cause: a sticky fp16->fp32 fallback after one NaN question (q1658), not a leak | R4 stopped at 1,690 questions (rows valid); fixed by P1-9 (per-question fallback); the 33 questions q1658-1690 were scored in fp32 (231 rows, labelled in the dtype column) and are kept as is: fp32 is the more precise reference, and rescoring would mean overwriting results rows
- P1-4 | llava CPU load hit MemoryError (needs ~14 GB commit; 11.6 GB free while R4 runs) | not a code bug; quick check deferred until R4 finishes
- P1-8 | write_meta reads git HEAD when meta is written (end of run), so a commit made during a run would be recorded as the run's commit (H4 provenance) | fix task P1-8; for R4 the lead holds commits until it ends and records segment commits in RUNS.md
- P1-7 | lead's spec resampled each split independently, ignoring that 242/250 yes items repeat across splits (CI too narrow); builder flagged it | reassignment 1: joint cluster bootstrap over item_keys across splits (CONTEXT rule)
- P1-3 | Phase 0 test tests/test_run_pope_cli.py (~l.365) still expected internvl to raise NotImplementedError; with the loader implemented it fails (outside P1-3's file list) | reassignment 1: same builder, file added, assert on an unregistered model name instead of llava (P1-4 would break it again)
