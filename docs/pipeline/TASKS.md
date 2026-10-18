# TASKS: Phase 1 (Three-model harness + RQ1)
Phase 0 tasks: docs/pipeline/archive/phase0_TASKS.md.
Order: {P1-1, P1-2} → R4 (qwen full RQ1, GPU ≈ 2 h) while {P1-5, P1-3 (CPU check)} → P1-4 (CPU check) → R5, R6 (GPU) · R7 (Kaggle, HUMAN) → P1-6.
Max 2 builders in parallel. One GPU job at a time; while R4 runs, quick checks use CPU.
User (2026-10-17): GPU is free; finish the small tasks first. So P1-3 runs its quick check on the GPU before R4 starts.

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
- Status: IN PROGRESS, reassignment 1 (2026-10-17): loader works (256 tokens, greedy 20/20 + 21/21, fp16, 0.049 s/image forward, peak 4.11 GiB; lead cross-check vs lws Mac run: 40/40 answers agree, max dp 0.0077); fixing a stale test

---
## P1-4: llava branch in models.py + Kaggle bundle
- Type: BUILD
- Goal: H1 bundle for llava-hf/llava-1.5-7b-hf and a self-contained Kaggle bundle for the llava RQ1 run (R7, HUMAN).
- Files: vlmhall/models.py, tests/test_models_offline.py, scripts/make_kaggle_bundle.py, tests/test_kaggle_bundle.py, kaggle/README.md, kaggle/run_llava_rq1.sh, kaggle/requirements-kaggle.txt (output: dist/kaggle_llava_rq1.zip, git-ignored)
- Refs: docs/SPEC.md H1, H5, I6; docs/PLAN.md Compute budget + Backup runner; reference/lws_harness/README.md (Kaggle section) and requirements-kaggle.txt (secondary)
- Approved deps: none (weights from run R3)
- Details: 336 canvas, 576 image tokens, LLaVA-1.5 chat template via the processor, fill = CLIP image_mean, fp16, `--device-map auto` support (accelerate) for T4 x2. No quantization. Bundle = vlmhall/, scripts/, manifests/ (pope_analysis_1500 + pope_full_9000 with metas), kaggle/ files; requirements keep Kaggle's own torch/numpy/pandas and pin transformers 5.17.0, accelerate 1.15.0, datasets 5.0.1, huggingface-hub 1.33.0, hf-xet 1.6.0, tokenizers 0.23.2, safetensors 0.8.0. run_llava_rq1.sh: install, print env + GPU, run `python scripts/run_rq1.py --model llava --manifest pope_analysis_1500 --device cuda --device-map auto --out /kaggle/working/results/llava/rq1/rows.csv` (resumable across sessions), then zip /kaggle/working/results. README: exact upload steps (dataset upload, Internet on, GPU T4 x2), expected time, how to resume after the 12 h limit, and how to copy the results back into results/llava/rq1/.
- Quick check (no GPU needed; ≤ 10 min): load llava on CPU (bf16) or with `--device-map auto` and CPU offload, score 2 questions × original,no_image into checks/llava_2/; build the bundle; unzip it into checks/kaggle_unzip/ and run `python scripts/run_rq1.py --help` from there.
- Acceptance: (1) offline tests; (2) 576 visual tokens and finite p_yes on the 2 questions; (3) the bundle has only the listed files and is < 50 MB; (4) pytest + ruff pass.
- Dependencies: P1-3 (models.py), R3
- Status: TODO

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
- Status: step 1 DONE (external/published_pope.csv: 23 found, 20 not found; lead spot-checked); step 2 IN PROGRESS (dispatched 2026-10-17)

---
## Carry-over to Phase 2
- pope_rq2_300: per-model vs shared manifest (I3) decision; build_rq2_manifest fills non-FP rows TP/TN (confirm against R2.4).

## Incident log
(task | cause | action)
- P1-3 | Phase 0 test tests/test_run_pope_cli.py (~l.365) still expected internvl to raise NotImplementedError; with the loader implemented it fails (outside P1-3's file list) | reassignment 1: same builder, file added, assert on an unregistered model name instead of llava (P1-4 would break it again)
