# TASKS: Phase 4 at reduced scope (planned 2026-11-15)
Status: STARTED 2026-11-15 on the user's "Go". This approves P4-1..P4-5, no package installs, and local commits. Runs still need "run <ID>"; pushing needs "push". The MME regression reading (<= 20 points) stands unless the user changes it.
2026-11-15, user: "Eta and push if you want and i approve evrything". The lead takes this as approval of: overwriting qwen's degenerate detector_final output, P4-6 (detector robustness variant), the MME <= 20-point reading, and pushing main to origin.

Phase 3 files: docs/pipeline/archive/phase3_{CONTEXT,TASKS,RUNS,SCOPE_CHECK}.md. Scope decision: HANDOFF.md section 2026-11-15.

## Document notes (conflicts and readings)
- PLAN puts Phase 4 at Nov 4-10. The submitted midterm moved the freeze to Nov 21, and the user said on 2026-11-13: "don't worry about the dates". Target: freeze Nov 21.
- SPEC R4.5/R4.6 list layer-PAI; it was dropped under R4.7 (PLAN Phase 4: "If R4.7 dropped R4.4, this phase runs the full evaluation of the reproductions and the final detector only").
- SPEC R4.3 rebalancing shifts a yes/no logit, so it is defined only on yes/no benchmarks (POPE, MME, HallusionBench, AMBER discriminative). It is reported as N/A on CHAIR, AMBER generative and VQAv2.
- SPEC R4.6 "MME and VQAv2 move by <= 1 point". VQAv2 is read as <= 1 accuracy point. MME perception is a 0-2000 total, so it is read as <= 1 percentage point of the maximum (<= 20 points). Both raw deltas are reported. Approved by the user on 2026-11-15 ("i approve evrything").
- SPEC R3.2 asks for an AMBER test. The reliance features need counterfactual passes that do not exist for AMBER, so the AMBER test uses the feature sets that need none (confidence, cheap, onepass). The full sets are tested on POPE only.
- The generation cost of VCD/PAI is why P4-1 exists. The current cache-free decoding (vlmhall/decoding/__init__.py) costs one full forward per stream per token. The lead's estimate: about 25 GPU-h for qwen's generative benchmarks, and far more for llava on Kaggle.
- POPE exclusion count. SPEC R4.5 says "the 8,500 non-tuning questions" (pope_full_9000 minus pope_tune_500 by (split, question_id)). vlmhall/manifests.py RQ4_EXCLUSION_RULE (recorded in pope_tune_500.meta.json) excludes by item_key, because a tuned yes question is shared by all three splits; that leaves 7,975. No tuning happens in Phase 4 (R4.4 dropped; published VCD/PAI settings), so I4 is not at stake. Lead decision 2026-11-15: follow SPEC (8,500), per the rule that SPEC wins on what done means. analyze_rq4_full states the gap in its md/meta.

## P4-1: KV-cached generation for VCD and PAI
- Type: BUILD
- Goal: token-by-token generation with a KV cache for `--method vcd` and `--method pai`.
  - Each of a method's two streams keeps its own cache. For Qwen2.5-VL, each stream also keeps its own mRoPE state (`rope_deltas`), saved and restored around every forward. This removes the reason the cache-free path exists.
  - Select it with `--decode-cache on|off` in scripts/run_bench.py. The default is on for generative items. `off` is the current cache-free path, kept unchanged as the reference.
  - PAI with the cache boosts the newest query row at every step, as the official cached code does (PAI attention.py:90-94), including the first-token policy ("official" / "always").
  - POPE / yes-no scoring at the first answer position is unchanged.
  - Record decode_cache in the rows' method settings and the meta.
- Files: vlmhall/decoding/__init__.py, vlmhall/decoding/vcd.py, vlmhall/decoding/pai.py, vlmhall/bench.py, scripts/run_bench.py, tests/test_decoding_cache.py
- Refs:
  - SPEC R4.1, R4.2, R4.5, I6.
  - vlmhall/decoding/__init__.py docstring (why cache-free).
  - Official cached decoding: VCD vcd_utils/vcd_sample.py; PAI attention.py, CFG.py.
  - docs/pipeline/CONTEXT.md.
- Approved deps: none
- Quick check (laptop GPU, only when no run is active; one model at a time):
  - Run the following with `--decode-cache off` and `--decode-cache on` (out folders off/on), each with `--method pai` and then `--method vcd`:
    `.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark chair_500 --method <m> --limit 3 --decode-cache <x> --out checks/p4_1/qwen_<m>_<x>`
  - The same for `--model internvl`.
  - Compare pred_answer and the s per new token.
- Acceptance:
  1. Unit tests on tiny random-weight models built from configs (no download) pass:
     - a LLaMA-type decoder;
     - a Qwen2.5-VL-type model with two interleaved streams (and different visual inputs per stream);
     - cached = cache-free tokens for argmax decoding (PAI with gamma 1 and 1.1, both first-token policies);
     - VCD scores equal within 1e-4 in fp32 over >= 8 steps.
  2. Quick check, PAI: identical pred_answer on 3/3 items for qwen and internvl.
  3. Quick check, VCD (same per-item seed): identical pred_answer on >= 2/3. Report the first differing token index for any difference (fp16 can diverge late).
  4. Cached is >= 5x faster in s per new token than off on the qwen check.
  5. pytest and ruff clean.
- Dependencies: none
- Status: DONE (2026-11-15), with acceptance 4 met for VCD only (see the incident log).
  - Changed: decoding Stream has its own KV cache and rope_deltas, swapped in around each forward; Forwarder.prefill/step; cached generate in vcd/pai; --decode-cache on|off (default on, in meta and method_settings).
  - Tests: 31 new; pytest 898 passed, 1 skipped; tiny-model cached vs cache-free max score diff <= 6.2e-06.
  - Ruff: clean on P4-1's files; the only failure is E501 in P4-4's in-progress file.
  - GPU quick check (lead, 16:36-16:43Z after R18; checks/p4_1/, 3 chair_500 items x 64 new tokens each):
    - PAI identical text 3/3 on qwen and on internvl (acceptance 2 met).
    - VCD identical 2/3 on qwen (first differing token index 19 of 64: " is" vs "'s", the seeded sample under fp16) and 3/3 on internvl (acceptance 3 met).
    - s per new token, off -> on: qwen vcd 0.2703 -> 0.0521 (5.2x); qwen pai 0.1626 -> 0.0703 (2.3x); internvl vcd 0.1085 -> 0.0403 (2.7x); internvl pai 0.2673 -> 0.0547 (4.9x).
  - Follow-up: external/README.md:190,223 still say cache-free; moved into P4-3.

## P4-2: One-pass RQ3 features (image-attention mass per layer + logit lens)
- Type: BUILD
- Goal:
  - scripts/run_rq3_features.py with vlmhall/rq3_features.py: one eager forward per question at the first answer position (no generation). It records:
    - per LLM layer, the answer-position attention mass on the image tokens, mean over heads (vlmhall.attention.capture_attention; never store all layers' attention at once);
    - per layer, the logit-lens yes/no gap: the layer's hidden state at the answer position through the model's final norm and lm_head, yes/no logsumexp as vlmhall.scoring;
    - the final p_yes, yes/no logits and pred_answer.
  - Rows are keyed (benchmark, split, question_id), with columns attn_img_L<l> and lens_gap_L<l>.
  - Manifests: pope_full_9000, pope_analysis_1500 and amber_disc (the AMBER loader from vlmhall/bench).
  - vlmhall/features.py gets 17 "onepass" features with cost 0 extra passes (the answer pass run with eager attention):
    - attention mass averaged over 8 equal layer bins (attn_bin1-8);
    - logit-lens gap averaged over the same 8 bins (lens_bin1-8);
    - lens_commit (the first layer from which the lens answer equals the final answer at every later layer, divided by the number of layers).
  - FEATURE_SETS adds "onepass" (= cheap + 17) and "full_v2" (= full + 17, 48 features). Existing sets and their outputs are unchanged.
- Files: vlmhall/rq3_features.py (new), scripts/run_rq3_features.py (new), vlmhall/features.py, tests/test_rq3_features.py, tests/fixtures/rq3_features/*
- Refs: SPEC R3.1, R2.1, H4, H5, I6 (fp16 eager, never bf16); PLAN Phase 4 "R3 final (adds the R1 and R2 features from all models)"; CONTEXT
- Approved deps: none
- Quick check (laptop GPU, only when no run is active). On 2026-11-15 the GPU is reserved for the lead's run R18 until the lead says it is free: write the code and CPU tests first, run no GPU command, and if the GPU is still reserved when everything else is done, report PARTIAL with the GPU check pending.
  - `.venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest pope_analysis_1500 --limit 5 --out checks/p4_2/qwen_pope`
  - the same with `--manifest amber_disc --out checks/p4_2/qwen_amber`
  - `--model internvl --manifest pope_analysis_1500 --limit 5 --out checks/p4_2/internvl_pope`
- Acceptance:
  1. Attention masses lie in [0, 1].
  2. The last layer's lens gap equals the model's final yes-no gap within 1e-3 (same forward).
  3. p_yes is within 2e-2 of results/<model>/rq1/rows.csv (condition original) for the same 5 POPE questions (eager vs sdpa fp16).
  4. Resume-safe writer and meta (H4), and the H5 greedy check.
  5. Fixture tests cover binning, lens_commit and the feature-set definitions.
  6. pytest and ruff clean.
- Dependencies: none
- Status: DONE (2026-11-15).
  - GPU quick check (lead, 16:43-16:45Z; checks/p4_2/): all 3 commands exit 0, greedy check 5/5 PASS each.
    - Attention mass in [0.0068, 0.429], 0 outside [0, 1] (acceptance 1).
    - Last-layer lens vs final gap max |diff| 3.6e-15 (acceptance 2).
    - p_yes vs the RQ1 rows: qwen POPE max |diff| 7.5e-4, qwen AMBER (vs bench greedy rows) 2.2e-5, internvl POPE 2.3e-4; lead recomputed qwen and internvl with pandas (acceptance 3).
    - internvl ran in float32: the fp16 eager probe gave NaN/inf logits and the designed device fallback switched to fp32 (its RQ1 reference rows are fp16 sdpa). Noted for R21's time and memory: 0.18 s per forward + 0.067 s per lens.
  - Changed: vlmhall/rq3_features.py (hidden-state capture with the final norm applied in the hook; lens through lm_head; meta checks), scripts/run_rq3_features.py (resume, meta, fp16 probe and fallback, H5 check with exit 2, reference p_yes comparison), 17 onepass features in vlmhall/features.py.
  - Tests: 27 new; pytest 945 passed, 1 skipped; ruff clean. Acceptance 1, 2, 4, 5, 6 met on CPU fixtures; 3 pending the GPU.
  - Deviation, accepted by the lead: FEATURE_SETS keeps the 4 v1 sets, and onepass / full_v2 are in FEATURE_SETS_V2, so train_detector's v1 outputs cannot change. P4-5 uses FEATURE_SETS_V2.
  - Details: bins are weighted by relative depth (4.5 layers per bin at 36 layers). lens_commit = c/L with 0-based c, and 1.0 if the lens never commits.
  - Pending: the 3 GPU quick-check commands after R18 (the lead runs them).

## P4-3: Kaggle bundle for llava Phase 4 (R20)
- Type: BUILD
- Goal: `scripts/make_kaggle_bundle.py --job phase4` and `kaggle/run_llava_phase4.sh`, with JOB set to one of:
  - `greedy9000`: run_pope `--method greedy` on pope_full_9000, out results/llava/rq4/greedy;
  - `bench_vcd` / `bench_pai`: run_bench `--method vcd|pai`, BENCHMARK list (default all), cached decoding;
  - `features`: run_rq3_features on pope_analysis_1500 and amber_disc.

  Also:
  - `LIMIT=n` check mode writes to /kaggle/working/results_check only.
  - MAX_HOURS stop-and-resume; results.zip at the end.
  - `scripts/import_kaggle_results.py` supports these outputs (rq4/greedy, bench/<benchmark>_<method>, rq3_features/<manifest>) with the same refusal checks as now.
  - kaggle/README.md gets section 8 with the upload, notebook and import steps.
- Also (moved from P4-1): external/README.md lines 190 and 223 still describe VCD/PAI generation as cache-free. Update them to say generation uses a per-stream KV cache by default (`--decode-cache on`), with `off` kept as the cache-free reference; cite the P4-1 check (cached = cache-free text on 3/3 PAI items for qwen and internvl).
- Files: scripts/make_kaggle_bundle.py, kaggle/run_llava_phase4.sh, kaggle/README.md, scripts/import_kaggle_results.py, tests/test_kaggle_phase4.py, external/README.md, and (added at reassignment 1) tests/test_kaggle_bundle.py and tests/test_import_kaggle_results.py, only the assertions that pin the pre-Phase-4 job and experiment sets
- Refs: SPEC I1-I3, H4; kaggle/README.md sections 6-7; CONTEXT
- Approved deps: none
- Quick check: tests only; `bash -n kaggle/run_llava_phase4.sh`; `.venv/Scripts/python scripts/make_kaggle_bundle.py --job phase4 --out dist/kaggle_llava_phase4.zip` (list files + sha256)
- Acceptance:
  1. The bundle builds from a clean commit and contains P4-1's and P4-2's code.
  2. LIMIT runs can never write into the main results folder.
  3. An import dry run on a fixture zip passes for each JOB and refuses a broken one (missing rows, NaN, wrong benchmark).
  4. pytest and ruff clean.
- Dependencies: P4-1, P4-2
- Status: DONE (2026-11-15), after reassignment 1.
  - Reassignment 1 report DONE: only the 5 pinned assertions changed (test_kaggle_bundle.py:302; test_import_kaggle_results.py:549, :695, :827, :841); test_kaggle_phase4.py already covers the newly allowed imports (rq4 greedy, bench vcd/pai) and the still-refused ones (bench pai_always, rq4 with no method). Lead verification: pytest 1064 passed, 1 skipped; ruff clean; bash -n clean.
  - Features jobs on Kaggle use `--ref-rows none`; the lead compares llava p_yes with results/llava/rq1 after import.
  - First report PARTIAL: bundle, run script, import, README section 8, external/README.md:190,223 done; tests/test_kaggle_phase4.py 104 pass; ruff and bash -n pass; quick-check zip 72 files, 0.855 MB, git_dirty=True.
  - Blocker: 4 pytest failures from 5 old assertions outside its Files that pin the pre-Phase-4 sets (tests/test_kaggle_bundle.py:302 job set; tests/test_import_kaggle_results.py:549 and :695 rq4 greedy refusal, :827 experiment set, :841 bench vcd refusal).
  - Lead: Phase 4 extends these sets on purpose, so the two files join Files for those assertions only; reassigned to the same builder. The final bundle is rebuilt by the lead from a clean commit.

## P4-4: Full evaluation table (R4.5, R4.6) + H9 recheck
- Type: ANALYZE
- Goal: `scripts/analyze_rq4_full.py --model <m> (repeatable)`. For each model and method (greedy, vcd, pai, rebalance) it reports:
  - POPE accuracy, F1, yes-ratio on the 8,500 non-tuning questions (pope_full_9000 minus pope_tune_500; per split and pooled);
  - MME perception total;
  - HallusionBench all, pair and figure accuracy;
  - AMBER discriminative accuracy/F1 and generative CHAIR/Cover/Hal/Cog;
  - CHAIR-500 CHAIRs/CHAIRi/recall;
  - VQAv2 accuracy;
  - added latency per sample vs greedy, same machine only.

  All with 95% bootstrap CIs (clusters as analyze_bench).

  R4.6:
  - Paired diffs vs greedy on the same items: paired bootstrap, plus McNemar on yes/no items.
  - Paired diffs vs the matched rebalancing control: greedy's logit gap shifted to the method's yes ratio (vlmhall.rebalance); yes/no benchmarks only, N/A elsewhere and stated.
  - Regression flags: VQAv2 |delta| <= 1 point; MME |delta| <= 20 points (both raw deltas shown).

  H9 recheck:
  - POPE greedy accuracy/F1 vs external/published_pope.csv per model, reusing scripts/baseline_table.py logic;
  - llava from its new pope_full_9000 greedy rows.
- Inputs (read only):
  - greedy POPE: qwen results/qwen/rq1/rows.csv (condition original); llava results/llava/rq4/greedy/rows.csv (R20); internvl results/internvl/rq1/rows.csv.
  - methods: results/<model>/rq4/{vcd,pai}/rows.csv.
  - benchmarks: results/<model>/bench/<benchmark>/ (greedy) and <benchmark>_<method>/.
  - Missing inputs are listed with status missing/partial, never dropped.
- Outputs: results/rq4_full/rq4_full.{csv,md,meta.json} and results/baselines_phase4/pope_vs_published.{csv,md,meta.json}. Existing results/baselines/ stays untouched.
- Files: scripts/analyze_rq4_full.py (new), scripts/baseline_table.py (an option for other greedy rows; default outputs unchanged), tests/test_analyze_rq4_full.py, tests/fixtures/phase4/*
- Refs: SPEC R4.3, R4.5, R4.6, H7, H9, I4, I5; CONTEXT; scripts/analyze_rq4_repro.py and analyze_bench.py (reuse, don't copy)
- Approved deps: none
- Quick check: `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_rq4_full.py --model qwen --model llava --out checks/p4_4` on today's rows. llava POPE vcd/pai exist; the rest show missing/partial.
- Acceptance:
  1. POPE uses exactly 8,500 questions per model, with n shown.
  2. Every paired result states its n and basis.
  3. Rebalancing N/A on generative benchmarks is written in the table.
  4. On the existing llava rows, vcd/pai POPE values equal an independent pandas computation on the same 8,500 questions (fixture or quick-check test).
  5. Fixture tests with known answers pass.
  6. pytest and ruff clean.
- Dependencies: none (code); the real table needs R18-R20
- Status: DONE (2026-11-15).
  - Builder: scripts/analyze_rq4_full.py; baseline_table.py gains --greedy-rows/--greedy-manifest (default CSV byte-identical); 20 tests + fixtures; pytest 918 passed, 1 skipped; ruff clean.
  - Quick check (checks/p4_4/): 644 rows, POPE n 8,500 per model; llava pooled vcd acc 0.8555 / F1 0.8486, pai 0.8701 / 0.8604; qwen vcd partial (R18 was writing).
  - Final table (lead, 2026-11-18, after R18-R20 DONE): `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_rq4_full.py --model qwen --model llava --data-cache checks/data_cache` (log docs/pipeline/logs/P4_rq4_full.log), exit 0 in 72 s; results/rq4_full (644 rows) and results/baselines_phase4. Status counts: value 212 complete, 16 missing (only llava amber_disc/amber_gen vcd/pai, the R20 quota fallback), 32 n/a (rebalancing on generative benchmarks). H9: 12/12 compared, all within 3 points, published value inside our CI.
  - Lead spot-checks: qwen pai POPE pooled recomputed from results/qwen/rq4/pai/rows.csv on pope_full_9000 minus pope_tune_500: n 8500, acc 0.871059, F1 0.858581 = the table; qwen chair_500 pai CHAIR_s 0.176 = run_bench's scores.json. qwen CHAIR-500 captions under greedy/vcd/pai have the same length (64 tokens) and repetition share (0.26/0.23/0.25), so the higher CHAIR under vcd/pai is not degenerate output (SPEC I5: a negative result).
  - Registered: RESULTS.md lines 3222-3439 (218 rows, complete cells only), written by checks/results_rows_rq4_full.py from rq4_full.csv and pope_vs_published.csv; the block equals the generator output.
  - Lead spot-check: llava vcd pooled on the 8,500, recomputed independently with pandas: n 8500, acc 0.855529, F1 0.848619 = the table.

## P4-5: Final detector (R3 final)
- Type: ANALYZE
- Goal: `scripts/train_detector.py --features-rows <rq3_features rows.csv>` adds the onepass and full_v2 sets (vlmhall.features.FEATURE_SETS_V2, from P4-2; FEATURE_SETS keeps the v1 sets). Training stays on POPE H3a train only (random + popular questions of train images; C tuned by CV on train). Two test sets:
  1. POPE H3a test (adversarial questions of test images), all sets.
  2. AMBER discriminative for the sets with no counterfactual pass (confidence, cheap, onepass). Labels:
     - fp = gt "no" and pred "yes", on every AMBER item (reassignment 1; was: existence questions only);
     - fp/pred_yes = the same label among the AMBER "yes" answers (reassignment 1);
     - error = any wrong answer, all AMBER items.

  Metrics (R3.3): AUROC, P@90R, ECE with bootstrap CIs, and paired AUROC diffs vs confidence and vs cheap (cluster bootstrap by image_id). Output: results/<model>/rq3/detector_final_<manifest>.{csv,md,meta.json}.
- Files: scripts/train_detector.py, vlmhall/detector.py, tests/test_detector_final.py
- Refs: SPEC R3.1-R3.4, I4, H3a, H7; CONTEXT
- Approved deps: none
- Quick check: tests only, plus `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_analysis_1500.csv --features-rows checks/p4_2/qwen_pope/rows.csv --limit 50 --out checks/p4_5`
- Acceptance:
  1. Without `--features-rows`, the detector_v1 outputs reproduce byte-identically.
  2. AMBER items are never used in training or CV.
  3. Tests cover the AMBER label rules.
  4. pytest and ruff clean.
- Dependencies: P4-2
- Status: DONE, 2026-11-15: qwen, internvl and llava registered. llava (after R20): RESULTS.md lines 3165-3191, spot-check AMBER error/all confidence AUROC 0.7936 and fp/all 0.7237 recomputed from the raw rows (match). P4-6's clipped variant for llava: lines 3192-3218, yes_no_mass shift 3219-3221. Earlier: reassigned once (AMBER fp labels).
  - Changed: train_detector.py gains --features-rows (POPE plus optional AMBER rows), --amber-manifest, --model; writes detector_final_<manifest>.{csv,md,meta.json}; the v1 path is unchanged. vlmhall/detector.py adds evaluate_vs_refs, zero_pass_sets, amber_test_set, align_to_manifest, first_per_split, check_disjoint.
  - Tests: 15 new (AMBER label rules, AMBER kept out of training and CV, v1 equivalence, end-to-end); its files 68 pass. Full suite at that time: 956 pass, 4 fail, all 4 in P4-3's in-progress Kaggle tests.
  - Acceptance 1: v1 rerun for 3 models, 12/12 CSVs byte-identical. 2-3: tests. 4: clean on its files.
  - Quick check: exit 1 as expected, because checks/p4_2/qwen_pope has only 5 adversarial rows ("145 questions have no one-pass row"). A plumbing run with synthetic per-layer columns passed (24 rows, 7.5 s; metrics meaningless).
  - Pending: the real run on R21's rows; the lead runs it when R21 is DONE.
- Real run, qwen (lead, 2026-11-15, after R21): `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_full_9000.csv --features-rows results/qwen/rq3_features/pope_full_9000/rows.csv results/qwen/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv`, 75 s, 24 rows in results/qwen/rq3/detector_final_pope_full_9000.*.
  - POPE H3a rows are sound: confidence 0.849 and cheap 0.948 (+0.099 [0.073, 0.128]) equal the v1 values after P3-7. Spot-check: AMBER error/all confidence AUROC 0.8284 recomputed from the raw R21 rows, match.
  - The AMBER fp test is degenerate (incident log). Not registered in RESULTS.md; the qwen output must be regenerated after the fix below (overwrite needs the user's OK).
- Reassignment 1 (2026-11-15): AMBER fp labels use the POPE rule on every AMBER discriminative item.
  - Change vlmhall.detector.amber_test_set / AMBER_TEST_TASKS and train_detector.py (docstrings and meta "not_tested_on_amber" too):
    - fp/all: every AMBER item (existence, attribute, relation); fp = 1 iff gt "no" and pred "yes". Population "all".
    - fp/pred_yes: the AMBER items answered "yes" (all splits); fp = 1 iff gt "no". Population "pred_yes". This task now has an AMBER test.
    - error/all: unchanged.
    - Drop the existence-only population and its "all existence gt are no" check.
  - Why: every existence question has gt "no", so there fp equals pred_yes, which equals p_yes > 0.5; any set containing p_yes scores AUROC near 1 by construction (qwen cheap 0.998, P@90R 0.986).
  - Quick check: `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_full_9000.csv --features-rows results/qwen/rq3_features/pope_full_9000/rows.csv results/qwen/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv --out checks/p4_5_fix` (about 75 s; never write to results/).
  - Added acceptance:
    5. Tests cover the new AMBER rules (fp/all on all splits with the POPE rule; fp/pred_yes on "yes" answers only; error unchanged) and no existence-only population remains.
    6. In the quick-check CSV there are 9 AMBER rows (3 tasks x confidence, cheap, onepass), and the 18 pope_h3a_test rows equal those in results/qwen/rq3/detector_final_pope_full_9000.csv on every metric column.
    7. Acceptance 1 still holds (v1 outputs byte-identical for the 3 models, to a checks/ directory).
- Reassignment 1 result (builder DONE, 2026-11-15): AMBER_TEST_TASKS covers fp/all, error/all and fp/pred_yes, with the POPE rules on every split; tests 16; pytest 1065 passed, 1 skipped; ruff clean. Quick check: 27 rows in 115 s (checks/p4_5_fix), 9 AMBER rows, the 18 pope_h3a_test rows byte-identical to the first run; v1 12/12 CSVs byte-identical.
  - Lead spot-check, qwen AMBER from raw R21 rows: fp/all n 14,216 with 733 positives, confidence AUROC 0.778 (match); fp/pred_yes n 4,606, 0.7131 (match).
- internvl run (lead, 2026-11-15): `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model internvl --manifest manifests/pope_analysis_1500.csv --features-rows results/internvl/rq3_features/pope_analysis_1500/rows.csv results/internvl/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv`, 99 s, 27 rows; RESULTS.md lines 3051-3077. Spot-check: AMBER error/all confidence AUROC 0.8152 recomputed from the raw rows (match).
  - Finding, not an incident: on AMBER the trained internvl detectors fall to or below chance (cheap error/all 0.480, fp/all 0.529) while confidence alone keeps 0.815 / 0.792. Lead diagnosis (scratch check, not registered): yes_no_mass is nearly constant on internvl's POPE training questions (mean 0.999989, sd 2.1e-5) but varies on AMBER (1% of items at z <= -222, min z -4,009 on the POPE scale); its positive standardized weight then dominates the linear score, and on AMBER low yes_no_mass goes with errors. qwen's shift is milder (train sd 1.1e-3, AMBER 1% at z <= -11) and its trained sets also trail confidence on AMBER error/all. The detector follows the registered protocol (R3.2); a robustness variant (clip test features to the train range, or drop near-constant features) would be a protocol addition and needs the user's OK.
- qwen rerun (lead, 2026-11-15, after the user's approval): same command as the first run; 108 s, 27 rows, byte-identical to the builder's checks/p4_5_fix CSV; git_dirty false. RESULTS.md lines 3078-3104.

## P4-6: Detector robustness variant (feature clipping) and shift diagnostics
- Type: ANALYZE
- Goal: a sensitivity variant of the P4-5 final detector that shows whether the AMBER transfer failure comes from out-of-range features. With `--clip-to-train`, train_detector's final path clips every test feature (POPE H3a test and AMBER) to the [min, max] of that task's training rows before standardization. Everything else is unchanged: training rows, C grid and CV, feature sets, metrics, bootstrap. The main P4-5 result stays the registered protocol; this variant is reported next to it.
  - Outputs, new stems only, never overwriting P4-5 files:
    - results/<model>/rq3/detector_final_clipped_<manifest>.{csv,md,meta.json} and its companions, same columns as detector_final;
    - detector_final_shift_<manifest>.csv, one row per (task, feature) for every feature in the sets tested on AMBER (confidence, cheap, onepass). Columns: train mean and sd; for each test set, the fraction of rows below the train min and above the train max, and min / median / max z on the train scale.
- Why: on internvl, yes_no_mass has train sd 2.1e-5 on POPE but reaches z -4,009 on AMBER; cheap error/all AUROC on AMBER is 0.480 vs 0.815 for confidence (P4-5 finding).
- Files: scripts/train_detector.py, vlmhall/detector.py, tests/test_detector_robust.py (new)
- Refs: SPEC R3.2-R3.4, I4, I5; CONTEXT
- Approved deps: none
- Quick check: `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model internvl --manifest manifests/pope_analysis_1500.csv --features-rows results/internvl/rq3_features/pope_analysis_1500/rows.csv results/internvl/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv --clip-to-train --out checks/p4_6` (about 2 min; never write to results/).
- Acceptance:
  1. Without `--clip-to-train`, the detector_final outputs for qwen and internvl reproduce byte-identically (to checks/), and the v1 outputs stay byte-identical for the 3 models.
  2. Clipping bounds come from training rows only. AMBER and test rows never affect the bounds, the scaler, C or the fit (tested).
  3. Tests cover the clip rule on a tiny fixture (values below min, above max and inside the range) and the shift table columns.
  4. In the quick check, the shift table reports yes_no_mass with train sd near 2.1e-5 and an AMBER min z near -4,009 (the lead's scratch values).
  5. pytest and ruff clean.
- Dependencies: P4-5
- Status: DONE, 2026-11-15.
  - Builder: detector.py adds union_features, train_bounds, clip_to_bounds and shift_table; train_detector.py adds --clip-to-train (writes detector_final_clipped_* and detector_final_shift_*; the shift table is written only with the flag). 9 new tests. Byte-identity to checks/p4_6_ident: final qwen and internvl, and v1 for 3 models, identical. pytest 1074 passed, 1 skipped (an earlier run had 6 WinError 1455 paging-file failures while CPU jobs overlapped; they pass alone and in the lead's rerun); ruff clean.
  - Acceptance 4: train sd 2.18e-5 and AMBER min z -3,929. The lead's -4,009 used the eager-pass POPE yes_no_mass; the detector trains on the RQ1-row answer features (builder reproduced -4,009 from the eager rows). Accepted.
  - Lead runs: `... train_detector.py --model qwen|internvl ... --clip-to-train` (commands in RESULTS.md), 27 rows each. RESULTS.md lines 3105-3164 (qwen clipped 3105-3131, qwen yes_no_mass shift 3132-3134, internvl clipped 3135-3161, internvl shift 3162-3164).
  - Spot-checks: internvl clipped AMBER error/all cheap AUROC 0.7041 recomputed from the predictions file (match); the share of AMBER yes_no_mass below the train min is 0.2864 counted from the raw rows at the rounded bound 0.999851 vs 0.285875 in the table (exact bound; consistent). The lead's full verification: 1074 passed, 1 skipped; ruff clean.
  - Reading: clipping restores internvl's AMBER transfer for FP (cheap fp/all 0.529 -> 0.872, above confidence 0.792) but not for errors (0.480 -> 0.704, still below confidence 0.815); qwen barely changes (cheap error/all 0.736 both ways). Out-of-range yes_no_mass explains internvl's collapse; the error-detector gap to confidence on AMBER remains.

## Order
- Round 1: P4-1 (GPU quick check) + P4-4 (CPU).
- Round 2: P4-2 (GPU quick check).
- Round 3: P4-3 + P4-5 (CPU).
- The runs fill the gaps (RUNS.md). Builder GPU quick checks never overlap a laptop run.

## Incident log
(task | cause | action)
- R19 (lead, operations) | on the user's "Stop" the lead stopped the chain's background task and killed the run_bench python processes, but the chain's bash subshell survived: R19_vcd ended (exit 127), R19_pai's Valorant guard waited from 21:32Z, and when the game closed it started PAI at 23:52:54Z next to the resumed VCD run (checks/r19_resume.sh); PAI hit CUDA OOM after 13 s (exit 1), and the old chain printed CHAIN DONE. No rows lost: the six *_pai rows.csv files hold only the header; the VCD run continued. | For a pause, kill the chain's bash.exe processes (command line contains the chain script) before the python ones. The resume script runs PAI after VCD and resumes from 0 rows.
- P4-5 | sanity check on the first real run (qwen): the AMBER fp test used the existence questions only, where every gt is "no", so fp equals pred_yes, which equals p_yes > 0.5 (checked on 4,924 rows); sets containing p_yes scored AUROC 0.998 (cheap) and 0.997 (onepass) by construction. Cause: the lead's task text defined fp on existence questions without a population. | Reassignment 1: fp on AMBER uses the POPE rule (gt no, pred yes) on all items, and fp/pred_yes gains an AMBER test. The degenerate qwen output is not registered; it is regenerated after the fix.
- R19/R21 (lead, operations) | the first snapshot export used plain `git archive`, which with core.autocrlf=true wrote CRLF text files; the CHAIR scorer refused external/chair_synonyms.txt on its sha256 during the R19 LIMIT check (rows were written; scoring only). | Re-exported with `git -c core.autocrlf=false archive`, verified 615/615 files byte-identical to the a265d89 blobs, rescored the check with --score-only (exit 0). R18's export had the same CRLF issue but R18 reads only manifests (-text, unconverted) and scores from logits, so it was unaffected.
- P4-1 | acceptance 4 (>= 5x per new token on qwen) met by VCD (5.2x) but not by PAI (2.3x). Diagnosis from the check logs: cached PAI forwards cost 41 ms (image stream, eager attention + hooks) and 29 ms (text-only CFG stream), close to the cached floor (VCD sdpa 26 ms). PAI's text-only stream is short, so it costs only 31 ms even without a cache, which caps the possible PAI speedup at about 3x. This is a ceiling of the method, not a defect; outputs are identical 3/3. | Accepted by the lead as DONE with the PAI figure stated; R19's estimate recomputed from the measured rates (RUNS.md).
- R19 vcd (run crash) | 2026-11-16 04:36Z: chair_500 q477671 gave non-finite float16 logits, and the per-item float32 reload failed with "OSError: The paging file is too small for this operation to complete. (os error 1455)" (Windows commit limit 39.4 GB = 31.4 GB RAM + 8 GB pagefile, under pressure from other apps at that moment). Not a code fault: run_bench unloads float16 before the reload, and the same item fell back cleanly in the greedy run (2026-11-13 22:15, float32 loaded in 14.4 s). amber_gen_vcd had finished (1,004/1,004); chair_500_vcd kept its written rows; no rows were lost | resumed at 04:40Z with checks/r19_vcd_resume2.sh (vcd step only; log appends; commit free 12.5 GB at restart; hard stop 05:45Z per the user's "not run laptop overnight"; stops if Valorant starts)
- R19 vcd (resume2 failed) | 04:38Z: on resume the fp16 probe runs on the first item still to do, which is chair_500 q477671 (non-finite in fp16), so the probe moved to fp32 for the whole remainder, and that fp32 load failed with the same OSError 1455 (commit 27.1 of 39.4 GB in use; processes' private bytes 16.9 GB, pools 2 GB, about 8 GB unattributed). A successful fp32 probe would have run the remaining 1,427 items in fp32 (slow; mixed dtype in chair_500_vcd) | resume3 (checks/r19_vcd_resume3.sh, 04:5xZ) runs `--benchmark vqav2_1000,chair_500` so the probe runs on a vqav2 item (fp16); q477671 then takes the per-item fp32 fallback, as in the greedy run. If that reload fails again, the remedy is to free memory (reboot or close apps) before resuming chair_500; no rows are lost either way
