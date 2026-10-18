# TASKS: Phase 0 (Foundations)
Order: R0 (env) → T1 → {T2, T3} → {T4a, T5} → T6a → T4b (needs R1) → T6b → T7. Max 2 builders in parallel; only T6b and T7 use the GPU.

---
## T1: Setup: package layout, tooling, reference extraction
- Type: BUILD
- Goal: create the package skeleton and tool config so pytest and ruff run, and confirm the venv from R0 has CUDA torch.
- Files: pyproject.toml, requirements.txt, vlmhall/__init__.py, vlmhall/data/__init__.py, scripts/.gitkeep, tests/conftest.py, tests/test_layout.py, tests/fixtures/.gitkeep, manifests/.gitkeep, results/.gitkeep, figures/.gitkeep, reports/.gitkeep, checks/.gitkeep, reference/lws_harness/** (extracted; approved with "go", Oct 17)
- Refs: docs/PLAN.md Phase 0 deliverables; docs/SPEC.md H8; HANDOFF.md "Setup commands"; docs/pipeline/CONTEXT.md Layout + Conventions
- Approved deps: none (the venv and every package come from run R0).
- Details:
  - pyproject.toml: requires-python ">=3.12,<3.14"; [tool.ruff] line-length 120, target-version py312, lint select E,F,W,I,UP,B, extend-exclude smoke_test, reference, .venv; [tool.pytest.ini_options] testpaths ["tests"], pythonpath ["."], marker `gpu` (skipped by default).
  - requirements.txt: exact pins for the top-level packages actually installed in .venv (torch+cu130, torchvision, the smoke_test/requirements.txt set, pytest, ruff, scikit-learn, matplotlib), taken from `pip freeze`.
  - Extraction (approved): `unzip -q lws_harness.zip -x '__MACOSX/*' 'lws_harness/.venv/*' '*/__pycache__/*' '*/.pytest_cache/*' '*.DS_Store' '*.pyc' -d reference/`. Do not modify or delete lws_harness.zip.
  - tests/test_layout.py: imports vlmhall and checks that every layout directory exists.
- Quick check: `.venv/Scripts/python -m pytest -q && .venv/Scripts/python -m ruff check vlmhall scripts tests && .venv/Scripts/python -c "import torch, vlmhall; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- Acceptance: (1) pytest passes; (2) ruff clean; (3) torch version ends in +cu130 and CUDA is available on the RTX 5070 Ti; (4) ruff and pytest do not touch smoke_test/ or reference/; (5) if extracted, reference/lws_harness/ contains no .venv, __MACOSX, __pycache__ or .DS_Store.
- Dependencies: R0
- Status: DONE (2026-10-17; lead verified pytest 12 passed + 1 gpu skipped, ruff clean, reference/ 83 files, no venv/MACOSX)

---
## T2: vlmhall/device.py + vlmhall/io.py
- Type: BUILD
- Goal: device/dtype selection, finiteness probe, timing gate, environment logging, VRAM guard; resume-safe CSV writer and run metadata.
- Files: vlmhall/device.py, vlmhall/io.py, tests/test_device.py, tests/test_io.py
- Refs: docs/SPEC.md H4, H6, §0 S1 and "Harness rules"; docs/PLAN.md "Backup runner" (log mem_get_info at start, abort if < 9 GB free); smoke_test/smoke_test.py resolve_device (l.538), check_dtype (l.581), check_versions (l.605), setup_logging (l.614), _row_complete / prepare_results_file / read_results (l.290–346)
- Approved deps: none
- Details:
  - device: resolve_device("auto"|"cuda"|"mps"|"cpu"); resolve_dtype("auto" → fp16 on cuda/mps, bf16 on cpu); finite_probe(fn, dtypes) returns the first dtype whose logits are finite (generic callable, no model import); TimingGate records per-forward seconds by kind (image/text) and logs a WARNING when a CUDA image forward takes > 1 s; env_info() returns python, platform, torch, cuda, transformers, GPU name, total/free VRAM; check_free_vram(min_gb) raises with a clear message below the threshold.
  - io: ResumableCSV(path, columns, key_cols) opens, drops a torn last row (rewrite + fsync), exposes done_keys, appends with flush + os.fsync per row; read_results(path) -> DataFrame; write_meta(path, dict) adds env, the command line, manifest name + sha256, git commit (None when not a repo), UTC timestamps; sha256_file; setup_logging(log_path).
- Quick check: tests only
- Acceptance: tests cover (1) torn last row dropped and file still parseable; (2) resume returns the done keys and a second write of the same key is skipped; (3) key = (benchmark, split, question_id, condition), so the same question_id in two splits is two rows; (4) meta.json has env, command, manifest sha256, git=None; (5) TimingGate warns only for CUDA image forwards > 1 s (simulated times); (6) resolve_device("auto") falls back to cpu when CUDA/MPS are monkeypatched off; (7) check_free_vram raises below the threshold (monkeypatched). pytest and ruff pass.
- Dependencies: T1
- Status: DONE (2026-10-17; REQS H4, H6, S1, 9 GB guard; VRAM reported in GiB)

---
## T3: vlmhall/stats.py
- Type: BUILD
- Goal: all H7 statistics as pure numpy functions.
- Files: vlmhall/stats.py, tests/test_stats.py
- Refs: docs/SPEC.md H7, H8, §0 S3 (report n); smoke_test/smoke_test.py bootstrap_ci, bootstrap_diff_ci, mcnemar, _classification, _paired (l.348–440); reference/lws_harness/lws/stats.py (secondary, if extracted)
- Approved deps: none (scikit-learn is installed by R0, for tests only)
- Details: bootstrap_ci(x, n_boot=1000, seed=0, stat=np.mean, groups=None) with optional cluster resampling by `groups` (used later for items shared across splits); n_boot < 1000 raises unless allow_small=True (tests only). paired_bootstrap_diff(a, b, ...) on the same questions. mcnemar(b, c) (same method as the smoke test). auroc(y, score); precision_at_recall(y, score, recall=0.9); ece(y, p, n_bins=15); pope_metrics(gt, pred) → accuracy, precision, recall, F1, yes_ratio, n. Every result dict includes n.
- Quick check: tests only
- Acceptance: tests show (1) auroc equals sklearn.metrics.roc_auc_score on a seeded random fixture within 1e-12; (2) precision_at_recall matches a hand-built toy case; (3) ece = 0 on a perfectly calibrated toy and matches a hand-computed 2-bin case; (4) mcnemar matches smoke_test.mcnemar on 3 (b, c) cases; (5) bootstrap and paired bootstrap are deterministic under a fixed seed, and the 95% CI contains the point estimate; (6) grouped bootstrap resamples whole groups; (7) pope_metrics on a toy confusion matrix. pytest and ruff pass.
- Dependencies: T1
- Status: DONE (2026-10-17; 36 tests; REQS H7, H8, S3)

---
## T4a: vlmhall/manifests.py + vlmhall/data/pope.py (code + fixture tests; split from T4 on 2026-10-17 so it need not wait for R1)
- Type: BUILD
- Goal: deterministic builders for the POPE manifests (H3, H3a) and a POPE loader that yields H2 records from a manifest; T4b runs them on real data.
- Files: vlmhall/manifests.py, vlmhall/data/pope.py, scripts/build_manifests.py, tests/test_manifests.py, tests/test_pope.py, tests/fixtures/fake_pope.py (do NOT write anything in manifests/; T4b freezes them)
- Refs: docs/SPEC.md H2 (POPE), H3, H3a, I3, I4, §0 "Harness rules"; smoke_test/smoke_test.py load_pope (l.256–288); smoke_test/results/smoke_qwen25vl3b.csv (sample order); docs/pipeline/CONTEXT.md
- Approved deps: none
- Details:
  - Source: datasets.load_dataset("lmms-lab/POPE", split="test") (cached by R1). Record the dataset revision sha in each meta.json if available.
  - Columns: benchmark, split, question_id, image_id, question, answer, item_key, row_index. item_key = image_id + "|" + normalized question (identical for the yes questions POPE shares across splits). row_index = index into the HF test split.
  - pope_full_9000: all rows, splits ordered adversarial, popular, random, dataset order within a split.
  - pope_analysis_1500: per split, exactly the smoke_test.load_pope sampler (n=500, seed 0, n//2 yes), in sampled order, splits ordered adversarial, popular, random.
  - pope_tune_500: from pope_full_9000 minus pope_analysis_1500; 250 yes / 250 no, stratified by split (167/167/166), seed 0.
  - api_500: the adversarial 500 of pope_analysis_1500 (= the smoke-test sample).
  - pope_h3a_partition.csv: every POPE image_id assigned train or test, 50/50, seed 0.
  - build_rq2_manifest(results_df, n=300, max_fp=100, seed=0): function + tests only. Do not freeze pope_rq2_300 (it needs model FPs).
  - build_manifests.py refuses to overwrite an existing manifest whose sha256 differs (exit 1, prints both hashes). --limit K builds from the first K rows per split into --out (for dry runs into checks/).
  - data/pope.py: iter_records(manifest) yields H2 records with the PIL image loaded by row_index, asserting that question_id and split match.
- Quick check: tests only. The fixture is an in-memory datasets.Dataset (Dataset.from_dict) with the POPE schema: a few images x 3 splits x 6 questions (3 yes shared across splits, 3 no), small PIL images. build_manifests.py gets a --source fixture|hf option, or an injectable loader, so the CLI is tested end-to-end on the fixture into a tmp dir. No network.
- Acceptance (on the fixture, scaled n): (1) builders take n as a parameter; production defaults are 9000 / 1500 / 500 / 500; (2) the analysis sampler reproduces smoke_test.load_pope index selection exactly on the fixture (same rng calls; compare with a re-implementation parsed from smoke_test.py, not an import of it); (3) each split of the analysis manifest is balanced yes/no (n//2 yes); (4) the tune manifest is disjoint from the analysis manifest by (split, question_id), balanced yes/no and stratified by split; (5) every image_id appears in the partition exactly once; (6) (split, question_id) is unique in every manifest; (7) each manifest has a meta.json with seed, rule, counts and sha256; (8) build_manifests.py prints the number of distinct item_keys among pope_analysis_1500 yes rows; (9) fixture tests need no download. pytest and ruff pass.
- Dependencies: T1
- Status: DONE (2026-10-18; 31 tests; REQS H2 POPE, H3 builders, H3a, I3, I4, key rule)

---
## T4b: Freeze the POPE manifests from the real dataset
- Type: BUILD
- Goal: run build_manifests.py on lmms-lab/POPE and freeze the H3/H3a manifests.
- Files: manifests/pope_full_9000.csv, manifests/pope_analysis_1500.csv, manifests/pope_tune_500.csv, manifests/api_500.csv, manifests/pope_h3a_partition.csv, manifests/*.meta.json, manifests/README.md
- Refs: as T4a; smoke_test/results/smoke_qwen25vl3b.csv (sample order)
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/build_manifests.py --out manifests` (CPU, needs R1), then `.venv/Scripts/python -m pytest -q`
- Acceptance: (1) row counts 9000 / 1500 / 500 / 500; (2) the 500 adversarial question_ids of pope_analysis_1500, in order, equal the `with_image` question_id order in smoke_test/results/smoke_qwen25vl3b.csv (500/500); (3) each split of pope_analysis_1500 is 250 yes / 250 no; (4) pope_tune_500 disjoint from pope_analysis_1500 and 250/250; (5) every POPE image_id in the partition exactly once, report train/test counts; (6) (split, question_id) unique in every manifest; (7) meta.json per manifest with seed, rule, counts, dataset revision, sha256; (8) report the number of distinct item_keys among pope_analysis_1500 yes rows; manifests/README.md states the rules, that manifests are frozen, and the I4 rule: the RQ4 final POPE score excludes every pope_full_9000 row whose item_key is in pope_tune_500 (not only the same (split, question_id)); pope_tune_500.meta.json records that excluded-row count. (9) pytest and ruff pass.
- Dependencies: T4a (DONE), R1 (DONE)
- Status: DONE (2026-10-18; lead spot-check with pandas: counts, smoke order 500/500, 258 yes item_keys, 1025 RQ4 exclusions, 250/250 partition, tune disjoint; all match)

---
## T5: vlmhall/scoring.py + vlmhall/conditions.py (stub registry)
- Type: BUILD
- Goal: model-agnostic yes/no scoring math and the condition registry, with original and no_image implemented.
- Files: vlmhall/scoring.py, vlmhall/conditions.py, tests/test_scoring.py, tests/test_conditions.py
- Refs: docs/SPEC.md H1 (single-token ids), H5, R1.1 (names only), R1.2 (KL, logit gap), §0 S4 and "Harness rules"; smoke_test/smoke_test.py letterbox (l.86), _original (l.101), _single_token_ids (l.144), score_yes_no (l.220), greedy_generate / first_word (l.240–255), kl_two_way (l.366)
- Approved deps: none
- Details:
  - scoring: YES_VARIANTS / NO_VARIANTS from the smoke test; single_token_ids(tokenizer, variants) as in the smoke test; yes_no_logits(logits_1d, yes_ids, no_ids) via logsumexp; p_yes, predict, yes_no_mass, top_token helpers; kl_two_way; logit_gap; first_word; greedy_agreement(pred_answers, greedy_texts) → (n_agree, n, passed = n_agree ≥ 9 of 10).
  - conditions: letterbox(image, side, fill) identical to the smoke test; CONDITIONS registry name → callable(canvas, record, seed); original and no_image implemented; gray, blur_low, blur_high, shuffle4, random_image registered as stubs that raise NotImplementedError("Phase 1"); parse_conditions("original,no_image") validates names and accepts the alias with_image → original; IMAGE_CONDITIONS / TEXT_CONDITIONS.
- Quick check: tests only
- Acceptance: tests show (1) single_token_ids drops multi-token variants (fake tokenizer); (2) yes_no_logits equals a manual logsumexp; p_yes equals the 2-way softmax; (3) letterbox output is pixel-identical to smoke_test.letterbox on a synthetic non-square image; (4) parse_conditions rejects unknown names and maps with_image; (5) the stub conditions raise NotImplementedError; (6) greedy_agreement passes at 9/10 and fails at 8/10. pytest and ruff pass.
- Dependencies: T1
- Status: DONE (2026-10-17; 48 tests; REQS H1 ids, H5, R1.1 names, R1.2, S4)

---
## T6a: vlmhall/models.py (qwen branch) + scripts/run_pope.py (code + offline tests; split from T6 on 2026-10-17)
- Type: BUILD
- Goal: H1 loader for qwen and the POPE runner that writes resume-safe rows plus meta from a manifest.
- Files: vlmhall/models.py, scripts/run_pope.py, tests/test_models_offline.py, tests/test_run_pope_cli.py
- Refs: docs/SPEC.md H1, H4, H5, H6, I3, I6, §0 S1, S4 and "Harness rules"; docs/PLAN.md Phase 0 deliverable command and "Backup runner"; smoke_test/smoke_test.py ModelBundle .. greedy_generate (l.119–247), score_question / check_dtype (l.548–604), main (l.648+)
- Approved deps: none
- Details:
  - load_model("qwen", device, dtype) → ModelBundle (model, processor, tokenizer, device, dtype, image_side=448, n_layers, yes_ids, no_ids, build_inputs(question, image|None) → inputs with image_token_positions). Same prompt, letterbox fill, sdpa attention and float16 default as the smoke test. Unknown model names raise NotImplementedError (internvl and llava come in Phase 1).
  - run_pope.py: --model --manifest --conditions --splits --limit --out --device --dtype --fallback-dtype --min-free-gb (default 9 on CUDA) --seed. Reads the manifest through vlmhall.data.pope, writes results/<model>/<experiment>/rows.csv (smoke CSV columns + benchmark), rows.meta.json (write_meta + GPU, VRAM at start, max_memory_allocated at end, dtype, token ids, mean s per image and text forward, greedy agreement) and rows.log. fp16 finiteness probe with fallback, TimingGate, greedy check on the first 10 items (exit code 2 if < 9/10), resume skips done keys.
  - Offline tests: CLI parsing, output-path logic, image-token-position finder on synthetic input_ids, registry errors. No downloads.
- Quick check: tests only (no model download, no GPU). The runner's model call is injectable so a fake bundle (deterministic logits) drives run_pope end-to-end on the T4a fixture manifest into a tmp dir: rows written, resume adds 0 rows, meta fields present, greedy-check exit code 2 when agreement < 9/10.
- Acceptance: (1) offline tests pass, pytest and ruff pass; (2) the end-to-end fake-bundle test covers rows, resume, meta fields (GPU name/VRAM keys, manifest sha256, dtype, s per forward, greedy agreement) and the exit-2 path; (3) no quantization code path exists.
- Dependencies: T2, T4a, T5
- Status: DONE (2026-10-18; 28 offline tests; REQS H1 qwen, H4, H5, H6, I3, I6, S1, S4)

---
## T6b: qwen GPU quick check with run_pope.py
- Type: BUILD
- Goal: run the real qwen model through run_pope.py on 20 questions; fix any loader/runner issue it reveals.
- Files: vlmhall/models.py, scripts/run_pope.py (fixes only), results/qwen/regression20/ (script output)
- Refs: as T6a; docs/PLAN.md Phase 0 Acceptance
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original,no_image --limit 20 --out results/qwen/regression20/rows.csv`, then the same command again (it should score 0 new rows). GPU: close Chrome first.
- Acceptance: (1) 40 rows (20 adversarial questions x 2 conditions) with finite p_yes; (2) the second run adds 0 rows; (3) meta.json has GPU name, VRAM, manifest sha256, dtype, s per forward, greedy agreement >= 9/10; (4) pytest and ruff pass.
- Dependencies: T6a, T4b, R1
- Status: DONE (2026-10-18; 40 rows, resume 0, fp16 no fallback, peak 7.07 GiB, image 0.119 s, text 0.026 s, greedy 20/20)

## T6c: Same-machine port check (diagnostic for the T7 regression failure)
- Type: ANALYZE
- Goal: separate a port error from cross-GPU fp16 numerics by running the frozen smoke_test.py on this machine and comparing it with the harness rows.
- Files: results/qwen/smoke_local20/ (smoke_test.py output: CSV, .log, summary JSON), results/qwen/regression20/same_machine.json (check_regression.py output). No code edits.
- Refs: docs/SPEC.md §0 regression reference; docs/PLAN.md Phase 0 Acceptance; incident T7 below
- Approved deps: none
- Quick check: `.venv/Scripts/python smoke_test/smoke_test.py --split adversarial --n 500 --seed 0 --conditions with_image,no_image --device cuda --dtype float16 --limit 20 --out results/qwen/smoke_local20/smoke_local20.csv --summary-out results/qwen/smoke_local20/smoke_local20_summary.json`, then `.venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20/rows.csv --reference results/qwen/smoke_local20/smoke_local20.csv --limit 20 --out results/qwen/regression20/same_machine.json`
- Acceptance: both commands complete (the second may exit 1); report max |dp_yes| per condition, answer agreement, and max |d logit| for harness vs local smoke; also local smoke vs smoke_test/results/smoke_qwen25vl3b.csv (max |dp_yes|), computed with a one-off pandas command whose output is printed (not saved by hand).
- Dependencies: T6b (DONE), T7 code
- Status: DONE (2026-10-18; harness vs local smoke_test.py: max |dp_yes| 0.0, all logits identical, answers 40/40; local smoke vs Adwait CSV 0.00356; lead recomputed with pandas)

---
---
## T7: Regression and speed check vs the smoke test (code + fixture tests may start before T6b; the quick check needs T6b output)
- Type: ANALYZE
- Goal: verify the Phase 0 acceptance numbers (p_yes within 1e-3 on the first 20 smoke questions; image forward ≤ 0.5 s) from script output.
- Files: scripts/check_regression.py, tests/test_check_regression.py
- Refs: docs/PLAN.md Phase 0 Acceptance; docs/SPEC.md H10, §0 S1 and the regression reference; smoke_test/results/smoke_qwen25vl3b.csv
- Approved deps: none
- Details: --run results/qwen/regression20/rows.csv --reference smoke_test/results/smoke_qwen25vl3b.csv --limit 20 --tol 1e-3 --max-s 0.5 --out results/qwen/regression20/regression.json. Map with_image → original; join on (split, question_id, condition) for the first --limit smoke questions; write n_pairs, max and mean abs p_yes diff per condition, answer agreement, pass flag, and from rows.meta.json the GPU name, VRAM, mean s per image and text forward, H10 pass flag. Exit 1 on any failure.
- Quick check: `.venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20/rows.csv --limit 20 --out results/qwen/regression20/regression.json`
- Acceptance: (1) fixture tests pass; (2) regression.json shows n_pairs = 40, max abs p_yes diff ≤ 1e-3, answer agreement 40/40; (3) mean image forward ≤ 0.5 s (H10). A failure of (2) or (3) is an incident, not a pass.
- Dependencies: code: T5 (DONE); quick check: T6b
- Status: DONE (2026-10-17 local). User decision 2026-10-17: acceptance (2) is met by the same-machine check (harness = smoke_test.py bit-exact, answers 40/40, cross-GPU max diff 0.00356 <= 5e-3); PLAN text unchanged, deviation documented in HANDOFF. Lead ran the quick check: exit 1, max |dp_yes| 0.00356 (5/40 pairs > 1e-3), answers 40/40, H10 PASS (image 0.119 s; lead confirmed image rows only). Diagnosis in incident log; T6c runs the same-machine port check; tolerance decision goes to the user.

---
## Carry-over to Phase 1
- manifests (I4): RQ4 POPE score must exclude rows by item_key of pope_tune_500, because yes questions repeat across splits.
- manifests: build_rq2_manifest fills the non-FP rows with a TP/TN split (builder choice); confirm against R2.4 in Phase 2, plus per-model vs shared manifest (I3).
- stats: unpaired bootstrap of a difference between two groups (R1.3 FP vs TP); not in H7 list, not ported in T3.
- stats: mcnemar keeps the smoke quirk chi2_cc = 1/n when b == c; report p_exact only.

## Incident log
(task | cause | action)
- T7 | regression gate fails: max abs p_yes diff 0.00356 vs smoke CSV (5/40 pairs > 1e-3, all with p_yes 0.47-0.69); answers 40/40. Every diff is about 1 fp16 ulp (0.0156) in one yes/no logit (max logit-gap diff 0.032 = 2 ulp), so the cause is most likely cross-GPU fp16 numerics (RTX 5070 Ti vs Adwait's GPU), not the port. 1e-3 in p_yes is below fp16 logit resolution near p = 0.5 (1 ulp can move p_yes by about 0.004) | T6c same-machine port check; tolerance/criterion change is a PLAN acceptance change and goes to the user. T6c result: harness = smoke_test.py bit-exact on the same GPU (max |dp_yes| 0.0), so the port is exact; the residual 0.0036 is cross-GPU fp16. User accepted the same-machine criterion (2026-10-17).
- T1 | the approved unzip -x exclude patterns did not work in UnZip 6.00, so .venv/__MACOSX/__pycache__/.DS_Store were extracted | builder deleted only those paths it had just extracted (not listed in the plan; reported to the user); zip untouched; result matches the filtered zip by CRC. No further action.
