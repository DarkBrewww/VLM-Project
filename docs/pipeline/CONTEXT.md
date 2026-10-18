# CONTEXT: Phase 1 (Three-model harness + RQ1). Every builder reads this first.
Phase 1, Sun Oct 18 – Thu Oct 22 2026. Phase 2 (RQ2 + midterm) overlaps from Oct 20. Midterm Oct 27 · freeze Nov 10.
Goal: POPE baselines for qwen, internvl and llava, all seven condition variants, RQ1 reliance results with CIs, H9 table.
Phase 0 is done (see HANDOFF.md, last section; docs/pipeline/archive/phase0_*.md).
## Documents
HANDOFF.md · docs/PLAN.md (Phase 1) · docs/SPEC.md (§0, §1, §2 H1/H2/H5/H9, §3 R1) · docs/CSE590_Project_Proposal.pdf
smoke_test/: frozen. reference/lws_harness/: teammate's Mac harness + results, read-only, NOT reportable (I1); use only to cross-check.
external/: published baseline numbers with citations (H9). These are not our results.
State: docs/pipeline/{CONTEXT,TASKS,RUNS,RESULTS}.md · run logs: docs/pipeline/logs/
## Layout
vlmhall/ · vlmhall/data/ · scripts/ · tests/ (+ fixtures/) · manifests/ (frozen; never rewrite) · external/ · kaggle/ · dist/ (built bundles, git-ignored)
results/<model>/<experiment>/ (rows.csv, rows.meta.json, rows.log, summary.json; written by scripts only) · checks/ (scratch, never reported)
## Conventions
- Python 3.12 venv .venv; type hints; pathlib; no absolute paths in code; forward slashes in commands.
- RNG: numpy default_rng; per-item seeds come from a stable hash of (split, question_id[, condition]), never Python hash() or row position.
- A condition's output for a (split, question_id) must not depend on the manifest or on processing order.
- Writers: vlmhall.io.ResumableCSV (append, fsync, torn-row drop). Key = (benchmark, split, question_id, condition).
- Every script: --limit and --out; logs its command; root on sys.path. Tests: tiny fixtures, no downloads/network/GPU, < 60 s.
- Conditions (SPEC R1.1): original, gray, blur_low, blur_high, shuffle4, random_image, no_image (`rq1` preset = all seven). Canvas 448 (qwen, internvl), 336 (llava).
- No quantization anywhere (I6). fp16 default on CUDA; bf16 on CPU.
- Git (from P1-1): the lead commits before every full run, so run meta records the commit. Builders do not run git commands that write.
- Never write results/ by hand; never edit smoke_test/, reference/, manifests/, docs/PLAN.md, docs/SPEC.md.
## Shared modules (DONE in Phase 0 unless marked)
- vlmhall.device: resolve_device, resolve_dtype, finite_probe, TimingGate, env_info, check_free_vram (GiB)
- vlmhall.io: ResumableCSV (KEY_COLS), read_results, write_meta, sha256_file, git_commit, setup_logging
- vlmhall.stats: bootstrap_ci(groups=), paired_bootstrap_diff, bootstrap_indices, mcnemar (report p_exact), auroc, precision_at_recall, ece, pope_metrics; P1-5 adds unpaired_bootstrap_diff
- vlmhall.scoring: single_token_ids, yes_no_logits, p_yes, kl_two_way, logit_gap, first_word, greedy_agreement
- vlmhall.conditions: letterbox, CONDITIONS, ALIASES, parse_conditions (P1-2 implements the 5 stubs + rq1 preset)
- vlmhall.manifests / vlmhall.data.pope: builders, RULES, rq4_exclusion_mask, load_pope_split, iter_records
- vlmhall.models: load_model -> ModelBundle; qwen DONE; internvl (P1-3), llava (P1-4); vlmhall.rq1 (P1-5)
## Verification
.venv/Scripts/python -m pytest -q   (GPU tests opt-in: --run-gpu)
.venv/Scripts/python -m ruff check vlmhall scripts tests
## Requirements this phase
- H1: internvl (OpenGVLab/InternVL3-2B-hf) and llava (llava-hf/llava-1.5-7b-hf) bundles like qwen
- H2 (POPE) uniform records · H5: greedy agreement ≥ 9/10 on 10 items per run, every model
- H9: POPE acc/F1 within 3 points of published/lmms-eval under a matched protocol, or the gap explained in RESULTS.md
- R1.1: seven condition variants as named above (blur radii fixed in code; shuffle4 112-px tiles on 448, seeded; random_image seeded)
- R1.2: per counterfactual: flip rate, KL(original ‖ cf) on the 2-way softmax, shift in the yes−no logit gap
- R1.3: FP vs TP primary; FP vs TN (S2 caveat) and correct vs incorrect secondary; bootstrap CIs; per model, per split
- R1.4: qwen on pope_full_9000; internvl, llava on pope_analysis_1500; FP counts next to every FP statistic (S3)
- R1.5: qwen native resolution vs 448 canvas on 300 questions; report the recall difference (S4)
- Pooled-over-splits statistics resample by item_key (yes questions repeat across splits).
## Machines
- Manush laptop, RTX 5070 Ti Laptop 12 GB: qwen (0.119 s/image forward) and internvl runs; abort if < 9 GiB free. One GPU job at a time.
- While a full run uses the GPU, builder quick checks run on CPU (bf16). Hide the GPU with CUDA_VISIBLE_DEVICES=-1 (an empty value does not work on Windows).
- Kaggle T4 16 GB (HUMAN, Vignesh/Manush): llava RQ1. Adwait laptop: R2 deferred (optional).
