# CONTEXT: Phase 3 (benchmarks, detector v1, VCD/PAI reproduction). Planned 2026-11-13; dates pending the user (see TASKS.md "Dates").
Goal: every benchmark loads, is scored and has greedy baselines for 3 models; VCD and PAI reproduced on llava POPE; R4.3 rebalancing matched to them; detector v1 stabilised; R4.7 scope decision. Phases 0-2 done (archive/phase0_*, archive/phase1_2_*).
## Documents
HANDOFF.md · docs/PLAN.md (Phase 3, compute budget, risks) · docs/SPEC.md (§0, §1, H2, H3, H9, R3.1-R3.4, R4.1-R4.3, R4.7, A1) · docs/CSE590_Project_Proposal.pdf
smoke_test/: frozen. reference/lws_harness/: read-only, not reportable. external/: published numbers and source data with citations (README per file).
State: docs/pipeline/{CONTEXT,TASKS,RUNS,RESULTS}.md · logs: docs/pipeline/logs/
## Layout
vlmhall/ (+ data/, decoding/ new) · scripts/ · tests/ (+ fixtures/) · manifests/ (frozen; never rewrite) · external/ · kaggle/ · dist/ (git-ignored)
results/<model>/<experiment>/ (rq1, rq2, rq3, rq4, bench) written by scripts only · checks/ (scratch, git-ignored) · reports/
## Conventions
- Python 3.12 .venv; type hints; pathlib; no absolute paths in code; forward slashes in commands; pandas to_csv with lineterminator="\n".
- RNG: numpy default_rng; per-item seeds from a stable hash of (benchmark, split, question_id[, method]); never Python hash().
- Writers: vlmhall.io.ResumableCSV, key (benchmark, split, question_id, condition/method). Meta via write_meta(git=git_state() taken at start).
- Every script: --limit and --out; logs its command; setup_logging. Tests: tiny fixtures, no downloads/network/GPU, < 60 s each file.
- Yes/no benchmarks (POPE, MME, HallusionBench, AMBER discriminative) are scored from the yes/no logits (vlmhall.scoring), with the H5 greedy check. Generative ones (CHAIR-500, AMBER generative, VQAv2) use greedy decoding unless a method says otherwise.
- No quantization (I6). fp16 on CUDA; fp32 on CPU; eager attention wherever attention is modified (PAI), never bf16 there.
- Published settings (VCD alpha/beta/noise steps, PAI alpha/layers/gamma) come from the official repos and are cited in code and external/README.md. If a setting cannot be found, the builder reports it; it never guesses.
- Never write results/ by hand; never edit smoke_test/, reference/, existing manifests/, docs/PLAN.md, docs/SPEC.md. Builders run no git commands that write.
## Shared modules (existing)
- vlmhall.device, io, stats (bootstrap_ci, paired/unpaired bootstrap, mcnemar, auroc, precision_at_recall, ece, pope_metrics), scoring, conditions (RandomImagePool), manifests, data.pope, models (load_model -> ModelBundle; qwen, internvl, llava; device_map auto), rq1, attention, rq2
- vlmhall.features (31 RQ3 features from RQ1 rows), vlmhall.detector (fit/tune/evaluate), vlmhall.rebalance (shift_for_ratio, paired_metric_diffs)
- scripts: run_pope, run_rq1, run_rq2, analyze_*, train_detector, rebalance_control (--match-rows for R4.3), analyze_confidence_matched, check_random_image_swaps, make_kaggle_bundle, import_kaggle_results, make_figures
## Verification
.venv/Scripts/python -m pytest -q   (tests/test_layout.py needs checks/ to exist until P3-7 fixes it)
.venv/Scripts/python -m ruff check vlmhall scripts tests
## Requirements this phase
- H2: uniform loaders {benchmark, split, question_id, image_id, image, question, answer, meta} for AMBER (disc + gen), HallusionBench, CHAIR-500, MME perception, VQAv2-1000
- H3: frozen manifests chair_500, vqav2_1000 (+ full-list manifests for MME, HallusionBench, AMBER)
- R3.1-R3.4: detector v1 DONE in PR #2 (31 features; partial: no attention/logit-lens, no AMBER test); P3-7 stabilises the fits
- R4.1/R4.2: VCD and PAI on llava with the published POPE protocol; pass = within about 1 point of published acc/F1 on the matching split
- R4.3: rebalancing control matched to each method's yes ratio (tool exists; needs VCD/PAI rows)
- A1: api_500 with and without the image on GPT-4o-mini or Gemini 2.5 Flash, < $50 (needs a key from the user)
- R4.7: scope decision (drop layer-targeted PAI if R4.1 fails by the scope check) written to HANDOFF.md
## Machines
- Manush laptop, RTX 5070 Ti 12 GB: qwen and internvl (abort if < 9 GiB free); one GPU job at a time; builder GPU checks only when no run is active.
- Kaggle GPU T4 x2 (account manushpatel08): every llava run (HUMAN). A committed run stuck in Queued can be cancelled and resubmitted.
- CPU-only on Windows: CUDA_VISIBLE_DEVICES=-1 (empty value does not hide the GPU).
