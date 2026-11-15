# CONTEXT: Phase 4 at reduced scope (full evaluation of VCD/PAI + final detector). Planned 2026-11-15.
Goal: R4.5/R4.6 full evaluation of greedy, VCD, PAI and rebalancing on qwen and llava (internvl stretch); final detector (R3 final, ~48 features, AMBER test); H9 recheck. Layer-targeted PAI (R4.4) was dropped under R4.7 at the Phase 3 scope check (HANDOFF.md 2026-11-15).
Dates: freeze Nov 21 (moved by the submitted midterm); Phase 5 (report, figures, demo) Nov 22-Dec 1 draft; final due Dec 10.
## Documents
HANDOFF.md · docs/PLAN.md (Phase 4, compute budget, risks) · docs/SPEC.md (§0, §1, H4, H5, H7, H9, R3.1-R3.4, R4.5, R4.6, R4.7) · docs/CSE590_Project_Proposal.pdf
smoke_test/: frozen. external/: published numbers + citations. Phase 3 pipeline files: docs/pipeline/archive/phase3_*.md.
State: docs/pipeline/{CONTEXT,TASKS,RUNS,RESULTS}.md · logs: docs/pipeline/logs/
## Layout
vlmhall/ (decoding/, data/) · scripts/ · tests/ (+ fixtures/) · manifests/ (frozen; never rewrite) · external/ · kaggle/ · dist/ (git-ignored)
results/<model>/<experiment>/ written by scripts only: rq1, rq2, rq3, rq3_features (new), rq4/<method>/, bench/<benchmark>[_<method>]/ · results/rq4_full/, results/baselines_phase4/ (new) · checks/ (scratch, git-ignored)
## Conventions
- Python 3.12 .venv; type hints; pathlib; forward slashes; pandas to_csv(lineterminator="\n"); read rows with csv or pandas keep_default_na=False (answers like "None" are text).
- RNG: numpy default_rng / per-item torch.Generator from a stable hash (decoding.METHOD_SEED_RULE); never Python hash().
- Writers: vlmhall.io.ResumableCSV keyed (benchmark, split, question_id, condition/method); write_meta(git=git_state() at start).
- Every script: --limit and --out; logs its command. Tests: tiny fixtures or tiny random-weight models built from configs; no downloads, network or GPU; < 60 s per file.
- Yes/no items scored from the yes/no logits at the first answer position (vlmhall.scoring) with the H5 greedy check (>= 9/10). Generative items: greedy, or the method's published decoding (VCD samples from its scores; PAI argmax over its scores).
- No quantization (I6). fp16 on CUDA, fp32 on CPU; eager attention wherever attention is read or modified (PAI, RQ3 features), never bf16 there.
- VCD/PAI settings: the official scripts' (VCD alpha 1, beta 0.2, noise step 500; PAI alpha 0.2, gamma 1.1, layers 2..end), accepted at the scope check; cited in vlmhall/decoding/*.py and external/README.md.
- POPE for R4.5 = pope_full_9000 minus pope_tune_500 (8,500 questions; I4). Rebalancing (R4.3) applies to yes/no benchmarks only; it is N/A on generative ones.
- Never write results/ by hand; never edit smoke_test/, existing manifests/, docs/PLAN.md, docs/SPEC.md. Builders run no git commands that write.
## Shared modules (existing)
- vlmhall: device, io, stats (bootstrap_ci, paired bootstrap, mcnemar, auroc, precision_at_recall, ece, pope_metrics), scoring, conditions, manifests, models (load_model -> ModelBundle), rq1, attention (capture_attention, eager_attention), rq2, features (31 features, FEATURE_SETS), detector, rebalance (shift_for_ratio, paired_metric_diffs), bench (runner), bench_metrics (6 scorers), decoding (vcd, pai; cache-free generation)
- scripts: run_pope (--method greedy|vcd|pai), run_bench (--method, --score-only), run_rq1, run_rq2, train_detector, rebalance_control, analyze_bench, analyze_rq4_repro, baseline_table (H9), make_kaggle_bundle, import_kaggle_results, make_figures
## Verification
.venv/Scripts/python -m pytest -q   (867 passed, 1 skipped at Phase 3 end)
.venv/Scripts/python -m ruff check vlmhall scripts tests
## Requirements this phase
- R4.5: greedy / VCD / PAI / rebalancing on POPE (acc, F1, yes-ratio; 8,500 non-tuning), CHAIR-500 (CHAIRs/i), AMBER (Hal/Cog), HallusionBench pair acc, MME perception, VQAv2-1000, added latency per sample; qwen and llava (internvl stretch)
- R4.6: paired tests on the same questions vs greedy and vs the matched rebalancing control; regression check: MME and VQAv2 move by <= 1 point (MME read as <= 1 percentage point of its 2000 max, i.e. <= 20 points; see TASKS "Document notes")
- R3.1-R3.4 final: + per-layer image-attention mass and logit-lens features (R2-type) for all three models; test on POPE H3a and AMBER discriminative
- H9 recheck: POPE greedy accuracy/F1 vs published for each model, llava now on pope_full_9000
- R4.4: dropped (R4.7). A1: deferred.
## Machines
- Manush laptop, RTX 5070 Ti 12 GB: qwen and internvl (abort if < 9 GiB free); one GPU job at a time; builder GPU quick checks only when no run is active and never two at once; the user games on it, so full runs need the user's go.
- Kaggle GPU T4 x2 (manushpatel08, 30 GPU-h/week, 2 batch sessions at once, 12 h each): every llava run; the lead drives it via the laptop Chrome.
- CPU-only on Windows: CUDA_VISIBLE_DEVICES=-1.
