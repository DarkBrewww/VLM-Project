# Looking Without Seeing: Team Progress Update

Oct 19, 2026 · Manush Patel

Phases 0 to 2 are done, 8 days ahead of plan: RQ1 and RQ2 are complete for all three models, and the midterm report and slides are ready for team review before the Oct 27, 2026 deadline.

Appendices A to E record everything built and run so far, for pasting into an LLM before planning new work, so nothing gets rebuilt.

## Status by phase

Three of six phases are done; the experiment freeze is Nov 10 and the final report is due Dec 10.

| Phase | Planned dates | Status | Main output |
| --- | --- | --- | --- |
| 0. Foundations | Oct 15 - Oct 17 | Done Oct 17 | Harness, scoring, manifests, smoke-test port |
| 1. Three-model harness + RQ1 | Oct 18 - Oct 22 | Done Oct 19 | POPE baselines and RQ1 reliance for qwen, internvl, llava |
| 2. RQ2 + midterm | Oct 20 - Oct 27 | Done Oct 19 | Attention and layer knockout for 3 models; midterm PDF and slides |
| 3. Benchmarks, detector v1, VCD/PAI | Oct 28 - Nov 3 | Not started | AMBER, HallusionBench, CHAIR, MME, VQAv2 baselines; detector v1; scope check Nov 3 |
| 4. Layer-targeted PAI + full evaluation | Nov 4 - Nov 10 | Not started | RQ4 result, final detector; experiments frozen Nov 10 |
| 5. Report, figures, demo | Nov 11 - Nov 14 | Not started | Complete final draft; buffer until Dec 10 |

## Key results

Hallucinated "yes" answers (false positives, FP) barely react when the image is removed, yet flip easily under local perturbations; no single layer band reads the image in all three models. Every number below comes from the project's results registry.

**POPE baselines and RQ1 (FP vs correct "yes" answers, TP)**

| Model | POPE questions | Accuracy | F1 | FP | KL when image removed, FP vs TP | Flip rate under shuffled tiles, FP vs TP |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-VL-3B (qwen) | 9,000 | 0.872 | 0.860 | 190 | 0.077 vs 0.410 | 0.379 vs 0.070 |
| InternVL3-2B (internvl) | 1,500 | 0.879 | 0.871 | 47 | 0.087 vs 0.253 | 0.277 vs 0.031 |
| LLaVA-1.5-7B (llava) | 1,500 | 0.843 | 0.825 | 44 | 0.095 vs 0.518 | 0.364 vs 0.075 |

A native-resolution check on qwen found no detectable recall difference from our 448 px canvas (0.75 vs 0.705; difference 0.045 [-0.045, 0.137]), a null result.

**RQ2 (300 shared questions; image-token keys masked at one layer at a time)**

| Model | Layers | Image-access band (layers) | Largest all-question drop, nats | Largest FP effect (masking raises p("no")) |
| --- | --- | --- | --- | --- |
| qwen | 36 | 8, 12, 14, 17, 20-21, 26 | 0.0113 (layer 8) | -0.076 at layer 25 |
| internvl | 28 | 1-4, 11, 17, 19 | 0.0040 (layer 11) | -0.414 at layer 16 |
| llava | 32 | 2, 13, 15, 25, 27, 29-30 | 0.0043 (layer 13) | -0.209 at layer 14 |

- The three bands overlap only at relative depth 0.406-0.417, so the cross-family "consistent" verdict is formally met but weak.
- The big FP effects are a yes/no direction effect of the layer: correct "no" answers move the same way and correct "yes" answers the opposite way, only far less.

## Caveats

The FP vs TP gaps may be partly a confidence effect, and the RQ2 effects are small; the report states both.

- **Margin confound.** FP answers sit nearer 50/50 than correct ones, so any change moves them more. Nothing controls for this yet; a margin-matched comparison would change the protocol and needs a team decision.
- **Small RQ2 effects.** All-question knockout drops are a few thousandths of a nat, and only one layer is masked at a time.
- **Precision.** 30.5% of llava's knockout effects are below half-precision (fp16) resolution, versus 2.5% for qwen; internvl ran in full precision (fp32) because fp16 failed with the attention method RQ2 needs.
- **Small FP counts per split.** Some POPE splits have fewer than 10 FP; those are shown but not interpreted.

## Decisions needed from the team

Please review the midterm report and slides and settle these by Oct 24, 2026, so there is time to revise before Oct 27.

- [ ] Does the course set a page limit? The report is 27 pages; it can be cut to about 8-10 pages plus an appendix.
- [ ] Confirm the author list and order: Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa.
- [ ] Keep or drop Geva et al. 2023, the source of the knockout method, which the proposal does not cite.
- [ ] Who presents which slides (13 slides)?
- [ ] Start Phase 3 early, or keep the planned Oct 28 start?
- [ ] Should we control for the margin confound (a protocol change) before the final report?

## Files

Everything is in the private GitHub repo ManushPatel08/VLM-Project (ask Manush for access); the midterm PDF and slides are sent alongside this update.

| What | Where in the repo |
| --- | --- |
| Midterm report (27 pages) | reports/midterm/report.pdf (source: report.md) |
| Midterm slides (13) | reports/midterm/slides.pptx (source: slides.md) |
| Figures (12) | figures/ |
| Results registry (every reported number, with the command that made it) | docs/pipeline/RESULTS.md |
| Run log and phase notes | docs/pipeline/RUNS.md, HANDOFF.md |
| Code | vlmhall/ (package), scripts/ (runners and analysis) |

## Appendix A. How to use this record

Paste Appendices A to E into your LLM before planning work. Everything listed exists in the repo (ManushPatel08/VLM-Project, branch main, commit e28b770) and passes 642 tests, so extend it instead of rebuilding it.

**Project rules (from docs/SPEC.md, section 1)**

- Every reported number comes from a script output in results/ and is registered in docs/pipeline/RESULTS.md as claim, value, file, command, date. Numbers are never typed by hand, and files in results/ are never edited.
- The samples in manifests/ are frozen; every model and condition reads the same manifest.
- No weight quantization. fp16 on CUDA by default; RQ2 (attention and knockout) never uses bf16.
- Randomness uses numpy default_rng; per-question seeds come from a stable hash of (split, question_id, condition).
- Writers are resume-safe (append, fsync, torn-row drop). Every script has --limit and --out, and records the git commit at run start.
- smoke_test/, docs/PLAN.md, docs/SPEC.md and the proposal PDF are not edited without team approval.

**How the work is run**

- Claude Code is started in the project folder; the /lead command plans each phase, dispatches vlm-builder subagents and checks results. Its state lives in docs/pipeline/ (CONTEXT.md, TASKS.md, RUNS.md, RESULTS.md), and HANDOFF.md gets a dated section at the end of each phase.
- Runs longer than 10 minutes are queued in docs/pipeline/RUNS.md with the exact command, machine and output path.
- Setup: Python 3.12 venv in .venv, torch 2.14.1 (cu130). Checks: `.venv/Scripts/python -m pytest -q` and `.venv/Scripts/python -m ruff check vlmhall scripts tests`.

## Appendix B. Code that already exists

The harness is the Python package vlmhall/ plus command-line scripts in scripts/; it supersedes the teammate Mac harness in reference/lws_harness, which is kept read-only for cross-checks and is not reported.

| Module or script | What it does |
| --- | --- |
| vlmhall/models.py | Loads qwen (Qwen/Qwen2.5-VL-3B-Instruct), internvl (OpenGVLab/InternVL3-2B-hf) and llava (llava-hf/llava-1.5-7b-hf); device_map auto for 2 GPUs; native-resolution mode |
| vlmhall/scoring.py | Yes/no scoring from logits at the first answer position (logsumexp over Yes/yes/" Yes" vs No/no/" No"); p_yes, 2-way KL, yes-no logit gap, greedy agreement |
| vlmhall/conditions.py | Letterbox canvas (448 px qwen/internvl, 336 px llava) and the 7 image conditions; seeded random-image pool |
| vlmhall/data/pope.py, vlmhall/manifests.py | POPE loader (lmms-lab/POPE, test split) with uniform records; manifest builders; RQ4 exclusion mask |
| vlmhall/device.py | Device and dtype choice, finite-logit probe with fp32 fallback per question, timing, VRAM checks, memory guard |
| vlmhall/io.py | Resume-safe CSV writer; run metadata (git state at start, environment, sha256) |
| vlmhall/stats.py | Bootstrap CIs (clustered by item_key), paired and unpaired bootstrap differences, McNemar, AUROC, precision at recall, ECE, POPE metrics |
| vlmhall/rq1.py | RQ1 reliance metrics (flip rate, KL, gap shift) and contrasts |
| vlmhall/attention.py | Eager attention capture (answer query to image tokens, per layer) and single-layer knockout of image-token keys |
| vlmhall/rq2.py | RQ2 per-layer drop and attention tables, image-access band rule, cross-family check |
| scripts/run_pope.py, run_rq1.py, run_rq2.py | Runners: POPE baseline, RQ1 conditions, RQ2 attention and knockout |
| scripts/build_manifests.py, build_rq2_manifest.py | Rebuild and verify the frozen manifests; build pope_rq2_300 |
| scripts/analyze_rq1.py, analyze_resolution.py, analyze_rq2.py, baseline_table.py | RQ1 contrasts, native-resolution check, RQ2 bands, comparison with published POPE numbers |
| scripts/make_figures.py | All 12 figures, from results/ only |
| scripts/check_regression.py | Regression check against the smoke test |
| scripts/make_kaggle_bundle.py, import_kaggle_results.py, kaggle/ | Ship llava jobs to Kaggle (GPU T4 x2) and validate results on import |
| scripts/build_report.py, build_slides.py, check_report_numbers.py | Markdown to PDF report, Markdown to PPTX slides, check every number in the text against RESULTS.md |
| tests/ | 642 tests; no downloads, network or GPU needed |

## Appendix C. Data samples and experiment runs

All POPE work uses six frozen samples, and seven experiment runs are complete; rows are keyed by (split, question_id).

**Frozen samples (manifests/)**

| Sample | Questions | Rule and use |
| --- | --- | --- |
| pope_full_9000 | 9,000 | Every POPE test question (adversarial, popular, random; 3,000 each). qwen RQ1 |
| pope_analysis_1500 | 1,500 | 500 per split, seed 0. internvl and llava RQ1 |
| pope_tune_500 | 500 | Disjoint from the analysis sample. RQ4 tuning only; the RQ4 test set drops every row sharing an item_key with it |
| api_500 | 500 | The adversarial rows of pope_analysis_1500 (the smoke-test sample). For the API reference model (A1) |
| pope_h3a_partition | one row per image | 50/50 train/test split by image, seed 0. For the RQ3 detector |
| pope_rq2_300 | 300 | Shared RQ2 set: 70 questions that are an FP for at least one model, plus 230 answered correctly by all three |

item_key = image_id + normalized question. POPE asks each image's "yes" questions in all three splits, so pooled statistics resample by item_key.

**Runs (all complete)**

| Run | Model | Data | Rows | Machine | Output |
| --- | --- | --- | --- | --- | --- |
| R4 | qwen RQ1 | pope_full_9000, 7 conditions | 63,000 | Laptop, RTX 5070 Ti 12 GB | results/qwen/rq1/ |
| R5 | qwen native-resolution check | 300 questions | 2,100 | Laptop | results/qwen/rq1_native300/ |
| R6 | internvl RQ1 | pope_analysis_1500, 7 conditions | 10,500 | Laptop | results/internvl/rq1/ |
| R7 | llava RQ1 | pope_analysis_1500, 7 conditions | 10,500 | Kaggle, T4 x2 | results/llava/rq1/ |
| R8 | qwen RQ2 | pope_rq2_300, unmasked + 36 layers | 11,100 | Laptop | results/qwen/rq2/ |
| R9 | internvl RQ2 | pope_rq2_300, unmasked + 28 layers | 8,700 | Laptop | results/internvl/rq2/ |
| R10 | llava RQ2 | pope_rq2_300, unmasked + 32 layers | 9,900 | Kaggle, T4 x2 | results/llava/rq2/ |

Phase 0 also ran the environment setup, weight and data prefetch, and a 20-question regression against the smoke test (results/qwen/regression20/).

**Analysis outputs**

- Per model: POPE baselines (per split and pooled), RQ1 condition metrics and contrasts (results/<model>/rq1/), RQ2 knockout, attention, contrasts and band tables (results/<model>/rq2/).
- Across models: results/rq2_cross_model.json (band consistency); results/baselines/pope_vs_published.csv, comparing with 43 published POPE numbers in external/published_pope.csv (with citations).
- 12 figures in figures/; midterm report and slides in reports/midterm/.

## Appendix D. Decisions made and problems solved

These choices are settled and these problems are fixed in code; reopen them only on purpose.

**Decisions**

- Scoring is from logits, not generated text: p(yes) over the yes/no tokens at the first answer position, prompt ending "Answer the question using a single word."
- Images are letterboxed onto one square canvas (448 px for qwen and internvl, 336 px for llava, pad colour as each model's own preprocessing).
- The seven RQ1 conditions: original, gray, blur_low (radius = side/112), blur_high (side/28), shuffle4 (4x4 tiles, seeded), random_image (a seeded other POPE image not known to contain the object), no_image.
- RQ1 sample sizes: qwen on all 9,000 POPE questions; internvl and llava on pope_analysis_1500 (SPEC R1.4).
- Regression rule (Oct 17): bit-exact against smoke_test.py on the same machine, 40/40 answers, cross-GPU difference up to 5e-3 accepted.
- RQ2 uses one shared 300-question set for all models (Oct 18).
- Midterm format: Markdown to PDF plus PPTX (Oct 19); related work cites the proposal's references, plus Geva et al. 2023 pending team approval.

**Problems already solved**

- POPE repeats "yes" questions across splits: pooled CIs use a cluster bootstrap by item_key, or they come out too narrow.
- A single fp16 NaN used to switch a whole run to fp32 and slow it badly; the fallback is now per question, with a GPU memory guard.
- bf16 with eager attention shifts p_yes by about 0.019, so RQ2 never uses bf16. internvl gives NaN in fp16 with eager attention, so its RQ2 ran in fp32.
- fp16 p_yes differs by up to about 0.005 across GPUs: run each model's experiment on one machine.
- Kaggle: GPUs need a phone-verified account; llava-7B needs GPU T4 x2 with device_map auto; .sh files must have LF line endings; attention tensors from 2 GPUs are moved to CPU before stacking; a committed run stuck in "Queued" can be cancelled and resubmitted.
- Windows: hide the GPU with CUDA_VISIBLE_DEVICES=-1 (an empty value does not work).
- Where our F1 trails published POPE numbers by more than 3 points (llava), the gap is in recall, not precision; it comes from protocol differences (logit scoring, single-word prompt, one canvas).

## Appendix E. Not started yet

None of the following exists in the repo yet; tell the team before you start one, so two people do not build the same thing. Requirement IDs refer to docs/SPEC.md.

**Phase 3 (planned Oct 28 - Nov 3; scope check Nov 3)**

- Loaders and metrics for the other benchmarks (H2): AMBER (official scorer), HallusionBench (pair metrics), CHAIR-500 (standard synonym list), MME perception, VQAv2-1000; then greedy baselines for all three models.
- RQ3 detector v1 (R3.1-R3.4): vlmhall/features.py and scripts/train_detector.py; about 60 features (per-layer image attention, RQ1 reliance scores, top-1 probability, entropy, a logit-lens feature); logistic regression trained and tested on different images (pope_h3a_partition); AUROC, precision at 90% recall, ECE; baseline = top-1 confidence.
- RQ4 reproductions (R4.1-R4.3): VCD and PAI on llava with their published POPE settings, plus the rebalancing control (shift the yes/no logit to match the yes-ratio).
- API reference (A1): api_500 with and without the image on GPT-4o-mini or Gemini 2.5 Flash (or the current successor), under $50.

**Phase 4 (Nov 4 - Nov 10; experiments frozen Nov 10)**

- Layer-targeted PAI (R4.4): boost image attention only in the RQ2 band layers; tune on pope_tune_500.
- Full evaluation (R4.5-R4.6) of greedy, VCD, PAI, layer-targeted PAI and rebalancing on all benchmarks, with paired tests; final detector.

**Phase 5 (Nov 11 - Nov 14) and after**

- Final report, figures and demo (D2, due Dec 10); README with setup for Windows CUDA, macOS MPS and Kaggle (D5).

**Open items from HANDOFF.md**

- Vignesh: collect the official VCD and PAI code and their published POPE settings (input to R4.1-R4.2).
- Optional: control the FP vs TP comparisons for answer confidence (margin matching); this changes the protocol and needs a team decision.
