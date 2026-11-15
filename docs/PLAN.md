# PLAN: Oct 15 → Dec 10, 2026

Goal: the full SPEC scope, with slides on Brightspace by **Tue Dec 8** and the final presentation, report and code on **Thu Dec 10** (the only fixed dates). Targets: experiments frozen Sat Nov 21, final-report draft Tue Dec 1. The original one-month plan (freeze Nov 10, draft Nov 14) is kept below for the record; **"Revision 2026-11-14" supersedes its Phase 3-5 dates, requirement lists and deliverables.**

Requirement IDs refer to `docs/SPEC.md`. The rules in SPEC §1 (I1–I6) apply to every phase.

## Revision 2026-11-14 (approved by Adwait; supersedes Phases 3-5 below)

**Scope rule (user, 2026-11-14):** nothing is dropped because a self-set date slips. Only the course deadlines are fixed: slides on Brightspace Tue Dec 8, final presentation, report and code Thu Dec 10. Everything in SPEC that can be done in reasonable scope and reported with verifiable results gets done. If something is not going as planned, debug it, rescope it or move the date; do not cut it. A result that comes out null or negative is still run and reported (I5). This overrides SPEC R4.7: layer-targeted PAI (R4.4) runs whether or not the VCD/PAI reproduction passes by the scope check.

### Where we stand (Nov 14)
- Done: Phases 0-2 (harness, POPE baselines, RQ1, RQ2, midterm; midterm graded 98/100). PR #1 (confidence-matched contrasts, random-image swap check) and PR #2 (RQ3 detector v1, R4.3 rebalancing control; main = 4547e47).
- Results that shape the rest (all in RESULTS.md): 80-84% of the RQ1 FP vs TP reliance gap is a confidence effect; the RQ2 band meets the R2.3 rule only on drops of a few thousandths of a nat; on FP vs TP among "yes" answers, confidence alone reaches AUROC 0.883 / 0.805 / 0.825 (qwen / internvl / llava) and the six counterfactual passes add nothing significant; rebalancing to a 50% yes ratio alone raises pooled POPE F1 by 1.2-2.7 points.
- So every RQ4 method is compared with the rebalancing control on the same questions (R4.3, R4.6), and generative benchmarks (CHAIR-500, AMBER generative), where a yes/no shift cannot explain a gain, carry weight. Layer-PAI rests on the thin RQ2 band; it runs and is reported either way.
- Not started: every Phase 3 item except features.py, train_detector.py and the rebalancing control.

### Dates (targets except the last two rows)
| Date | Milestone |
|---|---|
| Sun Nov 15 | Scope check: status of the VCD/PAI reproduction. A miss means debugging against the published code, not dropping anything |
| Sat Nov 21 | Target experiment freeze. Moves if work remains |
| Tue Dec 1 | Target final-report draft with every figure and table |
| **Tue Dec 8** | **Slides on Brightspace (48 h before the talk); fixed** |
| **Thu Dec 10** | **Final presentation; final report (6-8 pages, CVPR/NeurIPS format, submitted as .docx) and code; fixed** |

### Phase 3' (from Sat Nov 14): benchmarks, RQ3 final, RQ4, API reference
**Requirements:** the full SPEC set: H2 (AMBER discriminative + generative, HallusionBench, CHAIR-500, MME perception, VQAv2-1000), H9 recheck, R3.1-R3.4 (final), R4.1-R4.6, A1.
**Deliverables:**
- Loaders and scorers for every H2 benchmark: AMBER (official scorer, discriminative and generative), HallusionBench (pair metrics), CHAIR-500 (standard synonym list), MME perception, VQAv2-1000. Port Vignesh's lws_harness loaders where they exist. Each scorer is checked on a tiny fixture with a known answer.
- Greedy baselines for all three models on every benchmark.
- `vlmhall/decoding/{vcd,pai}.py` and a runner. VCD and PAI on llava with their published settings (R4.1, R4.2), compared with the published POPE numbers with CIs.
- Layer-targeted PAI (R4.4): α tuned on `pope_tune_500`, one final run per model (qwen, llava; internvl stretch) at the R2.3 band.
- R4.5 full evaluation for greedy, VCD, PAI, layer-PAI and rebalancing on qwen and llava: POPE on the 8,500 non-tuning questions, CHAIRs/CHAIRi on CHAIR-500, AMBER Hal/Cog, HallusionBench pair accuracy, MME perception, VQAv2-1000, added latency per sample.
- R4.3/R4.6: `scripts/rebalance_control.py --match-rows` for each method on POPE and AMBER discriminative (method vs greedy rebalanced to the method's yes ratio), plus paired tests layer-PAI vs PAI, vs rebalancing, vs greedy; MME/VQAv2 regression (≤ 1 point).
- RQ3 final (R3.1): add the logit-lens feature and per-layer image-attention mass. Both need a pass with hooks; record them on `pope_analysis_1500` and `pope_full_9000` (qwen) during the RQ4 greedy runs where possible, so no separate sweep is needed. Retrain detector v1 with them; test on POPE adversarial (as now) and AMBER discriminative (R3.2), against confidence alone and the cheap set.
- A1: `api_500` with and without the image on GPT-4o-mini or Gemini 2.5 Flash (confirm the model is still served; otherwise its current successor). Cost < $50, logged. Needs an API key from a team member.
**Acceptance:** fixture tests pass for every scorer; VCD and PAI POPE numbers sit next to the published ones with CIs; the method-vs-rebalanced table exists with paired CIs; every R4.5 metric exists for every method on qwen and llava; MME/VQAv2 deltas reported pass or fail; detector final AUROC on POPE and AMBER vs confidence alone with CIs; A1 table; every number in RESULTS.md.
**Order:** by dependency, not by importance. VCD/PAI on POPE and the H2 loaders first (in parallel), then the generative runs and layer-PAI, then the detector retrain and A1.

### Phase 5' (report, figures, qualitative examples, demo; target Nov 22 – Dec 1, final polish to Dec 8)
**Requirements:** D2, D3, D4, D5, R2.5.
**Deliverables:**
- `reports/final/`: 6-8 pages, CVPR/NeurIPS template, delivered as .docx. Every number from RESULTS.md.
- `scripts/make_figures.py` regenerates every figure from `results/`.
- Qualitative examples (midterm feedback: slides were too text-heavy). A script renders example panels from `results/` and the benchmark images: image, question, answer and p_yes under each RQ1 condition, the detector score, each RQ4 method's answer or caption with hallucinated objects marked (CHAIR, AMBER). Examples are picked by a stated rule (e.g. the FP and TP closest to the median of each group, a leaked random-image swap, the detector's top-ranked FPs and its worst miss), not hand-picked for effect.
- Slides: one figure or example per slide, a one-line takeaway as the title, numbers and caveats in the speaker notes.
- `demo/` (image + question → answer, reliance under counterfactuals, detector score, layer-PAI toggle) and README.
**Acceptance:** fresh-clone check (README install, `pytest`, `make_figures.py` regenerates every figure); every report and slide number in RESULTS.md; slides uploaded by Dec 8.

### Compute
The budget table at the top still holds for RQ4 (POPE 9,000 × 5 methods ≈ 4-8 h per model; CHAIR-500 × 5 methods ≈ 2-3 h per model; MME + VQAv2 × 5 methods ≈ 1.5-3 h per model). Add AMBER (discriminative + generative) and HallusionBench baselines for three models, layer-PAI α tuning on 500 questions, and the hook passes for attention and logit lens. Spread llava over the three Kaggle accounts and qwen/internvl over Manush's laptop; if the quota binds, move the target dates, not the scope.

### Suggested ownership (Nov 14; teammates to confirm)
- **Manush**: runs `/lead`; VCD/PAI and layer-PAI; RQ4 analysis.
- **Vignesh**: H2 loaders and scorers (AMBER, HallusionBench, CHAIR, MME, VQAv2) and their baselines.
- **Adwait**: RQ3 final (logit lens, attention features, AMBER test); A1; independent recompute of every RQ4 headline number before it goes in the report; figures and qualitative examples.
- Everyone: report sections and their slides.

---

## Where we stand (Oct 15)
- Done: proposal; smoke test (Qwen on 500 POPE-adversarial, with and without the image), verified; the resulting rules are SPEC §0.
- About 2.5 weeks behind the proposal timeline: the harness was due Oct 4 and RQ1 Oct 11. This plan recovers by running phases in parallel across the three team members and by fixing the speed blocker first.
- Blocker S1: image forwards take 6.5 s instead of about 0.2 s. Everything below assumes S1 is fixed on Day 1 or that the work moves to Kaggle or a Mac.

## Compute budget (assumes ≤ 0.3 s per image forward; llava ≈ 0.6 s on a T4)
| Workload | Passes | Est. time |
|---|---|---|
| RQ1 qwen, 9,000 × 5 image + 1 text | 54k | ≈ 4 h |
| RQ1 internvl / llava, 1,500 × 6 | 9k each | ≈ 0.7 h / 1.5 h |
| RQ2 knockout, 300 × layers (36 / 28 / 32) + attention pass | 10.8k / 8.4k / 9.6k | ≈ 1 h / 0.7 h / 1.6 h |
| RQ4 POPE, 9,000 × 5 methods (VCD = 2 passes) | ≈ 54k per model | ≈ 4–8 h per model |
| RQ4 CHAIR-500 captions (64 tokens) × 5 methods | generation | ≈ 2–3 h per model |
| MME + VQAv2 regression × 5 methods | ≈ 17k per model | ≈ 1.5–3 h per model |

Machines: Adwait's Windows + NVIDIA laptop (ran the smoke test; usable once S1 is fixed), Manush's Windows laptop (runs the agent pipeline; GPU to confirm), Vignesh's laptop (to confirm), and Kaggle T4 (16 GB; llava attention and knockout runs; 30 GPU-h per week per account, so use all three accounts). Total ≈ 40–55 GPU-h over 4 weeks, which fits across three machines and Kaggle. **If S1 can't be fixed, qwen RQ1 drops to `pope_analysis_1500` and RQ4 keeps POPE + CHAIR only for llava.**

### Backup runner: Manush's laptop
**GPU: NVIDIA GeForce RTX 5070 Ti Laptop, 12 GB (12,227 MiB)**, driver 592.01, CUDA 13.1 · CPU Intel Core Ultra 9 275HX · 32 GB RAM · Windows 11 Home (checked 2026-10-15).
**→ The 12 GB tier below applies:** all qwen and internvl runs can move here; llava stays on Kaggle.
The NVIDIA GPU also drives the display, and desktop apps held ≈ 2.3 GB of VRAM when checked. That leaves ≈ 9.9 GB, enough for qwen (≈ 8.5–9 GB in use) only if Chrome, games and video players are closed during runs. A run here should log `torch.cuda.mem_get_info()` at start and abort if < 9 GB is free.
Manush's laptop is the fallback for any run that fails on its assigned machine. It is also where the agent pipeline runs, so a run started here pauses builder quick checks that need the GPU.

**Memory needed per workload** (fp16 weights + activations; Windows reserves about 0.5–1 GB of VRAM):
| Workload | Needs | Notes |
|---|---|---|
| internvl (2B), every RQ | ≥ 8 GB | ≈ 4.5 GB weights |
| qwen (3.75B), answers, RQ1, RQ4 | ≥ 12 GB | ≈ 7.5 GB weights; 8 GB cards spill (S1) |
| qwen RQ2 attention / knockout | ≥ 12 GB | per-layer hooks; never store all layers' attention at once |
| llava (7B), answers, RQ1, VCD/PAI | ≥ 16 GB | ≈ 14 GB weights, tight on 16 GB, comfortable on 24 GB |
| llava RQ2 attention / knockout | ≥ 20 GB | otherwise Kaggle T4 at batch size 1 |

**What the backup can take over, by its VRAM:**
- **≥ 24 GB:** everything, including all llava runs. Becomes the primary machine for llava instead of Kaggle (no 30 GPU-h/week quota, no 12 h session limit).
- **16 GB:** all qwen and internvl runs, and llava answer-only runs and VCD/PAI on POPE. llava RQ2 stays on Kaggle.
- **12 GB:** all qwen and internvl runs. llava stays on Kaggle.
- **≤ 8 GB:** internvl only. Use it for builder quick checks, not full qwen or llava runs.

**Rerouting rule** (the lead applies this when writing `docs/pipeline/RUNS.md`): if a run on its assigned machine
(a) hits an out-of-memory error,
(b) measures > 1 s per image forward for qwen or internvl (> 2 s for llava), or
(c) Kaggle quota or session limits would block it,
then the lead reassigns the run to Manush's laptop, if the table above says it fits, and reports the change in the 5-line update. Before the first full run here:
- set *CUDA – Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*;
- check that torch is the cu130 build (RTX 50-series needs CUDA ≥ 12.8);
- confirm a `--limit 5` run reproduces the smoke test's `p_yes` within 1e-3.

## Suggested ownership (edit freely)
- **Manush**: agent pipeline (runs `/lead`), harness core, code review, RQ1 analysis.
- **Adwait**: S1 speed fix on his laptop (he ran the smoke test), qwen full runs, InternVL3 loader, RQ2 attention/knockout, figures.
- **Vignesh**: LLaVA on Kaggle, VCD/PAI reproduction, RQ4.
- Everyone: RQ3 features from their own model runs; report sections.

---

## Phase 0: Foundations (Thu Oct 15 – Sat Oct 17)
**Goal:** a tested harness package built from the smoke test, the speed fix, and frozen manifests.
**Requirements:** H3, H4, H5, H6, H7, H8, H10 (qwen only; H1 qwen branch).
**Deliverables:**
- Package `vlmhall/` with `device.py`, `io.py`, `scoring.py`, `stats.py`, `conditions.py` (stub registry), `manifests.py`, `models.py` (qwen branch ported from `smoke_test/smoke_test.py`), `data/pope.py`.
- `manifests/` holding all POPE manifests from H3, plus the H3a image partition.
- `tests/`, with pytest and ruff passing.
- `scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original,no_image --limit N`.
- Speed result (GPU name, VRAM, before/after s/forward, machine per model) recorded by the lead in the Machines table of `HANDOFF.md`.
**Acceptance:**
- pytest and ruff pass.
- The ported qwen scorer reproduces the smoke-test `p_yes` on the first 20 smoke questions to within 1e-3 (regression test against `smoke_test/results/smoke_qwen25vl3b.csv`).
- Image forward ≤ 0.5 s on the chosen qwen machine (H10).
**Human actions:** Adwait runs `nvidia-smi` and sets the sysmem-fallback policy on the smoke-test laptop; everyone reports their machine; Vignesh sets up Kaggle. If Manush's machine has no suitable GPU, builder quick checks run Qwen on CPU with `--limit 5`, and Adwait reruns the regression check on his GPU.

## Phase 1: Three-model harness + RQ1 (Sun Oct 18 – Thu Oct 22)
**Goal:** POPE baselines for all three models and RQ1 reliance results.
**Requirements:** H1 (internvl, llava), H2 (POPE), H9, R1.1, R1.2, R1.3, R1.4, R1.5.
**Deliverables:**
- internvl and llava branches in `models.py`, and all six conditions in `conditions.py`.
- `scripts/run_rq1.py` and `scripts/analyze_rq1.py` → `results/<model>/rq1/summary.json`.
- Baseline table: our POPE numbers next to published/lmms-eval ones (H9).
**Acceptance:**
- All three models score `pope_analysis_1500` under all six conditions.
- qwen also runs on `pope_full_9000`.
- R1.3 contrasts with CIs and FP counts exist per model and split.
- H9 holds or each gap is explained.
**Runs (human or approved background):** qwen RQ1 full (≈ 4 h), internvl RQ1 (≈ 0.7 h, Mac), llava RQ1 (≈ 1.5 h, Kaggle).

## Phase 2: RQ2 + midterm (Tue Oct 20 – Tue Oct 27)
Starts when the qwen loader exists, and overlaps Phase 1.
**Goal:** layer-wise attention and knockout for all three models, then the midterm report and slides.
**Requirements:** R2.1, R2.2, R2.3, R2.4, R2.5, D1, D3, D4 (midterm figures).
**Deliverables:**
- `vlmhall/attention.py` (attention capture and key masking per layer, per model family).
- `scripts/run_rq2.py`, `scripts/analyze_rq2.py`, `scripts/make_figures.py` (RQ1 + RQ2 figures).
- `reports/midterm/` (report + slides), `docs/pipeline/RESULTS.md`.
**Acceptance:**
- Unit test: masking layer ℓ changes logits only when image keys exist, and masking with zero image tokens is a no-op.
- Knockout curves with CIs exist for 3 models.
- The band is identified per model, and the cross-family consistency is stated.
- Every number in the midterm traces to RESULTS.md.
- **Midterm submitted Tue Oct 27.** Report writing starts Sat Oct 24 with whatever RQ2 results exist.

## Phase 3: Benchmarks, detector v1, VCD/PAI reproduction (Wed Oct 28 – Tue Nov 3) [superseded by Revision 2026-11-14]
**Goal:** every benchmark loads and has baselines; detector v1; VCD and PAI reproduced on llava. **The scope check moves from Nov 9 to Tue Nov 3.**
**Requirements:** H2 (AMBER, HallusionBench, CHAIR-500, MME, VQAv2), R3.1, R3.2, R3.3, R3.4, R4.1, R4.2, R4.3, A1, R4.7 (decision).
**Deliverables:**
- Loaders and metric scripts (CHAIR with the standard synonym list; AMBER official scorer; HallusionBench pair metrics).
- Greedy baselines for 3 models on all benchmarks.
- `vlmhall/features.py`, `scripts/train_detector.py`.
- `vlmhall/decoding/{vcd,pai,rebalance}.py`.
- API reference run (A1).
**Acceptance:**
- Each benchmark scorer is checked on a tiny fixture with a known answer.
- Detector AUROC with CI vs the confidence-only baseline on image-disjoint test data.
- VCD and PAI POPE numbers on llava sit next to the published ones.
- Scope decision written to HANDOFF.md.

## Phase 4: Layer-targeted PAI + full evaluation (Wed Nov 4 – Tue Nov 10) [superseded by Revision 2026-11-14]
**Goal:** the RQ4 result and the final detector. **Experiments frozen Tue Nov 10.**
**Requirements:** R4.4, R4.5, R4.6, R3 final (adds the R1 and R2 features from all models), H9 recheck.
**Deliverables:**
- α tuning on `pope_tune_500`, then one final run per method and model.
- `results/<model>/rq4/`, the paired-test table, the latency table, and the final detector results.
**Acceptance:**
- Every R4.5 metric for greedy / VCD / PAI / layer-PAI / rebalance on qwen and llava (internvl if time).
- Paired tests reported.
- MME/VQAv2 deltas reported, pass or fail.
- If R4.7 dropped R4.4, this phase runs the full evaluation of the reproductions and the final detector only.

## Phase 5: Report, figures, demo (Wed Nov 11 – Sat Nov 14) [superseded by Revision 2026-11-14]
**Goal:** a complete final draft. After this phase, only polish and presentation remain.
**Requirements:** D2, D3, D4, D5, R2.5.
**Deliverables:**
- `reports/final/` (full draft with every figure and table)
- `scripts/make_figures.py` (all figures)
- `demo/` (a notebook or small app: an image + question → answer, reliance under counterfactuals, detector score, layer-PAI toggle)
- README
**Acceptance:**
- Fresh-clone check: install from README, then `pytest` passes and `make_figures.py` regenerates every figure from `results/`.
- Every report number is in RESULTS.md.

## Buffer (Dec 1 – Dec 10)
Team review of the draft, rerunning anything a reviewer questions, rehearsal. Final due Dec 10.

## Risks
| Risk | Trigger | Response |
|---|---|---|
| S1 not fixable | > 1 s per image forward after Day 1 | Move qwen to Manush's laptop (backup runner) if it has ≥ 12 GB; else Kaggle; else shrink qwen RQ1 to 1,500 |
| llava 7B won't fit with attention outputs | OOM on T4 | Manush's laptop if ≥ 20 GB; else batch size 1, eager attention only for R2 passes, reduce to 200 samples |
| Kaggle quota runs out | < 5 GPU-h left in the week | Move the remaining llava answer-only runs to Manush's laptop if ≥ 16 GB |
| VCD/PAI don't reproduce | > 1 pt off at the scope check (Nov 15) | Debug against the authors' code and settings; report the gap with CIs. Layer-PAI still runs (scope rule overrides R4.7) |
| Kaggle quota too small for llava RQ4 | < 8 GPU-h left in the week | Use the other two Kaggle accounts and Manush's laptop; move the target dates. Shrink a manifest only if Dec 10 itself is at risk, and say so in the report |
| Too few FPs for R2.4/R3 | < 50 FPs per model | Add POPE questions from `pope_full_9000` and AMBER; report CIs |
| transformers 5.x lacks the needed internals | InternVL3 has no HF-native class | Use `trust_remote_code` with a pinned revision |
| Behind schedule at the midterm | RQ2 incomplete Oct 24 | Midterm reports qwen + one other model; finish the third in Phase 3 |
