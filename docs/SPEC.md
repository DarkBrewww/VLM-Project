# SPEC: requirements for "Looking Without Seeing"

The source is `docs/CSE590_Project_Proposal.pdf`, amended by §0 below (rules from the smoke test).
Each ID below is a pass/fail requirement. `docs/PLAN.md` assigns every ID to a phase.

**Models:** `qwen` = Qwen/Qwen2.5-VL-3B-Instruct · `internvl` = OpenGVLab/InternVL3-2B (HF-native `-hf` checkpoint if available) · `llava` = llava-hf/llava-1.5-7b-hf.
**Benchmarks:** POPE (lmms-lab/POPE; 3 splits × 3,000), AMBER, HallusionBench, CHAIR on COCO val2014 (500 images), MME perception, VQAv2 (1,000 questions).

---

## §0 Rules from the smoke test (Oct 11 run by Adwait; verified Oct 15)
- **S1 Speed.** The smoke run took 6.5 s per image forward on CUDA (expected ≈ 0.1–0.3 s), most likely because GPU memory spilled into system RAM. Before the first full run on any machine:
  - set NVIDIA *CUDA – Sysmem Fallback Policy* → *Prefer No Sysmem Fallback*;
  - log the GPU name, `torch.cuda.mem_get_info()` and `max_memory_allocated()`;
  - warn above 1 s per image forward (H6).
  If VRAM is ≤ 8 GB, run qwen on another machine (PLAN "Backup runner"). Quantize only answer-only runs (I6).
- **S2 Primary RQ1 contrast is FP vs TP** (same predicted answer). The text-only prior says "yes" on most questions, so KL against it is low for any "yes" answer, and FP vs TN is confounded by construction. Report FP vs TN only with that caveat.
- **S3 FP counts are small** (16 in 500 adversarial questions). qwen RQ1 uses all 9,000 POPE questions (R1.4). Report n next to every FP statistic.
- **S4 Resolution.** The 448×448 letterbox canvas (256 visual tokens) is used for all analyses. Check recall at native resolution on 300 questions (R1.5).
- **Harness rules:**
  - Key rows by (split, question_id); question IDs repeat across POPE splits.
  - POPE shares each image's 3 "yes" questions across all splits, so the RQ3 train/test split is by image ID (H3a).
  - RQ4 tuning questions are excluded from the final POPE score (I4).
  - The text-only prompt keeps "in the image" (language-prior baseline). State this in the method section.
  - Keep from `smoke_test.py`: logit scoring at the first assistant position, logsumexp over yes/no token variants, resume-safe CSV with fsync, fp16 finiteness probe with fallback, environment logging, McNemar.
  - Regression reference: `smoke_test/results/smoke_qwen25vl3b.csv` (POPE adversarial, 500 questions, seed 0, with_image / no_image). The ported qwen scorer must match its `p_yes` within 1e-3.

## §1 Integrity rules (apply to every task)
- **I1** Numbers in reports and slides come only from files in `results/`, each produced by a committed script with a logged command. Nobody types a result by hand.
- **I2** Nobody hand-edits any file in `results/`. Reruns overwrite through the script.
- **I3** Every sample is drawn from a frozen manifest in `manifests/` with a recorded seed. Every model and condition reads the same manifest.
- **I4** No tuning on evaluation items: tuning sets and test sets are disjoint and listed in their manifests.
- **I5** Negative and null results are reported, never dropped.
- **I6** Attention and knockout measurements use unquantized weights (fp16/bf16/fp32). Quantized weights are allowed only for answer-only runs, and are labelled in the results.

## §2 Harness (H)
- **H1** Shared model loader `load_model(name, device, dtype)` for qwen, internvl and llava. Returns a bundle with: `build_inputs(question, image | None)`, the image-token positions in `input_ids`, the number of LLM layers, and the single-token yes/no ids (from the smoke test's `_single_token_ids`).
- **H2** Benchmark loaders return uniform records `{benchmark, split, question_id, image_id, image, question, answer, meta}` for POPE, AMBER (discriminative + generative), HallusionBench, CHAIR-500, MME perception, and VQAv2-1000.
- **H3** Manifests: `pope_analysis_1500` (500 per split, balanced, seed 0; the 500 adversarial questions are the smoke-test sample), `pope_full_9000`, `pope_rq2_300`, `pope_tune_500` (drawn from the 9,000; excluded from the final RQ4 POPE score), `chair_500`, `vqav2_1000`, `api_500`. Plus a POPE image-ID train/test partition for RQ3 (H3a).
- **H4** Resume-safe writer (append, fsync, drop torn rows, as in the smoke test). One file per (model, experiment). Rows are keyed by (benchmark, split, question_id, condition/method). Each run writes a `*.meta.json` with the environment, git commit hash (if git is used), command, and manifest hash.
- **H5** Logit-based yes/no scoring for all three models, with a greedy-decoding agreement check on 10 items per run. Agreement must be at least 9/10.
- **H6** Device and dtype: auto-select CUDA/MPS/CPU, fp16 finiteness probe with fallback, and a **timing gate** that logs a warning when a CUDA image forward takes more than 1 s (S1). Log the GPU name and VRAM.
- **H7** `stats.py`: bootstrap CI (≥ 1,000 resamples, seeded), paired bootstrap of the difference on the same questions, McNemar, AUROC, precision at 90% recall, and ECE (15 bins).
- **H8** `pytest` suite on tiny fixtures that needs no model download (stats, conditions, manifests, writer resume, metric functions), and `ruff check` clean.
- **H9** Baseline sanity: POPE accuracy and F1 for each model within 3 points of published or lmms-eval numbers under a matched protocol, or the gap explained in the results registry.
- **H10** Speed fixed (S1): measured image-forward time ≤ 0.5 s for qwen on the compute used for RQ1.

## §3 RQ1: visual reliance
- **R1.1** Six conditions: `original`, `gray` (the normalization-mean colour, like the pad fill), `blur_low` and `blur_high` (Gaussian; radii fixed in code and stated in the report), `shuffle4` (4×4 grid on the 448 canvas = 112-px tiles that align with the 28-px tokens; seeded by question_id), `random_image` (a different POPE image; seeded), and `no_image`.
- **R1.2** Reliance metrics per counterfactual: flip rate; KL(original ‖ counterfactual) on the 2-way yes/no softmax; and the shift in the yes−no logit gap.
- **R1.3** Primary contrast **FP vs TP** (same predicted answer). Secondary contrasts FP vs TN (with the S2 caveat) and correct vs incorrect. All with bootstrap CIs, per model, per split.
- **R1.4** Coverage: qwen on `pope_full_9000`; internvl and llava on `pope_analysis_1500`. FP counts are reported next to every FP statistic.
- **R1.5** Resolution check (S4): qwen on 300 questions at native resolution vs the 448 canvas. Report the recall difference.

## §4 RQ2: where the image stops mattering
- **R2.1** Per-layer attention mass from the answer position to the image tokens (mean over heads; eager attention). Run on `pope_rq2_300` for each model.
- **R2.2** Attention knockout: mask the image-token keys at a single layer ℓ (all heads, answer and later positions), for every ℓ. Record Δ log p(gt answer) against the unmasked run.
- **R2.3** Image-access band: the layers whose knockout drop has a CI that excludes 0 and is ≥ 10% of the maximum drop. Report whether a band is consistent across ≥ 2 model families (the success criterion).
- **R2.4** All R2 outputs split by correct vs hallucinated. `pope_rq2_300` includes every available FP, up to 100.
- **R2.5** The report states that attention maps are descriptive and knockout carries the causal claim.

## §5 RQ3: hallucination detector
- **R3.1** About 60 features per sample: per-layer image-attention mass (binned if needed), reliance scores from R1 conditions, top-1 probability, entropy, and a logit-lens feature. Each feature is tagged with its inference cost (extra forward passes).
- **R3.2** Logistic regression (scikit-learn, standardized, C tuned by CV on train only). **Train/test split by image ID (H3a)**: train on the random + popular questions of the train images; test on the adversarial questions of the test images, and on AMBER discriminative.
- **R3.3** Metrics: AUROC, precision at 90% recall, ECE, with bootstrap CIs. Baseline: top-1 confidence alone. A "cheap-only" variant uses only features available from one forward pass.
- **R3.4** Label: hallucination = FP on an existence question. Also report the "any error" label.

## §6 RQ4: layer-targeted PAI
- **R4.1** Reproduce VCD on llava with its published POPE protocol (sampling settings, α, β, noise steps as published). Pass = within about 1 point of published POPE accuracy/F1 on the matching split.
- **R4.2** Reproduce PAI on llava the same way.
- **R4.3** Rebalancing control (Yin et al.): shift the yes/no logit by a constant until the yes-ratio matches the method under test. Uses no image information.
- **R4.4** Layer-targeted PAI: apply the PAI boost only at the R2.3 band. Tune α on `pope_tune_500`, then make one final run. Primary model qwen; llava as well; internvl is a stretch goal.
- **R4.5** Full evaluation for greedy, VCD, PAI, layer-PAI and rebalancing: POPE (accuracy, F1, yes-ratio; on the 8,500 non-tuning questions), CHAIRs/CHAIRi on CHAIR-500, AMBER Hal/Cog, HallusionBench pair accuracy, MME perception, VQAv2-1000, and added latency per sample.
- **R4.6** Paired tests on the same questions: layer-PAI vs uniform PAI, vs rebalancing, vs greedy. Regression check: MME and VQAv2 move by ≤ 1 point.
- **R4.7** Scope rule: if R4.1 does not pass by the scope check (PLAN Phase 3 end), drop R4.4 and report the reproductions alongside the analysis.

## §7 Reference and deliverables
- **A1** Larger-model reference: 500 POPE questions (`api_500`), with image and text-only, on GPT-4o-mini or Gemini 2.5 Flash (confirm the model is still served; otherwise use its current successor). Cost < $50, logged.
- **D1** Midterm report and slides covering RQ1 and RQ2 (due Oct 27).
- **D2** Final report, code, presentation and demo (due Dec 10). The project plan finishes a complete draft by Nov 14.
- **D3** Results registry `docs/pipeline/RESULTS.md`: one line per reported number → file → command.
- **D4** Every figure is generated by `scripts/make_figures.py` from `results/` only.
- **D5** README with environment setup (Windows CUDA, macOS MPS, Kaggle) and one command per experiment.
