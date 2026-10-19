# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Midterm report (draft)**
Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

> Draft status: all llava numbers ([PENDING: llava R7]) and all RQ2 results ([PENDING: R8-R10]) are pending. Every number in this draft is copied or rounded from a row of the results registry (`docs/pipeline/RESULTS.md`), and each row names the script output it comes from. Literals in `code` are method parameters set in code or in the specification, not results.

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We ask whether these hallucinated answers rely on the image less than correct answers do (RQ1), and at which language-model layers the answer position reads the image (RQ2). We score POPE yes/no questions from the answer logits under seven conditions: the original image, five image counterfactuals (gray, weak blur, strong blur, a shuffled tile grid, a random other image) and no image. The models are `Qwen2.5-VL-3B-Instruct` (qwen, all 9000 POPE questions) and `InternVL3-2B` (internvl, 1500 questions); `LLaVA-1.5-7B` (llava) is pending. Our baselines are within 3 points of the closest published POPE numbers in every comparison but one: qwen F1 on the 1500-question subset (gap -3.11 points, with the published value inside our confidence interval). Hallucinated "yes" answers (false positives, FP) depend less on the image than correct "yes" answers (true positives, TP). Removing the image moves the two-way answer distribution less for FP than for TP: the KL divergence is 0.077 vs 0.410 nats for qwen (n_FP = 190, n_TP = 3537) and 0.087 vs 0.253 for internvl (n_FP = 47, n_TP = 615). Local perturbations, in contrast, flip FP answers more often (shuffled tiles: flip rate 0.379 vs 0.070 for qwen). Several contrasts are null, and we report them. A native-resolution check found no detectable recall difference from our `448×448` canvas (difference 0.045 [-0.045, 0.137], n_yes = 132). The RQ2 method (per-layer attention mass and per-layer knockout of the image keys) is implemented; its runs are pending.

## 1 Introduction

Object hallucination is a VLM describing or confirming an object that is not in the image. On POPE, the standard yes/no probe, it appears as a false positive: the model answers "yes" to "Is there a <object> in the image?" when the object is absent. A common explanation is that the language model's prior overrides weak visual evidence: co-occurring objects (a fork next to a dining table) feel likely and get confirmed whether or not they are visible.

We test this explanation by measuring *visual reliance*, that is, how much a model's answer changes when the image is degraded, replaced or removed. If hallucinations come from the language prior, hallucinated answers should change less than correct answers when the image changes.

- **RQ1 (visual reliance).** Do hallucinated "yes" answers (FP) rely on the image less than correct "yes" answers (TP), as measured by counterfactual images and three metrics (flip rate, KL divergence, logit-gap shift)?
- **RQ2 (where the image stops mattering).** At which language-model layers does the answer position read the image tokens, does this *image-access band* differ between correct and hallucinated answers, and is it consistent across model families?

This midterm draft reports RQ1 for qwen and internvl and the RQ2 method. Later phases add llava, a hallucination detector (RQ3) and a layer-targeted intervention (RQ4).

## 2 Related work

[PENDING: align this section with the related-work section of the project proposal]

- **Measuring object hallucination.** CHAIR (Rohrbach et al., 2018) counts hallucinated objects in captions. POPE (Li et al., 2023) turns hallucination into balanced yes/no polling questions, with three splits that sample the absent objects at random, by overall frequency (popular) or by co-occurrence with the present objects (adversarial). We use POPE because its yes/no format allows logit-level scoring.
- **Language priors and counterfactual inputs.** Visual contrastive decoding (VCD; Leng et al., 2024) contrasts the output for the real image with the output for a distorted one, to suppress answers that the prior alone would give. Our counterfactual conditions follow the same idea but use it to *measure* reliance per question instead of changing decoding.
- **Attention to image tokens.** OPERA (Huang et al., 2024) links hallucination to attention patterns during decoding, and PAI (Liu et al., 2024) strengthens attention to image tokens at inference time. Both suggest that how much the model attends to the image matters; our RQ4 later targets such an intervention at specific layers.
- **Causal localisation.** Attention knockout blocks attention edges at a single layer to find where information flows (Geva et al., 2023). Neo et al. (2025) and Zhang et al. (2025) apply related interventions to VLMs. Our RQ2 knockout follows this design for the image-token keys at the answer position.

## 3 Setup

### 3.1 Models

| short name | checkpoint | canvas | precision | hardware |
|---|---|---|---|---|
| qwen | `Qwen/Qwen2.5-VL-3B-Instruct` | `448×448` letterbox (`256` visual tokens) | `fp16`, unquantized | RTX 5070 Ti Laptop GPU |
| internvl | `OpenGVLab/InternVL3-2B-hf` | `448×448` letterbox | `fp16`, unquantized | RTX 5070 Ti Laptop GPU |
| llava | `llava-hf/llava-1.5-7b-hf` | `336×336` letterbox | `fp16`, unquantized | Kaggle `T4` GPU [PENDING: llava R7] |

All models run through one harness on Hugging Face Transformers. No weights are quantized. Each run records its environment, command, git commit and manifest hash in a `meta.json` file.

### 3.2 Data: POPE manifests and sampling

POPE (`lmms-lab/POPE`, COCO images) has three splits (adversarial, popular, random) of 3000 questions each; half of the questions in each split have the answer "yes". All samples come from frozen manifests:

- `pope_full_9000`: all 9000 questions. Used for qwen (requirement R1.4).
- `pope_analysis_1500`: 500 balanced questions per split, drawn with seed 0 (330 images, 916 distinct items). Its 500 adversarial questions are exactly the sample of our earlier smoke test (500/500 same set, same order). Used for internvl and llava.

POPE asks the same three "yes" questions about each image in every split; only the "no" questions differ between splits. Questions are therefore keyed by (split, question_id), and an *item_key* (image id plus normalised question) identifies the same question across splits. In `pope_analysis_1500`, the 750 "yes" rows contain only 258 distinct item_keys.

### 3.3 Scoring

- **Prompt.** The user turn is the image (if any) followed by `<question>\nAnswer the question using a single word.` in each model's chat template.
- **Logit scoring.** One forward pass; we read the logits at the first assistant (answer) position. The "yes" logit is the logsumexp over the single-token variants `Yes`, `yes`, ` Yes`; the "no" logit likewise over `No`, `no`, ` No`. p(yes) is the two-way softmax of these two logits, and the predicted answer is the larger one. The *yes-no logit gap* is the "yes" logit minus the "no" logit.
- **Greedy-decoding check (H5).** Logit answers agree with greedy decoding: 20/20 for qwen on the regression check and 69/70 on the last segment of the full qwen run; 70/70 for internvl.
- **Text-only prompt.** The `no_image` prompt keeps the words "in the image". The question is not rephrased, so `no_image` measures the language prior for exactly the same text.
- **Numerical safety.** An `fp16` finiteness probe with a fallback runs before every model run (kept from the smoke test).

### 3.4 Conditions (R1.1)

Every image is first letterboxed onto a square canvas (aspect ratio kept, padding in the model's normalisation-mean colour). "side" below is the canvas side: `448` for qwen and internvl, `336` for llava.

| condition | what the model sees | parameters |
|---|---|---|
| `original` | the letterboxed image | none |
| `gray` | a flat canvas in the normalisation-mean colour (the pad colour) | none |
| `blur_low` | Gaussian blur of the canvas | sigma = side/`112` (`4` px at `448`, `3` px at `336`) |
| `blur_high` | Gaussian blur of the canvas | sigma = side/`28` (`16` px at `448`, `12` px at `336`) |
| `shuffle4` | canvas cut into a `4×4` grid, tiles permuted (never the identity) | tiles of side/`4` (`112` px at `448` = `4×4` qwen visual tokens); seeded |
| `random_image` | a different POPE image, letterboxed the same way | drawn from the `pope_full_9000` image pool, excluding the question's own image and, where possible, every image with a "yes" question for the queried object; seeded |
| `no_image` | no image at all: a text-only chat with no image tokens | the question still says "in the image" |

**Seeding.** Each stochastic condition draws from a numpy generator seeded by a SHA-256 hash of (split, question_id, condition) and the run seed `0`. A condition's output for a question therefore does not depend on the manifest, the processing order or the model.

### 3.5 Reliance metrics and contrasts (R1.2, R1.3)

For each counterfactual against `original`, on the same question:

- **flip rate:** fraction of questions whose yes/no prediction changes;
- **KL(original ‖ counterfactual)** on the two-way yes/no softmax, in nats;
- **gap shift:** the yes-no logit gap under the counterfactual minus the gap under `original`, in logits.

Outcome labels (TP, FP, TN, FN; "yes" = positive) come from the `original` condition. The **primary contrast is FP vs TP**: both groups predicted "yes", so a difference reflects hallucination rather than the predicted answer (S2). Secondary contrasts are FP vs TN (with the S2 caveat, Section 4.4) and correct vs incorrect.

### 3.6 Statistics

All intervals are `95%` percentile bootstrap CIs with `n_boot = 1000` and seed `0`. Per-split statistics resample questions independently. Statistics pooled over splits use a *cluster bootstrap by item_key*: they resample whole item_keys, because a "yes" question appears in every split and pooled questions are not independent. Contrasts are differences of group means (FP minus TP), with an unpaired bootstrap that resamples the two groups independently (by item_key clusters when pooled). The resolution check (Section 4.5) uses an exact McNemar test for paired answers. Every FP statistic is reported with its count (S3). In the figures, contrast points with fewer than `10` questions in a group are drawn hollow with dotted CI bars, because their bootstrap CI is not meaningful.

### 3.7 Hardware and harness checks

qwen and internvl ran on an RTX 5070 Ti Laptop GPU (`12 GB`) in `fp16`; llava runs on a Kaggle `T4` GPU ([PENDING: llava R7]). qwen takes 0.119 s per image forward and 0.026 s per text-only forward, with a peak allocation of 7.07 GiB. internvl takes 0.053 s per image forward and 0.023 s per text-only forward. On the same machine, the harness reproduces the frozen smoke-test script exactly (maximum absolute p(yes) difference 0.0; answers agree on 40/40, 20 questions × 2 conditions). Against the smoke-test CSV produced on a different GPU, the maximum p(yes) difference is 0.0036 (35/40 within 1e-3), and the answers still agree on 40/40.

## 4 RQ1 results

### 4.1 POPE baselines and comparison with published numbers (H9)

**Table 1.** POPE baseline, `original` condition. Pooled = one confusion matrix over all splits, with cluster-bootstrap CIs.

| model | manifest | split | n | accuracy | F1 | precision | recall | FP |
|---|---|---|---|---|---|---|---|---|
| qwen | `pope_full_9000` | adversarial | 3000 | 0.856 | 0.845 | 0.913 | 0.786 | 112 |
| qwen | `pope_full_9000` | popular | 3000 | 0.872 | 0.860 | 0.950 | 0.786 | 62 |
| qwen | `pope_full_9000` | random | 3000 | 0.888 | 0.875 | 0.987 | 0.786 | 16 |
| qwen | `pope_full_9000` | pooled | 9000 | 0.872 [0.862, 0.883] | 0.860 [0.848, 0.873] | 0.949 | 0.786 | 190 |
| qwen | `pope_analysis_1500` | adversarial | 500 | 0.832 | 0.8125 | 0.919 | 0.728 | 16 |
| qwen | `pope_analysis_1500` | popular | 500 | 0.852 | 0.831 | 0.968 | 0.728 | 6 |
| qwen | `pope_analysis_1500` | random | 500 | 0.862 | 0.841 | 0.995 | 0.728 | 1 |
| qwen | `pope_analysis_1500` | pooled | 1500 | 0.849 [0.819, 0.876] | 0.828 [0.787, 0.863] | 0.960 | 0.728 | 23 |
| internvl | `pope_analysis_1500` | adversarial | 500 | 0.866 | 0.860 | 0.903 | 0.820 | 22 |
| internvl | `pope_analysis_1500` | popular | 500 | 0.878 | 0.870 | 0.928 | 0.820 | 16 |
| internvl | `pope_analysis_1500` | random | 500 | 0.892 | 0.884 | 0.958 | 0.820 | 9 |
| internvl | `pope_analysis_1500` | pooled | 1500 | 0.879 [0.853, 0.902] | 0.871 [0.840, 0.900] | 0.929 | 0.820 | 47 |
| llava | `pope_analysis_1500` | all | [PENDING: llava R7] | [PENDING: llava R7] | [PENDING: llava R7] | [PENDING: llava R7] | [PENDING: llava R7] | [PENDING: llava R7] |

Recall is identical across splits for each model (0.786 for qwen on 9000 questions, 0.728 on 1500, 0.820 for internvl) because the "yes" questions are the same in every split. Precision falls from random to popular to adversarial as the FP count grows (qwen on the full set: 16, 62 and 112 FP; internvl: 9, 16 and 22). This is the pattern POPE was designed to expose: co-occurring absent objects are hallucinated most.

![Figure 1. POPE baseline (accuracy and F1) per split and pooled, qwen on all 9000 questions. Error bars: bootstrap CIs (Section 3.6).](figures/pope_baseline_pope_full_9000.png)

**Table 2.** Our POPE numbers vs published numbers (percent; H9). "Pooled" = one confusion matrix over all questions; "mean of splits" = mean of the three per-split F1 scores (the InternVL3 report's "POPE (avg)").

| model | metric | our manifest | ours [CI] | published | source | gap (pts) | within 3 pts | published inside our CI |
|---|---|---|---|---|---|---|---|---|
| qwen | F1, pooled | `pope_full_9000` | 85.99 [84.76, 87.31] | 85.9 | OpenCompass [OC] | 0.09 | yes | yes |
| qwen | accuracy, pooled | `pope_full_9000` | 87.19 [86.21, 88.27] | 87.2 | OpenCompass [OC] | -0.01 | yes | yes |
| qwen | F1, pooled | `pope_analysis_1500` | 82.79 [78.70, 86.29] | 85.9 | OpenCompass [OC] | -3.11 | **no** | yes |
| qwen | accuracy, pooled | `pope_analysis_1500` | 84.87 [81.85, 87.57] | 87.2 | OpenCompass [OC] | -2.33 | yes | yes |
| internvl | F1, mean of splits | `pope_analysis_1500` | 87.12 [83.96, 90.03] | 89.6 | InternVL3 report, Table 5; same value on the model card and in the `InternVL3.5` report [IVL3] | -2.48 | yes | yes |
| internvl | F1, pooled | `pope_analysis_1500` | 87.11 [83.96, 90.02] | 90.1 | OpenCompass [OC] | -2.99 | yes | **no** |
| internvl | accuracy, pooled | `pope_analysis_1500` | 87.87 [85.30, 90.23] | 90.3 | OpenCompass [OC] | -2.43 | yes | **no** |
| llava | F1 per split, F1 pooled, accuracy pooled | `pope_analysis_1500` | [PENDING: llava R7] | [PENDING: llava R7] | LLaVA-1.5 paper; lmms-eval; OpenCompass | [PENDING: llava R7] | [PENDING: llava R7] | [PENDING: llava R7] |

On all 9000 questions, qwen matches the OpenCompass entry closely (F1 85.99 vs 85.9; accuracy 87.19 vs 87.2). On the 1500-question subset, the F1 gap is -3.11 points, just outside the 3-point tolerance; the published value is still inside our CI [78.70, 86.29], so the gap is consistent with sampling error on 500 questions per split. internvl is within 3 points on all comparisons, but the two pooled OpenCompass values (F1 90.1, accuracy 90.3) lie above our CIs. The published numbers do not use our protocol (Section 6): OpenCompass/VLMEvalKit runs qwen at native dynamic resolution with a high pixel floor and internvl with dynamic tiling (up to six tiles plus a thumbnail), while we use one `448×448` canvas; the sources also differ in answer extraction (text parsing vs our logits) and prompt suffix. We therefore explain the gaps rather than tune them away.

### 4.2 Reliance by condition, all questions

![Figure 2. Flip rate, KL(original ‖ counterfactual) and yes-no gap shift by counterfactual, all questions, qwen and internvl on pope_analysis_1500, per split and pooled. Error bars: bootstrap CIs (pooled: cluster by item_key).](figures/rq1_reliance_pope_analysis_1500.png)

[PENDING: register per-condition reliance metrics, all questions (rq1_condition_metrics_*.csv), for qwen on both manifests and internvl]

Read qualitatively, Figure 2 shows the same ordering for both models. Removing the image (`no_image`) flips the most answers and `shuffle4` the fewest. `random_image` gives the largest KL divergence; for internvl, `gray` also gives a large KL and pushes the yes-no gap strongly toward "no". `no_image` is the only condition whose mean gap shift moves toward "yes" for both models, consistent with a text-only prior that favours "yes" (S2). That prior is why FP vs TN comparisons against `no_image` are confounded (Section 4.4). Exact values will be quoted once registered.

### 4.3 Primary contrast: FP vs TP (R1.3, S2, S3)

**Table 3.** FP minus TP difference of the per-question reliance metric [`95%` CI]; qwen, `pope_full_9000`, pooled over splits (cluster bootstrap by item_key). **n_FP = 190, n_TP = 3537.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | -0.300 [-0.384, -0.213] | -0.901 [-0.963, -0.838] | 3.74 [3.52, 3.99] |
| `blur_low` | 0.257 [0.172, 0.350] | 0.041 [-0.035, 0.129] | 1.23 [0.92, 1.54] |
| `blur_high` | 0.010 [-0.079, 0.097] | -0.440 [-0.492, -0.387] | 3.04 [2.80, 3.29] |
| `shuffle4` | 0.309 [0.231, 0.386] | 0.206 [0.142, 0.278] | 0.19 [-0.10, 0.51] |
| `random_image` | -0.056 [-0.103, -0.015] | -1.889 [-2.099, -1.678] | 4.31 [3.89, 4.75] |
| `no_image` | -0.251 [-0.298, -0.196] | -0.333 [-0.353, -0.314] | 3.44 [3.23, 3.68] |

**Table 4.** Same contrast, internvl, `pope_analysis_1500`, pooled. **n_FP = 47, n_TP = 615.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | 0.0 [0.0, 0.0] (FP 1.0, TP 1.0) | -1.424 [-1.841, -0.949] | 4.40 [3.65, 5.08] |
| `blur_low` | 0.319 [0.153, 0.488] | 0.998 [0.405, 1.663] | -0.15 [-1.26, 0.95] |
| `blur_high` | 0.120 [-0.037, 0.267] | -0.274 [-0.556, 0.044] | 3.39 [2.65, 4.05] |
| `shuffle4` | 0.246 [0.120, 0.383] | 0.652 [0.269, 1.143] | 0.07 [-0.91, 0.93] |
| `random_image` | -0.151 [-0.265, -0.046] | -2.709 [-3.583, -1.829] | 6.52 [4.95, 8.12] |
| `no_image` | 0.010 [-0.057, 0.091] | -0.166 [-0.208, -0.129] | 4.12 [3.51, 4.66] |

**Table 5.** Same contrast, qwen, `pope_analysis_1500` (the same questions as internvl), pooled. **n_FP = 23, n_TP = 546.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | -0.363 [-0.574, -0.151] | -1.009 [-1.125, -0.885] | 3.90 [3.32, 4.44] |
| `blur_low` | 0.270 [0.062, 0.506] | 0.086 [-0.121, 0.344] | 1.45 [0.63, 2.20] |
| `blur_high` | 0.086 [-0.140, 0.299] | -0.450 [-0.569, -0.316] | 2.91 [2.30, 3.43] |
| `shuffle4` | 0.237 [0.063, 0.430] | 0.204 [0.060, 0.344] | 0.48 [-0.33, 1.29] |
| `random_image` | -0.050 [-0.160, 0.042] | -1.952 [-2.398, -1.443] | 4.50 [3.33, 5.89] |
| `no_image` | -0.303 [-0.400, -0.180] | -0.358 [-0.401, -0.312] | 3.53 [2.96, 4.05] |

llava: [PENDING: llava R7]

![Figure 3. FP vs TP difference by counterfactual, qwen on all 9000 questions (n_FP / n_TP in the column headers). Error bars: unpaired bootstrap CIs.](figures/rq1_fp_vs_tp_pope_full_9000.png)

**Finding 1: when the image is removed or replaced, hallucinated "yes" answers move less than correct ones.** For qwen on all 9000 questions, removing the image (`no_image`) gives a KL of 0.077 nats for FP vs 0.410 for TP, and a gap shift of -0.41 logits for FP vs -3.85 for TP. The same holds for `gray` (KL 0.258 vs 1.159) and `random_image` (KL 1.989 vs 3.877); all these differences have CIs that exclude zero (Table 3). internvl, with its 47 FP, shows the same directions: `no_image` KL 0.087 vs 0.253 and gap shift -0.76 vs -4.87 logits; `random_image` KL difference -2.709 [-3.583, -1.829]. A hallucinated "yes" is held up much less by the image content than a correct "yes", as expected if the language prior, not the image, carries it.

**Finding 2: under local perturbations, hallucinated answers are more fragile.** `shuffle4` keeps every pixel but breaks the spatial layout, and `blur_low` removes fine detail. Both flip FP answers much more often than TP answers: for qwen, 0.379 vs 0.070 (`shuffle4`) and 0.437 vs 0.180 (`blur_low`); for internvl, 0.277 vs 0.031 (`shuffle4`) and a difference of 0.319 [0.153, 0.488] (`blur_low`). FP answers are thus weakly anchored to the image (Finding 1) and easy to tip over. Both patterns would also follow if FP answers simply start with a smaller yes-no margin than TP answers; we have not yet controlled for this (Section 7).

**Agreement across families on the same questions.** On `pope_analysis_1500`, qwen (Table 5) and internvl (Table 4) agree in sign, with CIs excluding zero, for: KL and gap shift under `gray`, `random_image` and `no_image`; gap shift under `blur_high`; flip rate and KL under `shuffle4`; and flip rate under `blur_low`.

**Null and divergent results (I5).**
- qwen, all 9000 questions: the `blur_high` flip difference (0.010 [-0.079, 0.097]), the `blur_low` KL difference (0.041 [-0.035, 0.129]) and the `shuffle4` gap-shift difference (0.19 [-0.10, 0.51]) are null.
- internvl: under `gray`, every "yes" answer, correct or hallucinated, flips to "no" (FP 1.0, TP 1.0), so the flip contrast is exactly 0.0. `no_image` flips FP and TP answers at similar rates (difference 0.010 [-0.057, 0.091]). The `blur_high` flip and KL differences and the `blur_low` and `shuffle4` gap-shift differences all have CIs that include zero.
- The models diverge on `blur_low` KL (higher for FP in internvl, 0.998 [0.405, 1.663]; null in qwen) and on the `no_image` flip contrast (negative in qwen, -0.251 [-0.298, -0.196] on 9000 questions; null in internvl).
- qwen on the 1500 subset (n_FP = 23) has the same sign in every cell as on the full 9000 questions; one cell loses significance: the `random_image` flip difference (-0.050 [-0.160, 0.042]).
- Per-split contrasts are shown in Figures 3 and 4. Splits with fewer than 10 FP (qwen popular, 6, and random, 1, on 1500 questions; internvl random, 9) are drawn hollow and not interpreted. [PENDING: register per-split FP vs TP contrasts]

![Figure 4. FP vs TP difference by counterfactual, qwen and internvl on pope_analysis_1500 (n_FP / n_TP in the column headers). Hollow markers: fewer than 10 questions in a group.](figures/rq1_fp_vs_tp_pope_analysis_1500.png)

### 4.4 Secondary contrasts: FP vs TN (with the S2 caveat) and correct vs incorrect

**S2 caveat.** FP vs TN is confounded by construction. The text-only prior says "yes" on most questions, so the KL against `no_image` is low for any "yes" answer; FP answers said "yes" and TN answers said "no", so the two groups differ in the predicted answer itself. A difference between FP and TN can therefore arise from the answer rather than from hallucination. FP vs TP (same predicted answer) is the primary contrast; FP vs TN is reported only as a secondary result and should not be read as evidence about hallucination on its own.

![Figure 5. Secondary contrast FP vs TN by counterfactual, qwen on all 9000 questions. Confounded by the predicted answer (S2).](figures/rq1_fp_vs_tn_pope_full_9000.png)

Group sizes: qwen n_FP = 190, n_TN = 4310 (9000 questions) and n_FP = 23, n_TN = 727 (1500); internvl n_FP = 47, n_TN = 703.

[PENDING: register FP vs TN contrasts (pooled and per split) for qwen and internvl]
[PENDING: register correct vs incorrect contrasts for qwen and internvl]
llava: [PENDING: llava R7]

### 4.5 Resolution check: native resolution vs the 448 canvas (R1.5, S4)

All analyses use the `448×448` letterbox canvas. To check that the canvas does not cost recall, we re-ran qwen at native resolution on 300 questions (the first 100 per split of `pope_analysis_1500`).

| measure | native | `448×448` canvas | native minus canvas [CI] | n |
|---|---|---|---|---|
| recall | 0.75 | 0.705 | 0.045 [-0.045, 0.137] | 132 "yes" questions (45 item_keys) |
| accuracy | 0.883 | 0.857 | 0.027 [-0.012, 0.068] | 300 |

**This is a null result.** Native resolution scores slightly higher, but both CIs include zero, and the exact McNemar test on the "yes" questions gives p = 0.146 (discordant pairs b = 3, c = 9). At this sample size we cannot rule out a recall loss of up to 0.137 from the canvas. We keep the canvas as planned and note the limited power in Section 6.

## 5 RQ2: where the image stops mattering (method; results pending)

**Question set.** RQ2 runs on `pope_rq2_300`, one question set shared by all models (R2.4): the union of every model's FP on `pope_analysis_1500` (at most 100), filled with TP and TN questions that every model answers correctly. It is frozen after llava's RQ1 run, because llava's FP must be included. [PENDING: register pope_rq2_300 composition (n FP, n TP, n TN)]

**Attention mass (R2.1).** The language model runs with eager attention in `fp16` on CUDA (never `bf16`); the vision tower is not modified. At every decoder layer, a hook reads the attention weights of the answer query row, averages them over heads and sums them over the image-token key positions. This gives the share of the answer position's attention that goes to the image at that layer.

**Knockout (R2.2).** At a single layer ℓ, for all heads, the answer position (and any later position) is blocked from attending to the image-token keys; every other layer is unchanged. We record Δ log p(gt) = log p(gt answer | image keys masked at ℓ) − log p(gt answer | unmasked) on the two-way yes/no softmax, and the drop at ℓ is the negated mean Δ. This is repeated for every layer.

**Image-access band (R2.3).** The band is the set of layers whose drop has a CI that excludes zero and whose mean drop is at least `10%` of the maximum drop over layers. Bands are reported as contiguous runs in relative depth (layer ℓ of L covers `[ℓ/L, (ℓ+1)/L)`), so that models with different depths can be compared. The band is consistent if the bands of at least two model families overlap in relative depth.

**Correct vs hallucinated (R2.4).** Every RQ2 output is split by the model's own outcome on this run: FP vs TP (primary) and correct vs incorrect, with cluster-bootstrap CIs by item_key.

**How to read the two measurements (R2.5).** Attention maps are descriptive: they show where the answer position looks, not what the model uses. The knockout carries the causal claim: a layer belongs to the image-access band only if blocking the image keys there measurably lowers the probability of the correct answer.

**Expectation (not a result).** Since RQ1 shows that FP answers depend less on the image, we expect smaller knockout drops for FP than for TP inside the band, if the RQ1 effect is present at the layer level.

**Results.** [PENDING: R8-R10]
- qwen attention mass and knockout by layer: [PENDING: R8]
- internvl attention mass and knockout by layer: [PENDING: R9]
- llava attention mass and knockout by layer: [PENDING: R10]
- image-access band per model and cross-family consistency: [PENDING: R8-R10]
- FP vs TP knockout and attention contrasts: [PENDING: R8-R10]

## 6 Limitations

- **Shared "yes" items across splits.** POPE reuses each image's "yes" questions in all three splits: the 750 "yes" rows of `pope_analysis_1500` contain only 258 distinct item_keys. The splits are not independent replications, and recall is identical across splits by construction. Pooled statistics use a cluster bootstrap by item_key, but per-split results should not be counted as separate evidence.
- **Small FP counts per split (S3).** On `pope_analysis_1500`, qwen has 16, 6 and 1 FP (adversarial, popular, random; 23 pooled) and internvl 22, 16 and 9 (47 pooled). Per-split contrasts with fewer than 10 FP are not interpretable. qwen was run on all 9000 questions for this reason (190 FP: 112, 62 and 16 per split). FP-level conclusions for internvl and llava rest on pooled counts.
- **`fp16` differences across GPUs.** Our harness reproduces the smoke test exactly on the same machine, but on a different GPU p(yes) differs by up to 0.0036 (35/40 within 1e-3), with all answers unchanged (40/40). llava runs on a Kaggle `T4` GPU, so small numerical differences from a local run are expected; they should not change answers except near the decision boundary.
- **Protocol gaps vs published numbers.** Our protocol differs from the published evaluations in resolution (a single `448×448` canvas vs native resolution for qwen or dynamic tiling for internvl), answer extraction (logits vs parsing generated text), prompt suffix, sample (500 questions per split) and, for llava, checkpoint (the Hugging Face conversion of the original checkpoint). qwen F1 on the subset misses the 3-point tolerance (-3.11 points), and two internvl comparisons have the published value outside our CI. We explain these gaps (Section 4.1) rather than claim exact replication.
- **Margin confound in FP vs TP.** FP answers may start with a smaller yes-no margin than TP answers, and that alone could produce lower KL under removal and higher flip rates under perturbation. We have not yet matched or controlled for the original margin.
- **Single random draws.** `shuffle4` and `random_image` use one seeded draw per question. Effects specific to a particular permutation or replacement image are averaged over questions, not over draws.
- **Resolution check power.** The native-resolution check covers 300 questions (132 "yes"), so it cannot rule out a moderate recall loss (Section 4.5).
- **Teammate's Mac results not used.** An earlier harness run by a teammate on a Mac (MPS) produced POPE results. They are not reported, because they did not come from the committed harness with a logged command (integrity rule I1); we used them only as a cross-check.
- **Benchmark scope.** Everything here is POPE, i.e. yes/no questions about COCO objects. Generative hallucination (CHAIR, AMBER) is planned for later phases.

## 7 Next steps

1. Run llava RQ1 on `pope_analysis_1500` on Kaggle (R7) and fill every [PENDING: llava R7] in this report, including the llava H9 comparison.
2. Freeze `pope_rq2_300` once llava's FP are known, then run RQ2 for qwen and internvl locally (R8, R9) and for llava on Kaggle (R10). Report the image-access band per model and its cross-family consistency.
3. Register the remaining RQ1 numbers that the analysis script already produces: per-condition reliance metrics, per-split FP vs TP contrasts, FP vs TN contrasts and correct vs incorrect contrasts.
4. Control FP vs TP for the original yes-no margin (compare FP and TP answers matched on their original gap), to separate "less image-dependent" from "less confident".
5. Later phases: a hallucination detector built from the reliance and attention features, trained and tested on disjoint POPE images (RQ3), and a layer-targeted attention intervention tuned on a held-out POPE set (RQ4). Project freeze: Nov 10; final report: Dec 10.

## References

- [OC] OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json, snapshot time=20250917132916; https://huggingface.co/spaces/opencompass/open_vlm_leaderboard.
- [IVL3] Zhu et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. arXiv 2504.10479v3, 2025. The same "POPE (avg)" value appears on the OpenGVLab/InternVL3-2B model card and in the `InternVL3.5` report (arXiv 2508.18265v2).
- Bai et al. `Qwen2.5-VL` Technical Report. 2025.
- Liu, Li, Li, Lee. Improved Baselines with Visual Instruction Tuning (`LLaVA-1.5`). CVPR 2024.
- Li et al. Evaluating Object Hallucination in Large Vision-Language Models (POPE). EMNLP 2023.
- Rohrbach et al. Object Hallucination in Image Captioning (CHAIR). EMNLP 2018.
- Leng et al. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. CVPR 2024.
- Huang et al. OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation. CVPR 2024.
- Liu, Zheng, Chen. Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs (PAI). ECCV 2024.
- Geva, Bastings, Filippova, Globerson. Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP 2023.
- Neo et al. Towards Interpreting Visual Information Processing in Vision-Language Models. ICLR 2025.
- Zhang et al. Cross-modal Information Flow in Multimodal Large Language Models. CVPR 2025.
- Duan et al. VLMEvalKit: An Open-Source Toolkit for Evaluating Large Multi-Modality Models. ACM MM 2024.
