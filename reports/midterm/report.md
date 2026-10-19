# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Midterm report**
Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

> Status: this is the midterm version. RQ1 and RQ2 are complete for all three models (RQ2 runs: qwen R8, internvl R9, llava R10), including the three-model cross-family verdict (Section 5.3). Every number in this report is copied or rounded from a row of the results registry (`docs/pipeline/RESULTS.md`), and each row names the script output it comes from. Literals in `code` are method parameters set in code or in the specification, not results.

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We ask whether these hallucinated answers rely on the image less than correct answers do (RQ1), and at which language-model layers the answer position reads the image (RQ2). We score POPE yes/no questions from the answer logits under seven conditions: the original image, five image counterfactuals (gray, weak blur, strong blur, a shuffled tile grid, a random other image) and no image. The models are `Qwen2.5-VL-3B-Instruct` (qwen, all 9000 POPE questions), `InternVL3-2B` (internvl) and `LLaVA-1.5-7B` (llava), the last two on a balanced 1500-question subset. qwen on all 9000 questions and internvl are within 3 points of the closest published POPE numbers. llava's F1 is 2.80 to 3.89 points below its published values, and qwen's F1 on the 1500-question subset is 3.11 points below; in both cases the gap is in recall, not precision (llava, in percent: recall 74.4 vs 80.9, precision 92.7 vs 92.1). Hallucinated "yes" answers (false positives, FP) depend less on the image than correct "yes" answers (true positives, TP). Removing the image moves the two-way answer distribution less for FP than for TP in all three models: the KL divergence is 0.077 vs 0.410 nats for qwen (n_FP = 190, n_TP = 3537), 0.087 vs 0.253 for internvl (n_FP = 47, n_TP = 615) and 0.095 vs 0.518 for llava (n_FP = 44, n_TP = 558). Local perturbations, in contrast, flip FP answers more often (shuffled tiles: flip rate 0.379 vs 0.070 for qwen, 0.364 vs 0.075 for llava). Both patterns could partly reflect a smaller starting yes-no margin of FP answers, which we have not yet controlled. Several contrasts are null or differ between models, and we report them. A native-resolution check found no detectable recall difference from our `448×448` canvas (difference 0.045 [-0.045, 0.137], n_yes = 132). For RQ2, we block the answer position's access to the image keys at one language-model layer at a time, in all three models, on 300 shared questions enriched for hallucinations. The resulting image-access bands are weak: the largest mean drop in log p(correct answer) is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava. By our cross-family rule the bands are consistent, but all three overlap only in one thin slice of relative depth (0.406-0.417), and only pairs of models overlap elsewhere; we read this as a weak, rule-based result. For hallucinated answers, the knockout effect is much larger and changes sign with depth: at some layers image access supports the correct "no", at others it pushes toward the hallucinated "yes" (masking internvl layer 16 raises log p(correct) by 0.414 nats on average, n_FP = 47; llava layer 14 by 0.209, n_FP = 44). The same layers mostly shift correct answers in the same yes/no direction, only far less, so the margin confound applies here too. Many of llava's knockout effects are below `fp16` logit resolution (30.5% of its knockout deltas are exactly zero). Attention mass to the image differs little between hallucinated and correct answers.

## 1 Introduction

Object hallucination is a VLM describing or confirming an object that is not in the image. On POPE, the standard yes/no probe, it appears as a false positive: the model answers "yes" to "Is there a <object> in the image?" when the object is absent. A common explanation is that the language model's prior overrides weak visual evidence: co-occurring objects (a fork next to a dining table) feel likely and get confirmed whether or not they are visible.

We test this explanation by measuring *visual reliance*, that is, how much a model's answer changes when the image is degraded, replaced or removed. If hallucinations come from the language prior, hallucinated answers should change less than correct answers when the image changes.

- **RQ1 (visual reliance).** Do hallucinated "yes" answers (FP) rely on the image less than correct "yes" answers (TP), as measured by counterfactual images and three metrics (flip rate, KL divergence, logit-gap shift)?
- **RQ2 (where the image stops mattering).** At which language-model layers does the answer position read the image tokens, does this *image-access band* differ between correct and hallucinated answers, and is it consistent across model families?

This midterm report covers RQ1 and RQ2 for all three models. Later phases add a hallucination detector (RQ3) and a layer-targeted intervention (RQ4).

## 2 Related work

- **Measuring object hallucination.** CHAIR (Rohrbach et al., 2018) counts hallucinated objects in captions. POPE (Li et al., 2023) turns hallucination into balanced yes/no polling questions, with three splits that sample the absent objects at random, by overall frequency (popular) or by co-occurrence with the present objects (adversarial). We use POPE because its yes/no format allows logit-level scoring.
- **Language priors and counterfactual inputs.** Language priors are a known problem in visual question answering, where balancing the data with complementary images forces models to use the image (Goyal et al., 2017). Visual contrastive decoding (VCD; Leng et al., 2024) contrasts the output for the real image with the output for a distorted one, to suppress answers that the prior alone would give, although its reported gains may come from other factors (Yin et al., 2025). Our counterfactual conditions follow the same idea but use it to *measure* reliance per question instead of changing decoding. VES-RFT (Hou et al., 2026) rewards sensitivity to visual evidence during fine-tuning; our metrics measure that sensitivity without training.
- **Attention to image tokens.** PAI (Liu, Zheng and Chen, 2024) strengthens attention to image tokens at inference time, which suggests that how much the model attends to the image matters; our RQ4 later targets such an intervention at specific layers.
- **Localising and editing the mechanism.** Attention knockout blocks attention edges at a single layer to find where information flows (Geva et al., 2023). Zhang et al. (2025) use related attention interventions to trace how image information reaches the answer in multimodal language models, and Jiang et al. (2025) interpret and edit vision-language representations to mitigate hallucinations. Our RQ2 knockout follows the knockout design for the image-token keys at the answer position.

## 3 Setup

### 3.1 Models

| short name | checkpoint | canvas | precision | hardware |
|---|---|---|---|---|
| qwen | `Qwen/Qwen2.5-VL-3B-Instruct` | `448×448` letterbox (`256` visual tokens) | `fp16`, unquantized | RTX 5070 Ti Laptop GPU |
| internvl | `OpenGVLab/InternVL3-2B-hf` | `448×448` letterbox | `fp16`, unquantized | RTX 5070 Ti Laptop GPU |
| llava | `llava-hf/llava-1.5-7b-hf` | `336×336` letterbox | `fp16`, unquantized | two Kaggle `T4` GPUs (model split across both) |

The checkpoints come from the Qwen2.5-VL (Bai et al., 2025), InternVL3 (Zhu et al., 2025) and LLaVA-1.5 (Liu et al., 2024) releases. All models run through one harness on Hugging Face Transformers. No weights are quantized. Each run records its environment, command, git commit and manifest hash in a `meta.json` file. The Kaggle llava run has no git checkout; its import record names the git commit its code bundle was archived from and stores the SHA-256 of every returned file.

### 3.2 Data: POPE manifests and sampling

POPE (`lmms-lab/POPE`, COCO images) has three splits (adversarial, popular, random) of 3000 questions each; half of the questions in each split have the answer "yes". All samples come from frozen manifests:

- `pope_full_9000`: all 9000 questions. Used for qwen (requirement R1.4).
- `pope_analysis_1500`: 500 balanced questions per split, drawn with seed 0 (330 images, 916 distinct items). Its 500 adversarial questions are exactly the sample of our earlier smoke test (500/500 same set, same order). Used for internvl and llava.

POPE asks the same three "yes" questions about each image in every split; only the "no" questions differ between splits. Questions are therefore keyed by (split, question_id), and an *item_key* (image id plus normalised question) identifies the same question across splits. In `pope_analysis_1500`, the 750 "yes" rows contain only 258 distinct item_keys.

### 3.3 Scoring

- **Prompt.** The user turn is the image (if any) followed by `<question>\nAnswer the question using a single word.` in each model's chat template.
- **Logit scoring.** One forward pass; we read the logits at the first assistant (answer) position. The "yes" logit is the logsumexp over the single-token variants `Yes`, `yes`, ` Yes`; the "no" logit likewise over `No`, `no`, ` No`. p(yes) is the two-way softmax of these two logits, and the predicted answer is the larger one. The *yes-no logit gap* is the "yes" logit minus the "no" logit.
- **Greedy-decoding check (H5).** Logit answers agree with greedy decoding: 20/20 for qwen on the regression check and 69/70 on the last segment of the full qwen run; 70/70 for internvl; 70/70 for llava.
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

qwen and internvl ran on an RTX 5070 Ti Laptop GPU (`12 GB`) in `fp16`; llava ran on two Kaggle `T4` GPUs in `fp16`, with the model split across both. qwen takes 0.119 s per image forward and 0.026 s per text-only forward, with a peak allocation of 7.07 GiB. internvl takes 0.053 s per image forward and 0.023 s per text-only forward. llava, the largest model, takes 0.575 s per image forward and 0.080 s per text-only forward on the `T4` GPUs; these times come from different hardware and are not comparable with the laptop times. On the same machine, the harness reproduces the frozen smoke-test script exactly (maximum absolute p(yes) difference 0.0; answers agree on 40/40, 20 questions × 2 conditions). Against the smoke-test CSV produced on a different GPU, the maximum p(yes) difference is 0.0036 (35/40 within 1e-3), and the answers still agree on 40/40.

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
| llava | `pope_analysis_1500` | adversarial | 500 | 0.830 | 0.814 | 0.899 | 0.744 | 21 |
| llava | `pope_analysis_1500` | popular | 500 | 0.846 | 0.829 | 0.935 | 0.744 | 13 |
| llava | `pope_analysis_1500` | random | 500 | 0.852 | 0.834 | 0.949 | 0.744 | 10 |
| llava | `pope_analysis_1500` | pooled | 1500 | 0.843 [0.814, 0.871] | 0.825 [0.788, 0.859] | 0.927 | 0.744 | 44 |

Recall is identical across splits for each model (0.786 for qwen on 9000 questions, 0.728 on 1500, 0.820 for internvl, 0.744 for llava) because the "yes" questions are the same in every split. Precision falls from random to popular to adversarial as the FP count grows (qwen on the full set: 16, 62 and 112 FP; internvl: 9, 16 and 22; llava: 10, 13 and 21). This is the pattern POPE was designed to expose: co-occurring absent objects are hallucinated most.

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
| llava | F1, random split | `pope_analysis_1500` | 83.41 [79.58, 86.92] | 87.3 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -3.89 | **no** | **no** |
| llava | F1, popular split | `pope_analysis_1500` | 82.85 [78.76, 86.51] | 86.1 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -3.25 | **no** | yes |
| llava | F1, adversarial split | `pope_analysis_1500` | 81.40 [77.28, 85.33] | 84.2 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -2.80 | yes | yes |
| llava | F1, mean of splits | `pope_analysis_1500` | 82.55 [78.87, 85.94] | 85.9 | LLaVA-1.5 paper (arXiv v1), Table 2, and LLaVA `MODEL_ZOO.md` [L15]; restated in the lmms-eval sheet [LMMS] | -3.35 | **no** | yes |
| llava | F1, pooled | `pope_analysis_1500` | 82.54 [78.85, 85.94] | 85.9 | lmms-eval results sheet [LMMS] | -3.36 | **no** | yes |
| llava | F1, pooled | `pope_analysis_1500` | 82.54 [78.85, 85.94] | 85.87 | LMMs-Eval paper, Table 27 [LMMS] | -3.33 | **no** | yes |
| llava | F1, pooled | `pope_analysis_1500` | 82.54 [78.85, 85.94] | 86.1 | OpenCompass [OC] | -3.56 | **no** | **no** |
| llava | accuracy, pooled | `pope_analysis_1500` | 84.27 [81.38, 87.09] | 87.0 | OpenCompass [OC] | -2.73 | yes | yes |

On all 9000 questions, qwen matches the OpenCompass entry closely (F1 85.99 vs 85.9; accuracy 87.19 vs 87.2). On the 1500-question subset, the F1 gap is -3.11 points, just outside the 3-point tolerance; the published value is still inside our CI [78.70, 86.29], so the gap is consistent with sampling error on 500 questions per split. internvl is within 3 points on all comparisons, but the two pooled OpenCompass values (F1 90.1, accuracy 90.3) lie above our CIs.

llava is further from its published numbers. Its F1 is 2.80 to 3.89 points below every published value; only the adversarial-split F1 (-2.80) and the pooled accuracy (-2.73) are within 3 points, and the published value lies outside our CI for the random-split F1 (87.3) and the OpenCompass pooled F1 (86.1). **The gap is in recall, not precision.** Against the OpenCompass entry, llava's pooled precision is 92.7 vs 92.1 but its recall is 74.4 vs 80.9 (percent). The same pattern holds for internvl (precision 92.9 vs 91.9, recall 82.0 vs 88.3) and for qwen on the 1500-question subset (precision 96.0 vs 95.5, recall 72.8 vs 78.0), while qwen on all 9000 questions matches in both (precision 94.9 vs 95.5, recall 78.6 vs 78.0). Our explanation, registered with the comparison: our logit rule, single-word prompt and single canvas give a lower "yes" rate than the published protocols, which parse generated text. For llava, H9 therefore rests on this explained gap, not on a match within 3 points.

The published numbers do not use our protocol (Section 6; details in `external/README.md`): OpenCompass/VLMEvalKit runs qwen at native dynamic resolution with a high pixel floor and internvl with dynamic tiling (up to six tiles plus a thumbnail), while we use one `448×448` canvas; the sources also differ in answer extraction (text parsing vs our logits) and prompt suffix. For llava, the image preprocessing is close to ours (the original code pads to a square at `336`), but the published numbers come from the original checkpoint and code rather than the Hugging Face conversion, use the suffix "Answer the question using a single word or phrase.", and parse generated text; LLaVA's own evaluation script counts any answer without "no" or "not" as "yes". We therefore explain the gaps rather than tune them away.

### 4.2 Reliance by condition, all questions

![Figure 2. Flip rate, KL(original ‖ counterfactual) and yes-no gap shift by counterfactual, all questions, qwen, internvl and llava on pope_analysis_1500, per split and pooled. Error bars: bootstrap CIs (pooled: cluster by item_key).](figures/rq1_reliance_pope_analysis_1500.png)

**Table 3.** Reliance by condition, all questions, pooled over splits: mean flip rate, KL(original ‖ counterfactual) in nats and gap shift in logits. The cluster-bootstrap CIs are in the registry and in Figure 2.

| model (manifest) | metric | `gray` | `blur_low` | `blur_high` | `shuffle4` | `random_image` | `no_image` |
|---|---|---|---|---|---|---|---|
| qwen (`pope_full_9000`) | flip rate | 0.464 | 0.197 | 0.398 | 0.069 | 0.434 | 0.626 |
| qwen (`pope_full_9000`) | KL (nats) | 0.651 | 0.250 | 0.508 | 0.066 | 1.725 | 0.657 |
| qwen (`pope_full_9000`) | gap shift (logits) | -0.29 | 0.39 | 0.15 | -0.04 | -3.47 | 1.02 |
| qwen (`pope_analysis_1500`) | flip rate | 0.449 | 0.186 | 0.392 | 0.068 | 0.405 | 0.665 |
| qwen (`pope_analysis_1500`) | KL (nats) | 0.634 | 0.257 | 0.497 | 0.067 | 1.612 | 0.677 |
| qwen (`pope_analysis_1500`) | gap shift (logits) | -0.04 | 0.49 | 0.40 | 0.01 | -3.23 | 1.28 |
| internvl (`pope_analysis_1500`) | flip rate | 0.441 | 0.150 | 0.387 | 0.085 | 0.458 | 0.559 |
| internvl (`pope_analysis_1500`) | KL (nats) | 2.333 | 0.408 | 0.739 | 0.164 | 3.199 | 0.871 |
| internvl (`pope_analysis_1500`) | gap shift (logits) | -4.16 | -0.78 | 0.15 | 0.53 | -5.73 | 2.32 |
| llava (`pope_analysis_1500`) | flip rate | 0.401 | 0.135 | 0.362 | 0.091 | 0.431 | 0.492 |
| llava (`pope_analysis_1500`) | KL (nats) | 1.529 | 0.156 | 0.794 | 0.078 | 1.206 | 0.446 |
| llava (`pope_analysis_1500`) | gap shift (logits) | -3.55 | -0.54 | -1.83 | 0.07 | -2.36 | 0.62 |

Removing the image (`no_image`) flips the most answers in every model (0.626 for qwen on 9000 questions, 0.559 for internvl, 0.492 for llava), and `shuffle4` flips the fewest (0.069, 0.085, 0.091). `random_image` gives the largest KL for qwen (1.725 nats) and internvl (3.199); for llava, `gray` gives the largest (1.529, vs 1.206 for `random_image`). `gray` pushes the yes-no gap strongly toward "no" in internvl (-4.16 logits) and llava (-3.55), but only slightly in qwen (-0.29 [-0.43, -0.15]). The blurs also differ between models: in qwen, both move the gap slightly toward "yes" (`blur_low` 0.39 [0.31, 0.48], `blur_high` 0.15 [0.02, 0.28]), while in llava both move it toward "no" (-0.54 and -1.83). `no_image` is the only condition that shifts the gap toward "yes" with a CI excluding zero in all three models (qwen 1.02 [0.88, 1.16]; internvl 2.32 [1.80, 2.81]; llava 0.62 [0.39, 0.85]). This is consistent with a text-only prior that favours "yes" (S2); the shift is largest in internvl and smallest in llava. That prior is why FP vs TN comparisons against `no_image` are confounded (Section 4.4). qwen on the 1500-question subset gives values close to its full-set values (for example, `no_image` flip rate 0.665 vs 0.626).

### 4.3 Primary contrast: FP vs TP (R1.3, S2, S3)

**Table 4.** FP minus TP difference of the per-question reliance metric [`95%` CI]; qwen, `pope_full_9000`, pooled over splits (cluster bootstrap by item_key). **n_FP = 190, n_TP = 3537.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | -0.300 [-0.384, -0.213] | -0.901 [-0.963, -0.838] | 3.74 [3.52, 3.99] |
| `blur_low` | 0.257 [0.172, 0.350] | 0.041 [-0.035, 0.129] | 1.23 [0.92, 1.54] |
| `blur_high` | 0.010 [-0.079, 0.097] | -0.440 [-0.492, -0.387] | 3.04 [2.80, 3.29] |
| `shuffle4` | 0.309 [0.231, 0.386] | 0.206 [0.142, 0.278] | 0.19 [-0.10, 0.51] |
| `random_image` | -0.056 [-0.103, -0.015] | -1.889 [-2.099, -1.678] | 4.31 [3.89, 4.75] |
| `no_image` | -0.251 [-0.298, -0.196] | -0.333 [-0.353, -0.314] | 3.44 [3.23, 3.68] |

**Table 5.** Same contrast, internvl, `pope_analysis_1500`, pooled. **n_FP = 47, n_TP = 615.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | 0.0 [0.0, 0.0] (FP 1.0, TP 1.0) | -1.424 [-1.841, -0.949] | 4.40 [3.65, 5.08] |
| `blur_low` | 0.319 [0.153, 0.488] | 0.998 [0.405, 1.663] | -0.15 [-1.26, 0.95] |
| `blur_high` | 0.120 [-0.037, 0.267] | -0.274 [-0.556, 0.044] | 3.39 [2.65, 4.05] |
| `shuffle4` | 0.246 [0.120, 0.383] | 0.652 [0.269, 1.143] | 0.07 [-0.91, 0.93] |
| `random_image` | -0.151 [-0.265, -0.046] | -2.709 [-3.583, -1.829] | 6.52 [4.95, 8.12] |
| `no_image` | 0.010 [-0.057, 0.091] | -0.166 [-0.208, -0.129] | 4.12 [3.51, 4.66] |

**Table 6.** Same contrast, qwen, `pope_analysis_1500` (the same questions as internvl and llava), pooled. **n_FP = 23, n_TP = 546.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | -0.363 [-0.574, -0.151] | -1.009 [-1.125, -0.885] | 3.90 [3.32, 4.44] |
| `blur_low` | 0.270 [0.062, 0.506] | 0.086 [-0.121, 0.344] | 1.45 [0.63, 2.20] |
| `blur_high` | 0.086 [-0.140, 0.299] | -0.450 [-0.569, -0.316] | 2.91 [2.30, 3.43] |
| `shuffle4` | 0.237 [0.063, 0.430] | 0.204 [0.060, 0.344] | 0.48 [-0.33, 1.29] |
| `random_image` | -0.050 [-0.160, 0.042] | -1.952 [-2.398, -1.443] | 4.50 [3.33, 5.89] |
| `no_image` | -0.303 [-0.400, -0.180] | -0.358 [-0.401, -0.312] | 3.53 [2.96, 4.05] |

**Table 7.** Same contrast, llava, `pope_analysis_1500`, pooled. **n_FP = 44, n_TP = 558.**

| condition | flip rate | KL (nats) | gap shift (logits) |
|---|---|---|---|
| `gray` | 0.0 [0.0, 0.0] (FP 1.0, TP 1.0) | -1.460 [-1.681, -1.220] | 2.13 [1.81, 2.43] |
| `blur_low` | 0.338 [0.172, 0.510] | 0.202 [-0.018, 0.451] | -0.04 [-0.70, 0.57] |
| `blur_high` | 0.131 [0.029, 0.225] | -0.653 [-0.979, -0.354] | 1.50 [0.92, 2.11] |
| `shuffle4` | 0.288 [0.141, 0.454] | 0.263 [0.120, 0.442] | -0.14 [-0.72, 0.46] |
| `random_image` | -0.044 [-0.134, 0.029] | -1.182 [-1.478, -0.882] | 2.24 [1.66, 2.82] |
| `no_image` | -0.017 [-0.193, 0.144] | -0.423 [-0.482, -0.362] | 2.08 [1.76, 2.35] |

![Figure 3. FP vs TP difference by counterfactual, qwen on all 9000 questions (n_FP / n_TP in the column headers). Error bars: unpaired bootstrap CIs.](figures/rq1_fp_vs_tp_pope_full_9000.png)

**Finding 1: when the image is removed or replaced, hallucinated "yes" answers move less than correct ones.** For qwen on all 9000 questions, removing the image (`no_image`) gives a KL of 0.077 nats for FP vs 0.410 for TP, and a gap shift of -0.41 logits for FP vs -3.85 for TP. The same holds for `gray` (KL 0.258 vs 1.159) and `random_image` (KL 1.989 vs 3.877); all these differences have CIs that exclude zero (Table 4). internvl, with its 47 FP, shows the same directions: `no_image` KL 0.087 vs 0.253 and gap shift -0.76 vs -4.87 logits; `random_image` KL difference -2.709 [-3.583, -1.829]. llava, with 44 FP, does too: `no_image` KL 0.095 vs 0.518 and gap shift -0.80 vs -2.87 logits; `gray` KL 2.187 vs 3.647; `random_image` KL 1.538 vs 2.720 (Table 7). A hallucinated "yes" is held up much less by the image content than a correct "yes", as expected if the language prior, not the image, carries it.

**Finding 2: under local perturbations, hallucinated answers are more fragile.** `shuffle4` keeps every pixel but breaks the spatial layout, and `blur_low` removes fine detail. Both flip FP answers much more often than TP answers: for qwen, 0.379 vs 0.070 (`shuffle4`) and 0.437 vs 0.180 (`blur_low`); for internvl, 0.277 vs 0.031 (`shuffle4`) and a difference of 0.319 [0.153, 0.488] (`blur_low`); for llava, 0.364 vs 0.075 (`shuffle4`) and 0.591 vs 0.253 (`blur_low`). FP answers are thus weakly anchored to the image (Finding 1) and easy to tip over. **Margin confound.** Both patterns would also follow if FP answers simply start with a smaller yes-no margin than TP answers, that is, nearer `p(yes) = 0.5`: such answers flip after a smaller push and have less distance to lose when the image is removed. We have not yet measured or controlled for the original margin (Sections 6 and 7), so Findings 1 and 2 do not yet separate "less image-dependent" from "less confident".

**Agreement across families on the same questions.** On `pope_analysis_1500`, qwen (Table 6), internvl (Table 5) and llava (Table 7) all agree in sign, with CIs excluding zero in all three, for: KL and gap shift under `gray`, `random_image` and `no_image`; gap shift under `blur_high`; flip rate and KL under `shuffle4`; and flip rate under `blur_low`.

**Per split (Table 8).** The pooled pattern holds within splits. In every split with at least `10` FP, the per-split difference keeps the pooled sign wherever the pooled CI excludes zero; no split reverses a pooled effect. Some cells lose significance in a single split (for example qwen on the 1500 subset, adversarial split: `shuffle4` and `blur_low` flips). Some pooled nulls become significant in one or two splits; we name these below but do not interpret them. Splits with fewer than `10` FP are named and not interpreted: qwen popular (6 FP) and random (1 FP) on the 1500 subset, and internvl random (9 FP). llava's smallest split, random, has 10 FP.

**Table 8.** FP minus TP per split [`95%` CI], iid bootstrap within the split, for four selected condition-metric cells; every cell is in the registry and in Figures 3 and 4.

| model (manifest) | split | n_FP / n_TP | `no_image` KL | `random_image` KL | `shuffle4` flip | `blur_low` flip |
|---|---|---|---|---|---|---|
| qwen (`pope_full_9000`) | adversarial | 112 / 1179 | -0.322 [-0.345, -0.296] | -1.794 [-2.069, -1.539] | 0.238 [0.160, 0.325] | 0.230 [0.136, 0.323] |
| qwen (`pope_full_9000`) | popular | 62 / 1179 | -0.346 [-0.368, -0.323] | -1.974 [-2.303, -1.626] | 0.340 [0.217, 0.458] | 0.304 [0.178, 0.435] |
| qwen (`pope_full_9000`) | random | 16 / 1179 | -0.362 [-0.385, -0.340] | -2.096 [-2.578, -1.634] | 0.679 [0.446, 0.869] | 0.258 [0.015, 0.504] |
| qwen (`pope_analysis_1500`) | adversarial | 16 / 182 | -0.356 [-0.407, -0.312] | -1.876 [-2.412, -1.390] | 0.179 [-0.025, 0.407] | 0.210 [-0.023, 0.471] |
| qwen (`pope_analysis_1500`) | popular | 6 / 182 | not interpreted (n_FP < `10`) | | | |
| qwen (`pope_analysis_1500`) | random | 1 / 182 | not interpreted (n_FP < `10`) | | | |
| internvl | adversarial | 22 / 205 | -0.162 [-0.212, -0.111] | -1.640 [-3.041, -0.308] | 0.208 [0.062, 0.385] | 0.220 [0.009, 0.438] |
| internvl | popular | 16 / 205 | -0.168 [-0.216, -0.124] | -3.814 [-5.274, -2.353] | 0.221 [0.033, 0.418] | 0.391 [0.150, 0.631] |
| internvl | random | 9 / 205 | not interpreted (n_FP < `10`) | | | |
| llava | adversarial | 21 / 186 | -0.428 [-0.488, -0.364] | -0.724 [-1.165, -0.260] | 0.263 [0.067, 0.480] | 0.319 [0.101, 0.531] |
| llava | popular | 13 / 186 | -0.401 [-0.493, -0.296] | -1.883 [-2.332, -1.402] | 0.299 [0.052, 0.556] | 0.363 [0.116, 0.615] |
| llava | random | 10 / 186 | -0.445 [-0.514, -0.365] | -1.225 [-1.691, -0.778] | 0.330 [0.041, 0.636] | 0.347 [0.026, 0.653] |

**Null and divergent results (I5).**
- qwen, all 9000 questions: the `blur_high` flip difference (0.010 [-0.079, 0.097]), the `blur_low` KL difference (0.041 [-0.035, 0.129]) and the `shuffle4` gap-shift difference (0.19 [-0.10, 0.51]) are null.
- internvl: under `gray`, every "yes" answer, correct or hallucinated, flips to "no" (FP 1.0, TP 1.0), so the flip contrast is exactly 0.0. `no_image` flips FP and TP answers at similar rates (difference 0.010 [-0.057, 0.091]). The `blur_high` flip and KL differences and the `blur_low` and `shuffle4` gap-shift differences all have CIs that include zero.
- llava: as in internvl, `gray` flips every "yes" answer (FP 1.0, TP 1.0), so the flip contrast is exactly 0.0. The `no_image` flip difference (-0.017 [-0.193, 0.144]), the `random_image` flip difference (-0.044 [-0.134, 0.029]), the `blur_low` KL difference (0.202 [-0.018, 0.451]) and the `blur_low` and `shuffle4` gap-shift differences are null.
- The models diverge on `blur_low` KL (higher for FP in internvl, 0.998 [0.405, 1.663]; null in qwen and llava), on the `no_image` flip contrast (negative in qwen, -0.251 [-0.298, -0.196] on 9000 questions; null in internvl and llava) and on the `blur_high` flip contrast (positive in llava, 0.131 [0.029, 0.225]; null in qwen and internvl).
- qwen on the 1500 subset (n_FP = 23) has the same sign in every cell as on the full 9000 questions; one cell loses significance: the `random_image` flip difference (-0.050 [-0.160, 0.042]).
- **Contradiction across splits.** llava's `random_image` flip difference changes sign between splits: 0.043 [0.016, 0.075] in the adversarial and the random split, where every FP answer flips, but -0.254 [-0.512, -0.018] in the popular split; pooled, it is null. internvl's `no_image` flip difference is null pooled but negative in the popular split (-0.054 [-0.088, -0.024]). We do not interpret these single-split effects.
- Splits with fewer than 10 FP (qwen popular, 6, and random, 1, on 1500 questions; internvl random, 9) are drawn hollow in Figure 4 and not interpreted.

![Figure 4. FP vs TP difference by counterfactual, qwen, internvl and llava on pope_analysis_1500 (n_FP / n_TP in the column headers). Hollow markers: fewer than 10 questions in a group.](figures/rq1_fp_vs_tp_pope_analysis_1500.png)

### 4.4 Secondary contrasts: FP vs TN (with the S2 caveat) and correct vs incorrect

**S2 caveat.** FP vs TN is confounded by construction. The text-only prior says "yes" on most questions, so the KL against `no_image` is low for any "yes" answer; FP answers said "yes" and TN answers said "no", so the two groups differ in the predicted answer itself. A difference between FP and TN can therefore arise from the answer rather than from hallucination. FP vs TP (same predicted answer) is the primary contrast; FP vs TN is reported only as a secondary result and should not be read as evidence about hallucination on its own.

![Figure 5. Secondary contrast FP vs TN by counterfactual, qwen on all 9000 questions. Confounded by the predicted answer (S2).](figures/rq1_fp_vs_tn_pope_full_9000.png)

Group sizes: qwen n_FP = 190, n_TN = 4310 (9000 questions) and n_FP = 23, n_TN = 727 (1500); internvl n_FP = 47, n_TN = 703; llava n_FP = 44, n_TN = 706. Correct vs incorrect: qwen 7847 vs 1153 (9000 questions) and 1273 vs 227 (1500); internvl 1318 vs 182; llava 1264 vs 236.

**Table 9.** FP minus TN, pooled over splits (cluster bootstrap by item_key) [`95%` CI]. Secondary contrast, confounded by the predicted answer (S2). Gap-shift differences are in the registry.

| condition | metric | qwen (`pope_full_9000`) | internvl | llava |
|---|---|---|---|---|
| `gray` | flip rate | 0.387 [0.300, 0.476] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| `gray` | KL (nats) | -0.100 [-0.150, -0.044] | 3.740 [3.343, 4.180] | 2.070 [1.899, 2.281] |
| `blur_low` | flip rate | 0.292 [0.209, 0.381] | 0.509 [0.351, 0.669] | 0.561 [0.404, 0.727] |
| `blur_low` | KL (nats) | 0.075 [0.001, 0.154] | 1.520 [0.924, 2.145] | 0.444 [0.238, 0.679] |
| `blur_high` | flip rate | 0.330 [0.247, 0.416] | 0.591 [0.451, 0.728] | 0.895 [0.806, 0.960] |
| `blur_high` | KL (nats) | -0.168 [-0.210, -0.119] | 0.589 [0.370, 0.871] | 1.028 [0.750, 1.304] |
| `shuffle4` | flip rate | 0.349 [0.272, 0.428] | 0.211 [0.086, 0.347] | 0.327 [0.185, 0.484] |
| `shuffle4` | KL (nats) | 0.241 [0.178, 0.310] | 0.572 [0.200, 1.063] | 0.305 [0.164, 0.480] |
| `random_image` | flip rate | 0.839 [0.789, 0.878] | 0.696 [0.583, 0.800] | 0.830 [0.742, 0.906] |
| `random_image` | KL (nats) | 1.754 [1.564, 1.948] | 3.739 [2.912, 4.517] | 1.322 [1.056, 1.612] |
| `no_image` | flip rate | -0.797 [-0.840, -0.748] | -0.892 [-0.950, -0.814] | 0.096 [-0.072, 0.243] |
| `no_image` | KL (nats) | -0.833 [-0.852, -0.813] | -1.341 [-1.385, -1.297] | -0.369 [-0.409, -0.324] |

**FP vs TN, read with the S2 caveat.** Without the image, TN answers flip to "yes" far more often than FP answers flip to "no" in qwen (TN 0.860 vs FP 0.063) and internvl (0.956 vs 0.064). The text-only prior says "yes": it turns correct "no" answers into "yes" and leaves "yes" answers in place. This is the confound itself, not evidence about hallucination. The premise holds less for llava. Without the image, llava flips about half of its "yes" answers (FP 0.523, TP 0.539) and 0.426 of its TN answers, so its FP vs TN flip difference is null (0.096 [-0.072, 0.243]), while its KL difference stays negative (-0.369 [-0.409, -0.324]). Under every image counterfactual, FP answers flip more often than TN answers in all three models (all CIs exclude zero). The KL differences point the same way except in qwen under `gray` and `blur_high`, where FP answers flip more often but move less in KL than TN answers (-0.100 [-0.150, -0.044] and -0.168 [-0.210, -0.119]). The two metrics disagree there, and we report both.

**Table 10.** Correct minus incorrect, pooled over splits (cluster bootstrap by item_key) [`95%` CI]. Incorrect = FP + FN, so this contrast is not specific to hallucination. Gap-shift differences are in the registry.

| condition | metric | qwen (`pope_full_9000`) | internvl | llava |
|---|---|---|---|---|
| `gray` | flip rate | 0.215 [0.175, 0.257] | 0.208 [0.108, 0.294] | 0.255 [0.180, 0.329] |
| `gray` | KL (nats) | 0.532 [0.503, 0.558] | 1.257 [0.832, 1.627] | 0.929 [0.711, 1.144] |
| `blur_low` | flip rate | -0.284 [-0.331, -0.234] | -0.142 [-0.246, -0.049] | -0.046 [-0.120, 0.024] |
| `blur_low` | KL (nats) | -0.079 [-0.119, -0.041] | -0.373 [-0.683, -0.111] | -0.029 [-0.102, 0.040] |
| `blur_high` | flip rate | 0.004 [-0.047, 0.052] | -0.116 [-0.233, 0.010] | 0.078 [-0.019, 0.171] |
| `blur_high` | KL (nats) | 0.278 [0.250, 0.308] | 0.128 [-0.048, 0.297] | 0.402 [0.263, 0.546] |
| `shuffle4` | flip rate | -0.164 [-0.197, -0.133] | -0.291 [-0.383, -0.204] | -0.239 [-0.323, -0.153] |
| `shuffle4` | KL (nats) | -0.088 [-0.112, -0.065] | -0.572 [-0.797, -0.374] | -0.126 [-0.180, -0.075] |
| `random_image` | flip rate | 0.283 [0.252, 0.314] | 0.234 [0.147, 0.316] | 0.219 [0.145, 0.289] |
| `random_image` | KL (nats) | 1.182 [1.082, 1.273] | 1.738 [1.195, 2.223] | 0.732 [0.568, 0.894] |
| `no_image` | flip rate | -0.099 [-0.141, -0.056] | -0.201 [-0.290, -0.107] | -0.100 [-0.199, 0.014] |
| `no_image` | KL (nats) | 0.213 [0.175, 0.250] | 0.075 [-0.065, 0.223] | 0.270 [0.220, 0.321] |

**Correct vs incorrect.** In all three models, correct answers move more than incorrect ones when the image content is replaced (`gray`, `random_image`: flip and KL differences positive, CIs exclude zero) and less under `shuffle4` (both negative). The `blur_high` flip difference is null in all three models. The models diverge on `blur_low`, where incorrect answers flip more often in qwen and internvl but not in llava (null), and on `no_image`: the flip difference is negative in qwen and internvl and null in llava (-0.100 [-0.199, 0.014]), and the KL difference is positive in qwen and llava and null in internvl (0.075 [-0.065, 0.223]).

**Robustness of the secondary contrasts.** qwen on the 1500 subset has the same sign as on all 9000 questions in every FP vs TN and correct vs incorrect cell where both CIs exclude zero; a few cells lose significance on the smaller set (for example the `blur_low` KL difference in both contrasts). Per split (at least `10` FP for FP vs TN), no FP vs TN or correct vs incorrect difference reverses a pooled difference whose CI excludes zero.

### 4.5 Resolution check: native resolution vs the 448 canvas (R1.5, S4)

All analyses use the `448×448` letterbox canvas. To check that the canvas does not cost recall, we re-ran qwen at native resolution on 300 questions (the first 100 per split of `pope_analysis_1500`).

| measure | native | `448×448` canvas | native minus canvas [CI] | n |
|---|---|---|---|---|
| recall | 0.75 | 0.705 | 0.045 [-0.045, 0.137] | 132 "yes" questions (45 item_keys) |
| accuracy | 0.883 | 0.857 | 0.027 [-0.012, 0.068] | 300 |

**This is a null result.** Native resolution scores slightly higher, but both CIs include zero, and the exact McNemar test on the "yes" questions gives p = 0.146 (discordant pairs b = 3, c = 9). At this sample size we cannot rule out a recall loss of up to 0.137 from the canvas. We keep the canvas as planned and note the limited power in Section 6.

## 5 RQ2: where the image stops mattering

**Question set.** RQ2 runs on `pope_rq2_300`, one question set shared by all models (R2.4): the union of every model's FP on `pope_analysis_1500` (at most 100), filled with TP and TN questions that every model answers correctly. It was frozen after llava's RQ1 run (R7), so that llava's FP are included.

**Table 11.** Composition of `pope_rq2_300`. Outcomes are each model's RQ1 outcomes (`original` condition) on these questions.

| part | composition |
|---|---|
| questions | 300: 115 with ground truth "yes", 185 with ground truth "no" |
| distinct item_keys / images | 264 / 187 |
| FP union (FP for at least one model) | 70: FP for one model 38, for two models 20, for all three 12 |
| fill (correct for every model) | 230: 115 TP, 115 TN |
| qwen outcomes | TP 115, FP 23, TN 162, FN 0 |
| internvl outcomes | TP 115, FP 47, TN 138, FN 0 |
| llava outcomes | TP 115, FP 44, TN 141, FN 0 |
| by split | adversarial 112 (39 "yes", 35 FP union); popular 98 (38, 21); random 90 (38, 14) |

The set holds every FP of every model on `pope_analysis_1500` (23, 47 and 44). Every ground-truth "yes" question is a fill question, so each model has 115 TP and no FN here; FN are not studied in RQ2. Answers near the decision boundary can change between the RQ1 and RQ2 runs, so RQ2 splits by each model's own outcome on its RQ2 run (R2.4, below).

**Attention mass (R2.1).** The language model runs with eager attention, never in `bf16`: `fp16` on CUDA for qwen and llava, `fp32` for internvl, whose `fp16` finiteness probe gave NaN/inf logits under eager attention. The vision tower is not modified. At every decoder layer, a hook reads the attention weights of the answer query row, averages them over heads and sums them over the image-token key positions. This gives the share of the answer position's attention that goes to the image at that layer.

**Knockout (R2.2).** At a single layer ℓ, for all heads, the answer position (and any later position) is blocked from attending to the image-token keys; every other layer is unchanged. We record Δ log p(gt) = log p(gt answer | image keys masked at ℓ) − log p(gt answer | unmasked) on the two-way yes/no softmax, and the drop at ℓ is the negated mean Δ. This is repeated for every layer.

**Image-access band (R2.3).** The band is the set of layers whose drop has a CI that excludes zero and whose mean drop is at least `10%` of the maximum drop over layers. Bands are reported as contiguous runs in relative depth (layer ℓ of L covers `[ℓ/L, (ℓ+1)/L)`), so that models with different depths can be compared. The band is consistent if the bands of at least two model families overlap in relative depth.

**Correct vs hallucinated (R2.4).** Every RQ2 output is split by the model's own outcome on this run: FP vs TP (primary) and correct vs incorrect, with cluster-bootstrap CIs by item_key.

**How to read the two measurements (R2.5).** Attention maps are descriptive: they show where the answer position looks, not what the model uses. The knockout carries the causal claim: a layer belongs to the image-access band only if blocking the image keys there measurably lowers the probability of the correct answer.

**Expectation (not a result).** Since RQ1 shows that FP answers depend less on the image, we expect smaller knockout drops for FP than for TP inside the band, if the RQ1 effect is present at the layer level.

### 5.1 Runs

qwen (R8) produced 11,100 rows, internvl (R9) 8,700 rows and llava (R10) 9,900 rows: for each of the 300 questions, one unmasked forward and one knockout forward per layer (36 layers for qwen, 28 for internvl, 32 for llava), with eager attention, `fp16` for qwen and llava and `fp32` for internvl. The eager unmasked p(yes) differs from the RQ1 run (`sdpa` attention) by at most 0.0047 for qwen and 0.0097 for internvl over the 300 questions. The llava run did not include this comparison; computed afterwards from llava's RQ1 rows, its eager unmasked p(yes) differs from RQ1 by at most 0.0039 over the 300 questions, with no question over 0.01 and 0 answer changes. One forward takes 0.144 s unmasked and 0.132 s with knockout for qwen (4.90 s per question), and 0.227 s and 0.219 s for internvl (6.36 s per question), on the RTX 5070 Ti Laptop GPU. llava ran on two Kaggle `T4` GPUs (model split across both): 0.597 s unmasked and 0.598 s with knockout, 19.7 s per question; these times are not comparable with the laptop times. Groups come from each model's own eager unmasked prediction: qwen TP 115, FP 24, TN 161, FN 0 (accuracy 0.92); internvl TP 115, FP 47, TN 138, FN 0 (accuracy 0.843); llava TP 115, FP 44, TN 141, FN 0 (accuracy 0.853). One qwen question in the popular split was a TN in RQ1 (`sdpa`) and is an FP under eager attention, so qwen has 24 FP here against 23 in Table 11; the internvl and llava groups equal their RQ1 outcomes in Table 11.

### 5.2 Image-access band per model (R2.3)

**Table 12.** All-question knockout drop (nats; drop = -mean Δ log p(gt)) and the R2.3 band, `pope_rq2_300`, n = 300 per model. CIs: cluster bootstrap by item_key.

| model | layers | n_FP / n_TP / n_TN | band: layers (relative depth) | max drop [CI] (layer) | threshold (`10%` of max) | most negative drop [CI] (layer) | layers with CI excluding 0 |
|---|---|---|---|---|---|---|---|
| qwen | 36 | 24 / 115 / 161 | 8 (0.222-0.250), 12 (0.333-0.361), 14 (0.389-0.417), 17 (0.472-0.500), 20-21 (0.556-0.611), 26 (0.722-0.750); 7 of 36 layers | 0.0113 [0.0065, 0.0173] (8) | 0.0011 | -0.0053 [-0.0074, -0.0034] (19) | 20 (11 of them negative) |
| internvl | 28 | 47 / 115 / 138 | 1-4 (0.036-0.179), 11 (0.393-0.429), 17 (0.607-0.643), 19 (0.679-0.714); 7 of 28 layers | 0.0040 [0.0025, 0.0057] (11) | 0.0004 | -0.0672 [-0.0896, -0.0465] (16) | 18 (11 of them negative) |
| llava | 32 | 44 / 115 / 141 | 2 (0.062-0.094), 13 (0.406-0.438), 15 (0.469-0.500), 25 (0.781-0.812), 27 (0.844-0.875), 29-30 (0.906-0.969); 7 of 32 layers | 0.0043 [0.0020, 0.0067] (13) | 0.0004 | -0.0272 [-0.0401, -0.0144] (14) | 19 (11 of them negative) |

**The drops are tiny.** Blocking the image keys at any single layer lowers the mean log p(gt) by at most 0.0113 nats in qwen (layer 8), 0.0040 nats in internvl (layer 11) and 0.0043 nats in llava (layer 13); on average, blocking one layer barely changes the answer. More layers have a CI excluding zero with a *negative* drop (masking raises log p(gt)) than with a positive one in all three models, and in internvl and llava the most negative drop (-0.0672 at internvl layer 16, -0.0272 at llava layer 14) is larger in magnitude than the largest positive one. The R2.3 rule counts only positive drops, so these negative layers, including the largest effect in internvl and in llava, are outside the band by construction. In llava the two sit side by side: layer 13 holds its largest positive drop and layer 14, directly after it, its most negative one.

![Figure 6. Knockout drop per layer, all questions, qwen (n = 300; n_FP = 24, n_TP = 115), internvl (n = 300; n_FP = 47, n_TP = 115) and llava (n = 300; n_FP = 44, n_TP = 115) on pope_rq2_300. Shaded: 95% cluster-bootstrap CIs. Tinted columns: the R2.3 image-access band; dashed line: the 10%-of-max threshold.](figures/rq2_knockout.png)

### 5.3 Cross-family consistency (R2.3)

By the R2.3 rule, the bands of the three families are **consistent** (registry row "RQ2 cross-family consistency of the image-access band (R2.3), models qwen,internvl,llava", from `results/rq2_cross_model.json`). All three bands overlap in only one slice of relative depth, 0.406-0.417, where qwen layer 14 (0.389-0.417), internvl layer 11 (0.393-0.429) and llava layer 13 (0.406-0.438) meet. Elsewhere only pairs overlap: internvl and llava at 0.062-0.094 (llava layer 2, inside internvl's early run of layers 1-4), qwen and internvl at 0.393-0.406 and 0.607-0.611, internvl and llava at 0.417-0.429, and qwen and llava at 0.472-0.500 (qwen layer 17, llava layer 15).

**This is a weak, rule-based statement.** The overlaps are thin: each spans a few hundredths of relative depth or less, and the qwen-internvl region at 0.607-0.611 is the sliver where qwen layer 21 (0.583-0.611) meets internvl layer 17 (0.607-0.643). They rest on all-question drops of a few thousandths of a nat: at the three-way overlap, 0.0061 (qwen), 0.0040 (internvl) and 0.0043 (llava); at the pairwise ones, as little as 0.0005 (llava layer 2), 0.0017 (llava layer 15) and 0.0018 (qwen layer 17). Large parts of each band have no counterpart in the other models: qwen's largest drop (layer 8, 0.222-0.250) and llava's late band layers (25, 27 and 29-30, between 0.781 and 0.969). We read "consistent" as a formal pass of the rule, not as evidence of a shared image-access stage across families.

![Figure 7. Knockout drop on relative depth l/L for qwen, internvl and llava, with each model's band and the regions where the bands of at least two families overlap (verdict: consistent, three families).](figures/rq2_cross_family.png)

### 5.4 FP vs TP (primary contrast, R2.4)

**Table 13.** Knockout drop (nats) for FP and TP, and FP minus TP with an unpaired cluster-bootstrap CI, at the layers named in the text. **qwen: n_FP = 24, n_TP = 115; internvl: n_FP = 47, n_TP = 115; llava: n_FP = 44, n_TP = 115.** Every layer is in the registry and in Figure 8.

| model | layer (relative depth) | FP drop [CI] | TP drop [CI] | FP minus TP [CI] |
|---|---|---|---|---|
| qwen | 8 (0.222-0.250) | 0.088 [0.041, 0.133] | -0.0031 [-0.0052, -0.0015] | 0.091 [0.045, 0.136] |
| qwen | 12 (0.333-0.361) | 0.059 [0.032, 0.092] | -0.0024 [-0.0046, -0.0008] | 0.062 [0.034, 0.094] |
| qwen | 14 (0.389-0.417) | 0.054 [0.031, 0.078] | -0.0018 [-0.0036, -0.0006] | 0.056 [0.032, 0.081] |
| qwen | 19 (0.528-0.556) | -0.050 [-0.061, -0.038] | 0.0022 [0.0011, 0.0037] | -0.052 [-0.064, -0.040] |
| qwen | 24 (0.667-0.694) | -0.042 [-0.066, -0.023] | 0.0039 [0.0020, 0.0062] | -0.046 [-0.069, -0.027] |
| qwen | 25 (0.694-0.722) | -0.076 [-0.097, -0.059] | 0.0043 [0.0028, 0.0060] | -0.081 [-0.102, -0.063] |
| qwen | 26 (0.722-0.750) | 0.061 [0.034, 0.087] | -0.0056 [-0.0079, -0.0035] | 0.066 [0.040, 0.094] |
| qwen | 27 (0.750-0.778) | -0.036 [-0.058, -0.013] | 0.0041 [0.0017, 0.0074] | -0.040 [-0.062, -0.016] |
| internvl | 1 (0.036-0.071) | 0.009 [0.003, 0.014] | -0.0001 [-0.0002, 0.0000] | 0.009 [0.004, 0.014] |
| internvl | 11 (0.393-0.429) | 0.025 [0.017, 0.033] | -0.0006 [-0.0011, -0.0002] | 0.025 [0.018, 0.034] |
| internvl | 16 (0.571-0.607) | -0.414 [-0.504, -0.330] | 0.0048 [0.0027, 0.0069] | -0.419 [-0.510, -0.335] |
| internvl | 18 (0.643-0.679) | -0.075 [-0.099, -0.052] | 0.0008 [0.0003, 0.0015] | -0.075 [-0.100, -0.053] |
| internvl | 20 (0.714-0.750) | -0.156 [-0.190, -0.128] | 0.0008 [0.0003, 0.0015] | -0.157 [-0.190, -0.128] |
| internvl | 21 (0.750-0.786) | -0.119 [-0.159, -0.084] | 0.0007 [0.0002, 0.0012] | -0.119 [-0.160, -0.085] |
| llava | 0 (0.000-0.031) | -0.028 [-0.040, -0.017] | 0.0061 [0.0047, 0.0077] | -0.034 [-0.047, -0.024] |
| llava | 11 (0.344-0.375) | -0.037 [-0.055, -0.024] | 0.0065 [0.0046, 0.0088] | -0.043 [-0.062, -0.031] |
| llava | 13 (0.406-0.438) | 0.030 [0.020, 0.042] | -0.0046 [-0.0063, -0.0030] | 0.035 [0.025, 0.047] |
| llava | 14 (0.438-0.469) | -0.209 [-0.251, -0.168] | 0.0348 [0.0229, 0.0505] | -0.244 [-0.289, -0.202] |
| llava | 17 (0.531-0.562) | -0.030 [-0.035, -0.026] | 0.0053 [0.0039, 0.0070] | -0.036 [-0.041, -0.031] |
| llava | 30 (0.938-0.969) | 0.008 [0.006, 0.011] | -0.0015 [-0.0020, -0.0011] | 0.010 [0.008, 0.012] |
| llava | 31 (0.969-1.000) | 0.019 [0.013, 0.029] | -0.0044 [-0.0051, -0.0036] | 0.024 [0.017, 0.033] |

**Finding 3: for hallucinated answers, the knockout effect is much larger and changes sign with depth.** FP drops are several times the all-question drops (qwen layer 8: 0.088 vs 0.0113; Table 12). At some layers they are positive: masking the image keys lowers log p("no") for FP, so image access there supports the correct "no" (qwen layers 8, 12, 14 and 26; internvl layers 1 and 11; llava layers 13 and 31, with 0.030 [0.020, 0.042] at layer 13 and 0.019 [0.013, 0.029] at layer 31, and smaller positive drops at its late band layers). At others they are strongly negative: masking *raises* log p("no"), so image access there pushes toward the hallucinated "yes" (qwen layers 19, 24, 25 and 27; internvl layers 16, 18, 20 and 21, with -0.414 [-0.504, -0.330] at layer 16; llava layers 0, 11, 14 and 17, with -0.209 [-0.251, -0.168] at layer 14). In internvl, the large negative drops sit at layers 16, 18, 20 and 21 (relative depth 0.571-0.786), interleaved with the small positive band layers 17 and 19; in qwen, positive and negative layers alternate from layer 8 to 27 (layer 26, positive, lies between layers 25 and 27, both negative); in llava, the most negative layer (14) directly follows the positive band layer 13. So the sign does not switch once at a fixed depth, and the most negative FP layer sits at a different relative depth in each model: 0.438-0.469 in llava (layer 14), 0.571-0.607 in internvl (layer 16) and 0.694-0.722 in qwen (layer 25). Every FP minus TP difference in Table 13 has a CI excluding zero; at other layers the difference is null (for example qwen layers 15, 16 and 23, internvl layers 0, 15, 22 and 23, and llava band layers 2 and 15; Figure 8).

**The same layers move every answer the same way.** Δ log p(gt) is signed by the ground truth, so a shift toward "yes" lowers it for "no"-truth questions (FP, TN) and raises it for TP. At every layer in Table 13, the TP drop has the opposite sign of the FP drop, with a CI excluding zero (except internvl layer 1). In qwen and internvl, the TN drop has the sign of the FP drop (CI excluding zero except at qwen layer 25): for example TN 0.0101 [0.0066, 0.0146] at qwen layer 8 (n_TN = 161), -0.0062 [-0.0098, -0.0036] at qwen layer 27 and -0.0091 [-0.0144, -0.0047] at internvl layer 16 (n_TN = 138). In llava (n_TN = 141), the TN drop has the sign of the FP drop, with a CI excluding zero, at layers 13, 14, 17 and 30 (for example -0.0210 [-0.0290, -0.0143] at layer 14), and is null at layers 0 and 11. So a knocked-out layer mostly shifts correct and hallucinated answers in the same yes/no direction; what sets FP apart is the size of the shift. **One exception (I5):** at llava's last layer, 31, the TN drop is negative (-0.0033 [-0.0039, -0.0026]) while the FP drop is positive. There, masking raises log p(gt) for TP and TN and lowers it for FP, so it moves every answer toward the model's own prediction rather than toward one answer. The all-question band is driven by the "no"-truth questions: at qwen's band layers 8, 12, 14, 17 and 26, and at llava's band layers 13, 25, 27, 29 and 30, masking slightly *raises* log p(gt) for TP. The expectation stated before the runs (smaller FP drops than TP drops inside the band) is not borne out in any of the three models.

**Margin confound.** As in RQ1 (Section 4.3), FP and TP differ in their starting margin. TP answers on this set are confident, with p(gt) close to `1`, where log p(gt) saturates and barely moves; FP answers lie nearer `0.5`, where any perturbation moves log p(gt) more, in either direction. The margin can explain why FP shifts are larger; it does not explain why their sign depends on the layer. The per-group margin is not yet a registered output (Section 7). Because no model has an FN here, incorrect = FP, and the secondary correct vs incorrect contrast mirrors FP vs TP with the opposite sign (for example internvl layer 16: 0.411 [0.329, 0.494], n_correct = 253, n_incorrect = 47; llava layer 14: 0.213 [0.171, 0.256], n_correct = 256, n_incorrect = 44).

![Figure 8. Knockout drop per layer for FP (model colour) and TP (grey), left, and FP minus TP with unpaired bootstrap 95% CIs, right; qwen (n_FP = 24, n_TP = 115), internvl (n_FP = 47, n_TP = 115) and llava (n_FP = 44, n_TP = 115). Tinted columns: the all-question band. Read with the margin confound (Section 5.4).](figures/rq2_knockout_fp_vs_tp.png)

### 5.5 Attention mass (descriptive only, R2.5)

Attention mass is descriptive: it shows where the answer position looks, not what the answer uses (R2.5). The share of the answer position's attention on the image tokens peaks at qwen layer 27 (0.257, all questions) and internvl layer 16 (0.328). FP vs TP differences are small: the largest are 0.029 [0.016, 0.042] at qwen layer 27 and -0.029 [-0.037, -0.020] at qwen layer 35, and 0.044 [0.027, 0.061] at internvl layer 20. At internvl layer 16, where both the attention mass and the FP knockout effect are largest, FP and TP attention do not differ (0.011 [-0.011, 0.032]). In llava, the share is highest at the first two layers (0.682 at layer 0 and 0.386 at layer 1, all questions), with a later peak at layer 14 (0.195). Unlike internvl, llava's FP answers attend more to the image than its TP answers at the layer of its largest FP knockout effect: at layer 14, 0.246 vs 0.199, a difference of 0.047 [0.024, 0.069] (n_FP = 44, n_TP = 115), the largest FP vs TP attention difference in llava. As attention is descriptive, this shows only that hallucinated answers look more at the image there, not that they use it. Across the three models, attention mass differs by a few hundredths at most between hallucinated and correct answers; the knockout differs much more, in the margin-confounded way described in Section 5.4.

![Figure 9. Attention mass from the answer position to the image tokens per layer (mean over heads, eager attention) for FP and TP, left, and FP minus TP, right; qwen (n_FP = 24, n_TP = 115), internvl (n_FP = 47, n_TP = 115) and llava (n_FP = 44, n_TP = 115). Descriptive only (R2.5).](figures/rq2_attention_fp_vs_tp.png)

### 5.6 Caveats

- The knockout is single-layer and blocks the image keys only for the answer position (and later positions). Other text positions still read the image at that layer and can pass it on, so a small single-layer drop does not show that a layer ignores the image.
- `pope_rq2_300` is enriched for FP and has no FN, so the "all questions" statistics, including the band, are not POPE-representative.
- RQ2 groups come from the eager unmasked prediction (qwen: 24 FP vs 23 in the manifest; internvl and llava: as in the manifest).
- internvl ran in `fp32` (its eager `fp16` probe gave NaN/inf logits); qwen and llava ran in `fp16`.
- **`fp16` logit resolution (llava).** In llava, 30.5% of the 9,600 knockout rows have a Δ log p(gt) of exactly zero, against 2.5% of 10,800 for qwen (`fp16`) and 0.0 of 8,400 for internvl (`fp32`). Many of llava's per-question knockout effects are smaller than the `fp16` logit step and are recorded as exactly zero. llava's small per-layer effects, and therefore its all-question drops of a few thousandths of a nat and its band, are partly invisible to this measurement.

## 6 Limitations

- **Shared "yes" items across splits.** POPE reuses each image's "yes" questions in all three splits: the 750 "yes" rows of `pope_analysis_1500` contain only 258 distinct item_keys. The splits are not independent replications, and recall is identical across splits by construction. Pooled statistics use a cluster bootstrap by item_key, but per-split results should not be counted as separate evidence.
- **Small FP counts per split (S3).** On `pope_analysis_1500`, qwen has 16, 6 and 1 FP (adversarial, popular, random; 23 pooled), internvl 22, 16 and 9 (47 pooled) and llava 21, 13 and 10 (44 pooled). Per-split contrasts with fewer than 10 FP are not interpretable. qwen was run on all 9000 questions for this reason (190 FP: 112, 62 and 16 per split). FP-level conclusions for internvl and llava rest on pooled counts.
- **`fp16` differences across GPUs.** Our harness reproduces the smoke test exactly on the same machine, but on a different GPU p(yes) differs by up to 0.0036 (35/40 within 1e-3), with all answers unchanged (40/40). llava ran on two Kaggle `T4` GPUs, so small numerical differences from a local run are expected; they should not change answers except near the decision boundary.
- **Protocol gaps vs published numbers.** Our protocol differs from the published evaluations in resolution (a single `448×448` canvas vs native resolution for qwen or dynamic tiling for internvl), answer extraction (logits vs parsing generated text), prompt suffix, sample (500 questions per split) and, for llava, checkpoint (the Hugging Face conversion of the original checkpoint). qwen F1 on the subset misses the 3-point tolerance (-3.11 points), two internvl comparisons have the published value outside our CI, and llava's F1 misses the tolerance in most comparisons (gaps from -2.80 to -3.89 points), with the gap in recall rather than precision. We explain these gaps (Section 4.1) rather than claim exact replication.
- **Margin confound in FP vs TP.** FP answers may start with a smaller yes-no margin than TP answers, that is, nearer `p(yes) = 0.5`, where a small push flips the answer. That alone could produce lower KL under removal and higher flip rates under perturbation. We have not yet measured, matched or controlled for the original margin.
- **Margin confound in the RQ2 FP vs TP contrast.** The same confound applies to the knockout: TP answers sit close to p(gt) = `1`, where log p(gt) saturates, and FP answers nearer `0.5`. It can explain why FP knockout effects are larger, not why their sign depends on the layer (Section 5.4).
- **RQ2 knockout scope.** The knockout blocks the image keys at one layer, for the answer position and later positions only. Other positions still read the image at that layer, and the other layers are untouched, so redundant routes can hide a layer's role. Multi-layer windows are not tested.
- **RQ2 question set and band rule.** `pope_rq2_300` is enriched for FP and has no FN, so all-question drops and the band are not POPE-representative; the band is driven by the "no"-truth questions. The R2.3 rule counts only positive drops, so the largest effects in internvl (a negative drop at layer 16) and llava (layer 14) are outside their bands by construction.
- **Weak cross-family result.** The three bands are "consistent" by the R2.3 rule, but all three overlap only at relative depth 0.406-0.417, other overlaps involve only two models, and the drops there are a few thousandths of a nat. This is a formal pass of the rule, not evidence of a shared image-access stage (Section 5.3).
- **RQ2 precision and groups.** internvl's RQ2 run is in `fp32` (its eager `fp16` probe gave NaN/inf logits), qwen's and llava's in `fp16`; RQ1 used `sdpa` attention in `fp16`. Eager p(yes) differs from RQ1 by up to 0.0047 (qwen), 0.0097 (internvl) and 0.0039 (llava, 0 answer changes); for qwen this moved one question from TN to FP (24 vs 23 FP).
- **`fp16` resolution of the llava knockout.** 30.5% of llava's knockout deltas are exactly zero, against 2.5% for qwen (`fp16`) and 0.0 for internvl (`fp32`): many of llava's per-question effects are below the `fp16` logit step, so its small per-layer effects are partly invisible and its all-question drops and band are measured coarsely (Section 5.6).
- **Attention is descriptive (R2.5).** The attention-mass results show where the answer position looks, not what it uses; only the knockout supports causal statements.
- **Single-split effects.** A few contrasts are significant in one or two splits but null pooled, and one (llava, `random_image` flip) changes sign between splits (Section 4.3). With 9 to 22 FP per split for internvl and llava, such effects are not interpreted.
- **Single random draws.** `shuffle4` and `random_image` use one seeded draw per question. Effects specific to a particular permutation or replacement image are averaged over questions, not over draws.
- **Resolution check power.** The native-resolution check covers 300 questions (132 "yes"), so it cannot rule out a moderate recall loss (Section 4.5).
- **Teammate's Mac results not used.** An earlier harness run by a teammate on a Mac (MPS) produced POPE results. They are not reported, because they did not come from the committed harness with a logged command (integrity rule I1); we used them only as a cross-check.
- **Benchmark scope.** Everything here is POPE, i.e. yes/no questions about COCO objects. Generative hallucination (CHAIR, Rohrbach et al., 2018; AMBER, Wang et al., 2023) is planned for later phases.

## 7 Next steps

Done for the midterm: RQ1 for all three models, including llava on `pope_analysis_1500` on Kaggle (R7) with its H9 comparison, the registration of every RQ1 contrast, the freeze of `pope_rq2_300`, and the RQ2 runs for qwen (R8), internvl (R9) and llava (R10, Kaggle) with their analysis and the three-model cross-family verdict (Section 5).

Next (Phase 3):

1. Control FP vs TP for the original yes-no margin in RQ1 and RQ2 (compare FP and TP answers matched on their original gap, i.e. their distance from `p(yes) = 0.5`), to separate "less image-dependent" from "less confident". For RQ2, a knockout metric on the yes-no logit difference instead of log p(gt) would avoid the saturation near p(gt) = `1`; this changes the protocol and needs approval first.
2. Later phases: a hallucination detector built from the reliance and attention features, trained and tested on disjoint POPE images (RQ3), and a layer-targeted attention intervention tuned on a held-out POPE set (RQ4). Project freeze: Nov 10; final report: Dec 10.

## References

Works are cited in the text by author and year; the bracketed tags mark the sources of published POPE numbers in Table 2.

- S. Bai et al. Qwen2.5-VL Technical Report. `arXiv:2502.13923`, 2025.
- M. Geva, J. Bastings, K. Filippova, and A. Globerson. Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP, 2023.
- Y. Goyal et al. Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering. CVPR, 2017.
- X. Hou et al. VES-RFT: Rewarding Visual Evidence Sensitivity to Mitigate Hallucinations in Large Vision-Language Models. CVPR, 2026.
- N. Jiang et al. Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations. ICLR, 2025.
- S. Leng et al. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. CVPR, 2024.
- Y. Li et al. Evaluating Object Hallucination in Large Vision-Language Models. EMNLP, 2023.
- [L15] H. Liu, C. Li, Y. Li, and Y. J. Lee. Improved Baselines with Visual Instruction Tuning. CVPR, 2024. Per-split POPE F1 in `arXiv:2310.03744` v2, Table 4; the combined value in v1, Table 2, and in haotian-liu/LLaVA `docs/MODEL_ZOO.md`.
- S. Liu, K. Zheng, and W. Chen. Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs. ECCV, 2024.
- [OC] OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json, snapshot time=20250917132916; https://huggingface.co/spaces/opencompass/open_vlm_leaderboard.
- A. Rohrbach et al. Object Hallucination in Image Captioning. EMNLP, 2018.
- J. Wang et al. AMBER: An LLM-free Multi-dimensional Benchmark for MLLMs Hallucination Evaluation. `arXiv:2311.07397`, 2023.
- H. Yin, G. Si, and Z. Wang. The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs? `arXiv:2504.10020`, 2025.
- [LMMS] Zhang et al. LMMs-Eval: Reality Check on the Evaluation of Large Multimodal Models. `arXiv:2407.12772` v2, POPE in Table 27; and the lmms-eval sheet "Comprehensive Evaluation Results of LLaVA Family Models", linked from the EvolvingLMMs-Lab/lmms-eval README (sheet header "Update: Mar. 8th, 2024").
- Z. Zhang et al. Cross-modal Information Flow in Multimodal Large Language Models. CVPR, 2025.
- [IVL3] J. Zhu et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. `arXiv:2504.10479`, 2025. The POPE value in Table 2 is "POPE (avg)" in v3, Table 5; the same value appears on the OpenGVLab/InternVL3-2B model card and in the `InternVL3.5` report (`arXiv:2508.18265` v2).
