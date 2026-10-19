# Looking Without Seeing

- Visual reliance and object hallucination in small open vision-language models
- Midterm
- Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

Notes:
Midterm deck. RQ1 and RQ2 cover all three models (RQ2 runs: qwen R8, internvl R9, llava R10). Every number on these slides is registered in docs/pipeline/RESULTS.md.

---

# Do hallucinated answers look at the image?

- On POPE, a hallucination is a "yes" for an absent object: a false positive (FP)
- RQ1: do FP answers rely on the image less than correct "yes" answers (TP)?
- RQ2: at which language-model layers does the answer position read the image?
- Models: qwen (`Qwen2.5-VL-3B-Instruct`), internvl (`InternVL3-2B-hf`), llava (`llava-1.5-7b-hf`)

Notes:
The usual explanation for object hallucination is that the language prior overrides weak visual evidence. If that is true, hallucinated answers should change less than correct answers when we degrade, replace or remove the image. We compare FP with TP because both groups answered "yes".

---

# Method: counterfactual images, logit scoring

- Seven conditions: original, gray, blur_low, blur_high, shuffle4, random_image, no_image
- Answer = yes/no logits at the first answer position; one letterbox canvas (`448×448`, llava `336×336`)
- Reliance vs original: flip rate, KL on the yes/no softmax, yes-no logit-gap shift
- POPE: qwen on all 9000 questions; internvl and llava on 1500 (500 per split)
- Primary contrast: FP vs TP (same predicted answer); bootstrap CIs resample by item_key

Notes:
The yes logit is a logsumexp over Yes, yes and space-Yes, and the no logit is the same over the No variants. Greedy decoding agrees with the logit answer on 69/70 checked items for qwen, 70/70 for internvl and 70/70 for llava. The text-only prompt keeps the words "in the image", so no_image measures the language prior for the same question text. POPE repeats each image's "yes" questions in every split, so pooled CIs resample whole item_keys. Weights are unquantized and run in `fp16`; qwen and internvl ran on a laptop GPU, llava on two Kaggle T4 GPUs.

---

# Baselines: close for qwen and internvl; llava trails in recall

![](figures/pope_baseline_pope_analysis_1500.png)

- qwen, 9000 questions: F1 85.99 vs 85.9, accuracy 87.19 vs 87.2 (OpenCompass)
- internvl, 1500 questions: mean-of-splits F1 87.12 vs 89.6 (InternVL3 report)
- llava, 1500 questions: F1 2.80 to 3.89 points below published; accuracy 84.27 vs 87.0
- The gap is in recall, not precision: llava recall 74.4 vs 80.9, precision 92.7 vs 92.1 (%)
- qwen F1 on the 1500 subset: -3.11 points, but the published value is inside our CI

Notes:
The published protocols differ from ours. OpenCompass runs qwen at native dynamic resolution and internvl with dynamic tiling, and it parses generated text, while we read logits on one canvas. LLaVA's own evaluation script counts any answer without "no" or "not" as "yes", which raises recall; our logit rule gives a lower "yes" rate. Precision drops from random to adversarial as the FP count rises (llava: 10, 13 and 21 FP per split). Recall is identical across splits because the "yes" questions are shared.

---

# Removing the image flips the most answers

![](figures/rq1_reliance_pope_analysis_1500.png)

- Flip rate without the image: qwen 0.626, internvl 0.559, llava 0.492; shuffle4 flips the fewest (0.069, 0.085, 0.091)
- no_image is the only condition that moves the gap toward "yes" in all three models (1.02, 2.32, 0.62 logits)
- Largest KL: random_image for qwen and internvl, gray for llava

Notes:
Pooled means over splits; qwen values are on all 9000 questions. The no_image gap-shift CIs exclude zero in all three models, consistent with a text-only prior that favours "yes". The models differ on the blurs: in qwen they move the gap slightly toward "yes", in llava toward "no".

---

# Hallucinated "yes" answers barely depend on the image

![](figures/rq1_fp_vs_tp_pope_full_9000.png)

- Image removed, KL FP vs TP: qwen 0.077 vs 0.410 (n_FP = 190), internvl 0.087 vs 0.253 (n_FP = 47), llava 0.095 vs 0.518 (n_FP = 44)
- qwen yes-no gap without the image: -0.41 (FP) vs -3.85 (TP) logits
- Same direction for gray and random_image in all three models

Notes:
n_TP is 3537 for qwen, 615 for internvl and 558 for llava. qwen was run on all 9000 POPE questions to get enough false positives. On the shared 1500 questions, all three models agree in sign, with CIs excluding zero, for KL and gap shift under gray, random_image and no_image. A correct "yes" moves a lot and a hallucinated "yes" barely moves, which fits answers carried by the language prior rather than by the image.

---

# ...but they tip over under small perturbations

![](figures/rq1_fp_vs_tp_pope_analysis_1500.png)

- shuffle4 flips FP far more often: qwen 0.379 vs 0.070, internvl 0.277 vs 0.031, llava 0.364 vs 0.075
- blur_low: qwen 0.437 vs 0.180, llava 0.591 vs 0.253
- Margin confound: FP may sit nearer `p(yes) = 0.5`, so a small push flips them; not yet controlled

Notes:
shuffle4 keeps every pixel but breaks the layout, and blur_low removes fine detail. So FP answers are weakly anchored to the image and also fragile. Both patterns would also follow from a smaller starting yes-no margin, so we do not claim a mechanism yet. Hollow markers mean fewer than 10 FP in that split.

---

# Null and divergent results

- qwen: blur_high flip 0.010 [-0.079, 0.097]; blur_low KL 0.041 [-0.035, 0.129]; shuffle4 gap 0.19 [-0.10, 0.51]
- internvl and llava: gray flips every "yes" answer, correct or not (FP 1.0, TP 1.0)
- no_image flip: negative in qwen (-0.251), null in internvl (0.010 [-0.057, 0.091]) and llava (-0.017 [-0.193, 0.144])
- llava random_image flip changes sign across splits (0.043 vs -0.254); pooled it is null
- Splits with fewer than 10 FP are not interpreted (qwen on 1500: 6 popular, 1 random; internvl: 9 random)

Notes:
All values are FP minus TP differences with `95%` bootstrap CIs, pooled over splits unless a split is named. qwen is on 9000 questions; internvl and llava on 1500. The models also diverge on blur_low KL (higher for FP only in internvl) and on the blur_high flip contrast (positive only in llava).

---

# FP vs TN is confounded, so it is secondary (S2)

![](figures/rq1_fp_vs_tn_pope_full_9000.png)

- The text-only prior says "yes" on most questions, so KL against no_image is low for any "yes"
- Without the image, TN answers flip to "yes": qwen 0.860, internvl 0.956 (FP: 0.063, 0.064)
- llava's prior is less one-sided: flip rate TN 0.426 vs FP 0.523, difference null
- Correct vs incorrect: shuffle4 flips incorrect answers more in all three models

Notes:
FP said "yes" and TN said "no", so a difference can come from the answer, not from hallucination. This is why FP vs TP is the primary contrast: both groups gave the same answer. Under every image counterfactual, FP answers flip more often than TN answers in all three models. In the correct vs incorrect contrast, correct answers move more under gray and random_image.

---

# Native resolution: no detectable recall change (null)

- qwen, 300 questions: recall 0.75 at native resolution vs 0.705 on the 448 canvas
- Difference 0.045 [-0.045, 0.137]; McNemar p = 0.146 (n_yes = 132)
- Accuracy 0.883 vs 0.857, difference 0.027 [-0.012, 0.068]
- We keep the canvas; this check cannot rule out a moderate recall loss

Notes:
These are the first 100 questions per split of the 1500-question manifest. The CI is wide because only 132 of the questions are "yes" questions.

---

# RQ2: a weak image-access band, a thin overlap across families

![](figures/rq2_cross_family.png)

- Knockout: block the answer position's access to the image keys at one layer; drop in log p(correct answer); every layer
- 300 shared questions (70 FP of any model + 230 correct fill); qwen, internvl and llava
- Largest mean drop: qwen 0.0113 nats (layer 8), internvl 0.0040 (layer 11), llava 0.0043 (layer 13)
- All three bands overlap only at relative depth 0.406-0.417; elsewhere only pairs overlap
- "Consistent" by our rule, but a weak, rule-based result: thin overlaps, drops of a few thousandths of a nat

Notes:
The band is the set of layers whose drop CI excludes zero and is at least `10%` of the largest drop; models are compared on relative depth. llava's band is layers 2, 13, 15, 25, 27 and 29-30 of 32. The three-way overlap is qwen layer 14, internvl layer 11 and llava layer 13, with all-question drops of 0.0061, 0.0040 and 0.0043 nats; the pairwise overlaps rest on drops as small as 0.0005 (llava layer 2). So we treat "consistent" as a formal pass of the rule, not as a shared mechanism. Masking often raises log p(correct): the most negative mean drop is -0.0672 at internvl layer 16 and -0.0272 at llava layer 14, and the band rule ignores negative drops. Attention maps are descriptive; the knockout carries the causal claim (R2.5). internvl ran in `fp32` because its eager `fp16` probe gave NaN/inf logits; qwen and llava in `fp16`, llava on two Kaggle T4 GPUs at 19.7 s per question. The question set is enriched for FP, so "all questions" is not POPE-representative.

---

# RQ2: hallucinated answers swing with depth

![](figures/rq2_knockout_fp_vs_tp.png)

- FP knockout effects are much larger than TP effects and change sign with depth
- Image access supports the correct "no" (masking hurts FP): qwen layer 8, 0.088 [0.041, 0.133]; internvl layer 11, 0.025 [0.017, 0.033]; llava layer 13, 0.030 [0.020, 0.042]
- Image access pushes toward the hallucinated "yes" (masking helps FP): internvl layer 16, -0.414 [-0.504, -0.330]; llava layer 14, -0.209 [-0.251, -0.168]; qwen layer 25, -0.076 [-0.097, -0.059]
- TP shift the same way, far less (they sit near p = `1`): margin confound
- Attention mass (descriptive only): FP vs TP differences of at most a few hundredths (largest in llava: 0.047 at layer 14)
- llava: 30.5% of knockout deltas are exactly 0 at `fp16` resolution (qwen 2.5%, internvl 0.0 in `fp32`)

Notes:
n_FP = 24 for qwen, 47 for internvl and 44 for llava; n_TP = 115 for all three. Values are FP knockout drops in nats with cluster-bootstrap CIs. qwen has 24 FP here, not 23 as in the manifest: one popular-split question flipped from TN to FP under eager attention. The knockout drop is signed by the ground truth, so a shift toward "yes" lowers it for FP and TN and raises it for TP; at these layers the groups mostly move the same way, and FP move the most. One exception: at llava's last layer, 31, masking moves every answer toward its own prediction. We expected smaller FP drops than TP drops inside the band; that expectation is not borne out in any model. In qwen, positive and negative layers alternate from layer 8 to 27; in llava, the most negative layer, 14, directly follows the positive band layer 13. At internvl layer 16, FP and TP attention do not differ (0.011 [-0.011, 0.032]); at llava layer 14, FP attend more to the image (0.246 vs 0.199). Because so many llava deltas are exactly zero, its small per-layer effects are partly invisible.

---

# Limitations and next steps

- POPE reuses its "yes" questions: 258 distinct items in 750 "yes" rows; FP counts per split are small
- Protocol gaps vs published numbers (llava: recall); `fp16` p(yes) drift across GPUs up to 0.0036, with answers unchanged
- RQ2: single-layer knockout for the answer position only; FP vs TP is margin-confounded; attention is descriptive
- RQ2 cross-family "consistent" is weak: one thin three-way overlap, drops of a few thousandths of a nat
- llava knockout partly below `fp16` logit resolution (30.5% exact zeros)
- Next (Phase 3): margin-matched FP vs TP (RQ1 and RQ2); later RQ3 detector and RQ4 layer-targeted intervention

Notes:
Results from a teammate's earlier Mac harness are not reported. They did not come from the committed harness with a logged command, and were used only as a cross-check. internvl's RQ2 run used `fp32`, qwen's and llava's `fp16`; RQ2 groups come from each model's own eager prediction. llava's eager p(yes) differs from its RQ1 run by at most 0.0039, with no answer changes.
