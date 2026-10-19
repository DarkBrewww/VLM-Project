# Looking Without Seeing

- Visual reliance and object hallucination in small open vision-language models
- Midterm (draft)
- Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

Notes:
Draft deck. llava numbers and every RQ2 result are placeholders until the R7 to R10 runs return. Every number on these slides is registered in docs/pipeline/RESULTS.md.

---

# Do hallucinated answers look at the image?

- On POPE, a hallucination is a "yes" for an absent object: a false positive (FP)
- RQ1: do FP answers rely on the image less than correct "yes" answers (TP)?
- RQ2: at which language-model layers does the answer position read the image?
- Models: qwen (`Qwen2.5-VL-3B-Instruct`), internvl (`InternVL3-2B-hf`), llava (`llava-1.5-7b-hf`, [PENDING: llava R7])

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
The yes logit is a logsumexp over Yes, yes and space-Yes, and the no logit is the same over the No variants. Greedy decoding agrees with the logit answer on 69/70 checked items for qwen and 70/70 for internvl. The text-only prompt keeps the words "in the image", so no_image measures the language prior for the same question text. POPE repeats each image's "yes" questions in every split, so pooled CIs resample whole item_keys. Weights are unquantized and run in `fp16`.

---

# Baselines sit close to published numbers

![](figures/pope_baseline_pope_full_9000.png)

- qwen, 9000 questions: F1 85.99 vs 85.9, accuracy 87.19 vs 87.2 (OpenCompass)
- internvl, 1500 questions: mean-of-splits F1 87.12 vs 89.6 (InternVL3 report)
- One miss: qwen F1 on the 1500 subset is -3.11 points, but the published value is inside our CI
- llava: [PENDING: llava R7]

Notes:
The published protocols differ from ours. OpenCompass runs qwen at native dynamic resolution and internvl with dynamic tiling, and it parses generated text, while we read logits on one canvas. Precision drops from random to adversarial as the FP count rises (qwen: 16, 62 and 112 FP per split on 9000 questions). Recall is identical across splits because the "yes" questions are shared.

---

# Removing the image flips the most answers

![](figures/rq1_reliance_pope_analysis_1500.png)

- Same ordering in qwen and internvl: no_image flips the most, shuffle4 the fewest
- no_image pushes answers toward "yes": the text-only prior favours "yes"
- Values: [PENDING: register per-condition reliance metrics]

Notes:
This slide is a qualitative reading of the figure. The per-condition values come from the analysis script but are not registered yet, so no numbers are quoted. random_image gives the largest KL for both models.

---

# Hallucinated "yes" answers barely depend on the image

![](figures/rq1_fp_vs_tp_pope_full_9000.png)

- qwen, image removed: KL 0.077 (FP) vs 0.410 (TP) nats; n_FP = 190, n_TP = 3537
- Yes-no gap without the image: -0.41 (FP) vs -3.85 (TP) logits
- Same direction for gray and random_image; internvl agrees (no_image KL 0.087 vs 0.253, n_FP = 47)

Notes:
qwen was run on all 9000 POPE questions to get enough false positives. For the same image change, a correct "yes" moves a lot and a hallucinated "yes" barely moves. This fits answers that are carried by the language prior rather than by the image.

---

# ...but they tip over under small perturbations

![](figures/rq1_fp_vs_tp_pope_analysis_1500.png)

- shuffle4 flips FP far more often: qwen 0.379 vs 0.070, internvl 0.277 vs 0.031
- blur_low: qwen 0.437 vs 0.180
- Open question: a smaller starting margin for FP could explain both patterns (next step)

Notes:
shuffle4 keeps every pixel but breaks the layout, and blur_low removes fine detail. So FP answers are weakly anchored to the image and also fragile. We have not yet controlled for the original yes-no margin, so we do not claim a mechanism yet. Hollow markers mean fewer than 10 FP in that split.

---

# Null and divergent results

- qwen: blur_high flip 0.010 [-0.079, 0.097]; blur_low KL 0.041 [-0.035, 0.129]; shuffle4 gap 0.19 [-0.10, 0.51]
- internvl: gray flips every "yes" answer, correct or not (FP 1.0, TP 1.0)
- internvl: no_image flips FP and TP alike, 0.010 [-0.057, 0.091]
- Splits with fewer than 10 FP are not interpreted (qwen on 1500: 6 popular, 1 random)

Notes:
All values are FP minus TP differences with `95%` bootstrap CIs, pooled over splits. qwen is on 9000 questions and internvl on 1500.

---

# FP vs TN is confounded, so it is secondary (S2)

![](figures/rq1_fp_vs_tn_pope_full_9000.png)

- The text-only prior says "yes" on most questions, so KL against no_image is low for any "yes"
- FP said "yes" and TN said "no": a difference can come from the answer, not from hallucination
- Numbers: [PENDING: register FP vs TN contrasts]

Notes:
This is why FP vs TP is the primary contrast: both groups gave the same answer.

---

# Native resolution: no detectable recall change (null)

- qwen, 300 questions: recall 0.75 at native resolution vs 0.705 on the 448 canvas
- Difference 0.045 [-0.045, 0.137]; McNemar p = 0.146 (n_yes = 132)
- Accuracy 0.883 vs 0.857, difference 0.027 [-0.012, 0.068]
- We keep the canvas; this check cannot rule out a moderate recall loss

Notes:
These are the first 100 questions per split of the 1500-question manifest. The CI is wide because only 132 of the questions are "yes" questions.

---

# RQ2: where does the image stop mattering?

- Attention mass from the answer position to the image tokens, at every layer (eager attention, `fp16`)
- Knockout: block the image keys at one layer, measure the change in log p(correct answer); repeat for every layer
- Image-access band: layers whose drop CI excludes zero and is at least `10%` of the largest drop
- Attention maps are descriptive; the knockout carries the causal claim
- Results: [PENDING: R8-R10]

Notes:
RQ2 runs on one shared question set: the union of every model's false positives plus correct fill questions. It is frozen once llava's RQ1 run returns. The success criterion is a band that is consistent across at least two model families in relative depth. We expect smaller knockout drops for FP than for TP, but this is a hypothesis, not a result.

---

# Limitations and next steps

- POPE reuses its "yes" questions: 258 distinct items in 750 "yes" rows; FP counts per split are small
- Protocol gaps vs published numbers; `fp16` p(yes) drift across GPUs up to 0.0036, with answers unchanged
- Next: llava RQ1 (R7), then freeze the RQ2 question set, then RQ2 runs (R8-R10)
- Then: margin-matched FP vs TP; RQ3 detector; RQ4 layer-targeted intervention

Notes:
Results from a teammate's earlier Mac harness are not reported. They did not come from the committed harness with a logged command, and were used only as a cross-check.
