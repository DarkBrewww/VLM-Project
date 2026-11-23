# Looking Without Seeing

Visual reliance and object hallucination in small open vision-language models

Final presentation (draft)

Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

Notes:
Time: `0:20` (clock at end `0:20`)
First draft of the final deck, built from the final report sections (reports/final/sections/). RQ1 to RQ3 cover all three models; RQ4 covers qwen and llava. Every number on these slides is copied from the report sections and registered in docs/pipeline/RESULTS.md (scripts/check_report_numbers.py: 0 unmatched).
Timing: every slide's notes start with its speaking time and the clock at its end; the plan totals `15:00` for the whole deck, with no reserve for questions. Presenters are not yet assigned.

---

# Do hallucinated answers look at the image?

- On POPE, a hallucination is a "yes" for an absent object: a false positive (FP)
- RQ1: do FP answers rely on the image less than correct "yes" answers (TP), even at equal confidence?
- RQ2: at which language-model layers does the answer position read the image?
- RQ3: can signals from the answer pass flag hallucinated answers better than confidence?
- RQ4: do VCD and PAI reduce hallucination against greedy decoding and a yes-rate control?
- Models: Qwen2.5-VL-3B (qwen), InternVL3-2B (internvl), LLaVA-1.5-7B (llava)

Notes:
Time: `1:10` (clock at end `1:30`)
Checkpoints: `Qwen2.5-VL-3B-Instruct`, `InternVL3-2B-hf`, `llava-1.5-7b-hf`. The usual explanation for object hallucination is that the language prior overrides weak visual evidence. If that is true, hallucinated answers should change less than correct answers when we degrade, replace or remove the image. Because a hallucinated answer is often a hesitant one, we also ask how much of any difference is simply a difference in confidence. Our proposal planned a layer-targeted variant of PAI for RQ4; it was dropped during Phase 3, and RQ4 evaluates the published methods instead.

---

# Method: one harness, counterfactual images, logit scoring

- Answer = yes/no logits at the first answer position
- One letterbox canvas: `448×448` (llava `336×336`)
- Six counterfactuals vs original: gray, blur_low, blur_high, shuffle4, random_image, no_image
- Reliance: flip rate, KL on the yes/no softmax, yes-no logit-gap shift
- POPE: qwen on all 9000 questions; internvl and llava on 1500 (500 per split)
- New since the midterm: FP vs TP matched on the starting yes-no gap (`5` quantile bins of the FP gaps)
- Six further benchmarks: MME, HallusionBench, AMBER (yes/no and captions), CHAIR-500, VQAv2-1000

Notes:
Time: `1:10` (clock at end `2:40`)
The "yes" logit is a logsumexp over Yes, yes and space-Yes, and the "no" logit the same over the No variants. Logit answers agree with greedy decoding on 69/70 checked questions for qwen, 70/70 for internvl and 70/70 for llava. The text-only prompt keeps the words "in the image", so no_image measures the language prior for the same question text. POPE asks the same "yes" questions in every split: the 750 "yes" rows of the 1500-question manifest contain only 258 distinct item_keys, so pooled CIs resample whole item_keys. Weights are unquantized and run in `fp16` (internvl's RQ2 knockout runs in `fp32`); qwen and internvl ran on an RTX 5070 Ti Laptop GPU, llava on two Kaggle `T4` GPUs.

---

# POPE baselines match published numbers (qwen and llava on all 9000 questions)

![](figures/pope_baseline_pope_full_9000.png)

- qwen, 9000 questions: F1 85.99 vs 85.9, accuracy 87.19 vs 87.2 (OpenCompass)
- llava, 9000 questions: F1 85.98 vs 85.9 (mean of splits); every gap from -0.14 to 0.22 points
- internvl, 1500 questions: F1 87.12 vs 89.6 (InternVL3 report), within 3 points
- The midterm's llava gap (-2.80 to -3.89 F1 points) came from the 1500-question subset, not from the protocol

Notes:
Time: `0:45` (clock at end `3:25`)
llava's answers on all 9000 questions come from the greedy run of RQ4 (same model, prompt, canvas and logit rule); on the 1500 subset questions its pooled accuracy equals the RQ1 run's (0.843). qwen shows the same subset effect: recall 0.728 on the subset and 0.786 on all 9000 questions. internvl was run on the subset only; the two pooled OpenCompass values (F1 90.1, accuracy 90.3) lie above our CIs. The published protocols differ from ours (native resolution or tiling, text parsing, prompt suffix). The figure shows qwen on all 9000 questions; internvl has no full-set run.

---

# RQ1 raw: hallucinated "yes" answers move less when the image is removed

- Image removed, KL FP vs TP: qwen 0.077 vs 0.410 (n_FP = 190), internvl 0.087 vs 0.253 (n_FP = 47), llava 0.095 vs 0.518 (n_FP = 44)
- ...but small perturbations flip FP far more often: shuffle4 qwen 0.379 vs 0.070, internvl 0.277 vs 0.031, llava 0.364 vs 0.075
- This was the midterm reading; but FP answers also start nearer p(yes) = `0.5`

Notes:
Time: `0:50` (clock at end `4:15`)
The full condition-by-split grid for qwen is the report's Figure 4 (too dense to read on a slide); the next slide's raw points show the no_image and shuffle4 contrasts for all three models. n_TP is 3537 for qwen, 615 for internvl and 558 for llava; qwen ran on all 9000 POPE questions to get enough false positives. qwen's yes-no gap without the image moves by -0.41 logits for FP vs -3.85 for TP. The same direction holds for gray and random_image. Both raw patterns could also come from a smaller starting margin: an answer near `0.5` flips after a smaller push, and removing the image pulls every answer toward the text-only prior, so confident TP answers, which start far from it, move further.

---

# RQ1 matched: most of the reliance gap is a margin effect

![](figures/slide_rq1.png)

- Compare each FP only with TP answers that started at a similar yes-no logit gap
- The no_image KL difference keeps 0.168 (qwen), 0.203 (internvl) and 0.156 (llava) of its raw size
- Matched no_image KL difference, FP − TP:
  - qwen -0.056 [-0.079, -0.035]
  - llava -0.066 [-0.124, -0.022]
  - internvl -0.034 [-0.071, 0.0005], includes zero
- Hallucinated answers are mainly low-confidence answers; a small reliance deficit remains in qwen (most removal and replacement cells) and in llava (no_image KL only)

Notes:
Time: `1:20` (clock at end `5:35`)
The figure shows the no_image KL contrast, raw and matched, for all three models; the report's Figure 3 adds the no_image and shuffle4 flip contrasts. The bins are the `5` quantile bins of the FP original gaps, with edges fixed once; TP answers outside the edges are not used (qwen uses 2632 of its 3537 TP, internvl 267 of 615, llava 438 of 558). Under gray, blur_high, random_image and no_image, where a matched difference excludes zero, the direction never reverses: FP answers still move less than TP answers of the same starting confidence. With `10` bins, the qwen and llava no_image KL differences shrink but keep their sign (-0.039 [-0.058, -0.021] and -0.045 [-0.105, -0.008]); internvl's do not shrink (KL -0.036 [-0.082, 0.004], null; gap shift 0.22 [0.0013, 0.46]). Part of the qwen and llava residual may still be margin. Weak visual evidence can itself lower the margin, so matching compares answers at equal confidence; it does not separate confidence from image neglect. No primary cell was fixed in advance: no_image KL is highlighted because it tests the language prior directly and was the midterm's headline contrast; the report's Tables 8 to 10 give every cell. The matched CIs keep the bin edges fixed and are slightly narrow.

---

# RQ1 matched: the fragility of FP answers is mostly margin too

- blur_low flip difference after matching is null in all three models: qwen 0.081 [-0.015, 0.189], internvl 0.010 [-0.204, 0.237], llava 0.017 [-0.168, 0.224]
- The shuffle4 flip difference survives only for qwen: 0.114 [0.025, 0.201]
- The shuffle4 KL excess keeps 0.672 (qwen) and 0.844 (internvl) of its raw size: FP react more to a broken layout
- The random_image flip contrast is an artefact: without replacement images that contain the queried object it is null in all three models
- Native resolution vs the canvas (qwen, 300 questions): recall 0.75 vs 0.705, difference 0.045 [-0.045, 0.137], null

Notes:
Time: `0:45` (clock at end `6:20`)
gray flips every "yes" answer of internvl and llava (FP 1.0, TP 1.0), so that flip contrast is 0.0 before and after matching. New effects after matching, such as the shuffle4 gap shift in internvl (-1.37 [-2.39, -0.35]) and llava (-0.90 [-1.65, -0.15]), are reported but not interpreted. Replacement images contain the queried object more often for qwen FP than TP questions (17/190 vs 86/3537); without them, qwen's random_image flip difference is 0.003 [-0.019, 0.020]. The resolution check gives McNemar p = 0.146 and cannot rule out a recall loss of up to 0.137 from the canvas.

---

# RQ2: single-layer knockout barely moves the average answer

![](figures/rq2_cross_family.png)

- Block the answer position's access to the image keys at one layer; drop in log p(correct answer)
- Largest mean drop: qwen 0.0113 nats (layer 8), internvl 0.0040 (layer 11), llava 0.0043 (layer 13)
- The bands pass the cross-family rule, but all three overlap only at relative depth 0.406-0.417
- A formal pass of the rule, not evidence of a shared image-access stage
- Attention maps are descriptive; the knockout carries the causal claim (R2.5)

Notes:
Time: `1:00` (clock at end `7:20`)
pope_rq2_300 has 300 questions shared by all models: 70 FP of any model plus 230 correct fill. The band is the set of layers whose drop CI excludes zero and is at least `10%` of the largest drop; models are compared on relative depth. More layers have a negative drop (masking raises log p(correct)) with a CI excluding zero than a positive one, in all three models; the most negative are -0.0672 at internvl layer 16 and -0.0272 at llava layer 14, outside the band by construction. In llava, 30.5% of knockout deltas are exactly zero at `fp16` resolution (qwen 2.5%, internvl 0.0 in `fp32`), so its small effects are partly invisible. internvl ran in `fp32` because its eager `fp16` probe gave NaN/inf logits.

---

# RQ2: hallucinated answers swing with depth

![](figures/rq2_knockout_fp_vs_tp.png)

- Masking hurts FP (image access supports the correct "no"): mean log p(correct) falls by 0.088 (qwen layer 8), 0.025 (internvl layer 11), 0.030 (llava layer 13)
- Masking helps FP (image access pushes toward "yes"): it rises by 0.414 (internvl layer 16), 0.209 (llava layer 14), 0.076 (qwen layer 25); every CI excludes zero
- The same layers move correct answers the same yes/no way, far less
- The size gap is partly built into the metric: log p(gt) moves with slope `1−p(gt)`, large for every wrong answer; the sign pattern is the robust part
- The expectation stated before the runs (smaller FP drops inside the band) is not borne out in any model

Notes:
Time: `1:00` (clock at end `8:20`)
FP drops with CIs: qwen layer 8, 0.088 [0.041, 0.133]; internvl layer 11, 0.025 [0.017, 0.033]; llava layer 13, 0.030 [0.020, 0.042]; internvl layer 16, -0.414 [-0.504, -0.330]; llava layer 14, -0.209 [-0.251, -0.168]; qwen layer 25, -0.076 [-0.097, -0.059]. n_FP = 24 for qwen, 47 for internvl and 44 for llava; n_TP = 115 for all three. qwen has 24 FP here, not 23 as in the manifest: one popular-split question flipped from TN to FP under eager attention. One exception: at llava's last layer, 31, masking moves every answer toward its own prediction. Attention mass is descriptive only: FP vs TP differences are a few hundredths at most; at internvl layer 16 they do not differ (0.011 [-0.011, 0.032]), and at llava layer 14 FP attend more to the image (0.246 vs 0.199).

---

# Beyond POPE: six benchmarks under the same harness

![](figures/bench_baselines.png)

- AMBER yes/no separates the models: accuracy qwen 88.4, internvl 85.9, llava 80.9 (n = 14216)
- Relation queries are the weakest category: llava 57.7 vs 89.7 on existence
- AMBER Hal tracks length: internvl writes 618.2 new tokens on average vs 151.1 for qwen; Hal 73.7 vs 42.9
- At equal length (CHAIR-500), llava vs internvl flips: CHAIR_s 25.2 vs 15.8 (AMBER Hal 37.5 vs 73.7)
- HallusionBench: llava below both others on all three metrics; MME: only llava vs internvl separated, barely; VQAv2: CIs overlap

Notes:
Time: `0:50` (clock at end `9:10`)
These greedy baselines are the reference for RQ4 and the AMBER test set for the RQ3 detector. The CIs are per model; we ran no paired test between models. The figure plots percent, and the MME perception total in points, as in the report's Table 18. MME perception total: internvl 1628.7, qwen 1576.2, llava 1514.1. On CHAIR-500 and on HallusionBench, the qwen and internvl CIs overlap. CHAIR-500 captions are cut at `64` new tokens, so it compares the opening of a description. We read AMBER generative only within a model. No benchmark other than POPE was compared with published values.

---

# RQ3: a one-pass detector finds FP by finding unsure "yes" answers

![](figures/rq3_detector_final.png)

- Logistic regression on the seven answer-pass features (cheap set, no extra forward pass)
- Held-out POPE images, FP vs all: qwen 0.948 vs 0.849 for confidence (+0.099 [+0.073, +0.128], n = 1500, 55 FP)
- internvl 0.889 vs 0.771, llava 0.934 vs 0.810 (n = 248 each; 8 and 10 FP, small n)
- Reliance features (up to 6 extra forward passes) and attention or logit-lens features add no AUROC over cheap
- The gain comes from knowing the answer direction: among "yes" answers it equals confidence, qwen -0.0002 [-0.0028, +0.0027] (n = 647)

Notes:
Time: `1:05` (clock at end `10:15`)
The detector trains on the random and popular questions of the train images and is tested on the adversarial questions of the held-out test images. Its gain over confidence on FP vs all, and its absence among "yes" answers, both fit a detector that flags low-confidence "yes" answers; this matches the margin-matched reading of RQ1. Top-1 confidence does not know whether the answer was "yes"; a confidence baseline that knows the answer direction was not run. For any error, cheap minus confidence is +0.001 [-0.016, +0.017] for qwen (n = 1500). Precision at `90%` recall is low (qwen cheap 0.265 [0.120, 0.356]), so most flagged answers are not hallucinations.

---

# RQ3 on AMBER: FP detection transfers, except for internvl

- POPE-trained cheap detector on all 14216 AMBER yes/no queries: qwen 0.914 vs 0.778 for confidence; llava 0.901 vs 0.724
- internvl falls to chance (0.529; confidence 0.792): for 0.286 of AMBER queries, the yes/no probability mass lies below its POPE training range (cheap set; the onepass set also has shifted logit-lens features)
- Clipping the test features to the training range restores 0.872 (a post-hoc sensitivity variant, not the detector)
- For any error, confidence beats every trained detector in all three models (cheap minus confidence from -0.081 to -0.335)

Notes:
Time: `0:45` (clock at end `11:00`)
Paired differences over confidence: qwen +0.136 [+0.126, +0.146], llava +0.178 [+0.168, +0.188]. Under POPE's single-word prompt the yes/no mass is almost exactly `1` with a tiny spread (internvl sd 2.18e-5), so standardisation divides by a very small number; internvl's most extreme AMBER z is -3928.7. llava has an even more extreme minimum (-4400.5), but only 0.0112 of its queries lie below the range, and it transfers. AMBER's FP label includes attribute and relation queries, broader than the POPE existence questions.

---

# RQ4: VCD lowers POPE accuracy and loses to a yes-rate shift

![](figures/slide_rq4.png)

- VCD minus greedy, POPE pooled (n = 8500): qwen -0.85, llava -1.42 points
- A control that shifts greedy to VCD's yes rate (no image information) beats VCD; VCD minus control:
  - qwen -1.14 [-1.65, -0.61]
  - llava -1.81 [-2.53, -1.14]
- PAI is close to a no-op: under the official code its attention boost starts at the second generated token, after the yes/no answer
- VCD lands within about 1 point of published llava POPE accuracy and F1 in most cells; PAI's match tests only our harness

Notes:
Time: `1:15` (clock at end `12:15`)
The figure shows VCD and PAI minus greedy with paired CIs, in points, on four of the seven headline metrics; the report's Figure 13 has all seven (MME in points of the perception total) and the regression bounds. VCD minus greedy, pooled (n = 8500): qwen -0.85 [-1.32, -0.30], llava -1.42 [-2.13, -0.73] points. PAI minus greedy: +0.00 [-0.15, +0.14] (qwen), +0.04 [-0.11, +0.19] (llava); discordant answers 9/9 and 10/7. VCD's precision and recall miss the published values; PAI's match tests only our harness, since greedy alone matches it too. VCD's main published POPE gains are measured against sampled decoding; the VCD paper also reports a greedy variant in an ablation, which we did not compare. Under our protocol greedy scores higher: llava greedy accuracy on the 8500 questions is 88.57, 87.29 and 85.07 per split, above the published VCD accuracy (87.73, 85.38, 80.88), though with a different prompt, scoring and question selection. A constant shift of greedy to a yes ratio of `0.5` alone raises qwen's pooled accuracy by 1.04 points [0.11, 1.94] (n = 9000); it uses POPE's known yes share, and in the adversarial split it gains nothing. VCD's question-specific changes on top of its yes shift are therefore net wrong. PAI beats its control for qwen (+0.12 [+0.01, +0.25]), but PAI itself equals greedy, and the control's own small change is null. The official PAI POPE script sends no answer-format instruction, so there the boost can reach the answer word; we did not test this.

---

# RQ4 beyond POPE: worse qwen captions, VQAv2 losses for VCD

- qwen CHAIR-500 CHAIR_s at equal length (greedy 11.60): VCD +4.40, PAI +6.00 (n = 500; CIs exclude zero)
- qwen AMBER Hal: PAI +4.38 at the greedy length; VCD +13.55 with much longer descriptions (245.1 vs 151.1 new tokens), so confounded by length (n = 1004; CIs exclude zero)
- llava CHAIR_s unchanged: VCD +1.00, PAI -0.60 (CIs include zero)
- VCD fails the VQAv2 regression check in both models (-3.63 and -6.09 points, n = 1000); PAI passes all four checks
- The one gain: VCD on llava's HallusionBench pair accuracy, +3.96 over greedy and +3.74 over the control (n = 1129; CIs exclude zero)

Notes:
Time: `0:50` (clock at end `13:05`)
CIs, in points: qwen CHAIR_s VCD +4.40 [+1.19, +7.80], PAI +6.00 [+2.60, +9.40]; qwen AMBER Hal PAI +4.38 [+1.20, +7.77], VCD +13.55 [+10.36, +16.73]; llava CHAIR_s VCD +1.00 [-3.60, +5.21], PAI -0.60 [-4.21, +3.20]; llava HallusionBench pair accuracy +3.96 [+1.68, +6.36] over greedy and +3.74 [+1.32, +6.39] over the control. VCD's captions and VQAv2 answers are sampled from its scores, as published, so those comparisons mix the contrast with sampling. MME is scored from the logits, and qwen's VCD point estimate there (-29.7) is beyond the bound of 20 points. PAI decodes greedily and still raises qwen's caption hallucination; its settings were published for the `32`-layer LLaVA-1.5 and qwen runs them unchanged. llava's AMBER runs with VCD and PAI are missing; an optional Kaggle run awaits a team decision. VCD adds about as much time per yes/no item as greedy takes (qwen POPE 0.1334 s greedy, +0.1413 s).

---

# Together: a hallucinated "yes" is mainly an unsure answer

- RQ1: after margin matching, only a small reliance deficit remains: qwen in most removal and replacement cells, llava in one cell
- RQ2: single-layer image access matters little on average; the larger FP effects are not margin-matched
- RQ3: a detector finds FP by knowing the answer direction and finding low-confidence "yes" answers; reliance features add nothing
- RQ4: VCD loses to a yes-rate shift that uses no image; PAI does not reach the answer token
- Compare mitigations with greedy and a matched yes-rate control; report caption length next to caption hallucination

Notes:
Time: `1:15` (clock at end `14:20`)
This reading is consistent with all four results, but none of them proves it: the RQ1 residual is small but not zero in qwen and llava, matching is coarse, finer matching shrinks the qwen and llava residuals but not internvl's, and weak visual evidence can itself make an answer unsure, so matching does not separate confidence from image neglect. Greedy's yes ratio on the 8500 RQ4 questions (qwen 41.32, llava 43.02 percent) is below the share of "yes" questions in POPE, so any method that raises the yes rate can gain pooled accuracy without reading the image better (not in the adversarial split). Our VCD result under greedy decoding is consistent with Yin et al. (2025). Evaluation details changed conclusions three times: the sample (llava's midterm gap), the caption length (AMBER Hal) and the prompt format (the internvl detector, PAI).

---

# Limitations and null results

- Three small models (2B to 7B), POPE yes/no existence questions on COCO, one prompt and one canvas
- Few FP: 47 (internvl) and 44 (llava) on 1500 questions; 8 and 10 in the RQ3 test split
- RQ2 contrasts are not margin-matched; the knockout is single-layer and answer-position only
- Missing: llava AMBER with VCD and PAI; internvl in RQ4; layer-targeted PAI (R4.4) was dropped
- Kept as found (I5): no method improves POPE over greedy; reliance features do not help detection

Notes:
Time: `0:40` (clock at end `15:00`)
We report many cells per model, condition, metric, split and method without a multiple-comparison correction; single cells that reach significance against the general pattern are reported but not interpreted. The native-resolution check covers only 300 questions. The published LLaVA-1.5 settings of VCD and PAI ran unchanged on qwen, and nothing was tuned. llava ran on Kaggle `T4` GPUs and qwen and internvl on a laptop GPU, so latencies are comparable only within a model. Every number in this deck is in docs/pipeline/RESULTS.md with the command that produced it.
