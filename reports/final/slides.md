Kind: title
Footer: Looking Without Seeing · `CSE 590` final project

# Looking Without Seeing

Visual reliance and object hallucination in small open vision-language models

Adwait Mali · Manush Patel · Vignesh Mulbagal Venkataravanappa

`CSE 590` · Final presentation (recorded video)

Notes:
Time: `0:15` (clock at end `0:15`)
Speaker: Manush
Hi, I am Manush Patel. With Adwait Mali and Vignesh Mulbagal Venkataravanappa, I will present Looking Without Seeing. We study small open vision-language models that say "yes" to objects that are not in the image.
Details:
Recorded video of at most `10:00`: the slides are planned for `9:30`, which leaves `0:30` of slack. Speakers, as agreed: Manush from the introduction to RQ1, Adwait RQ2, the benchmarks and RQ3, Vignesh from RQ4 to the end. Every number on these slides and in these notes is copied from the final report sections (reports/final/sections/) and registered in docs/pipeline/RESULTS.md (scripts/check_report_numbers.py: 0 unmatched). RQ1 to RQ3 cover all three models; RQ4 covers qwen and llava. On every slide, the lines before Details: are the spoken text of the narration script (reports/final/script.md and script.pdf, timed at `140` words per minute, with the recording plan).

---

Section: Introduction

# Small VLMs say "yes" to objects that are not in the image

Callout: RQ1 | Do false "yes" answers rely less on the image?
Callout: RQ2 | Which layers pass the image to the answer?
Callout: RQ3 | Can the answer pass flag hallucinations?
Callout: RQ4 | Do VCD and PAI reduce them?

- A hallucination here is a "yes" to an absent object on POPE: a false positive (FP)
- Three models: qwen (Qwen2.5-VL-3B), internvl (InternVL3-2B), llava (LLaVA-1.5-7B)

Notes:
Time: `0:45` (clock at end `1:00`)
Speaker: Manush
Ask a small vision-language model whether there is a dog in the image. Even when there is no dog, it sometimes says yes. That is object hallucination. We measure it on POPE: yes-or-no questions about objects in COCO images. A hallucination is a "yes" to an absent object: a false positive, or FP. We test three models: qwen, internvl and llava.
RQ1: do false "yes" answers rely less on the image? RQ2: which layers pass the image to the answer? RQ3: can the answer pass flag hallucinations? RQ4: do two published fixes, VCD and PAI, reduce them?
Details:
Checkpoints: `Qwen2.5-VL-3B-Instruct`, `InternVL3-2B-hf`, `llava-1.5-7b-hf`. The usual explanation for object hallucination is that the language prior overrides weak visual evidence. If that is true, hallucinated answers should change less than correct "yes" answers (true positives, TP) when we degrade, replace or remove the image. Because a hallucinated answer is often a hesitant one, we also ask how much of any difference is simply a difference in confidence. RQ2 asks at which language-model layers the answer position reads the image; RQ3 whether signals from the answer pass flag hallucinated answers better than confidence; RQ4 whether VCD and PAI reduce hallucination against greedy decoding and a yes-rate control. Our proposal planned a layer-targeted variant of PAI for RQ4; it was dropped during Phase 3, and RQ4 evaluates the published methods instead.

---

Section: Method

# We score yes/no from the logits, then change the image

Flow: Image condition + question -> One forward pass of the VLM -> Yes/no logits at the first answer position -> Change vs the original: flip rate, KL, gap shift

- Six image conditions: gray, blur_low, blur_high, shuffle4, random_image, no_image
- POPE: qwen on all 9000 questions; internvl and llava on 1500
- POPE F1 on all 9000 questions matches published values: qwen 85.99 vs 85.9, llava 85.98 vs 85.9

Notes:
Time: `0:55` (clock at end `1:55`)
Speaker: Manush
Our method has one core idea. We do not parse generated text. We run one forward pass and read the yes and no logits at the first answer position. That gives every answer a yes probability and a yes-no margin. Then we change the image and measure how far the answer moves: the flip rate, the KL divergence, and the shift in the yes-no gap.
There are six image conditions, from gray and blur to shuffled patches, a random other image, and no image at all. qwen runs on all 9000 POPE questions; internvl and llava on 1500. Our F1 matches published values: 85.99 versus 85.9 for qwen, and 85.98 versus 85.9 for llava.
Details:
The "yes" logit is a logsumexp over Yes, yes and space-Yes, and the "no" logit the same over the No variants. Logit answers agree with greedy decoding on 69/70 checked questions for qwen, 70/70 for internvl and 70/70 for llava. One letterbox canvas: `448×448` (llava `336×336`). The text-only prompt keeps the words "in the image", so no_image measures the language prior for the same question text. Reliance metrics against the original image: flip rate, KL on the yes/no softmax, yes-no logit-gap shift. POPE asks the same "yes" questions in every split: the 750 "yes" rows of the 1500-question manifest contain only 258 distinct item_keys, so pooled CIs resample whole item_keys. Weights are unquantized and run in `fp16` (internvl's RQ2 knockout runs in `fp32`); qwen and internvl ran on an RTX 5070 Ti Laptop GPU, llava on two Kaggle `T4` GPUs.
POPE baselines against published numbers: qwen on all 9000 questions F1 85.99 vs 85.9 and accuracy 87.19 vs 87.2 (OpenCompass); llava on all 9000 questions F1 85.98 vs 85.9 (mean of splits), every gap from -0.14 to 0.22 points; internvl on 1500 questions F1 87.12 vs 89.6 (InternVL3 report), within 3 points, but the two pooled OpenCompass values (F1 90.1, accuracy 90.3) lie above our CIs. The midterm's llava gap (-2.80 to -3.89 F1 points) came from the 1500-question subset, not from the protocol: on the 1500 subset questions llava's pooled accuracy equals the RQ1 run's (0.843). qwen shows the same subset effect: recall 0.728 on the subset and 0.786 on all 9000 questions. Per split, qwen on all 9000 questions (accuracy, F1, FP): adversarial 0.856, 0.845, 112; popular 0.872, 0.860, 62; random 0.888, 0.875, 16. The published protocols differ from ours (native resolution or tiling, text parsing, prompt suffix).

---

Section: RQ1 · Visual reliance

# Most of the hallucination reliance gap is a margin effect

![](figures/slide_rq1.png)

- Raw: removing the image moves FP less than TP (KL 0.077 vs 0.410, qwen)
- Matched on starting margin, 0.168 (qwen), 0.203 (internvl) and 0.156 (llava) of that gap remain
- Still below zero for qwen and llava; internvl's CI includes zero

Notes:
Time: `1:15` (clock at end `3:10`)
Speaker: Manush
RQ1 asks whether hallucinated answers rely less on the image. Raw, they seem to. When we remove the image, qwen's false positives move much less than its correct "yes" answers: a KL of 0.077 versus 0.410.
But false positives start near the yes-no boundary; they are unsure. Removing the image pulls every answer toward the text-only prior, so confident correct answers have further to move. So we match on the starting margin: we compare each false positive only with correct answers that started at a similar gap.
After matching, the gap shrinks to 0.168 of its raw size for qwen, 0.203 for internvl and 0.156 for llava. It stays below zero for qwen and llava, so a small reliance deficit remains. For internvl, the interval includes zero. Weak visual evidence can itself make an answer unsure, so matching does not separate confidence from image neglect.
Hand-off (Manush to Adwait): Adwait will now show where in the model the image reaches the answer.
Details:
The figure shows the no_image KL contrast, FP minus TP, raw and margin-matched, for all three models; the report's Figure 3 adds the no_image and shuffle4 flip contrasts. Raw KL without the image, FP vs TP: qwen 0.077 vs 0.410 (n_FP = 190), internvl 0.087 vs 0.253 (n_FP = 47), llava 0.095 vs 0.518 (n_FP = 44); n_TP is 3537 for qwen, 615 for internvl and 558 for llava. qwen ran on all 9000 POPE questions to get enough false positives. In the raw contrast, small perturbations also flip FP far more often: shuffle4 qwen 0.379 vs 0.070, internvl 0.277 vs 0.031, llava 0.364 vs 0.075. But FP answers start nearer p(yes) = `0.5`: an answer near `0.5` flips after a smaller push, and removing the image pulls every answer toward the text-only prior, so confident TP answers, which start far from it, move further (qwen's yes-no gap without the image moves by -0.41 logits for FP vs -3.85 for TP).
Margin matching compares each FP only with TP answers that started at a similar yes-no logit gap. The bins are the `5` quantile bins of the FP original gaps, with edges fixed once; TP answers outside the edges are not used (qwen uses 2632 of its 3537 TP, internvl 267 of 615, llava 438 of 558). Matched no_image KL difference, FP − TP: qwen -0.056 [-0.079, -0.035], llava -0.066 [-0.124, -0.022], internvl -0.034 [-0.071, 0.0005], which includes zero. Under gray, blur_high, random_image and no_image, where a matched difference excludes zero, the direction never reverses. With `10` bins, the qwen and llava no_image KL differences shrink but keep their sign (-0.039 [-0.058, -0.021] and -0.045 [-0.105, -0.008]); internvl's do not shrink (KL -0.036 [-0.082, 0.004], null; gap shift 0.22 [0.0013, 0.46]). A small reliance deficit remains in qwen (most removal and replacement cells) and in llava (no_image KL only).
The extra fragility of FP answers is mostly margin too: after matching, the blur_low flip difference is null in all three models (qwen 0.081 [-0.015, 0.189], internvl 0.010 [-0.204, 0.237], llava 0.017 [-0.168, 0.224]), and the shuffle4 flip difference survives only for qwen (0.114 [0.025, 0.201]); the shuffle4 KL excess keeps 0.672 (qwen) and 0.844 (internvl) of its raw size. The random_image flip contrast is an artefact: replacement images contain the queried object more often for qwen FP than TP questions (17/190 vs 86/3537); without them, qwen's random_image flip difference is 0.003 [-0.019, 0.020]. Native resolution vs the canvas (qwen, 300 questions): recall 0.75 vs 0.705, difference 0.045 [-0.045, 0.137], null (McNemar p = 0.146).
Weak visual evidence can itself lower the margin, so matching compares answers at equal confidence; it does not separate confidence from image neglect. No primary cell was fixed in advance: no_image KL is highlighted because it tests the language prior directly and was the midterm's headline contrast; the report's Tables 8 to 10 give every cell. The matched CIs keep the bin edges fixed and are slightly narrow.

---

Section: RQ2 · Layers

# Blocking image access at one layer barely moves the average answer

![](figures/slide_rq2_depth.png)

- Largest mean drop in log p(correct): qwen 0.0113 nats, internvl 0.0040, llava 0.0043
- All three image-access bands meet only at relative depth 0.406-0.417
- Attention maps are descriptive; the knockout carries the causal claim (R2.5)

Notes:
Time: `0:55` (clock at end `4:05`)
Speaker: Adwait
Thanks, Manush. RQ2 asks which layers pass the image to the answer. Attention maps only show where the model looks, so we use a causal test. One layer at a time, we block the answer position from reading the image. Then we measure the drop in the log probability of the correct answer.
The drop is small. The largest mean drop is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava. The bars below mark each model's image-access band, the layers with a clear effect. All three bands meet only at relative depth 0.406 to 0.417. That is a thin overlap, not evidence of a shared stage. Attention maps are descriptive; the knockout carries the causal claim.
Details:
At one language-model layer, we block the answer position's access to the image keys and measure the drop in log p(correct answer). pope_rq2_300 has 300 questions shared by all models: 70 FP of any model plus 230 correct fill. Largest mean drop: qwen 0.0113 nats (layer 8), internvl 0.0040 (layer 11), llava 0.0043 (layer 13). The band is the set of layers whose drop CI excludes zero and is at least `10%` of the largest drop; models are compared on relative depth. The bands pass the cross-family rule, but all three overlap only at relative depth 0.406-0.417: a formal pass of the rule, not evidence of a shared image-access stage. More layers have a negative drop (masking raises log p(correct)) with a CI excluding zero than a positive one, in all three models; the most negative are -0.0672 at internvl layer 16 and -0.0272 at llava layer 14, outside the band by construction. In llava, 30.5% of knockout deltas are exactly zero at `fp16` resolution (qwen 2.5%, internvl 0.0 in `fp32`), so its small effects are partly invisible. internvl ran in `fp32` because its eager `fp16` probe gave NaN/inf logits. Attention maps are descriptive: they show where the answer position looks, not what the model uses; the knockout carries the causal claim (R2.5).

---

Section: RQ2 · Layers

# Knockout moves hallucinated and correct "yes" answers alike

![](figures/slide_rq2_fp.png)

- Some layers push answers toward "yes", others toward "no"
- On the yes-no gap, FP and TP move alike (internvl layer 16: -0.51 vs -0.63 logits)
- Margin-matched, FP and TP differ at 3, 4 and 2 layers, about chance

Notes:
Time: `0:50` (clock at end `4:55`)
Speaker: Adwait
Hallucinations look different at first. On the probability of the correct answer, the knockout effect on false positives is several times larger and changes sign with depth: at qwen layer 8 masking lowers it by 0.088, at internvl layer 16 it raises it by 0.414. But that probability barely moves for confident answers, so the size gap is mostly the metric.
The figure shows the yes-no logit gap instead: filled markers are false positives, open squares correct "yes" answers. They move together. At internvl layer 16 the gap shifts by minus 0.51 logits for false positives and minus 0.63 for true positives. After margin matching, the two differ at only 3, 4 and 2 layers, the triangles, about what chance gives. Knockout moves hallucinated and correct "yes" answers alike.
Details:
Where masking hurts FP, image access supports the correct "no"; where it helps FP, image access pushes toward the hallucinated "yes". FP drops with CIs: qwen layer 8, 0.088 [0.041, 0.133]; internvl layer 11, 0.025 [0.017, 0.033]; llava layer 13, 0.030 [0.020, 0.042]; internvl layer 16, -0.414 [-0.504, -0.330]; llava layer 14, -0.209 [-0.251, -0.168]; qwen layer 25, -0.076 [-0.097, -0.059]; every CI excludes zero. n_FP = 24 for qwen, 47 for internvl and 44 for llava; n_TP = 115 for all three. qwen has 24 FP here, not 23 as in the manifest: one popular-split question flipped from TN to FP under eager attention. The size gap is built into the metric: log p(gt) moves with slope `1−p(gt)`, large for every wrong answer. On the gap shift (masked minus unmasked yes-no logit gap), FP vs TP: internvl layer 16, -0.51 vs -0.63; llava layer 14, -0.33 vs -0.24; qwen layer 25, -0.10 vs -0.11. Layers where the FP minus TP gap shift excludes zero: raw 16 of 36 (qwen), 17 of 28 (internvl), 16 of 32 (llava); margin-matched 3, 4 and 2, against 1.8, 1.4 and 1.6 expected by chance. Matching keeps 14 of 24 qwen FP and 28 of 47 internvl FP, because the lowest-margin FP have no TP to match, so part of the drop is lower power. The expectation stated before the runs (smaller FP drops inside the band) is not borne out in any model. One exception: at llava's last layer, 31, masking moves every answer toward its own prediction. Attention mass is descriptive only: FP vs TP differences are a few hundredths at most; at internvl layer 16 they do not differ (0.011 [-0.011, 0.032]), and at llava layer 14 FP attend more to the image (0.246 vs 0.199).

---

Section: Benchmarks beyond POPE

# Beyond POPE, caption length decides which model looks worst

![](figures/slide_bench.png)

- AMBER yes/no separates the models: qwen 88.4, internvl 85.9, llava 80.9
- internvl writes 618.2 new tokens per AMBER caption on average, qwen 151.1: Hal 73.7 vs 42.9
- At equal length (CHAIR-500) llava vs internvl flips: CHAIR_s 25.2 vs 15.8

Notes:
Time: `0:35` (clock at end `5:30`)
Speaker: Adwait
Before detection, a quick look beyond POPE. On AMBER yes-or-no questions, the models separate: qwen 88.4, internvl 85.9, llava 80.9. On captions, length decides the ranking. internvl writes 618.2 new tokens per AMBER caption on average; qwen writes 151.1. AMBER's Hal score counts captions with any hallucinated object, so it grows with length, and internvl looks worst. At equal length, on CHAIR-500, llava looks worst instead: CHAIR_s 25.2 versus 15.8 for internvl.
Details:
These greedy baselines are the reference for RQ4 and the AMBER test set for the RQ3 detector. The figure plots percent with bootstrap CIs (n = 14216 AMBER yes/no queries, 1004 AMBER descriptions, 500 CHAIR-500 captions). The CIs are per model; we ran no paired test between models. Relation queries are the weakest AMBER category: llava 57.7 vs 89.7 on existence. AMBER Hal counts descriptions with at least one hallucinated object, so it grows with length; llava writes the shortest descriptions (89.6 new tokens). CHAIR-500 captions are cut at `64` new tokens, so it compares the opening of a description; there llava vs internvl flips (AMBER Hal 37.5 vs 73.7). We read AMBER generative only within a model. On CHAIR-500 and on HallusionBench, the qwen and internvl CIs overlap. HallusionBench: llava below both others on all three metrics; MME: only llava vs internvl separated, barely (perception total: internvl 1628.7, qwen 1576.2, llava 1514.1); VQAv2: CIs overlap. No benchmark other than POPE was compared with published values.

---

Section: RQ3 · Detection

# A one-pass detector flags hallucinations as unsure "yes" answers

![](figures/slide_rq3_pope.png)

- Seven answer-pass features beat confidence: qwen 0.948 vs 0.849 (n = 1500, 55 FP)
- Among "yes" answers it equals confidence; reliance and attention features add nothing
- Transfers to AMBER for qwen (0.914) and llava (0.901), not internvl (0.529)

Notes:
Time: `0:50` (clock at end `6:20`)
Speaker: Adwait
RQ3 asks whether we can flag hallucinations cheaply. We train a logistic regression on seven features of the answer pass, such as the yes probability, the entropy and the yes-no gap. It needs no extra forward pass. On held-out POPE images, it beats plain confidence: AUROC 0.948 versus 0.849 for qwen.
But among "yes" answers alone, it only equals confidence. So it works by finding unsure "yes" answers. Reliance and attention features add nothing. It transfers to the AMBER benchmark for qwen, at 0.914, and for llava, at 0.901, but not for internvl, at 0.529.
Hand-off (Adwait to Vignesh): Vignesh will now test whether two published fixes reduce hallucination.
Details:
Logistic regression on the seven answer-pass features (the cheap set: p(yes), top-1 probability, entropy, the yes-no gap and its absolute value, the predicted answer, yes_no_mass), no extra forward pass. The detector trains on the random and popular questions of the train images and is tested on the adversarial questions of the held-out test images. Held-out POPE, FP vs all: qwen 0.948 vs 0.849 for confidence (+0.099 [+0.073, +0.128], n = 1500, 55 FP); internvl 0.889 vs 0.771, llava 0.934 vs 0.810 (n = 248 each; 8 and 10 FP, small n, hollow markers). Reliance features (up to 6 extra forward passes) and attention or logit-lens features add no AUROC over cheap. The gain comes from knowing the answer direction: among "yes" answers the detector equals confidence, qwen -0.0002 [-0.0028, +0.0027] (n = 647). Top-1 confidence does not know whether the answer was "yes"; a confidence baseline that knows the answer direction was not run. This matches the margin-matched reading of RQ1. For any error, cheap minus confidence is +0.001 [-0.016, +0.017] for qwen (n = 1500). Precision at `90%` recall is low (qwen cheap 0.265 [0.120, 0.356]), so most flagged answers are not hallucinations.
AMBER (all 14216 yes/no queries, never used in training): qwen 0.914 vs 0.778 for confidence (+0.136 [+0.126, +0.146]), llava 0.901 vs 0.724 (+0.178 [+0.168, +0.188]). internvl falls to chance (0.529; confidence 0.792): for 0.286 of AMBER queries, the yes/no probability mass lies below its POPE training range (cheap set; the onepass set also has shifted logit-lens features). Clipping the test features to the training range restores 0.872 (a post-hoc sensitivity variant, not the detector). For any error, confidence beats every trained detector on AMBER in all three models (cheap minus confidence from -0.081 to -0.335). AMBER's FP label includes attribute and relation queries, broader than the POPE existence questions.

---

Section: RQ4 · Mitigation

# We test two published decoding fixes against a yes-rate control

Callout: VCD | contrasts the answer with one from a noised image
Callout: PAI | boosts attention to the image, then guides against a text-only pass
Callout: Control | shifts greedy decoding to the method's yes rate, with no image information

- qwen and llava, against greedy decoding: POPE (8500 questions) and six more benchmarks
- Published LLaVA-1.5 settings, nothing tuned; paired comparisons on the same items

Notes:
Time: `0:40` (clock at end `7:00`)
Speaker: Vignesh
Thanks, Adwait. RQ4 tests two published decoding fixes. VCD contrasts the answer with one from a noised image. PAI boosts attention to the image, then guides the answer against a text-only pass. We add a control. It shifts greedy decoding to the method's yes rate, with no image information. So a method that only shifts the yes rate cannot beat it. We run qwen and llava against greedy decoding, on 8500 POPE questions and six more benchmarks. We use the published LLaVA-1.5 settings, tune nothing, and compare on the same items.
Details:
VCD (Leng et al., 2024): a second forward pass sees a noised image (`500` steps of a `1000`-step forward diffusion); the scores are (1 + α) · l − α · l′ with α = `1`, and the plausibility cutoff is β = `0.2`. PAI (Liu, Zheng and Chen, 2024): in the LLM layers from `2` to the last, the newest query row's scores on the image keys become s + α · |s| with α = `0.2`, then classifier-free guidance against a text-only pass with γ = `1.1`. These are the published LLaVA-1.5 settings; qwen runs them unchanged, and nothing was tuned. The rebalancing control adds one constant to greedy's yes-no logit gap so that its yes rate matches the method's on the same items; it uses no image information, so a method that only shifts the yes rate cannot beat it. internvl was a stretch goal for RQ4 and was not run. POPE: the 8500 questions of pope_full_9000 outside pope_tune_500. The six other benchmarks: MME perception, HallusionBench, AMBER yes/no and captions, CHAIR-500 and VQAv2-1000. Protocol differences from the papers: our prompt and canvas, logit answers instead of text parsing, one seeded draw per question (VCD reports the mean of five runs), the Hugging Face conversion of the checkpoint, and the official-script settings.

---

Section: RQ4 · Mitigation

# VCD lowers POPE accuracy and loses to a yes-rate shift

![](figures/slide_rq4.png)

- VCD minus greedy, POPE: qwen -0.85, llava -1.42 points; minus the control: -1.14, -1.81
- PAI ≈ greedy: its attention boost starts after the yes/no answer token
- Captions: both raise qwen's CHAIR_s (+4.40, +6.00); one gain: VCD on llava HallusionBench (+3.96)

Notes:
Time: `1:20` (clock at end `8:20`)
Speaker: Vignesh
The results are negative. VCD lowers POPE accuracy. Against greedy decoding, it loses 0.85 points for qwen and 1.42 for llava. Against the yes-rate control, it loses 1.14 and 1.81. So a constant shift that uses no image beats VCD's image contrast. The figure shows each method minus greedy, with paired confidence intervals.
PAI is almost identical to greedy. The reason is simple. Under the official code, its attention boost starts after the yes or no token, so the boost never reaches the answer.
On captions of equal length, both methods make qwen worse: CHAIR_s rises by 4.40 with VCD and 6.00 with PAI. VCD also fails our VQAv2 regression check in both models. The one gain is VCD on llava's HallusionBench pair accuracy: +3.96 points.
Why do we disagree with the VCD paper? Its main POPE gains are measured against sampled decoding. Under our protocol, llava's greedy accuracy is already above the published VCD accuracy, though with a different prompt and scoring.
Details:
The figure shows VCD and PAI minus greedy with paired CIs, in points, on four of the seven headline metrics; the report's Figure 13 has all seven (MME in points of the perception total) and the regression bounds. VCD minus greedy, pooled (n = 8500): qwen -0.85 [-1.32, -0.30], llava -1.42 [-2.13, -0.73] points; VCD minus control: qwen -1.14 [-1.65, -0.61], llava -1.81 [-2.53, -1.14]. PAI minus greedy: +0.00 [-0.15, +0.14] (qwen), +0.04 [-0.11, +0.19] (llava); discordant answers 9/9 and 10/7. Under the official code, PAI's attention boost starts at the second generated token, after the yes/no answer. VCD lands within about 1 point of published llava POPE accuracy and F1 in most cells, but its precision and recall miss the published values; PAI's match tests only our harness, since greedy alone matches it too. VCD's main published POPE gains are measured against sampled decoding; the VCD paper also reports a greedy variant in an ablation, which we did not compare. Under our protocol greedy scores higher: llava greedy accuracy on the 8500 questions is 88.57, 87.29 and 85.07 per split, above the published VCD accuracy (87.73, 85.38, 80.88), though with a different prompt, scoring and question selection. A constant shift of greedy to a yes ratio of `0.5` alone raises qwen's pooled accuracy by 1.04 points [0.11, 1.94] (n = 9000); it uses POPE's known yes share, and in the adversarial split it gains nothing. VCD's question-specific changes on top of its yes shift are therefore net wrong. PAI beats its control for qwen (+0.12 [+0.01, +0.25]), but PAI itself equals greedy, and the control's own small change is null.
Beyond POPE: qwen CHAIR-500 CHAIR_s at equal length (greedy 11.60): VCD +4.40 [+1.19, +7.80], PAI +6.00 [+2.60, +9.40] (n = 500); llava CHAIR_s unchanged: VCD +1.00 [-3.60, +5.21], PAI -0.60 [-4.21, +3.20]. llava AMBER (run after the freeze, all methods at about the greedy length): VCD Hal +5.68 [+1.99, +9.27], PAI CHAIR -1.19 [-1.89, -0.39] (n = 1004). qwen AMBER Hal: PAI +4.38 [+1.20, +7.77] at the greedy length; VCD +13.55 [+10.36, +16.73] with much longer descriptions (245.1 vs 151.1 new tokens), so confounded by length (n = 1004). VCD fails the VQAv2 regression check in both models (-3.63 and -6.09 points, n = 1000); PAI passes all four checks; qwen's VCD MME point estimate (-29.7) is beyond the bound of 20 points. The one gain: VCD on llava's HallusionBench pair accuracy, +3.96 [+1.68, +6.36] over greedy and +3.74 [+1.32, +6.39] over the control (n = 1129). VCD's captions and VQAv2 answers are sampled from its scores, as published, so those comparisons mix the contrast with sampling. PAI's settings were published for the `32`-layer LLaVA-1.5, and qwen runs them unchanged. llava's AMBER runs with VCD and PAI are missing. VCD adds about as much time per yes/no item as greedy takes (qwen POPE 0.1334 s greedy, +0.1413 s).

---

Section: Conclusion

# Together: a hallucinated "yes" is mainly an unsure answer

- RQ1, RQ3: after margin matching only a small reliance deficit remains; detectors work by finding unsure "yes" answers
- RQ2: blocking image access at one layer moves the average answer little
- RQ4: VCD loses to a yes-rate shift that uses no image; PAI does not reach the answer token

*Limits: three small models, POPE yes/no existence questions on COCO, one prompt and one canvas, few FP per model*

Notes:
Time: `0:50` (clock at end `9:10`)
Speaker: Vignesh
Putting it together. Across RQ1 and RQ3, a hallucinated "yes" looks mainly like an unsure answer. After margin matching, only a small reliance deficit remains. Detectors work by finding unsure "yes" answers. In RQ2, blocking image access at one layer moves the average answer little. In RQ4, VCD loses to a yes-rate shift that uses no image, and PAI does not reach the answer token.
This reading fits all four results, but none of them proves it. Weak visual evidence can itself make an answer unsure. Our limits: three small models, POPE existence questions on COCO, one prompt and one canvas, and few false positives per model.
Details:
This reading is consistent with all four results, but none of them proves it: the RQ1 residual is small but not zero in qwen and llava, matching is coarse, finer matching shrinks the qwen and llava residuals but not internvl's, and weak visual evidence can itself make an answer unsure, so matching does not separate confidence from image neglect. RQ2's margin-matched gap-shift contrast keeps only 14 of 24 qwen FP and 28 of 47 internvl FP. Greedy's yes ratio on the 8500 RQ4 questions (qwen 41.32, llava 43.02 percent) is below the share of "yes" questions in POPE, so any method that raises the yes rate can gain pooled accuracy without reading the image better (not in the adversarial split). Our VCD result under greedy decoding is consistent with Yin et al. (2025). Evaluation details changed conclusions three times: the sample (llava's midterm gap), the caption length (AMBER Hal) and the prompt format (the internvl detector, PAI).
Limitations and null results, kept as found (I5): three small models (2B to 7B); few FP: 47 (internvl) and 44 (llava) on 1500 questions, 8 and 10 in the RQ3 test split; the RQ2 knockout is single-layer and answer-position only; missing: internvl in RQ4, and the layer-targeted PAI (R4.4), which was dropped; no method improves POPE over greedy, and reliance features do not help detection. We report many cells per model, condition, metric, split and method without a multiple-comparison correction; single cells that reach significance against the general pattern are reported but not interpreted. The native-resolution check covers only 300 questions.

---

Section: Takeaway

# Test mitigations against greedy decoding and a yes-rate control

Callout: Paper | reports/final/paper.pdf
Callout: Full report | reports/final/report.pdf
Callout: Code | the project repository; every number traced in docs/pipeline/RESULTS.md

- Compare hallucinated and correct answers at equal confidence
- Report caption length next to caption hallucination

Notes:
Time: `0:20` (clock at end `9:30`)
Speaker: Vignesh
Our takeaway is for anyone who evaluates hallucination. Compare hallucinated and correct answers at equal confidence. Test mitigations against greedy decoding and a yes-rate control. Report caption length next to caption hallucination. The paper, the full report and the code are listed here. Thank you for watching.
Details:
Close and thank the viewers. The paper (reports/final/paper.pdf) is the short submission; the full technical report (reports/final/report.pdf) has every table, figure and per-cell result; the repository README gives the setup (Windows CUDA, macOS MPS, Kaggle) and one command per experiment, and docs/pipeline/RESULTS.md lists every reported number with the file and the command that produced it. The planned `9:30` leaves `0:30` of slack within the `10:00` limit.
