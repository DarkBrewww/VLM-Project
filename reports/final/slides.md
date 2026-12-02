Kind: title
Footer: Looking Without Seeing · `CSE 590` final project

# Looking Without Seeing

Object hallucination in small open VLMs

Small VLMs say "yes" to objects that are not in the image

Adwait Mali · Manush Patel · Vignesh Mulbagal Venkataravanappa

`CSE 590` · Final project video

![](figures/slide_qualitative.png)

Callout: RQ1 | Rely less on image?
Callout: RQ2 | Which layers?
Callout: RQ3 | Can we detect it?
Callout: RQ4 | Do fixes help?

Notes:
Time: `1:00` (clock at end `1:00`)
Speaker: Manush
Hi, I am Manush Patel. With Adwait Mali and Vignesh Mulbagal Venkataravanappa, I will present Looking Without Seeing.
Here is a real example from POPE. Asked whether there is a backpack in this photo, qwen says yes, but there is no backpack. That is object hallucination. And when we remove the image, its yes probability for the backpack barely moves, while for the person, who is really there, it falls to the yes-no boundary. A fixed rule picked this typical case, not the most striking one.
So does the model ignore the image when it hallucinates? We test that in three small open models, qwen, internvl and llava, with four questions. RQ1: do hallucinated answers rely less on the image? RQ2: which layers pass the image to the answer? RQ3: can we detect hallucinations? RQ4: do published fixes help?
Details:
Recorded video of `5:00` to `7:00` (course format): `6` slides planned for `6:00`, which leaves slack for the hand-offs. Speakers, as agreed: Manush slides `1` and `2`, Adwait `3` and `4`, Vignesh `5` and `6`. Every number on these slides and in these notes is copied from the final report sections (reports/final/sections/, reports/final/paper/) and registered in docs/pipeline/RESULTS.md (scripts/check_report_numbers.py: 0 unmatched). On every slide, the lines before Details: are the spoken text of the narration script (reports/final/script.md and script.pdf, timed at `140` words per minute, with the recording plan).
The example (figures/slide_qualitative.png, scripts/make_figures.py) is chosen by a fixed rule, not by hand: among qwen's FP on pope_full_9000, the one whose original p(yes) is the median of all FP, and the TP on the same image and split with the highest p(yes). Here: "Is there a backpack in the image?" (no backpack; qwen says yes) and "Is there a person in the image?" on image COCO_val2014_000000418471. The bars are qwen's p(yes) with the image and with the image removed (no_image), read from results/qwen/rq1/rows.csv; the pixels come from the POPE dataset through the frozen manifest. One example shows the raw contrast only: after margin matching, only a small reliance gap remains (slide `4`).
Checkpoints: `Qwen2.5-VL-3B-Instruct`, `InternVL3-2B-hf`, `llava-1.5-7b-hf`. A hallucination here is a "yes" to an absent object on POPE (yes/no questions about COCO objects): a false positive (FP); a correct "yes" is a true positive (TP). The usual explanation for object hallucination is that the language prior overrides weak visual evidence. If that is true, hallucinated answers should change less than correct "yes" answers when we degrade, replace or remove the image. Because a hallucinated answer is often a hesitant one, we also ask how much of any difference is simply a difference in confidence. RQ1 to RQ3 cover all three models; RQ4 covers qwen and llava.

---

Section: Method

# We score yes/no from logits, then change one step per question

Flow: Image + question -> One forward pass of the VLM -> Yes/no logits at the first answer position -> Answer: yes or no

Callout: RQ1 | Counterfactual images: gray, blur, shuffle, random, none
Callout: RQ2 | Knock out image access at one layer
Callout: RQ3 | Detector on features of this pass
Callout: RQ4 | VCD and PAI against a yes-rate control

- qwen (Qwen2.5-VL-3B) · internvl (InternVL3-2B) · llava (LLaVA-1.5-7B)

Notes:
Time: `0:45` (clock at end `1:45`)
Speaker: Manush
Our method in one diagram. We do not parse generated text. One forward pass gives the yes and no logits at the first answer position, so every answer has a yes probability and a yes-no margin. Each research question changes one step. RQ1 changes the image: gray, blur, shuffled patches, a random image, or none. RQ2 blocks the answer from reading the image at one layer. RQ3 trains a detector on features of this pass. RQ4 changes decoding with VCD and PAI, against a control that only shifts the yes rate.
Hand-off (Manush to Adwait): Adwait will now show how we solved our midterm roadblocks.
Details:
The "yes" logit is a logsumexp over Yes, yes and space-Yes, and the "no" logit the same over the No variants. Logit answers agree with greedy decoding on 69/70 checked questions for qwen, 70/70 for internvl and 70/70 for llava. One letterbox canvas: `448×448` (llava `336×336`). Weights are unquantized and run in `fp16` (internvl's RQ2 knockout runs in `fp32`); qwen and internvl ran on an RTX 5070 Ti Laptop GPU, llava on two Kaggle `T4` GPUs. POPE: qwen on all 9000 questions; internvl and llava on 1500. POPE F1 on all 9000 questions matches published values: qwen 85.99 vs 85.9, llava 85.98 vs 85.9.
RQ1: six image conditions (gray, blur_low, blur_high, shuffle4, random_image, no_image); the text-only prompt keeps the words "in the image", so no_image measures the language prior for the same question text. Reliance metrics against the original image: flip rate, KL on the yes/no softmax, yes-no logit-gap shift. RQ2: at one language-model layer, we block the answer position's access to the image keys and measure the change of the answer (pope_rq2_300: 300 questions shared by all models). Attention maps are descriptive; the knockout carries the causal claim (R2.5). RQ3: logistic regression on the seven answer-pass features (the cheap set: p(yes), top-1 probability, entropy, the yes-no gap and its absolute value, the predicted answer, yes_no_mass), no extra forward pass, trained and tested on disjoint POPE images. RQ4: VCD contrasts the answer with one from a noised image; PAI boosts attention to the image, then guides against a text-only pass; both at the published LLaVA-1.5 settings, nothing tuned. The rebalancing control adds one constant to greedy's yes-no logit gap so that its yes rate matches the method's on the same items; it uses no image information, so a method that only shifts the yes rate cannot beat it.

---

Section: Midterm roadblocks

# Every roadblock from our midterm now has a fix and a result

Columns: Midterm roadblock | What we did | Outcome

Flow: **Margin confound** -> Margin-matched FP vs TP (RQ1, RQ2) -> Gap mostly margin
Flow: **Few FP per split** -> qwen on all 9000; pooled bootstrap -> 190 qwen FP
Flow: **POPE only** -> AMBER, CHAIR-500, HallusionBench, MME, VQAv2 -> Caption length decides ranking
Flow: **RQ3, RQ4 only planned** -> Detector; VCD, PAI vs yes-rate control -> Detector works; no fix beats greedy consistently

Notes:
Time: `1:00` (clock at end `2:45`)
Speaker: Adwait
Thanks, Manush. Our midterm report named four roadblocks. First, a margin confound. Hallucinated answers start closer to the yes-no boundary, so they could move less just because they are unsure. We now compare each false positive only with correct answers that started at a similar margin, in RQ1 and now also in RQ2.
Second, too few false positives per split: qwen had only 23 on 1500 questions. We ran qwen on all 9000 POPE questions, which gives 190, and pooled the splits with a bootstrap that resamples whole items.
Third, POPE was our only benchmark. We added AMBER, CHAIR-500, HallusionBench, MME and VQAv2, and found that caption length decides which model looks worst. Fourth, RQ3 and RQ4 were only plans. Both are done: the detector works, and neither fix beats greedy decoding consistently.
Details:
The roadblocks are the ones our midterm report named (its Caveats, Limitations and Next steps). Margin confound: FP answers start nearer p(yes) = `0.5` than TP answers, and an answer near `0.5` flips after a smaller push, so lower KL and higher flip rates could follow from the margin alone. The margin-matched RQ1 analysis was added after the midterm (Oct 27-28): each FP is compared only with TP answers in the same quantile bin of the original yes-no gap (`5` bins). The RQ2 margin-matched analysis (Adwait, scripts/analyze_rq2_margin_matched.py) applies the same matching to the knockout and uses the signed yes-no gap shift as its primary metric, the logit-difference metric the midterm proposed instead of log p(gt), which saturates for confident answers. Few FP: on pope_analysis_1500, qwen had 16, 6 and 1 FP per split (23 pooled), internvl 47 and llava 44 pooled; per-split contrasts with fewer than 10 FP are not interpretable. qwen on all 9000 POPE questions has 190 FP (112, 62 and 16 per split). POPE reuses each image's "yes" questions in all three splits (the 750 "yes" rows of the 1500-question manifest contain only 258 distinct item_keys), so pooled CIs resample whole item_keys. The 9000-question runs also explain the midterm's llava gap: F1 was -2.80 to -3.89 points below the published values on the 1500-question subset, and 85.98 vs 85.9 on all 9000 questions, so the gap came from the subset, not from the protocol. Beyond POPE: AMBER yes/no (n = 14216 queries) and descriptions (1004), CHAIR-500 captions (500), HallusionBench, MME and VQAv2-1000; AMBER Hal grows with caption length, so CHAIR-500 at equal length reverses the llava vs internvl ranking. RQ3 and RQ4, planned at the midterm, are done; the layer-targeted PAI variant (R4.4) was dropped, and RQ4 evaluates the published methods instead.

---

Section: Final results I · RQ1 and RQ2

# Most of the hallucination reliance gap is a margin effect

![](figures/slide_rq1.png)

- Matched: 0.156-0.203 of the gap remains
- RQ2 (causal knockout; attention descriptive), matched gap shift: FP ≠ TP at 3/36, 4/28, 2/32 layers; lowest-margin FP unmatched

Notes:
Time: `1:10` (clock at end `3:55`)
Speaker: Adwait
Raw, hallucinations seem to ignore the image. Without it, qwen's false positives move much less than its correct "yes" answers: a KL of 0.077 versus 0.410. But false positives start near the boundary; confident answers have further to move. After matching on the starting margin, only 0.168 of the gap remains for qwen, 0.203 for internvl and 0.156 for llava. A small deficit stays for qwen and llava; for internvl, the interval includes zero. Matching cannot tell whether weak evidence made the answer unsure.
In RQ2, attention maps only show where the model looks; our causal test, a knockout, blocks the answer from the image at one layer. Matched on margin, the shift of the yes-no gap differs between false and correct answers at only 3 of 36, 4 of 28 and 2 of 32 layers, close to chance. Caveat: the least confident false positives have no match, so qwen keeps 14 of its 24.
Hand-off (Adwait to Vignesh): Vignesh will now show the benchmarks, the detector and the fixes.
Details:
The figure shows the no_image KL contrast, FP minus TP, raw and margin-matched, for all three models. Raw KL without the image, FP vs TP: qwen 0.077 vs 0.410 (n_FP = 190), internvl 0.087 vs 0.253 (n_FP = 47), llava 0.095 vs 0.518 (n_FP = 44); n_TP is 3537 for qwen, 615 for internvl and 558 for llava. Removing the image pulls every answer toward the text-only prior, so confident TP answers, which start far from it, move further (qwen's yes-no gap without the image moves by -0.41 logits for FP vs -3.85 for TP). Matched no_image KL difference, FP − TP: qwen -0.056 [-0.079, -0.035], llava -0.066 [-0.124, -0.022], internvl -0.034 [-0.071, 0.0005], which includes zero; that is 0.168 (qwen), 0.203 (internvl) and 0.156 (llava) of the raw gap. TP answers outside the bin edges are not used (qwen uses 2632 of its 3537 TP, internvl 267 of 615, llava 438 of 558). Weak visual evidence can itself lower the margin, so matching compares answers at equal confidence; it does not separate confidence from image neglect. The matched CIs keep the bin edges fixed and are slightly narrow.
RQ2 (single-layer knockout of the image keys for the answer position, pope_rq2_300): the largest mean drop in log p(correct) is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava. Raw FP effects are larger and change sign with depth (qwen layer 8: 0.088; internvl layer 16: -0.414; llava layer 14: -0.209). Margin-matched FP vs TP (5 quantile bins of the FP unmasked gap; cluster bootstrap by item_key): on the primary signed yes-no gap shift, layers whose CI excludes 0 fall from 16 of 36 raw to 3 of 36 matched for qwen (expected by chance 1.8), from 17 of 28 to 4 of 28 for internvl (1.4) and from 16 of 32 to 2 of 32 for llava (1.6). On the knockout drop (log p(gt)), many layers remain: 18 of 36, 16 of 28 and 21 of 32. Caveat: the lowest-margin FP bins have no TP in qwen and internvl (TP per bin 0/0/11/11/47 and 0/0/4/5/34), so the matched contrast drops those FP: qwen uses 14 of 24 FP, internvl 28 of 47, llava 44 of 44; fewer significant layers is partly lower power. Attention maps are descriptive: they show where the answer position looks, not what the model uses; the knockout carries the causal claim (R2.5). In llava, 30.5% of knockout deltas are exactly zero at `fp16` resolution, so its small effects are partly invisible.

---

Section: Final results II · Benchmarks, RQ3, RQ4

# Neither fix beats greedy; a cheap detector finds unsure answers

Callout: 0.948 vs 0.849 | RQ3 AUROC, qwen: detector vs confidence | qwen

![](figures/slide_rq4.png)

- VCD vs greedy on POPE: -0.85 (qwen), -1.42 (llava) points
- PAI ≈ greedy; gains only in two llava cells

Notes:
Time: `1:10` (clock at end `5:05`)
Speaker: Vignesh
Thanks, Adwait. First, the benchmarks beyond POPE. On AMBER captions, internvl looks worst, but it writes 618.2 new tokens per caption on average, against 151.1 for qwen, and AMBER's Hal score grows with length. At equal length, on CHAIR-500, llava looks worst instead.
RQ3: a logistic regression on seven features of the answer pass flags hallucinations with an AUROC of 0.948 for qwen, against 0.849 for confidence alone. But among "yes" answers it only equals confidence: it works by finding unsure "yes" answers.
RQ4, in the figure, is negative. VCD lowers POPE accuracy, by 0.85 points for qwen and 1.42 for llava, and it loses to a yes-rate shift that uses no image. PAI changes almost nothing, because its attention boost starts after the answer token. Both raise qwen's caption hallucination at equal length. The only gains are two llava cells: VCD on HallusionBench pairs, by 3.96 points, and PAI on AMBER captions, where it lowers CHAIR by 1.19.
Details:
The figure shows VCD and PAI minus greedy with paired CIs, in points, on four of the seven headline metrics; the report's Figure 13 has all seven. VCD minus greedy, pooled (n = 8500): qwen -0.85 [-1.32, -0.30], llava -1.42 [-2.13, -0.73] points; VCD minus control: qwen -1.14 [-1.65, -0.61], llava -1.81 [-2.53, -1.14]. PAI minus greedy: +0.00 [-0.15, +0.14] (qwen), +0.04 [-0.11, +0.19] (llava). Under the official code, PAI's attention boost starts at the second generated token, after the yes/no answer. qwen CHAIR-500 CHAIR_s at equal length (greedy 11.60): VCD +4.40 [+1.19, +7.80], PAI +6.00 [+2.60, +9.40] (n = 500). VCD fails the VQAv2 regression check in both models (-3.63 and -6.09 points, n = 1000). The gains: VCD on llava's HallusionBench pair accuracy, +3.96 [+1.68, +6.36] over greedy (n = 1129), and PAI on llava's AMBER captions at about the greedy length, CHAIR -1.19 [-1.89, -0.39] and Cover +1.30 [+0.59, +2.02] (n = 1004), not seen on CHAIR-500. VCD's main published POPE gains are measured against sampled decoding; under our protocol llava's greedy accuracy is above the published VCD accuracy, though with a different prompt, scoring and question selection. llava's AMBER runs with VCD and PAI were made after the freeze: VCD lowers AMBER accuracy by 2.62 [2.16, 3.07] (n = 14216) and raises Hal by 5.68 [1.99, 9.27]; internvl was not run in RQ4.
RQ3: held-out POPE, FP vs all: qwen 0.948 vs 0.849 for confidence (+0.099 [+0.073, +0.128], n = 1500, 55 FP); internvl 0.889 vs 0.771, llava 0.934 vs 0.810 (n = 248 each; 8 and 10 FP, small n). Among "yes" answers the detector equals confidence, qwen -0.0002 [-0.0028, +0.0027] (n = 647); reliance and attention features add no AUROC over the cheap set. AMBER transfer: qwen 0.914, llava 0.901, internvl 0.529 (chance). Benchmarks: AMBER yes/no separates the models (qwen 88.4, internvl 85.9, llava 80.9); internvl writes 618.2 new tokens per AMBER caption on average, qwen 151.1 (Hal 73.7 vs 42.9); at equal length (CHAIR-500) llava vs internvl flips: CHAIR_s 25.2 vs 15.8. We read AMBER generative only within a model.

---

Section: Conclusion and future scope

# A hallucinated "yes" is mainly an unsure answer

**Takeaway:** compare at equal confidence; test fixes against greedy and a yes-rate control

## Future scope

- Knock out windows of layers
- Larger models, other prompts, beyond POPE
- Fixes that act at the answer token

*Full report: reports/final/report.pdf · Code: the submitted zip · Every number: docs/pipeline/RESULTS.md*

Notes:
Time: `0:55` (clock at end `6:00`)
Speaker: Vignesh
Putting it together: a hallucinated "yes" is mainly an unsure answer. After margin matching, little of the reliance gap remains, the detector finds unsure "yes" answers, and VCD loses to a shift that uses no image. This fits all four results, but none of them proves it, since weak visual evidence can itself make an answer unsure.
Our takeaway for evaluation: compare hallucinated and correct answers at equal confidence, and test every fix against greedy decoding and a yes-rate control. For future work, we would knock out windows of layers, test larger models and other prompts beyond POPE, and design fixes that act at the answer token. The report and the code, with every number traced to its command, are listed here. Thank you for watching.
Details:
This reading is consistent with all four results, but none of them proves it: the RQ1 residual is small but not zero in qwen and llava, matching is coarse, and weak visual evidence can itself make an answer unsure, so matching does not separate confidence from image neglect. Greedy's yes ratio on the 8500 RQ4 questions (qwen 41.32, llava 43.02 percent) is below the share of "yes" questions in POPE, so any method that raises the yes rate can gain pooled accuracy without reading the image better. Our VCD result under greedy decoding is consistent with Yin et al. (2025).
Future scope, from the reports' limitations: the knockout is single-layer and acts on the answer position only, and multi-layer windows were not tested; three small models (2B to 7B), one prompt and one canvas, and RQ1 to RQ3 rest on POPE existence questions, so the results may not hold for larger models or other protocols; under the single-word prompt PAI's boost never reaches the answer token, the layer-targeted PAI (R4.4) was dropped, internvl was not run in RQ4, and llava's AMBER runs with VCD and PAI are missing. Null and negative results are kept as found (I5). The submitted course report is the short paper in the course template; the full technical report (reports/final/report.pdf) has every table, figure and per-cell result; the README gives the setup and one command per experiment, and docs/pipeline/RESULTS.md lists every reported number with the file and the command that produced it.
