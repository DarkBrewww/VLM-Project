# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa**

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We study Qwen2.5-VL-3B (qwen), InternVL3-2B (internvl) and LLaVA-1.5-7B (llava) with one harness that scores yes/no answers from the answer logits. **RQ1:** removing the image moves hallucinated "yes" answers (FP) far less than correct ones (TP), but FP answers start nearer p(yes) = `0.5`. Against TP answers of a similar starting margin, only 0.168, 0.203 and 0.156 of the no-image KL difference remain: a small reliance deficit in qwen and llava. **RQ2:** blocking the answer's access to the image at one layer barely changes it (largest mean drop 0.0113 nats). **RQ3:** a detector on the answer pass flags FP better than confidence (test AUROC 0.948 vs 0.849 for qwen) only because it knows the answer direction. **RQ4:** VCD lowers POPE accuracy and loses to a control that only shifts the yes rate; PAI leaves it unchanged; on captions of equal length, both raise qwen's hallucination. Hallucinated answers are mainly low-confidence answers.

## 1 Introduction

Object hallucination is a VLM describing or confirming an object that is not in the image; on POPE (Li et al., 2023) it is a "yes" to "Is there a fork in the image?" when there is none. A common explanation is that the language model's prior overrides weak visual evidence. We test it by measuring *visual reliance*, how much an answer changes when the image is degraded, replaced or removed, and we ask how much of any difference is simply a difference in confidence.

- **RQ1.** Do hallucinated "yes" answers (false positives, FP) rely on the image less than correct ones (true positives, TP), also at matched starting confidence?
- **RQ2.** At which language-model layers does the answer read the image, does this differ for hallucinated answers, and is it consistent across model families?
- **RQ3.** Can answer-pass, reliance, attention and logit-lens features flag hallucinated answers better than the model's confidence, also on another benchmark?
- **RQ4.** Do VCD and PAI reduce hallucination relative to greedy decoding, without hurting general ability, and beyond a control that only rebalances the yes/no answers?

**Contributions.** (i) A per-question reliance analysis under six image counterfactuals for three model families, raw and margin-matched; the matching changes the conclusion. (ii) A single-layer knockout map of where the answer reads the image. (iii) A detector tested on held-out images and on AMBER. (iv) A paired evaluation of VCD and PAI against greedy decoding and a matched yes-rate control. This paper condenses our full technical report (`reports/final/report.pdf` in the project repository; *the full report*), which has every table and null result.

## 2 Related work

**Measuring hallucination.** CHAIR (Rohrbach et al., 2018) counts hallucinated objects in captions. POPE (Li et al., 2023) polls balanced yes/no questions whose absent objects are sampled at random, by frequency (popular) or by co-occurrence (adversarial). AMBER (Wang et al., 2023) scores captions and yes/no questions without an LLM judge, and HallusionBench (Guan et al., 2024) also scores question pairs. MME (Fu et al., 2023) and VQAv2 (Goyal et al., 2017) measure general ability.

**Language priors and counterfactual inputs.** VCD (Leng et al., 2024) contrasts the outputs for the real and a distorted image to suppress prior-driven answers, although its gains may come from other factors (Yin et al., 2025); VES-RFT (Hou et al., 2026) rewards sensitivity to visual evidence during fine-tuning. Our counterfactual images instead *measure* reliance per question.

**Attention and mechanism.** PAI (Liu, Zheng and Chen, 2024) strengthens attention to image tokens at inference time. Attention knockout blocks attention edges at one layer to find where information flows (Geva et al., 2023); Zhang et al. (2025) trace how image information reaches the answer in multimodal models. The logit lens (nostalgebraist, 2020) reads hidden states through the unembedding, and Jiang et al. (2025) use it to edit vision-language representations against hallucination. Our RQ2 knocks out the image keys at the answer position; our RQ3 detector uses logit-lens features.

## 3 Setup

Literals in `code` are method parameters set in code or in the specification, not results.

**Models and scoring.** We study `Qwen2.5-VL-3B-Instruct` (qwen; Bai et al., 2025), `InternVL3-2B` (internvl; Zhu et al., 2025) and `LLaVA-1.5-7B` (llava; Liu et al., 2024 [L15]) through one Hugging Face Transformers harness, with every image letterboxed onto one square canvas (`448×448`; llava `336×336`) and unquantized, unmodified `fp16` weights (internvl `fp32` in RQ2). qwen and internvl ran on an RTX 5070 Ti Laptop GPU, llava on two Kaggle `T4` GPUs. The prompt is the image and `<question>\nAnswer the question using a single word.` At the first answer position, the "yes" logit is the logsumexp over `Yes`, `yes` and ` Yes` (the "no" logit likewise), p(yes) is their two-way softmax, and the *yes-no gap* is their difference, whose distance from zero is the answer's *margin*. Generative benchmarks are decoded greedily. Samples come from frozen manifests, and every number in this paper is traced to a script output through a results registry.

**POPE and counterfactual images.** `pope_full_9000` holds all 9000 POPE questions and `pope_analysis_1500` 500 balanced questions per split. Each "yes" question recurs in all three splits, so pooled statistics cluster by *item_key* (image plus question). Six conditions replace the `original` canvas: `gray`, `blur_low`, `blur_high`, `shuffle4` (a `4×4` tile permutation), `random_image` (another POPE image) and `no_image` (text only, with the question unchanged, so it measures the language prior).

**Reliance and margin matching.** Against `original` we measure the *flip rate*, the *KL*(original ‖ counterfactual) on the two-way softmax in nats, and the *gap shift* in logits. The primary contrast is FP vs TP, since both groups said "yes". FP answers start closer to p(yes) = `0.5`, and how far an answer moves depends on where it starts, so the *margin-matched* contrast compares each FP only with TP answers in the same quantile bin of the original gap (`5` bins of the FP gaps, weighted by their FP share). Our registry and Figure 1 call it *confidence-matched*.

**Benchmarks and statistics.** Six further benchmarks are used whole (Table 1): MME perception (2114 questions), HallusionBench (1129; pair accuracy needs a question right on every figure), AMBER discriminative (14216) and generative (1004 descriptions; Hal is the share with a hallucinated object), CHAIR-500 (500 COCO images outside POPE, `64` new tokens) and VQAv2-1000 (1000). All intervals are `95%` percentile bootstrap CIs (`1000` replicates, seed `0`), clustered by item_key when pooled over POPE splits and paired for method comparisons.

**Table 1.** Greedy baselines in percent (MME perception total in points, max `2000`), `95%` bootstrap CIs. POPE: pooled, all 9000 questions for qwen and llava, 1500 for internvl. Length: mean new tokens per description. Lower is better for Hal and CHAIR_s.

| benchmark, metric | qwen | internvl | llava |
|---|---|---|---|
| POPE F1 | 85.99 [84.76, 87.31] | 87.11 [83.96, 90.02] | 85.96 [84.65, 87.27] |
| MME perception | 1576.2 [1521.5, 1633.0] | 1628.7 [1569.8, 1689.0] | 1514.1 [1458.2, 1569.6] |
| HallusionBench pair | 29.9 [25.2, 34.6] | 22.0 [17.7, 26.4] | 12.3 [9.3, 16.0] |
| AMBER disc. accuracy | 88.4 [87.9, 88.9] | 85.9 [85.3, 86.5] | 80.9 [80.3, 81.6] |
| AMBER gen. Hal | 42.9 [39.5, 46.0] | 73.7 [71.1, 76.5] | 37.5 [34.5, 40.5] |
| AMBER gen. length | 151.1 | 618.2 | 89.6 |
| CHAIR-500 CHAIR_s | 11.6 [9.0, 14.6] | 15.8 [12.6, 19.0] | 25.2 [21.8, 29.0] |
| VQAv2 accuracy | 77.9 [75.7, 80.2] | 74.2 [71.8, 76.7] | 75.5 [73.1, 78.0] |

**Baselines.** On POPE, all three models are within 3 points of every published accuracy and F1 value we compare with, on their largest sample (for example llava F1 85.98 vs 85.9 [L15]; pooled F1 on OpenCompass [OC]: 85.9, 90.1 and 86.1), although the published evaluations use other prompts and answer parsing; for internvl, run on 1500 questions only, two OpenCompass values lie above its CIs. AMBER Hal grows with description length: internvl's is far above llava's, yet on CHAIR-500, where captions have nearly equal length, llava's CHAIR_s is far above internvl's. We therefore read AMBER generative only within a model.

## 4 RQ1: do hallucinated answers rely less on the image?

**Method.** We score every POPE question under `original` and the six counterfactuals and compare FP with TP answers, first raw (all FP vs all TP, as registered at our midterm), then margin-matched. Groups: n_FP = 190, n_TP = 3537 for qwen (`pope_full_9000`); 47 / 615 for internvl and 44 / 558 for llava (`pope_analysis_1500`).

**Raw contrast.** Removing the image moves FP answers far less than TP answers (KL 0.077 vs 0.410 nats for qwen, 0.087 vs 0.253 for internvl, 0.095 vs 0.518 for llava), and shuffled tiles flip them more often (qwen 0.379 vs 0.070; internvl 0.277 vs 0.031; llava 0.364 vs 0.075). Read alone, the image holds up a hallucinated "yes" much less than a correct one.

**Margin-matched contrast.** After matching, the FP minus TP difference in `no_image` KL keeps 0.168 of its raw size for qwen, 0.203 for internvl and 0.156 for llava (Figure 1). It still excludes zero for qwen (-0.056 [-0.079, -0.035]) and llava (-0.066 [-0.124, -0.022]); for internvl its CI just reaches zero (-0.034 [-0.071, 0.0005]). Across the KL and gap-shift cells under `gray`, `blur_high`, `random_image` and `no_image`, between 0.131 and 0.315 of qwen's raw differences remain, all still excluding zero; for internvl and llava most become null. The `blur_low` flip difference becomes null in all three models, and the `shuffle4` flip difference survives only for qwen (0.114 [0.025, 0.201]). No matched difference that excludes zero reverses direction, and with `10` bins the qwen and llava residuals shrink but keep their signs.

**Caveat and null results.** Weak visual evidence can itself lower the margin, so matching compares answers at equal confidence; it does not separate confidence from image neglect. The matched analysis was added after our midterm with no primary cell fixed in advance; we highlight `no_image` KL as the direct test of the prior explanation. `gray` flips every "yes" answer of internvl and llava, so that flip contrast is exactly 0.0; the raw `random_image` flip contrast is an artefact of replacement images that contain the queried object; and a native-resolution rerun of qwen on 300 questions is null but cannot exclude a recall loss of up to 0.137 from the canvas.

<p><img src="figures/rq1_confidence_matched.png" width="88%"></p>

**Figure 1.** FP minus TP difference, raw and margin-matched (`5` quantile bins of the FP original yes-no gap), for `no_image` KL, `no_image` flip rate and `shuffle4` flip rate; qwen n_FP = 190, n_TP = 3537; internvl 47 / 615; llava 44 / 558. Bars: unpaired cluster-bootstrap `95%` CIs.

**Answer to RQ1.** Hallucinated "yes" answers move less than correct ones mainly because they start with a smaller margin; after matching, a small reliance deficit remains in qwen, across most removal and replacement cells, and in llava in one cell (`no_image` KL).

## 5 RQ2: where does the answer read the image?

**Method.** On `pope_rq2_300` (300 questions that hold every model's FP on `pope_analysis_1500`, filled with questions all models answer correctly), we block the answer position from attending to the image keys at one language-model layer at a time and record the drop in log p(correct answer). A layer joins the *image-access band* if its drop has a CI excluding zero and reaches `10%` of the largest drop (a rule fixed before the runs); bands count as consistent if those of two families overlap in relative depth. We also record its attention mass on the image. **Attention maps are descriptive: they show where the answer position looks, not what the model uses; the knockout carries the causal claim.**

**Result.** The largest mean drop is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava: blocking one layer barely changes the average answer. The bands pass the rule, but all three meet only at relative depth 0.406-0.417 (Figure 2), on drops of a few thousandths of a nat: a formal pass, not evidence of a shared image-access stage. The largest effects in internvl (-0.0672 [-0.0896, -0.0465]) and llava (-0.0272 [-0.0401, -0.0144]) are negative (masking raises log p(correct answer)) and lie outside the bands by construction.

**Hallucinated answers.** For FP (n_FP = 24, 47 and 44; n_TP = 115 per model), the drop in log p(gt) is several times the average (qwen layer 8: 0.088 vs 0.0113) and changes sign with depth: at internvl layer 16 (-0.414 [-0.504, -0.330]) and llava layer 14 (-0.209 [-0.251, -0.168]) image access pushes toward "yes". The size gap is mostly the metric, whose slope `1 − p(gt)` is at least `0.5` for any FP and near zero for a confident TP. On the yes-no logit gap shift, TP answers move about as far: -0.51 vs -0.63 logits for FP vs TP at internvl layer 16, -0.33 vs -0.24 at llava layer 14. Margin-matched as in RQ1, FP and TP differ at 3 of 36, 4 of 28 and 2 of 32 layers, close to the 1.8, 1.4 and 1.6 expected by chance; matching keeps 14 of 24 qwen and 28 of 47 internvl FP, so this is partly lower power. Smaller FP than TP drops inside the band, expected before the runs, do not appear; attention mass differs by a few hundredths at most.

<p><img src="figures/rq2_cross_family.png" width="68%"></p>

**Figure 2.** Knockout drop (−mean Δ log p(gt), nats) on relative depth (n = 300 per model; shaded: `95%` cluster-bootstrap CIs), each model's band, the regions where at least two families overlap, and the slice where all three overlap.

**Answer to RQ2.** Image access at the answer position is spread thinly over many layers, with bands that meet in one thin slice only. Where a layer has a larger effect, it shifts hallucinated and correct "yes" answers in the same direction by similar amounts; no layer treats hallucinations differently.

## 6 RQ3: can cheap signals detect hallucinated answers?

**Method.** A logistic regression uses feature sets of rising cost: `confidence` (top-1 probability), `cheap` (seven answer-pass features, including the signed yes-no gap and the predicted answer), `full` (plus the RQ1 counterfactual features; six extra passes), `onepass` (plus attention-mass and logit-lens features) and `full_v2` (all of them). It trains on the random and popular questions of half of the POPE images and is tested on the adversarial questions of the other half (qwen n = 1500 with 55 FP; internvl and llava n = 248 with 8 and 10 FP) and, unchanged, on all 14216 AMBER discriminative queries.

**Result.** For FP vs all other answers, `cheap` beats confidence: AUROC 0.948 vs 0.849 for qwen (+0.099 [+0.073, +0.128]), 0.889 vs 0.771 for internvl (+0.117 [+0.026, +0.211]) and 0.934 vs 0.810 for llava (+0.124 [+0.060, +0.195]) (Figure 3). No costlier set adds AUROC over `cheap` with a CI excluding zero. The gain is the answer direction, which top-1 confidence lacks: among "yes" answers, `cheap` equals confidence (qwen -0.0002 [-0.0028, +0.0027], n = 647), and for any error it is no better (+0.001 [-0.016, +0.017]). On AMBER, the FP detector transfers for qwen (0.914) and llava (0.901) but not for internvl (0.529, against 0.792 for confidence), where 0.286 of the queries have a yes/no probability mass below the POPE training range; post-hoc clipping to that range restores 0.872. For any error on AMBER, confidence beats every trained detector (`cheap` minus `confidence` from -0.081 to -0.335).

**Answer to RQ3.** Yes for FP, but only because the answer pass knows the answer direction: the detector finds low-confidence "yes" answers, as RQ1 suggests; reliance, attention and logit-lens features add nothing.

<p><img src="figures/rq3_detector_final.png" width="76%"></p>

**Figure 3.** Test AUROC by feature set and model, `95%` cluster-bootstrap CIs by image. Left: held-out POPE images; right: AMBER discriminative. Top: FP vs all other answers; bottom: any error. Hollow: fewer than `20` test positives.

## 7 RQ4: do VCD and PAI reduce hallucination?

**Method.** Both run their official code at the published LLaVA-1.5 settings, also for qwen. *VCD* (Leng et al., 2024) contrasts the logits for the image with those for a noised image (α = `1`, β = `0.2`). *PAI* (Liu, Zheng and Chen, 2024) amplifies attention to the image keys (α = `0.2`) with guidance against a text-only pass (γ = `1.1`); in the official code the boost starts at the second generated token, so a yes/no answer gets only the guidance. The *matched control* shifts greedy's yes-no gap by a constant to the method's yes rate, without the image. qwen and llava run on the 8500 POPE questions outside a tuning set and the six benchmarks; VCD's captions and VQAv2 answers are sampled, as published. A planned layer-targeted PAI variant was dropped, as PAI changed none of llava's greedy answers on a 1500-question subset.

**Reproduction.** Our VCD lands within about 1 point of its published llava POPE accuracy and F1 in most splits, although its precision and recall miss in every split. PAI's published numbers are matched too, but our greedy llava (86.94 accuracy, 85.98 F1) already passes the same tolerance and PAI changes almost no greedy answer: the PAI reproduction only reflects greedy decoding, not PAI's attention boost.

**Results.** VCD lowers pooled POPE accuracy in both models and loses more to the matched control (Table 2): its changes beyond a higher yes rate are net wrong. A constant shift alone is a strong baseline, as greedy says "yes" too rarely (41.32 percent for qwen, 43.02 for llava): moving qwen's yes ratio to `0.5` raises its pooled accuracy by 1.04 points [0.11, 1.94] (n = 9000). On CHAIR-500, where all methods write captions of nearly equal length, both methods raise qwen's CHAIR_s and neither changes llava's. qwen's VCD Hal increase on AMBER comes with longer descriptions (245.1 vs 151.1 new tokens) and is confounded by length, so CHAIR-500 carries the caption claim. On llava's AMBER, at about the greedy length, VCD raises Hal (+5.68 [+1.99, +9.27]) and PAI lowers CHAIR (-1.19 [-1.89, -0.39], n = 1004), its only caption gain. VCD fails the VQAv2 regression check (at most 1 point) in both models and, on its point estimate, qwen's MME check (at most 20 points); PAI passes all four. VCD's one gain, on llava's HallusionBench pairs, has no counterpart in qwen.

**Table 2.** Method minus greedy and VCD minus the matched control (points; MME in points of the perception total), paired `95%` CIs; POPE n = 8500, other n as in Section 3. Lower is better for Hal and CHAIR_s. n/a: the control exists for yes/no benchmarks only.

| model | metric | VCD − greedy | VCD − control | PAI − greedy |
|---|---|---|---|---|
| qwen | POPE accuracy | -0.85 [-1.32, -0.30] | -1.14 [-1.65, -0.61] | +0.00 [-0.15, +0.14] |
| qwen | MME total | -29.7 [-64.6, +7.4] | -39.5 [-72.1, -4.8] | -1.1 [-13.8, +7.2] |
| qwen | HallusionBench pair | +0.00 [-2.70, +2.86] | +0.22 [-2.58, +2.98] | +0.00 [-1.35, +1.29] |
| qwen | AMBER disc. accuracy | -1.35 [-1.68, -1.01] | -1.36 [-1.71, -1.01] | +0.07 [-0.05, +0.19] |
| qwen | AMBER gen. Hal | +13.55 [+10.36, +16.73] | n/a | +4.38 [+1.20, +7.77] |
| qwen | CHAIR-500 CHAIR_s | +4.40 [+1.19, +7.80] | n/a | +6.00 [+2.60, +9.40] |
| qwen | VQAv2 accuracy | -3.63 [-5.48, -2.04] | n/a | -0.07 [-0.70, +0.61] |
| llava | POPE accuracy | -1.42 [-2.13, -0.73] | -1.81 [-2.53, -1.14] | +0.04 [-0.11, +0.19] |
| llava | MME total | -17.0 [-55.2, +21.3] | -5.4 [-42.4, +33.1] | -12.9 [-33.8, +2.7] |
| llava | HallusionBench pair | +3.96 [+1.68, +6.36] | +3.74 [+1.32, +6.39] | +0.66 [-0.44, +1.80] |
| llava | AMBER disc. accuracy | -2.62 [-3.07, -2.16] | -2.95 [-3.40, -2.50] | -0.05 [-0.23, +0.12] |
| llava | CHAIR-500 CHAIR_s | +1.00 [-3.60, +5.21] | n/a | -0.60 [-4.21, +3.20] |
| llava | VQAv2 accuracy | -6.09 [-8.13, -4.28] | n/a | -0.50 [-1.34, +0.27] |

**Answer to RQ4.** Mostly no: against greedy decoding and a matched yes-rate control, neither method reduces hallucination on yes/no questions; VCD costs POPE and VQAv2 accuracy, PAI is close to a no-op on yes/no questions, and both raise qwen's caption hallucination. Exceptions: two llava cells (VCD on HallusionBench pairs, PAI on AMBER CHAIR).

## 8 Discussion and limitations

**One picture.** In these three small models, on yes/no object questions, a hallucinated "yes" is mostly an answer that the model was unsure of and that fell on the wrong side of the yes/no boundary. This does not rule out image neglect: weak visual evidence can itself make the model unsure, and margin matching compares answers at equal confidence without separating confidence from image neglect.

**Evaluation lessons.** Mitigations must beat a matched yes-rate shift (Section 7). Our VCD result is consistent with Yin et al. (2025); VCD's main published gains were measured against sampled decoding (its ablation also reports a greedy variant, which we did not compare). Evaluation details also matter: caption length flips the AMBER ranking of internvl and llava, and the single-word prompt breaks the internvl detector's transfer and keeps PAI's boost away from the answer token.

**Limitations.** We study three small open models (2B to 7B parameters) with one prompt, one letterbox canvas and first-token logit scoring; results may not hold for larger models or other protocols. RQ1 to RQ3 rest on POPE existence questions, with only 47 and 44 FP for internvl and llava (8 and 10 in the RQ3 test split). Many cells are reported without multiple-comparison correction. Matching is coarse (`5` bins), in RQ2 it drops the lowest-margin FP of qwen and internvl, and the secondary RQ1 contrasts (in the full report) are not matched. The knockout is single-layer, acts on the answer position only and is partly below `fp16` resolution in llava; attention maps support no causal claim. VCD's generative outputs mix the contrast with sampling, PAI's settings were published for the `32`-layer LLaVA-1.5, internvl was not run in RQ4, and llava's AMBER runs with VCD and PAI are missing.

## 9 Conclusion

Hallucinated "yes" answers of three small open VLMs move less than correct ones when the image changes, mostly because they are less confident. Knockout finds only weak image-access bands, a cheap detector works by recognising low-confidence "yes" answers, and neither VCD nor PAI beats a matched yes-rate control on yes/no questions. Mitigation studies should use such a control, report caption length next to caption hallucination, and test detectors for feature shift. Every number here, null and negative results included, is in our results registry with its command.

## References

- S. Bai et al. Qwen2.5-VL Technical Report. `arXiv:2502.13923`, 2025.
- C. Fu et al. MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models. `arXiv:2306.13394`, 2023.
- M. Geva, J. Bastings, K. Filippova, and A. Globerson. Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP, 2023.
- Y. Goyal et al. Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering. CVPR, 2017.
- T. Guan et al. HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models. CVPR, 2024.
- X. Hou et al. VES-RFT: Rewarding Visual Evidence Sensitivity to Mitigate Hallucinations in Large Vision-Language Models. CVPR, 2026.
- N. Jiang et al. Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations. ICLR, 2025.
- S. Leng et al. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. CVPR, 2024.
- Y. Li et al. Evaluating Object Hallucination in Large Vision-Language Models. EMNLP, 2023.
- [L15] H. Liu, C. Li, Y. Li, and Y. J. Lee. Improved Baselines with Visual Instruction Tuning. CVPR, 2024.
- S. Liu, K. Zheng, and W. Chen. Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs. ECCV, 2024.
- nostalgebraist. interpreting GPT: the logit lens. LessWrong blog post, 2020.
- [OC] OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json, snapshot time=20250917132916; https://huggingface.co/spaces/opencompass/open_vlm_leaderboard.
- A. Rohrbach et al. Object Hallucination in Image Captioning. EMNLP, 2018.
- J. Wang et al. AMBER: An LLM-free Multi-dimensional Benchmark for MLLMs Hallucination Evaluation. `arXiv:2311.07397`, 2023.
- H. Yin, G. Si, and Z. Wang. The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs? `arXiv:2504.10020`, 2025.
- Z. Zhang et al. Cross-modal Information Flow in Multimodal Large Language Models. CVPR, 2025.
- J. Zhu et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. `arXiv:2504.10479`, 2025.
