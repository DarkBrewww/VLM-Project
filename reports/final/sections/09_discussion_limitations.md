## 9 Discussion and limitations

### 9.1 What the four questions show together

**Hallucinated "yes" answers are mainly low-confidence answers.** Each RQ approaches hallucination from a different side, and the answers fit one picture.

- *RQ1 (Section 4).* The large raw gap in image reliance between hallucinated and correct "yes" answers is mostly a margin effect. Compared with TP answers that start at a similar yes-no logit gap, FP answers keep only a small reliance deficit, in qwen across most removal and replacement cells and in llava in one cell: the `no_image` KL difference shrinks to -0.056 [-0.079, -0.035] for qwen (0.168 of its raw size; n_FP = 190) and -0.066 [-0.124, -0.022] for llava (n_FP = 44), and for internvl its CI just reaches zero (-0.034 [-0.071, 0.0005]; n_FP = 47).
- *RQ2 (Section 5).* Blocking the image keys at a single layer barely changes the average answer. Its larger effects on hallucinated answers, which change sign with depth, move correct "yes" answers alike on the yes-no gap, and after margin matching FP and TP differ at about as many layers as chance predicts. Attention maps are descriptive; only the knockout carries causal claims (R2.5).
- *RQ3 (Section 7).* A detector built from the answer pass alone finds FP answers well (AUROC 0.948 for qwen on held-out images, n = 1500), but its gain over confidence comes from knowing the answer direction: among "yes" answers it equals confidence (qwen -0.0002 [-0.0028, +0.0027], n = 647), and the RQ1 reliance features add nothing.
- *RQ4 (Section 8).* VCD, which contrasts the real image with a noised one, lowers POPE accuracy and loses to a constant yes-rate shift that uses no image at all (pooled -1.14 points [-1.65, -0.61] for qwen and -1.81 [-2.53, -1.14] for llava, n = 8500). PAI, which boosts attention to the image, does not reach the yes/no answer token under its official code.

Together: in these three small models, on yes/no object questions, a hallucinated "yes" is mostly an answer that the model was unsure of and that fell on the wrong side of the yes/no boundary. This does not rule out image neglect: weak visual evidence can itself make the model unsure, so the margin may partly mediate low reliance. The margin-matched contrast compares FP and TP answers at equal confidence; it is not a decomposition into "unsure" and "ignored the image" (Section 4.3). The reading is consistent with all four results, but none of them proves it. The RQ1 residual after matching is small but not zero in qwen and llava, and matching is coarse (Section 4.3): with finer matching the qwen and llava residuals shrink further, while internvl's do not shrink. RQ2's matched contrast keeps only 14 of 24 qwen FP and 28 of 47 internvl FP, so its null is partly a matter of power.

**Methods that change how the model uses the image must beat a shift of the yes rate.** Greedy's yes ratio on the 8500 RQ4 questions (qwen 41.32, llava 43.02 percent) is below the share of "yes" questions in POPE, which is half of each full split, so any method that raises the yes rate can gain pooled POPE accuracy without reading the image better; in the adversarial split, the fixed shift gains nothing (Section 8.3). A constant shift of greedy's gap to a yes ratio of `0.5`, which uses POPE's known label balance but no image information, raises qwen's pooled accuracy by 1.04 points [0.11, 1.94] (n = 9000). The matched control of R4.3 isolates what a method adds beyond its yes-rate change. For VCD, that addition is negative in every split of both models (Table 28). Our VCD result under greedy decoding is consistent with Yin et al. (2025). The published VCD gains in its main POPE table were measured against sampled decoding, a different and, under our protocol, weaker-scoring baseline; the VCD paper also reports a greedy variant in an ablation, which we did not compare (Section 8.1).

**Reproducing a number is not reproducing a gain.** Our VCD lands within about 1 point of its published llava POPE accuracy and F1 in most cells, and every accuracy or F1 miss is toward a better score, although its precision and recall miss in every split (Table 26). PAI's published accuracy and F1 are matched too (Table 27), but greedy alone matches them as well, because PAI changes almost no greedy answer; that check tests our harness, not PAI's boost (Section 8.1). Neither method improves on our greedy baseline, which already scores above the published VCD accuracy and close to the published PAI results. VCD, whose implementation the reproduction does test, shows that a method can match its published numbers and still not help on a strong baseline.

**Evaluation details change conclusions.** Three of our results depend on how the evaluation is set up rather than on the models:

- the sample: llava's midterm F1 gaps to the published values (-2.80 to -3.89 points on the 1500-question subset) disappear on all 9000 POPE questions (Section 4.1);
- the caption length: internvl's AMBER Hal is far above llava's, but on CHAIR-500, where all captions have the same length, llava's CHAIR_s is far above internvl's (Section 6.2), and VCD's AMBER Hal increase for qwen comes with much longer descriptions (Section 8.4);
- the prompt format: a feature that is nearly constant under POPE's single-word prompt breaks the internvl detector on AMBER (Section 7.4), and with the single-word prompt PAI's boost never reaches the answer token (Section 8.7).

### 9.2 Limitations

**Scope.**
- Three small open models (2B to 7B parameters), one per family; no API reference model (A1 was deferred at the Phase 3 scope check). The results may not hold for larger models.
- RQ1 to RQ3 rest on POPE yes/no existence questions about COCO images; AMBER tests the RQ3 detector and the RQ4 methods on attribute and relation questions as well, and CHAIR-500 and AMBER generative test captions.
- One prompt, one letterbox canvas and logit scoring of the first answer token for all yes/no benchmarks. This protocol differs from the published evaluations (Section 4.1) and from VCD's and PAI's official scripts (Section 8.1). The native-resolution check covers only 300 questions and cannot exclude a moderate recall loss from the canvas (Section 4.6).

**Statistics and sample size.**
- internvl and llava have 47 and 44 FP on `pope_analysis_1500`, and only 8 and 10 FP in the RQ3 test split; their FP-level results have wide CIs and are flagged small n.
- POPE reuses each image's "yes" questions in all three splits; pooled statistics use a cluster bootstrap by item_key, but per-split results are not independent replications.
- We report many cells per model, condition, metric, split and method without a multiple-comparison correction. Single cells that reach significance against the general pattern are reported but not interpreted.
- The margin-matched CIs keep the bin edges fixed and are slightly narrow (Section 3.8).
- Stochastic conditions (`shuffle4`, `random_image`) and VCD's noise use one seeded draw per question; VCD's published numbers average five sampled runs.

**Confounds that remain.**
- RQ1 is margin-matched with `5` quantile bins; matching is coarse in the top bin, and part of the residual may still be margin (Section 4.3). The RQ2 FP vs TP contrast on the drop and the RQ1 secondary contrasts are not matched; the RQ2 gap-shift contrast is, but drops the lowest-margin FP of qwen and internvl (Section 5.6).
- FP and TP answers also differ in ground truth (object absent vs present), which margin matching cannot remove: removing the image takes away real evidence of the object only for TP answers (Section 4.3).
- RQ2's knockout blocks the image keys at one layer and for the answer position only; other positions and layers can carry the image information, so a small drop does not show that a layer ignores the image. Attention maps are descriptive and support no causal claim (R2.5).
- AMBER generative compares models at different caption lengths (Section 6.2); we use it only within a model, and even there VCD lengthens qwen's descriptions, so its AMBER Hal and Cover changes are confounded by length (Section 8.4).
- VCD's captions and VQAv2 answers are sampled, as published, so its generative comparisons mix the contrast with sampling (Section 8.2).

**RQ3 and RQ4 coverage.**
- The final detector has 48 features, fewer than the about 60 of R3.1; the AMBER test covers only the sets without counterfactual passes, and its FP label includes attribute and relation questions. The clipping variant was chosen after the AMBER failure was seen (Section 7.4).
- RQ4 evaluates VCD and PAI at their published settings only. The layer-targeted PAI variant (R4.4) was dropped under R4.7, so nothing was tuned, and the published LLaVA-1.5 settings were used unchanged for qwen. internvl was not evaluated in RQ4, and llava's AMBER runs with VCD and PAI were made after the freeze (Section 8.8).
- The regression checks flag point estimates; several passing cells have CIs beyond the bound, and the MME bound of 20 points is our reading of "1 point" in R4.6 (Section 8.5).

**Hardware and numerics.**
- llava ran on two Kaggle `T4` GPUs and qwen and internvl on a laptop RTX 5070 Ti; latencies are comparable only within a model. In `fp16`, p(yes) can differ slightly between GPUs, which can change answers only near the decision boundary (Section 3.9).
- Many of llava's single-layer knockout effects are below `fp16` logit resolution (Section 5.8).

### 9.3 Null and negative results (I5)

We report these as found; none was dropped.

- **RQ1.** After margin matching, most raw FP vs TP differences become null for internvl and llava; the `blur_low` flip difference is null in all three models, and the `shuffle4` flip difference survives only for qwen (Section 4.3). The resolution check is null (Section 4.6).
- **RQ2.** The expectation stated before the runs, smaller FP than TP knockout drops inside the band, is not borne out in any model, and the cross-family consistency is a formal pass of the rule only (Section 5).
- **RQ3.** No set with counterfactual or one-pass internal features beats the cheap set for FP detection on POPE; for any error and among "yes" answers, no trained set beats confidence reliably; on AMBER, confidence beats every trained error detector, and internvl's trained detectors fall to or below chance without clipping (Section 7).
- **RQ4.** Neither method improves POPE accuracy over greedy; VCD loses to greedy and to the matched control in every split; PAI is close to a no-op on yes/no items; both methods raise qwen's CHAIR-500 hallucination; VCD fails three of the four regression checks. The gains are VCD on llava's HallusionBench pair accuracy (Section 8.4) and PAI's lower CHAIR on llava's AMBER descriptions (Section 8.8), neither repeated in qwen.
