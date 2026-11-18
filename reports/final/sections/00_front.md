# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Final report (draft)**
Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

> Status: first full draft, written section by section so that each section's owner can revise its file. Every number in this report is copied or rounded from a row of the results registry (`docs/pipeline/RESULTS.md`), and each row names the script output it comes from. Literals in `code` are method parameters set in code or in the specification, not results. Negative and null results are kept.

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We study three of them, `Qwen2.5-VL-3B-Instruct` (qwen), `InternVL3-2B` (internvl) and `LLaVA-1.5-7B` (llava), through one harness that scores yes/no answers from the answer logits. On POPE, all three are within 3 points of every published accuracy and F1 value we compare with, on their largest evaluated sample (for example llava F1 85.98 vs 85.9 on all 9000 questions).

**RQ1** asks whether hallucinated "yes" answers (false positives, FP) rely on the image less than correct "yes" answers (true positives, TP), using six image counterfactuals. Raw contrasts say they do: removing the image moves FP answers far less than TP answers (KL 0.077 vs 0.410 nats for qwen, n_FP = 190, n_TP = 3537), and shuffled tiles flip them more often (0.379 vs 0.070). FP answers, however, start nearer p(yes) = 0.5. When each FP is compared only with TP answers that started at a similar yes-no logit gap, 0.168, 0.203 and 0.156 of the raw no-image KL difference remain (qwen; internvl, n_FP = 47; llava, n_FP = 44). The matched difference still excludes zero for qwen (-0.056 [-0.079, -0.035]) and llava (-0.066 [-0.124, -0.022]) but not for internvl, and the shuffled-tile flip difference survives only for qwen (0.114 [0.025, 0.201]). Most of the raw RQ1 effect is therefore a confidence effect; a small deficit in image reliance remains in two of the three models.

**RQ2** blocks the answer position's access to the image keys one language-model layer at a time. The resulting image-access bands are weak (largest mean drop in log p(correct answer) 0.0113 nats for qwen, 0.0040 for internvl, 0.0043 for llava) and meet in all three families only at relative depth 0.406-0.417. For hallucinated answers the knockout effects are larger and change sign with depth; these contrasts are not margin-matched. Attention maps are reported as descriptive only.

**RQ3.** A logistic detector on seven features of the answer pass flags FP answers on held-out POPE images better than the model's confidence alone (test AUROC 0.948 vs 0.849 for qwen) and transfers to AMBER for qwen (0.914) and llava (0.901), but not for internvl (0.529, against 0.792 for confidence), where the yes/no probability mass of 0.286 of AMBER items lies below its POPE training range. Among "yes" answers alone, the detector is no better than confidence.

**RQ4.** On qwen and llava, visual contrastive decoding (VCD) lowers pooled POPE accuracy against greedy decoding (-0.0085 and -0.0142 on 8500 questions), stays below a control that only shifts the yes/no threshold to VCD's yes rate (-0.0114 and -0.0181), and costs VQAv2 accuracy (-0.036 and -0.061). PAI with its published settings changes pooled POPE accuracy by 0 (qwen) and 0.0004 (llava). Neither method lowers CHAIR_s in captions; on qwen, both raise it (VCD 0.16, PAI 0.176, greedy 0.116).
