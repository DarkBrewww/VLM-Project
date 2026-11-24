## 1 Introduction

Object hallucination is a VLM describing or confirming an object that is not in the image; on POPE (Li et al., 2023) it is a "yes" to "Is there a fork in the image?" when there is none. A common explanation is that the language model's prior overrides weak visual evidence. We test it by measuring *visual reliance*, how much an answer changes when the image is degraded, replaced or removed, and we ask how much of any difference is simply a difference in confidence.

- **RQ1.** Do hallucinated "yes" answers (false positives, FP) rely on the image less than correct ones (true positives, TP), also at matched starting confidence?
- **RQ2.** At which language-model layers does the answer read the image, does this differ for hallucinated answers, and is it consistent across model families?
- **RQ3.** Can answer-pass, reliance, attention and logit-lens features flag hallucinated answers better than the model's confidence, also on another benchmark?
- **RQ4.** Do VCD and PAI reduce hallucination relative to greedy decoding, without hurting general ability, and beyond a control that only rebalances the yes/no answers?

**Contributions.** (i) A per-question reliance analysis under six image counterfactuals for three model families, raw and margin-matched; the matching changes the conclusion. (ii) A single-layer knockout map of where the answer reads the image. (iii) A detector tested on held-out images and on AMBER. (iv) A paired evaluation of VCD and PAI against greedy decoding and a matched yes-rate control. This paper condenses our full technical report (`reports/final/report.pdf` in the project repository; *the full report*), which has every table and null result.
