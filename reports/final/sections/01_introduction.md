## 1 Introduction

Object hallucination is a VLM describing or confirming an object that is not in the image. On POPE, the standard yes/no probe, it appears as a false positive: the model answers "yes" to "Is there a <object> in the image?" when the object is absent. A common explanation is that the language model's prior overrides weak visual evidence: co-occurring objects (a fork next to a dining table) feel likely and get confirmed whether or not they are visible.

We test this explanation by measuring *visual reliance*, that is, how much a model's answer changes when the image is degraded, replaced or removed. If hallucinations come from the language prior, hallucinated answers should change less than correct answers when the image changes. Because a hallucinated answer is often a hesitant one, we also ask how much of any difference is simply a difference in confidence. We then look inside the model, at the layers where the answer reads the image, and finally ask whether reliance signals can flag hallucinations and whether published inference-time fixes reduce them.

- **RQ1 (visual reliance).** Do hallucinated "yes" answers (FP) rely on the image less than correct "yes" answers (TP), as measured by counterfactual images and three metrics (flip rate, KL divergence, logit-gap shift), and does the difference survive when FP and TP answers are matched on their starting confidence?
- **RQ2 (where the image stops mattering).** At which language-model layers does the answer position read the image tokens, does this *image-access band* differ between correct and hallucinated answers, and is it consistent across model families?
- **RQ3 (hallucination detector).** Can a detector built from the answer logits, reliance, attention and logit-lens features flag hallucinated answers better than the model's own confidence, on held-out images and on a different benchmark?
- **RQ4 (inference-time mitigation).** Do visual contrastive decoding (VCD) and PAI reduce hallucination relative to greedy decoding, without hurting general ability, and do they do better than a control that only rebalances the yes/no answers? Our proposal planned a layer-targeted variant of PAI; it was dropped during Phase 3, and RQ4 evaluates the published methods instead.

We study three small open models from different families: `Qwen2.5-VL-3B-Instruct`, `InternVL3-2B` and `LLaVA-1.5-7B`. Everything runs through one harness with frozen question manifests, seeded image conditions and bootstrap confidence intervals, and every reported number is traced to a script output through the results registry (`docs/pipeline/RESULTS.md`; see the note at the top of this report).

**Contributions.**

- A per-question reliance analysis of POPE answers under six image counterfactuals for three model families, with the FP vs TP contrast reported both raw and matched on the starting yes-no margin (Section 4). The matching changes the conclusion: most of the raw reliance gap is a margin effect.
- A single-layer attention-knockout map of where the answer position reads the image, with a rule, fixed before the runs, for an image-access band and its cross-family consistency (Section 5).
- Baselines of the three models on six further benchmarks under the same harness (Section 6), a hallucination detector tested on held-out images and on AMBER (Section 7), and a paired evaluation of VCD and PAI against greedy decoding and a rebalancing control (Section 8).
- Code, frozen manifests, every result file and a command-line demo in the project repository (see `README.md`).

**Outline.** Section 2 reviews related work and Section 3 the setup. Sections 4 to 8 answer RQ1, RQ2, the benchmark baselines, RQ3 and RQ4. Section 9 discusses the results and their limitations, and Section 10 concludes.
