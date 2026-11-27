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
