## 6 Benchmark baselines beyond POPE

Before testing the RQ4 methods (Section 8), we measured greedy baselines for all three models on six further benchmarks: MME perception, HallusionBench and AMBER discriminative (yes/no, scored from the logits like POPE) and AMBER generative, CHAIR-500 and VQAv2-1000 (greedy decoding). Manifests, prompts, scoring and bootstrap units are in Section 3.3. One loader per benchmark returns the same record format (H2), so every model sees the same items, prompt and canvas. All 18 model × benchmark cells are complete: every manifest item was scored for every model. These baselines are the greedy reference for RQ4 and the AMBER test set for the RQ3 detector (Section 7). We did not compare them with published values; only POPE was checked against published numbers (Section 4.1), and our single-canvas, logit-scored protocol differs from the published evaluations.

### 6.1 Headline metrics

**Table 18.** Greedy baselines, three models × six benchmarks. Fractions are shown in percent, MME perception in points (max `2000`); `95%` bootstrap CIs in brackets (units per benchmark in Section 3.3; `1000` replicates, seed `0`). n = items scored per model (all items of the manifest). Lower is better for CHAIR, Hal, Cog, CHAIR_s and CHAIR_i. AMBER discriminative F1 counts "no" as the positive class (as in Table 19), while POPE F1 elsewhere in this report counts "yes".

| benchmark (n) | metric | qwen | internvl | llava |
|---|---|---|---|---|
| MME perception (2114) | perception total (points) | 1576.2 [1521.5, 1633.0] | 1628.7 [1569.8, 1689.0] | 1514.1 [1458.2, 1569.6] |
| HallusionBench (1129) | all-question accuracy | 63.1 [59.9, 66.0] | 57.8 [54.0, 61.4] | 49.5 [46.9, 52.1] |
| HallusionBench (1129) | question-pair accuracy | 29.9 [25.2, 34.6] | 22.0 [17.7, 26.4] | 12.3 [9.3, 16.0] |
| HallusionBench (1129) | figure accuracy | 36.4 [30.5, 42.0] | 32.1 [26.7, 37.1] | 19.9 [16.0, 24.2] |
| AMBER discriminative (14216) | accuracy | 88.4 [87.9, 88.9] | 85.9 [85.3, 86.5] | 80.9 [80.3, 81.6] |
| AMBER discriminative (14216) | F1 | 91.3 [90.9, 91.8] | 89.1 [88.6, 89.6] | 85.9 [85.4, 86.4] |
| AMBER generative (1004) | CHAIR | 7.4 [6.7, 8.1] | 7.8 [7.1, 8.8] | 9.0 [8.1, 9.9] |
| AMBER generative (1004) | Cover | 65.8 [64.6, 67.0] | 75.1 [74.0, 76.3] | 50.0 [48.8, 51.2] |
| AMBER generative (1004) | Hal | 42.9 [39.5, 46.0] | 73.7 [71.1, 76.5] | 37.5 [34.5, 40.5] |
| AMBER generative (1004) | Cog | 4.0 [3.5, 4.6] | 8.8 [8.0, 9.7] | 4.5 [3.9, 5.1] |
| CHAIR-500 (500) | CHAIR_s | 11.6 [9.0, 14.6] | 15.8 [12.6, 19.0] | 25.2 [21.8, 29.0] |
| CHAIR-500 (500) | CHAIR_i | 4.6 [3.5, 5.8] | 5.3 [4.2, 6.4] | 8.3 [7.1, 9.8] |
| CHAIR-500 (500) | object recall | 46.1 [43.3, 49.2] | 57.6 [55.1, 60.1] | 66.6 [64.5, 68.9] |
| VQAv2-1000 (1000) | VQA accuracy | 77.9 [75.7, 80.2] | 74.2 [71.8, 76.7] | 75.5 [73.1, 78.0] |

![Figure 11](figures/bench_baselines.png)

**Figure 11.** Greedy headline metric per benchmark and model with 95% bootstrap CIs, on the scale of Table 18: percent, and the MME perception total in points (max `2000`). Panels: MME perception total (n = 2114), HallusionBench all-question and pair accuracy (n = 1129), AMBER discriminative accuracy (n = 14216), AMBER generative Hal (n = 1004), CHAIR-500 CHAIR_s (n = 500) and VQAv2-1000 accuracy (n = 1000).

The CIs in Table 18 are per model; we ran no paired test between models, so we name a ranking only where the CIs do not overlap.

- **Yes/no hallucination benchmarks.** On AMBER discriminative, whose CIs are narrow (14216 queries), the three models are separated: qwen 88.4 [87.9, 88.9], internvl 85.9 [85.3, 86.5], llava 80.9 [80.3, 81.6]. On HallusionBench, llava is below both other models on all three metrics, with CIs that do not overlap theirs (all-question 49.5 [46.9, 52.1] vs internvl 57.8 [54.0, 61.4]; pair 12.3 [9.3, 16.0] vs 22.0 [17.7, 26.4]; figure 19.9 [16.0, 24.2] vs 32.1 [26.7, 37.1]), while the qwen and internvl CIs overlap on all three. The pair accuracy is the share of questions answered correctly on every figure they are asked about.
- **General perception.** On MME perception, only llava vs internvl is separated, and barely: llava's upper CI bound (1569.65) lies just below internvl's lower bound (1569.82). qwen (1576.2 [1521.5, 1633.0]) overlaps both. VQAv2 accuracy is similar for all three (74.2 to 77.9, overlapping CIs).
- **Captions at equal length (CHAIR-500).** llava has the highest CHAIR_s (25.2 [21.8, 29.0]) and CHAIR_i (8.3 [7.1, 9.8]), separated from both other models. qwen (CHAIR_s 11.6 [9.0, 14.6], CHAIR_i 4.6 [3.5, 5.8]) and internvl (15.8 [12.6, 19.0], 5.3 [4.2, 6.4]) overlap on both. Object recall separates all three models: qwen 46.1, internvl 57.6, llava 66.6. qwen names fewer of the annotated objects than both other models.

**Table 19.** AMBER discriminative by query category, greedy. Accuracy and F1 in percent; F1 counts "no" as the positive class, as in the registry rows. Same queries for every model.

| category (n) | qwen accuracy / F1 | internvl accuracy / F1 | llava accuracy / F1 |
|---|---|---|---|
| existence (4924) | 95.2 / 97.6 | 89.6 / 94.5 | 89.7 / 94.5 |
| attribute (7628) | 85.9 / 86.2 | 85.7 / 85.5 | 80.4 / 80.9 |
| relation (1664) | 79.5 / 79.0 | 76.1 / 74.2 | 57.7 / 66.0 |

Relation queries are the weakest category for every model, and llava's relation accuracy (57.7) is far below its existence accuracy (89.7). POPE asks only existence questions, so its results speak to the first row of Table 19 only. The RQ3 detector is tested on all three AMBER categories (Section 7.4).

### 6.2 Caption length confounds AMBER generative

AMBER generative descriptions run until the model stops (cap `2048` new tokens), while CHAIR-500 captions are cut at `64` new tokens (Section 3.3). The models write descriptions of very different length.

**Table 20.** Generated length (new tokens) under greedy decoding.

| benchmark | statistic | qwen | internvl | llava |
|---|---|---|---|---|
| AMBER generative (1004) | mean new tokens | 151.1 | 618.2 | 89.6 |
| AMBER generative (1004) | maximum | 2048 | 2048 | 158 |
| AMBER generative (1004) | stopped at end-of-sequence | 1003/1004 | 1000/1004 | 1004/1004 |
| CHAIR-500 (500) | mean new tokens | 64 | 63.97 | 63.8 |
| CHAIR-500 (500) | stopped at end-of-sequence | 0/500 | 6/500 | 21/500 |

**AMBER Hal and Cover reflect length as much as grounding.** internvl's descriptions are much longer than qwen's on average (618.2 vs 151.1 new tokens). Hal counts descriptions with at least one hallucinated object, and Cover the share of annotated objects mentioned; both grow with the number of objects a description names. internvl has the highest Hal (73.7) and the highest Cover (75.1), while its object-level CHAIR (7.8 [7.1, 8.8]) is close to qwen's (7.4 [6.7, 8.1]). This pattern is what length alone predicts: a similar rate of hallucinated objects per mention, spread over many more mentions. llava writes the shortest descriptions (89.6 tokens) and has the lowest Cover (50.0 [48.8, 51.2]); its Hal (37.5 [34.5, 40.5]) overlaps qwen's (42.9 [39.5, 46.0]).

**The llava vs internvl order flips at equal length.** internvl's AMBER Hal is far above llava's (73.7 [71.1, 76.5] vs 37.5 [34.5, 40.5]). On CHAIR-500, where all three models are cut at nearly the same length (mean 64, 63.97 and 63.8 new tokens), llava's CHAIR_s is far above internvl's (25.2 [21.8, 29.0] vs 15.8 [12.6, 19.0]). Both pairs of CIs are separated. Which model "hallucinates most" in free description therefore depends on how much it writes. We read AMBER generative only within a model (method vs greedy, Section 8.4), never across models. Even within a model, this reading assumes that the method does not change the description length; Section 8.4 shows that VCD does change it for qwen.

**CHAIR-500 scores the opening of a description.** qwen reached the `64`-token cap on every caption (0/500 stopped before it), internvl on all but 6 and llava on all but 21. CHAIR-500 therefore compares the models on the first `64` tokens of a description, not on complete descriptions, and with PAI's CHAIR prompt rather than AMBER's (Section 3.3).

### 6.3 Null and limiting results (I5)

- On VQAv2 the model CIs overlap, so it does not rank the models. On MME only llava vs internvl is separated, barely. On HallusionBench, llava is separated from both other models on all three metrics, while qwen and internvl overlap.
- No benchmark baseline was compared with published values (H9 covers POPE only, Section 4.1).
- The AMBER generative comparison across models is confounded by length (Section 6.2); it is not used to rank the models.
