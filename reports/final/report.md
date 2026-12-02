# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Final report (draft)**
Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa

> Status: first full draft, written section by section so that each section's owner can revise its file. Every number in this report is copied or rounded from a row of the results registry (`docs/pipeline/RESULTS.md`), and each row names the script output it comes from. Literals in `code` are method parameters set in code or in the specification, not results. Negative and null results are kept.

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We study three of them, `Qwen2.5-VL-3B-Instruct` (qwen), `InternVL3-2B` (internvl) and `LLaVA-1.5-7B` (llava), through one harness that scores yes/no answers from the answer logits. On POPE, all three are within 3 points of every published accuracy and F1 value we compare with, on their largest evaluated sample (for example llava F1 85.98 vs 85.9 on all 9000 questions; internvl on the 1500-question subset only, where two published values lie above its CI).

**RQ1** asks whether hallucinated "yes" answers (false positives, FP) rely on the image less than correct "yes" answers (true positives, TP), using six image counterfactuals. Raw contrasts say they do: removing the image moves FP answers far less than TP answers (KL 0.077 vs 0.410 nats for qwen, n_FP = 190, n_TP = 3537), and shuffled tiles flip them more often (0.379 vs 0.070). FP answers, however, start nearer p(yes) = 0.5. When each FP is compared only with TP answers that started at a similar yes-no logit gap (margin matching), 0.168, 0.203 and 0.156 of the raw no-image KL difference remain (qwen; internvl, n_FP = 47; llava, n_FP = 44). The matched difference still excludes zero for qwen (-0.056 [-0.079, -0.035]) and llava (-0.066 [-0.124, -0.022]) but not for internvl, and the shuffled-tile flip difference survives only for qwen (0.114 [0.025, 0.201]). Most of the raw RQ1 effect is therefore a margin effect. A small reliance deficit remains in qwen, across most removal and replacement cells, and in llava in one cell (no-image KL). Weak visual evidence can itself lower the margin, so the matched contrast compares FP and TP at equal confidence; it does not split the raw effect into a confidence part and an image-neglect part.

**RQ2** blocks the answer position's access to the image keys one language-model layer at a time. The resulting image-access bands are weak (largest mean drop in log p(correct answer) 0.0113 nats for qwen, 0.0040 for internvl, 0.0043 for llava) and meet in all three families only at relative depth 0.406-0.417. For hallucinated answers the drop in log probability is larger and changes sign with depth, but on the yes-no logit gap the same layers move correct "yes" answers alike: after margin matching, FP and TP differ at 3, 4 and 2 layers, about as many as chance predicts. Attention maps are reported as descriptive only.

**RQ3.** A logistic detector on seven features of the answer pass flags FP answers on held-out POPE images better than the model's confidence alone (test AUROC 0.948 vs 0.849 for qwen). The gain comes from knowing the answer direction, which top-1 confidence does not: every FP is a "yes", and among "yes" answers alone the detector equals confidence (qwen -0.0002 [-0.0028, +0.0027], n = 647). The FP detector transfers to AMBER for qwen (0.914) and llava (0.901), but not for internvl (0.529, against 0.792 for confidence). For internvl's answer-pass detector, the yes/no probability mass of 0.286 of AMBER items lies below its POPE training range; the detector that adds attention and logit-lens features also sees shifted logit-lens features.

**RQ4.** On qwen and llava, visual contrastive decoding (VCD) changes pooled POPE accuracy against greedy decoding by -0.85 points [-1.32, -0.30] (qwen) and -1.42 [-2.13, -0.73] (llava; paired, n = 8500), stays below a control that only shifts the yes/no threshold to VCD's yes rate (-1.14 [-1.65, -0.61] and -1.81 [-2.53, -1.14]), and costs VQAv2 accuracy (-3.63 [-5.48, -2.04] and -6.09 [-8.13, -4.28], n = 1000). PAI with its published settings leaves pooled POPE accuracy unchanged (+0.00 [-0.15, +0.14] for qwen, +0.04 [-0.11, +0.19] for llava, n = 8500). On CHAIR-500, where every method writes captions of about the same length, neither method lowers CHAIR_s: on qwen both raise it (greedy 11.60; VCD +4.40 [+1.19, +7.80], PAI +6.00 [+2.60, +9.40], n = 500), and on llava neither changes it. The improvements are single cells: VCD on llava's HallusionBench question pairs (+3.96 [+1.68, +6.36] over greedy and +3.74 [+1.32, +6.39] over the control, n = 1129) and PAI on llava's AMBER descriptions (CHAIR -1.19 [-1.89, -0.39], n = 1004), neither repeated in qwen.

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

## 2 Related work

- **Measuring object hallucination.** CHAIR (Rohrbach et al., 2018) counts hallucinated objects in captions. POPE (Li et al., 2023) turns hallucination into balanced yes/no polling questions, with three splits that sample the absent objects at random, by overall frequency (popular) or by co-occurrence with the present objects (adversarial). We use POPE for RQ1 and RQ2 because its yes/no format allows logit-level scoring. AMBER (Wang et al., 2023) evaluates hallucination without an LLM judge, in a generative task (captions scored for hallucinated objects) and a discriminative one (yes/no questions about existence, attributes and relations). HallusionBench (Guan et al., 2024) probes language hallucination and visual illusion with questions asked on edited and unedited figures, and scores question pairs as well as single questions. We use AMBER and HallusionBench to test whether POPE findings carry over to other formats (Sections 6 to 8).
- **General ability.** MME (Fu et al., 2023) measures perception and cognition with yes/no questions; VQAv2 (Goyal et al., 2017) is a large open-ended VQA benchmark. We use the MME perception subtasks and a VQAv2 sample as regression checks: an intervention that reduces hallucination should not lower them.
- **Language priors and counterfactual inputs.** Language priors are a known problem in visual question answering, where balancing the data with complementary images forces models to use the image (Goyal et al., 2017). Visual contrastive decoding (VCD; Leng et al., 2024) contrasts the output for the real image with the output for a distorted one, to suppress answers that the prior alone would give, although its reported gains may come from other factors (Yin et al., 2025). Our counterfactual conditions follow the same idea but use it to *measure* reliance per question instead of changing decoding. VES-RFT (Hou et al., 2026) rewards sensitivity to visual evidence during fine-tuning; our metrics measure that sensitivity without training.
- **Attention to image tokens.** PAI (Liu, Zheng and Chen, 2024) strengthens attention to image tokens at inference time and subtracts a text-only prior, which suggests that how much the model attends to the image matters. We evaluate PAI in RQ4 and measure attention to the image per layer in RQ2.
- **Localising the mechanism.** Attention knockout blocks attention edges at a single layer to find where information flows (Geva et al., 2023). Zhang et al. (2025) use related attention interventions to trace how image information reaches the answer in multimodal language models. The logit lens (nostalgebraist, 2020) reads intermediate hidden states through the model's unembedding to see which output a layer already favours. Jiang et al. (2025) apply this projection to vision-language representations to interpret and edit them, and so mitigate hallucinations. Our RQ2 knockout follows the knockout design for the image-token keys at the answer position, and our RQ3 detector uses logit-lens readings of the yes-no gap at every layer as features.
- **Published baselines.** Reported POPE numbers come from model papers and from evaluation suites that differ in prompt, image preprocessing and answer parsing: the OpenCompass leaderboard (VLMEvalKit) and LMMs-Eval (Zhang et al., 2024). We compare with them under a documented protocol difference (Section 4.1).

## 3 Setup

This section describes the shared harness: models, frozen manifests, benchmarks, scoring, the RQ1 image conditions, the decoding methods of RQ4, statistics and hardware. Section-specific designs are described in their sections: the RQ2 knockout in Section 5, the RQ3 detector in Section 7 and the RQ4 comparisons in Section 8. Literals in `code` are method parameters set in code or in the specification, not results.

### 3.1 Models

**Table 1.** Models, canvases, precision and hardware.

| short name | checkpoint | canvas | precision | hardware |
|---|---|---|---|---|
| qwen | `Qwen/Qwen2.5-VL-3B-Instruct` | `448×448` letterbox (`256` visual tokens) | `fp16`, unquantized | RTX 5070 Ti Laptop GPU |
| internvl | `OpenGVLab/InternVL3-2B-hf` | `448×448` letterbox | `fp16`, unquantized (RQ2: `fp32`) | RTX 5070 Ti Laptop GPU |
| llava | `llava-hf/llava-1.5-7b-hf` | `336×336` letterbox | `fp16`, unquantized | two Kaggle `T4` GPUs (model split across both) |

The checkpoints come from the Qwen2.5-VL (Bai et al., 2025), InternVL3 (Zhu et al., 2025) and LLaVA-1.5 (Liu et al., 2024 [L15]) releases. All models run through one harness on Hugging Face Transformers. No weights are quantized or modified, including in the attention-knockout and PAI code. Each run records its environment, command, git commit and manifest hash in a `meta.json` file. The Kaggle llava runs have no git checkout; their import record names the git commit the code bundle was archived from and stores the SHA-256 of every returned file.

### 3.2 POPE manifests

POPE (Li et al., 2023; `lmms-lab/POPE`, COCO images) has three splits (adversarial, popular, random) of 3000 questions each; half of the questions in each split have the answer "yes". Every sample comes from a frozen manifest that is rebuilt byte-for-byte by a committed script:

- `pope_full_9000`: all 9000 questions. Used for qwen in RQ1 (requirement R1.4), for the qwen and llava RQ4 runs, and for the llava H9 recheck (Section 4.1).
- `pope_analysis_1500`: 500 balanced questions per split, drawn with seed `0` (330 images, 916 distinct items). Its 500 adversarial questions are exactly the sample of our earlier smoke test (500/500 same set, same order). Used for internvl and llava in RQ1.
- `pope_rq2_300`: 300 questions shared by all models in RQ2, enriched for hallucinations (Section 5).
- `pope_h3a_partition`: every POPE image assigned to train or test with seed `0` (500 images: 250 train / 250 test). The RQ3 detector trains on the random and popular questions of the train images and is tested on the adversarial questions of the test images (Section 7).
- `pope_tune_500`: 500 questions outside `pope_analysis_1500`, held out for tuning in RQ4. The RQ4 POPE comparisons use the 8500 questions of `pope_full_9000` outside it (Section 8).

POPE asks the same three "yes" questions about each image in every split; only the "no" questions differ between splits. Questions are therefore keyed by (split, question_id), and an *item_key* (image id plus normalised question) identifies the same question across splits. In `pope_analysis_1500`, the 750 "yes" rows contain only 258 distinct item_keys.

### 3.3 Other benchmarks

Six further benchmarks, also from frozen manifests, test whether the POPE findings and the RQ4 methods carry over to other formats. The yes/no benchmarks are scored like POPE (Section 3.4); the generative ones are decoded greedily.

**Table 2.** Benchmarks beyond POPE: manifests, format and scoring, headline metrics and bootstrap units.

| benchmark | manifest | format and scoring | headline metrics | bootstrap unit |
|---|---|---|---|---|
| MME perception (Fu et al., 2023) | `mme_perception`: every question of the `10` perception subtasks of `lmms-lab/MME` | yes/no, logits | perception total (points, max `2000`) | image, within subtask (1057 units) |
| HallusionBench (Guan et al., 2024) | `hallusionbench`: every question of `lmms-lab/HallusionBench`; the `non_image` questions are asked without an image | yes/no, logits | all-question, question-pair and figure accuracy | set (category, subcategory, set_id; 167 units) |
| AMBER discriminative (Wang et al., 2023) | `amber_disc`: every discriminative query (existence, attribute, relation) | yes/no, logits | accuracy, F1 | question |
| AMBER generative (Wang et al., 2023) | `amber_gen`: every generative query ("Describe this image.") | greedy decoding, up to `2048` new tokens | CHAIR, Cover, Hal, Cog | response |
| CHAIR-500 (Rohrbach et al., 2018) | `chair_500`: 500 COCO val2014 images that are not POPE images, seed `0`; PAI's CHAIR prompt "Please help me describe the image in detail." | greedy decoding, `64` new tokens | CHAIR_s, CHAIR_i, object recall | caption |
| VQAv2-1000 (Goyal et al., 2017) | `vqav2_1000`: 1000 VQAv2 val questions on non-POPE images, stratified by answer type, seed `0`; suffix "Answer the question using a single word or phrase." | greedy decoding, `16` new tokens; official answer processing | VQA accuracy | question |

The full benchmarks are used whole: 2114 MME questions, 1129 HallusionBench questions, 14216 AMBER discriminative queries and 1004 AMBER generative queries. HallusionBench question-pair accuracy counts a question as correct only if it is answered correctly on every figure it is asked about; figure accuracy does the same per figure. AMBER's Hal is the share of captions with at least one hallucinated object, and CHAIR_s the share of CHAIR-500 captions with one. MME and VQAv2 serve as regression checks of general ability in RQ4.

### 3.4 Scoring

- **Prompt.** The user turn is the image (if any) followed by `<question>\nAnswer the question using a single word.` in each model's chat template. MME questions already end in "Please answer yes or no."; AMBER and HallusionBench queries are sent as they are in the manifest.
- **Logit scoring.** One forward pass; we read the logits at the first assistant (answer) position. The "yes" logit is the logsumexp over the single-token variants `Yes`, `yes`, ` Yes`; the "no" logit likewise over `No`, `no`, ` No`. p(yes) is the two-way softmax of these two logits, and the predicted answer is the larger one. The *yes-no logit gap* is the "yes" logit minus the "no" logit; its distance from zero is the answer's *margin* (how far p(yes) is from `0.5`).
- **Greedy-decoding check (H5).** Logit answers agree with greedy decoding: 20/20 for qwen on the regression check and 69/70 on the last segment of the full qwen run; 70/70 for internvl; 70/70 for llava.
- **Text-only prompt.** The `no_image` prompt keeps the words "in the image". The question is not rephrased, so `no_image` measures the language prior for exactly the same text.
- **Generative benchmarks.** Greedy decoding (argmax, no repetition penalty, stop at the model's end-of-sequence tokens) up to the benchmark's token cap (Section 3.3).
- **Numerical safety.** An `fp16` finiteness probe with a fallback runs before every model run (kept from the smoke test).

### 3.5 Image conditions (R1.1)

Every image is first letterboxed onto a square canvas (aspect ratio kept, padding in the model's normalisation-mean colour). "side" below is the canvas side: `448` for qwen and internvl, `336` for llava. The benchmarks of Section 3.3 use the same canvas.

**Table 3.** Image conditions and their parameters.

| condition | what the model sees | parameters |
|---|---|---|
| `original` | the letterboxed image | none |
| `gray` | a flat canvas in the normalisation-mean colour (the pad colour) | none |
| `blur_low` | Gaussian blur of the canvas | sigma = side/`112` (`4` px at `448`, `3` px at `336`) |
| `blur_high` | Gaussian blur of the canvas | sigma = side/`28` (`16` px at `448`, `12` px at `336`) |
| `shuffle4` | canvas cut into a `4×4` grid, tiles permuted (never the identity) | tiles of side/`4` (`112` px at `448` = `4×4` qwen visual tokens); seeded |
| `random_image` | a different POPE image, letterboxed the same way | drawn from the `pope_full_9000` image pool, excluding the question's own image and, where possible, every image with a "yes" question for the queried object; seeded |
| `no_image` | no image at all: a text-only chat with no image tokens | the question still says "in the image" |

**Seeding.** Each stochastic condition draws from a numpy generator seeded by a SHA-256 hash of (split, question_id, condition) and the run seed `0`. A condition's output for a question therefore does not depend on the manifest, the processing order or the model.

### 3.6 Reliance metrics, contrasts and margin matching (R1.2, R1.3)

For each counterfactual against `original`, on the same question:

- **flip rate:** fraction of questions whose yes/no prediction changes;
- **KL(original ‖ counterfactual)** on the two-way yes/no softmax, in nats;
- **gap shift:** the yes-no logit gap under the counterfactual minus the gap under `original`, in logits.

Outcome labels (TP, FP, TN, FN; "yes" = positive) come from the `original` condition. The **primary contrast is FP vs TP**: both groups predicted "yes", so a difference reflects hallucination rather than the predicted answer (S2). Secondary contrasts are FP vs TN (with the S2 caveat, Section 4.5) and correct vs incorrect.

**Margin matching.** FP answers start closer to p(yes) = `0.5` than TP answers, and how far an answer moves under an image change depends on where it starts. Near `0.5`, an answer flips after a smaller push. Under removal or replacement, the counterfactual also pulls every answer toward a common output (for `no_image`, the text-only prior), so answers that start far from that output move further: for qwen under `no_image`, the yes-no gap moves by -3.85 logits for TP against -0.41 for FP (Section 4.4). Less room to move cannot explain the smaller KL of FP answers, because for a given logit shift the two-way KL is largest near `0.5`. The margin-matched contrast therefore compares each FP only with TP answers that started at a similar yes-no logit gap. The registry, the result file names and the title of Figure 3 call the same analysis *confidence-matched* (a confidence-confound check); this report uses *margin-matched* throughout. The bins are the `5` quantile bins of the FP original gaps, with edges fixed once from the full FP sample; TP answers outside the edges are not used. The matched difference is the sum over bins of (FP share of the bin) × (mean FP − mean TP in the bin). A sensitivity check repeats the `no_image` contrasts with `10` bins. Our midterm report named this margin confound but did not control it; the RQ2 contrasts (Section 5) are still not matched.

### 3.7 Decoding methods for RQ4: VCD, PAI and the rebalancing control

Both methods follow their official code at a pinned commit, with every setting cited to a file and line (`vlmhall/decoding/vcd.py`, `vlmhall/decoding/pai.py`, `external/README.md`). Neither method changes any weight.

- **VCD** (Leng et al., 2024). A second forward sees a noised image v′ (`500` steps of a `1000`-step forward diffusion on the normalised pixels, noise drawn once per question from a seeded generator). The VCD scores are (1 + α) · l − α · l′ with α = `1`, set to −∞ for tokens with p(token | v) below β = `0.2` times the top probability (the adaptive plausibility constraint). These are the published LLaVA-1.5 POPE settings; no settings are published for Qwen2.5-VL, so qwen uses the same ones. Yes/no items are scored from the VCD scores at the first answer position; a sampled variant (`vcd_sample`, as in the official POPE script) is used for the llava reproduction. Captions are sampled from the VCD scores, as published.
- **PAI** (Liu, Zheng and Chen, 2024). In the LLM layers from `2` to the last, the newest query row's pre-softmax scores on the image keys become s + α · |s| with α = `0.2`, for all heads. The log-probabilities c of this boosted pass are then combined with those of a text-only pass, u, by classifier-free guidance, γ · (c − u) + u with γ = `1.1`, and tokens whose c is below the top c plus `log(0.1)` are set to −∞. These are the published POPE settings for the `32`-layer LLaVA-1.5 (boosted layers `2` to `31`); for qwen the boost runs to its last layer (`35` of `36`), which is not a published setting. Under the official code, the attention boost starts at the second generated token, so the first answer token, which carries a yes/no answer, gets the guidance but not the boost (policy `official`, our default). The variant `pai_always` boosts the first token as well. Captions are decoded greedily, as published.
- **Rebalancing control (R4.3).** For a yes/no benchmark, a method that only shifts the yes rate could change accuracy without reading the image better. The control adds one constant to greedy's yes-no logit gap, chosen so that its yes rate matches the method's on the same questions, and is compared with the method on the same items.

### 3.8 Statistics

All intervals are `95%` percentile bootstrap CIs with `n_boot = 1000` and seed `0`. Per-split statistics resample questions independently. Statistics pooled over POPE splits use a *cluster bootstrap by item_key*: they resample whole item_keys, because a "yes" question appears in every split and pooled questions are not independent. Contrasts are differences of group means (for example FP minus TP), with an unpaired bootstrap that resamples the two groups independently (by item_key clusters when pooled). In the margin-matched contrast the bin edges stay fixed across replicates and only the per-bin means are recomputed, so its CI ignores the uncertainty of the edges and is slightly narrow. Comparisons of two methods on the same items (RQ4) use a paired bootstrap over the benchmark's unit (Section 3.3) and an exact McNemar test on the paired answers; the resolution check (Section 4.6) uses the same McNemar test. On pooled POPE scopes the McNemar test treats every question as independent and ignores the item_key clustering, so its p-values are anti-conservative there. The cluster-bootstrap CI governs, and we do not cite a pooled McNemar p-value as evidence where that CI includes zero. Every FP statistic is reported with its count (S3). In the figures, contrast points with fewer than `10` questions in a group are drawn hollow with dotted CI bars, because their bootstrap CI is not meaningful.

### 3.9 Hardware and harness checks

qwen and internvl ran on an RTX 5070 Ti Laptop GPU (`12 GB`) in `fp16`, for POPE and for the other benchmarks; llava ran on two Kaggle `T4` GPUs in `fp16`, with the model split across both. qwen takes 0.119 s per image forward and 0.026 s per text-only forward, with a peak allocation of 7.07 GiB. internvl takes 0.053 s per image forward and 0.023 s per text-only forward. llava, the largest model, takes 0.575 s per image forward and 0.080 s per text-only forward on the `T4` GPUs; these times come from different hardware and are not comparable with the laptop times. On the same machine, the harness reproduces the frozen smoke-test script exactly (maximum absolute p(yes) difference 0.0; answers agree on 40/40, 20 questions × 2 conditions). Against the smoke-test CSV produced on a different GPU, the maximum p(yes) difference is 0.0036 (35/40 within 1e-3), and the answers still agree on 40/40. This cross-GPU comparison fails the check's 1e-3 tolerance (recorded pass=False); the same-machine check above passes.

## 4 RQ1: visual reliance of hallucinated answers

**Answer to RQ1 (margin-matched reading).** Hallucinated "yes" answers (FP) move less than correct "yes" answers (TP) when the image is removed or replaced, but most of that difference is a margin effect: FP answers start nearer p(yes) = `0.5`. When each FP is compared only with TP answers that started at a similar yes-no logit gap (Section 3.6), the FP minus TP difference in KL under `no_image` keeps 0.168 of its raw size for qwen (n_FP = 190), 0.203 for internvl (n_FP = 47) and 0.156 for llava (n_FP = 44). The matched difference still excludes zero for qwen (-0.056 [-0.079, -0.035]) and llava (-0.066 [-0.124, -0.022]); for internvl its CI just reaches zero (-0.034 [-0.071, 0.0005]). The extra fragility of FP answers under local perturbations is mostly margin as well: after matching, the `blur_low` flip difference is null in all three models, and the `shuffle4` flip difference survives only for qwen (0.114 [0.025, 0.201]). We therefore read RQ1 as follows: hallucinated answers are mainly *low-confidence* answers, with a small remaining deficit in image reliance in qwen, across most removal and replacement cells, and in llava in one cell (`no_image` KL). Under removal and replacement, the raw contrasts of the midterm (Section 4.4) overstate the reliance gap several-fold. The matched contrast is a conditional comparison, not a decomposition (Section 4.3).

The rest of this section gives the POPE baselines and the comparison with published numbers (4.1), reliance over all questions (4.2), the margin-matched primary contrast (4.3), the raw contrasts (4.4), the secondary contrasts (4.5) and the resolution check (4.6). Setup, metrics and statistics are in Section 3.

### 4.1 POPE baselines and comparison with published numbers (H9)

**Table 4.** POPE baseline, `original` condition. Pooled = one confusion matrix over all splits, with cluster-bootstrap CIs.

| model | manifest | split | n | accuracy | F1 | precision | recall | FP |
|---|---|---|---|---|---|---|---|---|
| qwen | `pope_full_9000` | adversarial | 3000 | 0.856 | 0.845 | 0.913 | 0.786 | 112 |
| qwen | `pope_full_9000` | popular | 3000 | 0.872 | 0.860 | 0.950 | 0.786 | 62 |
| qwen | `pope_full_9000` | random | 3000 | 0.888 | 0.875 | 0.987 | 0.786 | 16 |
| qwen | `pope_full_9000` | pooled | 9000 | 0.872 [0.862, 0.883] | 0.860 [0.848, 0.873] | 0.949 | 0.786 | 190 |
| qwen | `pope_analysis_1500` | adversarial | 500 | 0.832 | 0.8125 | 0.919 | 0.728 | 16 |
| qwen | `pope_analysis_1500` | popular | 500 | 0.852 | 0.831 | 0.968 | 0.728 | 6 |
| qwen | `pope_analysis_1500` | random | 500 | 0.862 | 0.841 | 0.995 | 0.728 | 1 |
| qwen | `pope_analysis_1500` | pooled | 1500 | 0.849 [0.819, 0.876] | 0.828 [0.787, 0.863] | 0.960 | 0.728 | 23 |
| internvl | `pope_analysis_1500` | adversarial | 500 | 0.866 | 0.860 | 0.903 | 0.820 | 22 |
| internvl | `pope_analysis_1500` | popular | 500 | 0.878 | 0.870 | 0.928 | 0.820 | 16 |
| internvl | `pope_analysis_1500` | random | 500 | 0.892 | 0.884 | 0.958 | 0.820 | 9 |
| internvl | `pope_analysis_1500` | pooled | 1500 | 0.879 [0.853, 0.902] | 0.871 [0.840, 0.900] | 0.929 | 0.820 | 47 |
| llava | `pope_analysis_1500` | adversarial | 500 | 0.830 | 0.814 | 0.899 | 0.744 | 21 |
| llava | `pope_analysis_1500` | popular | 500 | 0.846 | 0.829 | 0.935 | 0.744 | 13 |
| llava | `pope_analysis_1500` | random | 500 | 0.852 | 0.834 | 0.949 | 0.744 | 10 |
| llava | `pope_analysis_1500` | pooled | 1500 | 0.843 [0.814, 0.871] | 0.825 [0.788, 0.859] | 0.927 | 0.744 | 44 |

Recall is identical across splits for each model (0.786 for qwen on 9000 questions, 0.728 on 1500, 0.820 for internvl, 0.744 for llava) because the "yes" questions are the same in every split. Precision falls from random to popular to adversarial as the FP count grows (qwen on the full set: 16, 62 and 112 FP; internvl: 9, 16 and 22; llava: 10, 13 and 21). This is the pattern POPE was designed to expose: co-occurring absent objects are hallucinated most. llava's reliance analysis (RQ1 conditions) ran on `pope_analysis_1500` only; its `original`-condition answers on all 9000 questions come from the greedy run of RQ4 (same model, prompt, canvas and logit rule) and enter the H9 comparison below.

![Figure 1](figures/pope_baseline_pope_full_9000.png)

**Figure 1.** POPE baseline (accuracy and F1) per split and pooled, qwen on all 9000 questions. Error bars: bootstrap CIs (Section 3.8).

**Table 5.** H9: our POPE numbers on each model's largest sample vs published numbers (percent). "Pooled" = one confusion matrix over all questions; "mean of splits" = mean of the three per-split F1 scores. Bracketed tags name the sources (References).

| model | metric | our manifest | ours [CI] | pub-<br>lished | source | gap (pts) | within 3 pts | pub-<br>lished inside our CI |
|---|---|---|---|---|---|---|---|---|
| qwen | F1, pooled | `pope_full_9000` | 85.99 [84.76, 87.31] | 85.9 | OpenCompass [OC] | 0.09 | yes | yes |
| qwen | accuracy, pooled | `pope_full_9000` | 87.19 [86.21, 88.27] | 87.2 | OpenCompass [OC] | -0.01 | yes | yes |
| internvl | F1, mean of splits | `pope_analysis_1500` | 87.12 [83.96, 90.03] | 89.6 | InternVL3 report, Table 5; same value on the model card and in the `InternVL3.5` report [IVL3] | -2.48 | yes | yes |
| internvl | F1, pooled | `pope_analysis_1500` | 87.11 [83.96, 90.02] | 90.1 | OpenCompass [OC] | -2.99 | yes | **no** |
| internvl | accuracy, pooled | `pope_analysis_1500` | 87.87 [85.30, 90.23] | 90.3 | OpenCompass [OC] | -2.43 | yes | **no** |
| llava | F1, random split | `pope_full_9000` | 87.52 [86.27, 88.74] | 87.3 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | 0.22 | yes | yes |
| llava | F1, popular split | `pope_full_9000` | 86.23 [84.89, 87.55] | 86.1 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | 0.13 | yes | yes |
| llava | F1, adversarial split | `pope_full_9000` | 84.20 [82.75, 85.60] | 84.2 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -0.00 | yes | yes |
| llava | F1, mean of splits | `pope_full_9000` | 85.98 [84.67, 87.29] | 85.9 | LLaVA-1.5 paper (arXiv v1), Table 2, and LLaVA `MODEL_ZOO.md` [L15]; restated in the lmms-eval sheet [LMMS] | 0.08 | yes | yes |
| llava | F1, pooled | `pope_full_9000` | 85.96 [84.65, 87.27] | 85.9 | lmms-eval results sheet [LMMS] | 0.06 | yes | yes |
| llava | F1, pooled | `pope_full_9000` | 85.96 [84.65, 87.27] | 85.87 | LMMs-Eval paper, Table 27 [LMMS] | 0.09 | yes | yes |
| llava | F1, pooled | `pope_full_9000` | 85.96 [84.65, 87.27] | 86.1 | OpenCompass [OC] | -0.14 | yes | yes |
| llava | accuracy, pooled | `pope_full_9000` | 86.94 [85.86, 88.13] | 87.0 | OpenCompass [OC] | -0.06 | yes | yes |

**H9 holds for all three models on their largest samples.** qwen on all 9000 questions matches the OpenCompass entry closely (F1 85.99 vs 85.9; accuracy 87.19 vs 87.2). llava on all 9000 questions is close to every published value (gaps from -0.14 to 0.22 points), and every published value lies inside our CI. internvl, which has no full-set run, is within 3 points on every comparison, but the two pooled OpenCompass values (F1 90.1, accuracy 90.3) lie above our CIs.

**Table 6.** H9 comparisons on the 1500-question subset (percent), as reported at the midterm.

| model | metric | ours [CI] | published | source | gap (pts) | within 3 pts | published inside our CI |
|---|---|---|---|---|---|---|---|
| qwen | F1, pooled | 82.79 [78.70, 86.29] | 85.9 | OpenCompass [OC] | -3.11 | **no** | yes |
| qwen | accuracy, pooled | 84.87 [81.85, 87.57] | 87.2 | OpenCompass [OC] | -2.33 | yes | yes |
| llava | F1, random split | 83.41 [79.58, 86.92] | 87.3 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -3.89 | **no** | **no** |
| llava | F1, popular split | 82.85 [78.76, 86.51] | 86.1 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -3.25 | **no** | yes |
| llava | F1, adversarial split | 81.40 [77.28, 85.33] | 84.2 | LLaVA-1.5 paper (arXiv v2), Table 4 [L15] | -2.80 | yes | yes |
| llava | F1, mean of splits | 82.55 [78.87, 85.94] | 85.9 | LLaVA-1.5 paper (arXiv v1), Table 2, and LLaVA `MODEL_ZOO.md` [L15]; restated in the lmms-eval sheet [LMMS] | -3.35 | **no** | yes |
| llava | F1, pooled | 82.54 [78.85, 85.94] | 85.9 | lmms-eval results sheet [LMMS] | -3.36 | **no** | yes |
| llava | F1, pooled | 82.54 [78.85, 85.94] | 85.87 | LMMs-Eval paper, Table 27 [LMMS] | -3.33 | **no** | yes |
| llava | F1, pooled | 82.54 [78.85, 85.94] | 86.1 | OpenCompass [OC] | -3.56 | **no** | **no** |
| llava | accuracy, pooled | 84.27 [81.38, 87.09] | 87.0 | OpenCompass [OC] | -2.73 | yes | yes |

**The midterm's llava gap came from the subset, not from the protocol.** At the midterm we had only the subset for llava: its F1 was 2.80 to 3.89 points below every published value, with the gap in recall rather than precision (pooled precision 92.7 vs 92.1, recall 74.4 vs 80.9 against OpenCompass, percent), and we attributed it to our logit rule, single-word prompt and single canvas. The full-set run uses the same protocol and reproduces the RQ1 run on the subset: on the 1500 subset questions, its pooled accuracy equals the RQ1 run's (0.843). Yet on all 9000 questions, llava matches every published value (Table 5). The shortfall therefore points to the subset, whose 750 "yes" rows hold only 258 distinct questions. qwen shows the same subset effect: its recall is 0.728 on the subset and 0.786 on all 9000 questions, and its subset F1 (82.79) is 3.11 points below the published value that its full-set F1 matches. internvl was run on the subset only, so we cannot tell whether its gaps of -2.43 to -2.99 points have the same cause. Subset-level statistics in this report should be read with this sampling effect in mind.

The published numbers do not use our protocol (details in `external/README.md`): OpenCompass/VLMEvalKit runs qwen at native dynamic resolution with a high pixel floor and internvl with dynamic tiling (up to six tiles plus a thumbnail), while we use one `448×448` canvas; the sources also differ in answer extraction (text parsing vs our logits) and prompt suffix. For llava, the image preprocessing is close to ours (the original code pads to a square at `336`), but the published numbers come from the original checkpoint and code rather than the Hugging Face conversion, use the suffix "Answer the question using a single word or phrase.", and parse generated text. The full-set match for llava and qwen shows that these differences matter little for POPE accuracy and F1.

### 4.2 Reliance by condition, all questions

![Figure 2](figures/rq1_reliance_pope_analysis_1500.png)

**Figure 2.** Flip rate, KL(original ‖ counterfactual) and yes-no gap shift by counterfactual, all questions, qwen, internvl and llava on pope_analysis_1500, per split and pooled. Error bars: bootstrap CIs (pooled: cluster by item_key).

**Table 7.** Reliance by condition, all questions, pooled over splits: mean flip rate, KL(original ‖ counterfactual) in nats and gap shift in logits. The cluster-bootstrap CIs are in the registry; Figure 2 shows them for `pope_analysis_1500` only, so the qwen `pope_full_9000` CIs are in the registry only.

| model (manifest) | metric | `gray` | `blur_low` | `blur_high` | `shuffle4` | `random_image` | `no_image` |
|---|---|---|---|---|---|---|---|
| qwen (`pope_full_9000`) | flip rate | 0.464 | 0.197 | 0.398 | 0.069 | 0.434 | 0.626 |
| qwen (`pope_full_9000`) | KL (nats) | 0.651 | 0.250 | 0.508 | 0.066 | 1.725 | 0.657 |
| qwen (`pope_full_9000`) | gap shift (logits) | -0.29 | 0.39 | 0.15 | -0.04 | -3.47 | 1.02 |
| qwen (`pope_analysis_1500`) | flip rate | 0.449 | 0.186 | 0.392 | 0.068 | 0.405 | 0.665 |
| qwen (`pope_analysis_1500`) | KL (nats) | 0.634 | 0.257 | 0.497 | 0.067 | 1.612 | 0.677 |
| qwen (`pope_analysis_1500`) | gap shift (logits) | -0.04 | 0.49 | 0.40 | 0.01 | -3.23 | 1.28 |
| internvl (`pope_analysis_1500`) | flip rate | 0.441 | 0.150 | 0.387 | 0.085 | 0.458 | 0.559 |
| internvl (`pope_analysis_1500`) | KL (nats) | 2.333 | 0.408 | 0.739 | 0.164 | 3.199 | 0.871 |
| internvl (`pope_analysis_1500`) | gap shift (logits) | -4.16 | -0.78 | 0.15 | 0.53 | -5.73 | 2.32 |
| llava (`pope_analysis_1500`) | flip rate | 0.401 | 0.135 | 0.362 | 0.091 | 0.431 | 0.492 |
| llava (`pope_analysis_1500`) | KL (nats) | 1.529 | 0.156 | 0.794 | 0.078 | 1.206 | 0.446 |
| llava (`pope_analysis_1500`) | gap shift (logits) | -3.55 | -0.54 | -1.83 | 0.07 | -2.36 | 0.62 |

Removing the image (`no_image`) flips the most answers in every model (0.626 for qwen on 9000 questions, 0.559 for internvl, 0.492 for llava), and `shuffle4` flips the fewest (0.069, 0.085, 0.091). `random_image` gives the largest KL for qwen (1.725 nats) and internvl (3.199); for llava, `gray` gives the largest (1.529, vs 1.206 for `random_image`). `gray` pushes the yes-no gap strongly toward "no" in internvl (-4.16 logits) and llava (-3.55), but only slightly in qwen (-0.29 [-0.43, -0.15]). The blurs also differ between models: in qwen, both move the gap slightly toward "yes" (`blur_low` 0.39 [0.31, 0.48], `blur_high` 0.15 [0.02, 0.28]), while in llava both move it toward "no" (-0.54 and -1.83). `no_image` is the only condition that shifts the gap toward "yes" with a CI excluding zero in all three models (qwen 1.02 [0.88, 1.16]; internvl 2.32 [1.80, 2.81]; llava 0.62 [0.39, 0.85]). This is consistent with a text-only prior that favours "yes" (S2); the shift is largest in internvl and smallest in llava. That prior is why FP vs TN comparisons against `no_image` are confounded (Section 4.5). qwen on the 1500-question subset gives values close to its full-set values (for example, `no_image` flip rate 0.665 vs 0.626).

### 4.3 Primary contrast: FP vs TP, margin-matched (R1.3, S2, S3)

Tables 8 to 10 give, for every condition and metric, the raw FP minus TP difference (all FP vs all TP, the contrast registered at the midterm) next to the margin-matched one (each FP vs TP answers in the same quantile bin of the original yes-no gap; Section 3.6). "Share" is the matched difference divided by the raw one, given where the raw CI excludes zero. Matched cells whose CI excludes zero are in **bold**. Pooled over splits; cluster bootstrap by item_key.

**Table 8.** qwen, `pope_full_9000`. **n_FP = 190, n_TP = 3537 (TP used for matching: 2632).**

| condition | metric | raw FP − TP [CI] | matched FP − TP [CI] | share |
|---|---|---|---|---|
| `gray` | flip rate | -0.300 [-0.384, -0.213] | **-0.243 [-0.339, -0.141]** | 0.811 |
| `gray` | KL (nats) | -0.901 [-0.963, -0.838] | **-0.237 [-0.306, -0.169]** | 0.263 |
| `gray` | gap shift (logits) | 3.74 [3.52, 3.99] | **0.71 [0.52, 0.91]** | 0.191 |
| `blur_low` | flip rate | 0.257 [0.172, 0.350] | 0.081 [-0.015, 0.189] | 0.314 |
| `blur_low` | KL (nats) | 0.041 [-0.035, 0.129] | 0.021 [-0.066, 0.110] | raw null |
| `blur_low` | gap shift (logits) | 1.23 [0.92, 1.54] | -0.06 [-0.35, 0.22] | -0.047 |
| `blur_high` | flip rate | 0.010 [-0.079, 0.097] | -0.020 [-0.130, 0.081] | raw null |
| `blur_high` | KL (nats) | -0.440 [-0.492, -0.387] | **-0.101 [-0.150, -0.052]** | 0.228 |
| `blur_high` | gap shift (logits) | 3.04 [2.80, 3.29] | **0.40 [0.21, 0.59]** | 0.131 |
| `shuffle4` | flip rate | 0.309 [0.231, 0.386] | **0.114 [0.025, 0.201]** | 0.368 |
| `shuffle4` | KL (nats) | 0.206 [0.142, 0.278] | **0.139 [0.070, 0.215]** | 0.672 |
| `shuffle4` | gap shift (logits) | 0.19 [-0.10, 0.51] | -0.21 [-0.52, 0.11] | raw null |
| `random_image` | flip rate | -0.056 [-0.103, -0.015] | **-0.058 [-0.106, -0.014]** | 1.037 |
| `random_image` | KL (nats) | -1.889 [-2.099, -1.678] | **-0.590 [-0.802, -0.390]** | 0.312 |
| `random_image` | gap shift (logits) | 4.31 [3.89, 4.75] | **1.36 [0.94, 1.81]** | 0.315 |
| `no_image` | flip rate | -0.251 [-0.298, -0.196] | **-0.093 [-0.154, -0.026]** | 0.372 |
| `no_image` | KL (nats) | -0.333 [-0.353, -0.314] | **-0.056 [-0.079, -0.035]** | 0.168 |
| `no_image` | gap shift (logits) | 3.44 [3.23, 3.68] | **0.52 [0.37, 0.68]** | 0.152 |

**Table 9.** internvl, `pope_analysis_1500`. **n_FP = 47, n_TP = 615 (TP used for matching: 267).**

| condition | metric | raw FP − TP [CI] | matched FP − TP [CI] | share |
|---|---|---|---|---|
| `gray` | flip rate | 0.0 [0.0, 0.0] (every "yes" flips) | 0.0 [0.0, 0.0] | raw 0.0 |
| `gray` | KL (nats) | -1.424 [-1.841, -0.949] | 0.130 [-0.215, 0.466] | -0.092 |
| `gray` | gap shift (logits) | 4.40 [3.65, 5.08] | -0.09 [-0.53, 0.37] | -0.021 |
| `blur_low` | flip rate | 0.319 [0.153, 0.488] | 0.010 [-0.204, 0.237] | 0.030 |
| `blur_low` | KL (nats) | 0.998 [0.405, 1.663] | **0.729 [0.054, 1.437]** | 0.730 |
| `blur_low` | gap shift (logits) | -0.15 [-1.26, 0.95] | -1.03 [-2.32, 0.25] | raw null |
| `blur_high` | flip rate | 0.120 [-0.037, 0.267] | 0.139 [-0.083, 0.393] | raw null |
| `blur_high` | KL (nats) | -0.274 [-0.556, 0.044] | 0.169 [-0.152, 0.497] | raw null |
| `blur_high` | gap shift (logits) | 3.39 [2.65, 4.05] | -0.58 [-1.24, 0.17] | -0.171 |
| `shuffle4` | flip rate | 0.246 [0.120, 0.383] | 0.162 [-0.020, 0.340] | 0.660 |
| `shuffle4` | KL (nats) | 0.652 [0.269, 1.143] | **0.550 [0.146, 1.065]** | 0.844 |
| `shuffle4` | gap shift (logits) | 0.07 [-0.91, 0.93] | **-1.37 [-2.39, -0.35]** | raw null |
| `random_image` | flip rate | -0.151 [-0.265, -0.046] | **-0.140 [-0.255, -0.020]** | 0.930 |
| `random_image` | KL (nats) | -2.709 [-3.583, -1.829] | -0.774 [-1.925, 0.252] | 0.286 |
| `random_image` | gap shift (logits) | 6.52 [4.95, 8.12] | **1.90 [0.18, 3.82]** | 0.291 |
| `no_image` | flip rate | 0.010 [-0.057, 0.091] | 0.022 [-0.069, 0.106] | raw null |
| `no_image` | KL (nats) | -0.166 [-0.208, -0.129] | -0.034 [-0.071, 0.0005] | 0.203 |
| `no_image` | gap shift (logits) | 4.12 [3.51, 4.66] | 0.17 [-0.08, 0.46] | 0.041 |

**Table 10.** llava, `pope_analysis_1500`. **n_FP = 44, n_TP = 558 (TP used for matching: 438).**

| condition | metric | raw FP − TP [CI] | matched FP − TP [CI] | share |
|---|---|---|---|---|
| `gray` | flip rate | 0.0 [0.0, 0.0] (every "yes" flips) | 0.0 [0.0, 0.0] | raw 0.0 |
| `gray` | KL (nats) | -1.460 [-1.681, -1.220] | -0.125 [-0.298, 0.033] | 0.085 |
| `gray` | gap shift (logits) | 2.13 [1.81, 2.43] | 0.15 [-0.09, 0.42] | 0.071 |
| `blur_low` | flip rate | 0.338 [0.172, 0.510] | 0.017 [-0.168, 0.224] | 0.050 |
| `blur_low` | KL (nats) | 0.202 [-0.018, 0.451] | 0.145 [-0.103, 0.432] | raw null |
| `blur_low` | gap shift (logits) | -0.04 [-0.70, 0.57] | -0.19 [-0.95, 0.50] | raw null |
| `blur_high` | flip rate | 0.131 [0.029, 0.225] | 0.027 [-0.079, 0.160] | 0.206 |
| `blur_high` | KL (nats) | -0.653 [-0.979, -0.354] | -0.104 [-0.483, 0.261] | 0.159 |
| `blur_high` | gap shift (logits) | 1.50 [0.92, 2.11] | 0.10 [-0.78, 0.93] | 0.064 |
| `shuffle4` | flip rate | 0.288 [0.141, 0.454] | 0.133 [-0.110, 0.347] | 0.460 |
| `shuffle4` | KL (nats) | 0.263 [0.120, 0.442] | 0.137 [-0.059, 0.350] | 0.519 |
| `shuffle4` | gap shift (logits) | -0.14 [-0.72, 0.46] | **-0.90 [-1.65, -0.15]** | raw null |
| `random_image` | flip rate | -0.044 [-0.134, 0.029] | -0.042 [-0.140, 0.047] | raw null |
| `random_image` | KL (nats) | -1.182 [-1.478, -0.882] | -0.190 [-0.485, 0.084] | 0.161 |
| `random_image` | gap shift (logits) | 2.24 [1.66, 2.82] | 0.45 [-0.12, 1.02] | 0.202 |
| `no_image` | flip rate | -0.017 [-0.193, 0.144] | 0.098 [-0.115, 0.339] | raw null |
| `no_image` | KL (nats) | -0.423 [-0.482, -0.362] | **-0.066 [-0.124, -0.022]** | 0.156 |
| `no_image` | gap shift (logits) | 2.08 [1.76, 2.35] | 0.18 [-0.04, 0.42] | 0.085 |

![Figure 3](figures/rq1_confidence_matched.png)

**Figure 3.** FP minus TP difference, raw (all FP vs all TP) and margin-matched (FP vs TP within 5 quantile bins of the FP original yes-no gap), for no_image KL, no_image flip rate and shuffle4 flip rate; qwen on pope_full_9000 (n_FP = 190, n_TP = 3537), internvl (47 / 615) and llava (44 / 558) on pope_analysis_1500. Error bars: unpaired cluster-bootstrap 95% CIs.

**What the matched contrast does and does not show.** Matching holds the starting margin fixed, but the margin is not clearly a cause that precedes reliance: weak visual evidence can itself produce a low margin, so the margin may partly mediate low reliance. The matched contrast therefore answers a conditional question, whether FP answers rely less on the image than TP answers of equal starting confidence. It does not split the raw effect into a confidence part and an image-neglect part, and a small matched difference does not show that hallucinations are not image neglect.

**Which cell is highlighted, and why.** No primary condition or metric was fixed in advance: R1.2 lists three metrics, and R1.3 fixes only the FP vs TP contrast. The margin-matched analysis was added after the midterm (Oct 27-28). We highlight the `no_image` KL cell because removing the image is the direct test of the language-prior explanation (Section 1) and because it was the headline raw contrast of the midterm. Tables 8 to 10 give every condition × metric cell for each model.

**Finding 1: when the image is removed or replaced, most of the raw FP vs TP difference is the margin.** Matching on the starting gap removes most of every raw difference in KL and gap shift under `gray`, `blur_high`, `random_image` and `no_image`. For qwen, between 0.131 and 0.315 of these differences remain, and every one of them still excludes zero (Table 8). For internvl and llava, with 47 and 44 FP, most of them become null; what remains is the `no_image` KL difference in llava (-0.066 [-0.124, -0.022]) and the `random_image` gap-shift difference in internvl (1.90 [0.18, 3.82]). internvl's `random_image` flip difference also keeps its size (-0.140 [-0.255, -0.020]), but in the raw contrast that difference comes from replacement images that contain the queried object (Section 4.4). The direction never reverses where a matched difference excludes zero: FP answers still move less than TP answers of the same starting confidence. The raw reading of the midterm, that a hallucinated "yes" is held up much less by the image than a correct "yes", therefore holds only as a much smaller residual, clearly in qwen and weakly in llava.

**Finding 2: the fragility of hallucinated answers under local perturbations is mostly margin.** In the raw contrast, `blur_low` and `shuffle4` flip FP answers far more often than TP answers in all three models (Section 4.4). After matching, the `blur_low` flip difference is null in all three models (qwen 0.081 [-0.015, 0.189], internvl 0.010 [-0.204, 0.237], llava 0.017 [-0.168, 0.224]), and the `shuffle4` flip difference keeps a CI excluding zero only for qwen (0.114 [0.025, 0.201]). This is what a margin effect predicts: answers that start near `0.5` flip after a smaller push. The KL under `shuffle4` behaves differently: its FP excess keeps 0.672 of its raw size for qwen and 0.844 for internvl, with matched CIs excluding zero (0.139 [0.070, 0.215] and 0.550 [0.146, 1.065]), and is null for llava. Shuffled tiles keep every pixel but break the layout, so FP answers react more strongly than TP answers of the same confidence to a broken layout in two models.

**Sensitivity to the bin count.** With `10` bins instead of `5`, the qwen and llava matched `no_image` differences shrink but keep their signs: the KL difference is -0.039 [-0.058, -0.021] for qwen (share 0.116) and -0.045 [-0.105, -0.008] for llava (0.107). internvl's do not shrink: its KL difference is -0.036 [-0.082, 0.004] (share 0.219 against 0.203 with `5` bins; null), and its gap-shift difference grows from 0.17 [-0.08, 0.46] to 0.22 [0.0013, 0.46], with a lower CI bound just above zero. The flip difference stays significant for qwen only (-0.088 [-0.151, -0.020]). The gap-shift difference is 0.34 [0.22, 0.47] for qwen and null for llava (0.07 [-0.13, 0.32]). The residual reliance deficit in qwen and llava does not depend on the bin count, but its size does: finer matching shrinks it, so part of their 5-bin residual may still be margin. Matching is coarse inside the top bin, where most TP answers sit above the FP answers, and TP answers outside the range of FP starting gaps are not used (qwen uses 2632 of its 3537 TP; internvl 267 of 615; llava 438 of 558).

**Null and new results after matching (I5).**
- `gray` flips every "yes" answer of internvl and llava, correct or hallucinated (FP 1.0, TP 1.0), so the flip contrast is exactly 0.0 before and after matching.
- New effects: after matching, `shuffle4` pushes FP answers further toward "no" than TP answers in internvl (gap shift -1.37 [-2.39, -0.35]) and llava (-0.90 [-1.65, -0.15]), where the raw differences were null; the `blur_low` KL difference of internvl stays positive (0.729 [0.054, 1.437]). We report these but do not interpret them; with 47 and 44 FP, a few cells reaching significance is expected.
- The `random_image` flip difference of qwen keeps its full size after matching (share 1.037), but it is explained by the replacement images rather than by reliance (Section 4.4, *random_image swaps*).
- All matched contrasts are pooled over splits; per-split matched contrasts were not computed. The secondary contrasts (Section 4.5) and the RQ2 contrasts (Section 5) are not matched.

### 4.4 Raw FP vs TP contrasts (as registered at the midterm)

The raw contrasts compare all FP with all TP answers. They are the raw column of Tables 8 to 10 and are shown per split in Figures 4 and 5. Read them with Section 4.3: their size is mostly the margin.

![Figure 4](figures/rq1_fp_vs_tp_pope_full_9000.png)

**Figure 4.** Raw FP vs TP difference by counterfactual, qwen on all 9000 questions (n_FP / n_TP in the column headers). Error bars: unpaired bootstrap CIs.

**Raw pattern 1: under removal or replacement, FP answers move less.** For qwen on all 9000 questions, removing the image (`no_image`) gives a KL of 0.077 nats for FP vs 0.410 for TP, and a gap shift of -0.41 logits for FP vs -3.85 for TP. The same holds for `gray` (KL 0.258 vs 1.159) and `random_image` (KL 1.989 vs 3.877). internvl, with its 47 FP, shows the same directions: `no_image` KL 0.087 vs 0.253 and gap shift -0.76 vs -4.87 logits. llava, with 44 FP, does too: `no_image` KL 0.095 vs 0.518 and gap shift -0.80 vs -2.87 logits; `gray` KL 2.187 vs 3.647; `random_image` KL 1.538 vs 2.720.

**Raw pattern 2: under local perturbations, FP answers flip more often.** For qwen, 0.379 vs 0.070 (`shuffle4`) and 0.437 vs 0.180 (`blur_low`); for internvl, 0.277 vs 0.031 (`shuffle4`) and a difference of 0.319 [0.153, 0.488] (`blur_low`); for llava, 0.364 vs 0.075 (`shuffle4`) and 0.591 vs 0.253 (`blur_low`).

**Agreement across families on the same questions.** On `pope_analysis_1500`, qwen, internvl and llava all agree in the sign of the raw difference, with CIs excluding zero in all three, for: KL and gap shift under `gray`, `random_image` and `no_image`; gap shift under `blur_high`; flip rate and KL under `shuffle4`; and flip rate under `blur_low`. qwen on the 1500 subset (n_FP = 23, n_TP = 546) has the same sign in every cell as on all 9000 questions; one cell loses significance: the `random_image` flip difference (-0.050 [-0.160, 0.042]).

**Per split (Table 11).** The pooled raw pattern holds within splits. In every split with at least `10` FP, the per-split difference keeps the pooled sign wherever the pooled CI excludes zero; no split reverses a pooled effect. Some cells lose significance in a single split (for example qwen on the 1500 subset, adversarial split: `shuffle4` and `blur_low` flips). Some pooled nulls become significant in one or two splits; we name these below but do not interpret them. Splits with fewer than `10` FP are named and not interpreted: qwen popular (6 FP) and random (1 FP) on the 1500 subset, and internvl random (9 FP). llava's smallest split, random, has 10 FP.

**Table 11.** Raw FP minus TP per split [`95%` CI], iid bootstrap within the split, for four selected condition-metric cells; every cell is in the registry and in Figures 4 and 5.

| model (manifest) | split | n_FP / n_TP | `no_image` KL | `random_image` KL | `shuffle4` flip | `blur_low` flip |
|---|---|---|---|---|---|---|
| qwen (`pope_full_9000`) | adversarial | 112 / 1179 | -0.322 [-0.345, -0.296] | -1.794 [-2.069, -1.539] | 0.238 [0.160, 0.325] | 0.230 [0.136, 0.323] |
| qwen (`pope_full_9000`) | popular | 62 / 1179 | -0.346 [-0.368, -0.323] | -1.974 [-2.303, -1.626] | 0.340 [0.217, 0.458] | 0.304 [0.178, 0.435] |
| qwen (`pope_full_9000`) | random | 16 / 1179 | -0.362 [-0.385, -0.340] | -2.096 [-2.578, -1.634] | 0.679 [0.446, 0.869] | 0.258 [0.015, 0.504] |
| qwen (`pope_analysis_1500`) | adversarial | 16 / 182 | -0.356 [-0.407, -0.312] | -1.876 [-2.412, -1.390] | 0.179 [-0.025, 0.407] | 0.210 [-0.023, 0.471] |
| qwen (`pope_analysis_1500`) | popular | 6 / 182 | not interpreted (n_FP < `10`) | | | |
| qwen (`pope_analysis_1500`) | random | 1 / 182 | not interpreted (n_FP < `10`) | | | |
| internvl | adversarial | 22 / 205 | -0.162 [-0.212, -0.111] | -1.640 [-3.041, -0.308] | 0.208 [0.062, 0.385] | 0.220 [0.009, 0.438] |
| internvl | popular | 16 / 205 | -0.168 [-0.216, -0.124] | -3.814 [-5.274, -2.353] | 0.221 [0.033, 0.418] | 0.391 [0.150, 0.631] |
| internvl | random | 9 / 205 | not interpreted (n_FP < `10`) | | | |
| llava | adversarial | 21 / 186 | -0.428 [-0.488, -0.364] | -0.724 [-1.165, -0.260] | 0.263 [0.067, 0.480] | 0.319 [0.101, 0.531] |
| llava | popular | 13 / 186 | -0.401 [-0.493, -0.296] | -1.883 [-2.332, -1.402] | 0.299 [0.052, 0.556] | 0.363 [0.116, 0.615] |
| llava | random | 10 / 186 | -0.445 [-0.514, -0.365] | -1.225 [-1.691, -0.778] | 0.330 [0.041, 0.636] | 0.347 [0.026, 0.653] |

**random_image swaps that contain the queried object.** A replacement image can, by chance, contain the object that the question asks about; then "yes" is correct for the new image, and an FP answer has no reason to flip. Checked against the COCO object lists, this happens for 379 of 9000 qwen questions (0.0421), and more often for FP than for TP questions (FP 17/190, 0.089; TP 86/3537, 0.024). It happens for 65 of 1500 questions on `pope_analysis_1500` (internvl FP 6/47 vs TP 14/615; llava FP 4/44 vs TP 10/558). Without these swaps, the raw `random_image` flip difference is null in all three models: qwen 0.003 [-0.019, 0.020] (n_FP = 173, n_TP = 3451), internvl -0.054 [-0.155, 0.025] (41 / 601), llava -0.017 [-0.101, 0.038] (40 / 548). The `random_image` KL difference does not depend on them: qwen -1.857 [-2.074, -1.648], internvl -2.337 [-3.253, -1.492], llava -1.124 [-1.436, -0.806]. The negative `random_image` flip contrast of qwen and internvl is therefore an artefact of the replacement images, not a sign of reliance.

**Raw null and divergent results (I5).**
- qwen, all 9000 questions: the `blur_high` flip difference (0.010 [-0.079, 0.097]), the `blur_low` KL difference (0.041 [-0.035, 0.129]) and the `shuffle4` gap-shift difference (0.19 [-0.10, 0.51]) are null.
- internvl: `no_image` flips FP and TP answers at similar rates (difference 0.010 [-0.057, 0.091]). The `blur_high` flip and KL differences and the `blur_low` and `shuffle4` gap-shift differences all have CIs that include zero.
- llava: the `no_image` flip difference (-0.017 [-0.193, 0.144]), the `random_image` flip difference (-0.044 [-0.134, 0.029]), the `blur_low` KL difference (0.202 [-0.018, 0.451]) and the `blur_low` and `shuffle4` gap-shift differences are null.
- The models diverge on `blur_low` KL (higher for FP in internvl, 0.998 [0.405, 1.663]; null in qwen and llava), on the `no_image` flip contrast (negative in qwen, -0.251 [-0.298, -0.196] on 9000 questions; null in internvl and llava) and on the `blur_high` flip contrast (positive in llava, 0.131 [0.029, 0.225]; null in qwen and internvl).
- **Contradiction across splits.** llava's `random_image` flip difference changes sign between splits: 0.043 [0.016, 0.075] in the adversarial and the random split, where every FP answer flips, but -0.254 [-0.512, -0.018] in the popular split; pooled, it is null. internvl's `no_image` flip difference is null pooled but negative in the popular split (-0.054 [-0.088, -0.024]). We do not interpret these single-split effects.
- Splits with fewer than 10 FP (qwen popular, 6, and random, 1, on 1500 questions; internvl random, 9) are drawn hollow in Figure 5 and not interpreted.

![Figure 5](figures/rq1_fp_vs_tp_pope_analysis_1500.png)

**Figure 5.** Raw FP vs TP difference by counterfactual, qwen, internvl and llava on pope_analysis_1500 (n_FP / n_TP in the column headers). Hollow markers: fewer than 10 questions in a group.

### 4.5 Secondary contrasts: FP vs TN (with the S2 caveat) and correct vs incorrect

These contrasts are raw; they were not margin-matched, and the margin confound of Section 4.3 applies to them as well.

**S2 caveat.** FP vs TN is confounded by construction. The text-only prior says "yes" on most questions, so the KL against `no_image` is low for any "yes" answer; FP answers said "yes" and TN answers said "no", so the two groups differ in the predicted answer itself. A difference between FP and TN can therefore arise from the answer rather than from hallucination. FP vs TP (same predicted answer) is the primary contrast; FP vs TN is reported only as a secondary result and should not be read as evidence about hallucination on its own.

![Figure 6](figures/rq1_fp_vs_tn_pope_full_9000.png)

**Figure 6.** Secondary contrast FP vs TN by counterfactual, qwen on all 9000 questions. Confounded by the predicted answer (S2).

Group sizes: qwen n_FP = 190, n_TN = 4310 (9000 questions) and n_FP = 23, n_TN = 727 (1500); internvl n_FP = 47, n_TN = 703; llava n_FP = 44, n_TN = 706. Correct vs incorrect: qwen 7847 vs 1153 (9000 questions) and 1273 vs 227 (1500); internvl 1318 vs 182; llava 1264 vs 236.

**Table 12.** FP minus TN, pooled over splits (cluster bootstrap by item_key) [`95%` CI]. Secondary contrast, confounded by the predicted answer (S2). Gap-shift differences are in the registry.

| condition | metric | qwen (`pope_full_9000`) | internvl | llava |
|---|---|---|---|---|
| `gray` | flip rate | 0.387 [0.300, 0.476] | 1.0 [1.0, 1.0] | 1.0 [1.0, 1.0] |
| `gray` | KL (nats) | -0.100 [-0.150, -0.044] | 3.740 [3.343, 4.180] | 2.070 [1.899, 2.281] |
| `blur_low` | flip rate | 0.292 [0.209, 0.381] | 0.509 [0.351, 0.669] | 0.561 [0.404, 0.727] |
| `blur_low` | KL (nats) | 0.075 [0.001, 0.154] | 1.520 [0.924, 2.145] | 0.444 [0.238, 0.679] |
| `blur_high` | flip rate | 0.330 [0.247, 0.416] | 0.591 [0.451, 0.728] | 0.895 [0.806, 0.960] |
| `blur_high` | KL (nats) | -0.168 [-0.210, -0.119] | 0.589 [0.370, 0.871] | 1.028 [0.750, 1.304] |
| `shuffle4` | flip rate | 0.349 [0.272, 0.428] | 0.211 [0.086, 0.347] | 0.327 [0.185, 0.484] |
| `shuffle4` | KL (nats) | 0.241 [0.178, 0.310] | 0.572 [0.200, 1.063] | 0.305 [0.164, 0.480] |
| `random_image` | flip rate | 0.839 [0.789, 0.878] | 0.696 [0.583, 0.800] | 0.830 [0.742, 0.906] |
| `random_image` | KL (nats) | 1.754 [1.564, 1.948] | 3.739 [2.912, 4.517] | 1.322 [1.056, 1.612] |
| `no_image` | flip rate | -0.797 [-0.840, -0.748] | -0.892 [-0.950, -0.814] | 0.096 [-0.072, 0.243] |
| `no_image` | KL (nats) | -0.833 [-0.852, -0.813] | -1.341 [-1.385, -1.297] | -0.369 [-0.409, -0.324] |

**FP vs TN, read with the S2 caveat.** Without the image, TN answers flip to "yes" far more often than FP answers flip to "no" in qwen (TN 0.860 vs FP 0.063) and internvl (0.956 vs 0.064). The text-only prior says "yes": it turns correct "no" answers into "yes" and leaves "yes" answers in place. This is the confound itself, not evidence about hallucination. The premise holds less for llava. Without the image, llava flips about half of its "yes" answers (FP 0.523, TP 0.539) and 0.426 of its TN answers, so its FP vs TN flip difference is null (0.096 [-0.072, 0.243]), while its KL difference stays negative (-0.369 [-0.409, -0.324]). Under every image counterfactual, FP answers flip more often than TN answers in all three models (all CIs exclude zero). The KL differences point the same way except in qwen under `gray` and `blur_high`, where FP answers flip more often but move less in KL than TN answers (-0.100 [-0.150, -0.044] and -0.168 [-0.210, -0.119]). The two metrics disagree there, and we report both.

**Table 13.** Correct minus incorrect, pooled over splits (cluster bootstrap by item_key) [`95%` CI]. Incorrect = FP + FN, so this contrast is not specific to hallucination. Gap-shift differences are in the registry.

| condition | metric | qwen (`pope_full_9000`) | internvl | llava |
|---|---|---|---|---|
| `gray` | flip rate | 0.215 [0.175, 0.257] | 0.208 [0.108, 0.294] | 0.255 [0.180, 0.329] |
| `gray` | KL (nats) | 0.532 [0.503, 0.558] | 1.257 [0.832, 1.627] | 0.929 [0.711, 1.144] |
| `blur_low` | flip rate | -0.284 [-0.331, -0.234] | -0.142 [-0.246, -0.049] | -0.046 [-0.120, 0.024] |
| `blur_low` | KL (nats) | -0.079 [-0.119, -0.041] | -0.373 [-0.683, -0.111] | -0.029 [-0.102, 0.040] |
| `blur_high` | flip rate | 0.004 [-0.047, 0.052] | -0.116 [-0.233, 0.010] | 0.078 [-0.019, 0.171] |
| `blur_high` | KL (nats) | 0.278 [0.250, 0.308] | 0.128 [-0.048, 0.297] | 0.402 [0.263, 0.546] |
| `shuffle4` | flip rate | -0.164 [-0.197, -0.133] | -0.291 [-0.383, -0.204] | -0.239 [-0.323, -0.153] |
| `shuffle4` | KL (nats) | -0.088 [-0.112, -0.065] | -0.572 [-0.797, -0.374] | -0.126 [-0.180, -0.075] |
| `random_image` | flip rate | 0.283 [0.252, 0.314] | 0.234 [0.147, 0.316] | 0.219 [0.145, 0.289] |
| `random_image` | KL (nats) | 1.182 [1.082, 1.273] | 1.738 [1.195, 2.223] | 0.732 [0.568, 0.894] |
| `no_image` | flip rate | -0.099 [-0.141, -0.056] | -0.201 [-0.290, -0.107] | -0.100 [-0.199, 0.014] |
| `no_image` | KL (nats) | 0.213 [0.175, 0.250] | 0.075 [-0.065, 0.223] | 0.270 [0.220, 0.321] |

**Correct vs incorrect.** In all three models, correct answers move more than incorrect ones when the image content is replaced (`gray`, `random_image`: flip and KL differences positive, CIs exclude zero) and less under `shuffle4` (both negative). The `blur_high` flip difference is null in all three models. The models diverge on `blur_low`, where incorrect answers flip more often in qwen and internvl but not in llava (null), and on `no_image`: the flip difference is negative in qwen and internvl and null in llava (-0.100 [-0.199, 0.014]), and the KL difference is positive in qwen and llava and null in internvl (0.075 [-0.065, 0.223]).

**Robustness of the secondary contrasts.** qwen on the 1500 subset has the same sign as on all 9000 questions in every FP vs TN and correct vs incorrect cell where both CIs exclude zero; a few cells lose significance on the smaller set (for example the `blur_low` KL difference in both contrasts). Per split (at least `10` FP for FP vs TN), no FP vs TN or correct vs incorrect difference reverses a pooled difference whose CI excludes zero.

### 4.6 Resolution check: native resolution vs the 448 canvas (R1.5, S4)

All analyses use the `448×448` letterbox canvas for qwen. To check that the canvas does not cost recall, we re-ran qwen at native resolution on 300 questions (the first 100 per split of `pope_analysis_1500`).

**Table 14.** qwen at native resolution vs the `448×448` canvas, same 300 questions.

| measure | native | `448×448` canvas | native minus canvas [CI] | n |
|---|---|---|---|---|
| recall | 0.75 | 0.705 | 0.045 [-0.045, 0.137] | 132 "yes" questions (45 item_keys) |
| accuracy | 0.883 | 0.857 | 0.027 [-0.012, 0.068] | 300 |

**This is a null result.** Native resolution scores slightly higher, but both CIs include zero, and the exact McNemar test on the "yes" questions gives p = 0.146 (discordant pairs b = 3, c = 9). At this sample size we cannot rule out a recall loss of up to 0.137 from the canvas. qwen's full-set POPE numbers on the canvas match the published native-resolution numbers (Table 5), which suggests that any loss is small; we kept the canvas throughout.

## 5 RQ2: where the image stops mattering

**Answer to RQ2.** Blocking the answer position's access to the image keys at a single language-model layer barely changes the correct answer's probability on average: the largest mean drop in log p(correct answer) is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava. The resulting image-access bands pass our cross-family rule, but all three families overlap only in one thin slice of relative depth (0.406-0.417); we read this as a weak, rule-based result, not as evidence of a shared image-access stage. For hallucinated answers, the drop in log p(correct answer) is much larger and changes sign with depth, but most of that size difference is built into the log-probability metric. On the yes-no logit gap, which has no such built-in slope, the same layers move correct and hallucinated "yes" answers alike, and after margin matching FP and TP differ at about as many layers as chance predicts (Section 5.6). Attention mass to the image differs little between hallucinated and correct answers.

**How to read the two measurements (R2.5).** Attention maps are descriptive: they show where the answer position looks, not what the model uses. The knockout carries the causal claim: a layer belongs to the image-access band only if blocking the image keys there measurably lowers the probability of the correct answer.

### 5.1 Design

**Question set.** RQ2 runs on `pope_rq2_300`, one question set shared by all models (R2.4): the union of every model's FP on `pope_analysis_1500` (at most `100`), filled with TP and TN questions that every model answers correctly. It was frozen after llava's RQ1 run, so that llava's FP are included.

**Table 15.** Composition of `pope_rq2_300`. Outcomes are each model's RQ1 outcomes (`original` condition) on these questions.

| part | composition |
|---|---|
| questions | 300: 115 with ground truth "yes", 185 with ground truth "no" |
| distinct item_keys / images | 264 / 187 |
| FP union (FP for at least one model) | 70: FP for one model 38, for two models 20, for all three 12 |
| fill (correct for every model) | 230: 115 TP, 115 TN |
| qwen outcomes | TP 115, FP 23, TN 162, FN 0 |
| internvl outcomes | TP 115, FP 47, TN 138, FN 0 |
| llava outcomes | TP 115, FP 44, TN 141, FN 0 |
| by split | adversarial 112 (39 "yes", 35 FP union); popular 98 (38, 21); random 90 (38, 14) |

The set holds every FP of every model on `pope_analysis_1500` (23, 47 and 44). Every ground-truth "yes" question is a fill question, so each model has 115 TP and no FN here; FN are not studied in RQ2. Answers near the decision boundary can change between the RQ1 and RQ2 runs, so RQ2 splits by each model's own outcome on its RQ2 run (R2.4, below).

**Attention mass (R2.1).** The language model runs with eager attention, never in `bf16`: `fp16` on CUDA for qwen and llava, `fp32` for internvl, whose `fp16` finiteness probe gave NaN/inf logits under eager attention. The vision tower is not modified. At every decoder layer, a hook reads the attention weights of the answer query row, averages them over heads and sums them over the image-token key positions. This gives the share of the answer position's attention that goes to the image at that layer.

**Knockout (R2.2).** At a single layer ℓ, for all heads, the answer position (and any later position) is blocked from attending to the image-token keys; every other layer is unchanged. We record Δ log p(gt) = log p(gt answer | image keys masked at ℓ) − log p(gt answer | unmasked) on the two-way yes/no softmax, and the drop at ℓ is the negated mean Δ. This is repeated for every layer.

**Image-access band (R2.3).** The band is the set of layers whose drop has a CI that excludes zero and whose mean drop is at least `10%` of the maximum drop over layers. Bands are reported as contiguous runs in relative depth (layer ℓ of L covers `[ℓ/L, (ℓ+1)/L)`), so that models with different depths can be compared. The band is consistent if the bands of at least two model families overlap in relative depth.

**Correct vs hallucinated (R2.4).** Every RQ2 output is split by the model's own outcome on this run: FP vs TP (primary) and correct vs incorrect, with cluster-bootstrap CIs by item_key. The registered contrasts on the drop are raw: FP and TP are not matched on their starting margin. Section 5.6 adds a margin-matched contrast on the yes-no gap shift.

**Expectation (stated before the runs, not a result).** Since RQ1 shows that FP answers depend less on the image, we expected smaller knockout drops for FP than for TP inside the band, if the RQ1 effect is present at the layer level.

### 5.2 Runs

qwen produced 11,100 rows, internvl 8,700 rows and llava 9,900 rows: for each of the 300 questions, one unmasked forward and one knockout forward per layer (36 layers for qwen, 28 for internvl, 32 for llava), with eager attention, `fp16` for qwen and llava and `fp32` for internvl. The eager unmasked p(yes) differs from the RQ1 run (`sdpa` attention) by at most 0.0047 for qwen and 0.0097 for internvl over the 300 questions. For llava, computed afterwards from its RQ1 rows, the eager unmasked p(yes) differs from RQ1 by at most 0.0039 over the 300 questions, with no question over 0.01 and 0 answer changes. One forward takes 0.144 s unmasked and 0.132 s with knockout for qwen (4.90 s per question), and 0.227 s and 0.219 s for internvl (6.36 s per question), on the RTX 5070 Ti Laptop GPU. llava ran on two Kaggle `T4` GPUs (model split across both): 0.597 s unmasked and 0.598 s with knockout, 19.7 s per question; these times are not comparable with the laptop times. Groups come from each model's own eager unmasked prediction: qwen TP 115, FP 24, TN 161, FN 0 (accuracy 0.92); internvl TP 115, FP 47, TN 138, FN 0 (accuracy 0.843); llava TP 115, FP 44, TN 141, FN 0 (accuracy 0.853). One qwen question in the popular split was a TN in RQ1 (`sdpa`) and is an FP under eager attention, so qwen has 24 FP here against 23 in Table 15; the internvl and llava groups equal their RQ1 outcomes.

### 5.3 Image-access band per model (R2.3)

**Table 16.** All-question knockout drop (nats; drop = -mean Δ log p(gt)) and the R2.3 band, `pope_rq2_300`, n = 300 per model. CIs: cluster bootstrap by item_key.

| model | layers | n_FP / n_TP / n_TN | band: layers (relative depth) | max drop [CI] (layer) | threshold (`10%` of max) | most negative drop [CI] (layer) | layers with CI excluding 0 |
|---|---|---|---|---|---|---|---|
| qwen | 36 | 24 / 115 / 161 | 8 (0.222-0.250), 12 (0.333-0.361), 14 (0.389-0.417), 17 (0.472-0.500), 20-21 (0.556-0.611), 26 (0.722-0.750); 7 of 36 layers | 0.0113 [0.0065, 0.0173] (8) | 0.0011 | -0.0053 [-0.0074, -0.0034] (19) | 20 (11 of them negative) |
| internvl | 28 | 47 / 115 / 138 | 1-4 (0.036-0.179), 11 (0.393-0.429), 17 (0.607-0.643), 19 (0.679-0.714); 7 of 28 layers | 0.0040 [0.0025, 0.0057] (11) | 0.0004 | -0.0672 [-0.0896, -0.0465] (16) | 18 (11 of them negative) |
| llava | 32 | 44 / 115 / 141 | 2 (0.062-0.094), 13 (0.406-0.438), 15 (0.469-0.500), 25 (0.781-0.812), 27 (0.844-0.875), 29-30 (0.906-0.969); 7 of 32 layers | 0.0043 [0.0020, 0.0067] (13) | 0.0004 | -0.0272 [-0.0401, -0.0144] (14) | 19 (11 of them negative) |

**The drops are tiny.** Blocking the image keys at any single layer lowers the mean log p(gt) by at most 0.0113 nats in qwen (layer 8), 0.0040 nats in internvl (layer 11) and 0.0043 nats in llava (layer 13); on average, blocking one layer barely changes the answer. More layers have a CI excluding zero with a *negative* drop (masking raises log p(gt)) than with a positive one in all three models, and in internvl and llava the most negative drop (-0.0672 at internvl layer 16, -0.0272 at llava layer 14) is larger in magnitude than the largest positive one. The R2.3 rule counts only positive drops, so these negative layers, including the largest effect in internvl and in llava, are outside the band by construction. In llava the two sit side by side: layer 13 holds its largest positive drop and layer 14, directly after it, its most negative one.

![Figure 7](figures/rq2_knockout.png)

**Figure 7.** Knockout drop per layer, all questions, qwen (n = 300; n_FP = 24, n_TP = 115), internvl (n = 300; n_FP = 47, n_TP = 115) and llava (n = 300; n_FP = 44, n_TP = 115) on pope_rq2_300. Shaded: 95% cluster-bootstrap CIs. Tinted columns: the R2.3 image-access band; dashed line: the 10%-of-max threshold.

### 5.4 Cross-family consistency (R2.3)

By the R2.3 rule, the bands of the three families are **consistent** (registry row "RQ2 cross-family consistency of the image-access band (R2.3), models qwen,internvl,llava", from `results/rq2_cross_model.json`). All three bands overlap in only one slice of relative depth, 0.406-0.417, where qwen layer 14 (0.389-0.417), internvl layer 11 (0.393-0.429) and llava layer 13 (0.406-0.438) meet. Elsewhere only pairs overlap: internvl and llava at 0.062-0.094 (llava layer 2, inside internvl's early run of layers 1-4), qwen and internvl at 0.393-0.406 and 0.607-0.611, internvl and llava at 0.417-0.429, and qwen and llava at 0.472-0.500 (qwen layer 17, llava layer 15).

**This is a weak, rule-based statement.** The overlaps are thin: each spans a few hundredths of relative depth or less, and the qwen-internvl region at 0.607-0.611 is the sliver where qwen layer 21 (0.583-0.611) meets internvl layer 17 (0.607-0.643). They rest on all-question drops of a few thousandths of a nat: at the three-way overlap, 0.0061 (qwen), 0.0040 (internvl) and 0.0043 (llava); at the pairwise ones, as little as 0.0005 (llava layer 2), 0.0017 (llava layer 15) and 0.0018 (qwen layer 17). Large parts of each band have no counterpart in the other models: qwen's largest drop (layer 8, 0.222-0.250) and llava's late band layers (25, 27 and 29-30, between 0.781 and 0.969). We read "consistent" as a formal pass of the rule, not as evidence of a shared image-access stage across families.

![Figure 8](figures/rq2_cross_family.png)

**Figure 8.** Knockout drop on relative depth l/L for qwen, internvl and llava, with each model's band and the regions where the bands of at least two families overlap and, marked separately, the slice where all three families overlap (0.406-0.417; verdict: consistent, three families).

### 5.5 FP vs TP (primary contrast, R2.4), with the margin caveat

**Table 17.** Knockout drop (nats) for FP and TP, and FP minus TP with an unpaired cluster-bootstrap CI, at the layers named in the text. **qwen: n_FP = 24, n_TP = 115; internvl: n_FP = 47, n_TP = 115; llava: n_FP = 44, n_TP = 115.** Raw groups, not margin-matched. Every layer is in the registry and in Figure 9.

| model | layer (relative depth) | FP drop [CI] | TP drop [CI] | FP minus TP [CI] |
|---|---|---|---|---|
| qwen | 8 (0.222-0.250) | 0.088 [0.041, 0.133] | -0.0031 [-0.0052, -0.0015] | 0.091 [0.045, 0.136] |
| qwen | 12 (0.333-0.361) | 0.059 [0.032, 0.092] | -0.0024 [-0.0046, -0.0008] | 0.062 [0.034, 0.094] |
| qwen | 14 (0.389-0.417) | 0.054 [0.031, 0.078] | -0.0018 [-0.0036, -0.0006] | 0.056 [0.032, 0.081] |
| qwen | 19 (0.528-0.556) | -0.050 [-0.061, -0.038] | 0.0022 [0.0011, 0.0037] | -0.052 [-0.064, -0.040] |
| qwen | 24 (0.667-0.694) | -0.042 [-0.066, -0.023] | 0.0039 [0.0020, 0.0062] | -0.046 [-0.069, -0.027] |
| qwen | 25 (0.694-0.722) | -0.076 [-0.097, -0.059] | 0.0043 [0.0028, 0.0060] | -0.081 [-0.102, -0.063] |
| qwen | 26 (0.722-0.750) | 0.061 [0.034, 0.087] | -0.0056 [-0.0079, -0.0035] | 0.066 [0.040, 0.094] |
| qwen | 27 (0.750-0.778) | -0.036 [-0.058, -0.013] | 0.0041 [0.0017, 0.0074] | -0.040 [-0.062, -0.016] |
| internvl | 1 (0.036-0.071) | 0.009 [0.003, 0.014] | -0.0001 [-0.0002, 0.0000] | 0.009 [0.004, 0.014] |
| internvl | 11 (0.393-0.429) | 0.025 [0.017, 0.033] | -0.0006 [-0.0011, -0.0002] | 0.025 [0.018, 0.034] |
| internvl | 16 (0.571-0.607) | -0.414 [-0.504, -0.330] | 0.0048 [0.0027, 0.0069] | -0.419 [-0.510, -0.335] |
| internvl | 18 (0.643-0.679) | -0.075 [-0.099, -0.052] | 0.0008 [0.0003, 0.0015] | -0.075 [-0.100, -0.053] |
| internvl | 20 (0.714-0.750) | -0.156 [-0.190, -0.128] | 0.0008 [0.0003, 0.0015] | -0.157 [-0.190, -0.128] |
| internvl | 21 (0.750-0.786) | -0.119 [-0.159, -0.084] | 0.0007 [0.0002, 0.0012] | -0.119 [-0.160, -0.085] |
| llava | 0 (0.000-0.031) | -0.028 [-0.040, -0.017] | 0.0061 [0.0047, 0.0077] | -0.034 [-0.047, -0.024] |
| llava | 11 (0.344-0.375) | -0.037 [-0.055, -0.024] | 0.0065 [0.0046, 0.0088] | -0.043 [-0.062, -0.031] |
| llava | 13 (0.406-0.438) | 0.030 [0.020, 0.042] | -0.0046 [-0.0063, -0.0030] | 0.035 [0.025, 0.047] |
| llava | 14 (0.438-0.469) | -0.209 [-0.251, -0.168] | 0.0348 [0.0229, 0.0505] | -0.244 [-0.289, -0.202] |
| llava | 17 (0.531-0.562) | -0.030 [-0.035, -0.026] | 0.0053 [0.0039, 0.0070] | -0.036 [-0.041, -0.031] |
| llava | 30 (0.938-0.969) | 0.008 [0.006, 0.011] | -0.0015 [-0.0020, -0.0011] | 0.010 [0.008, 0.012] |
| llava | 31 (0.969-1.000) | 0.019 [0.013, 0.029] | -0.0044 [-0.0051, -0.0036] | 0.024 [0.017, 0.033] |

**Finding 3: for hallucinated answers, the knockout effect is much larger and changes sign with depth.** FP drops are several times the all-question drops (qwen layer 8: 0.088 vs 0.0113; Table 16). At some layers they are positive: masking the image keys lowers log p("no") for FP, so image access there supports the correct "no" (qwen layers 8, 12, 14 and 26; internvl layers 1 and 11; llava layers 13 and 31, with 0.030 [0.020, 0.042] at layer 13 and 0.019 [0.013, 0.029] at layer 31, and smaller positive drops at its late band layers). At others they are strongly negative: masking *raises* log p("no"), so image access there pushes toward the hallucinated "yes" (qwen layers 19, 24, 25 and 27; internvl layers 16, 18, 20 and 21, with -0.414 [-0.504, -0.330] at layer 16; llava layers 0, 11, 14 and 17, with -0.209 [-0.251, -0.168] at layer 14). In internvl, the large negative drops sit at layers 16, 18, 20 and 21 (relative depth 0.571-0.786), interleaved with the small positive band layers 17 and 19; in qwen, positive and negative layers alternate from layer 8 to 27 (layer 26, positive, lies between layers 25 and 27, both negative); in llava, the most negative layer (14) directly follows the positive band layer 13. So the sign does not switch once at a fixed depth, and the most negative FP layer sits at a different relative depth in each model: 0.438-0.469 in llava (layer 14), 0.571-0.607 in internvl (layer 16) and 0.694-0.722 in qwen (layer 25). Every FP minus TP difference in Table 17 has a CI excluding zero; at other layers the difference is null (for example qwen layers 15, 16 and 23, internvl layers 0, 15, 22 and 23, and llava band layers 2 and 15; Figure 9).

**The same layers move every answer the same way.** Δ log p(gt) is signed by the ground truth, so a shift toward "yes" lowers it for "no"-truth questions (FP, TN) and raises it for TP. At every layer in Table 17, the TP drop has the opposite sign of the FP drop, with a CI excluding zero (except internvl layer 1). In qwen and internvl, the TN drop has the sign of the FP drop (CI excluding zero except at qwen layer 25): for example TN 0.0101 [0.0066, 0.0146] at qwen layer 8 (n_TN = 161), -0.0062 [-0.0098, -0.0036] at qwen layer 27 and -0.0091 [-0.0144, -0.0047] at internvl layer 16 (n_TN = 138). In llava (n_TN = 141), the TN drop has the sign of the FP drop, with a CI excluding zero, at layers 13, 14, 17 and 30 (for example -0.0210 [-0.0290, -0.0143] at layer 14), and is null at layers 0 and 11. So a knocked-out layer mostly shifts correct and hallucinated answers in the same yes/no direction. On log p(gt), FP answers move more, but that size difference is mostly built into the metric (margin caveat below and Section 5.6). **One exception (I5):** at llava's last layer, 31, the TN drop is negative (-0.0033 [-0.0039, -0.0026]) while the FP drop is positive. There, masking raises log p(gt) for TP and TN and lowers it for FP, so it moves every answer toward the model's own prediction rather than toward one answer. The all-question band is mostly driven by the "no"-truth questions: at qwen's band layers 8, 12, 14, 17 and 26, and at llava's band layers 13, 25, 27, 29 and 30, masking slightly *raises* log p(gt) for TP. The exception is llava band layer 15, where masking lowers log p(gt) for TP (drop 0.0026 [0.0000085, 0.0061], n_TP = 115) while the FP and TN drops are null (0.0038 [-0.0056, 0.0129] and 0.0004 [-0.0005, 0.0014]); this layer is part of the qwen-llava overlap at 0.472-0.500. The expectation stated before the runs (smaller FP drops than TP drops inside the band) is not borne out in any of the three models.

**Margin caveat: the size difference is partly built into the metric.** Δ log p(gt) on the two-way softmax responds to a shift of the yes-no gap with slope `1 − p(gt)`. That slope is at least `0.5` for every incorrect answer (an FP has p(gt) below `0.5`) and close to zero for confident correct answers, so for the same logit movement FP drops are larger than TP and TN drops, whatever the starting margin. TP answers on this set are confident, with p(gt) close to `1`, where log p(gt) saturates and barely moves. Matching on the starting margin, as in RQ1 (Section 4.3), does not remove this part of the FP vs TP size difference on log p(gt). The sign pattern is not produced by the metric: the sign of the FP effect depends on the layer. But at those layers correct answers move in the same yes/no direction, so the sign pattern is a property of the layer, not of hallucinations; Section 5.6 tests this on a metric without the slope. Because no model has an FN here, incorrect = FP, and the secondary correct vs incorrect contrast mirrors FP vs TP with the opposite sign (for example internvl layer 16: 0.411 [0.329, 0.494], n_correct = 253, n_incorrect = 47; llava layer 14: 0.213 [0.171, 0.256], n_correct = 256, n_incorrect = 44).

![Figure 9](figures/rq2_knockout_fp_vs_tp.png)

**Figure 9.** Knockout drop per layer for FP (model colour) and TP (grey), left, and FP minus TP with unpaired bootstrap 95% CIs, right; qwen (n_FP = 24, n_TP = 115), internvl (n_FP = 47, n_TP = 115) and llava (n_FP = 44, n_TP = 115). Tinted columns: the all-question band. Raw groups, not margin-matched (Section 5.5).

### 5.6 Margin-matched FP vs TP on the yes-no gap shift

**Metric and matching.** The *gap shift* is the masked minus the unmasked yes-no logit gap of an answer. Unlike Δ log p(gt), it is not signed by the ground truth and has no slope that depends on p(gt), so a layer that pushes every answer toward "no" gives FP and TP shifts of the same sign and comparable size. We match FP and TP on their unmasked yes-no gap as in RQ1 (Section 4.3): `5` quantile bins of the FP gaps, each FP compared only with TP in the same bin, weighted by the FP share, with cluster-bootstrap CIs by item_key.

**Hallucinated and correct "yes" answers move alike.** At the layers with the largest FP effects, TP shifts are as large as FP shifts: -0.51 vs -0.63 logits for FP vs TP at internvl layer 16, -0.33 vs -0.24 at llava layer 14, -0.10 vs -0.11 at qwen layer 25. Raw, the FP minus TP gap shift excludes zero at 16 of 36 layers (qwen), 17 of 28 (internvl) and 16 of 32 (llava). Matched, it excludes zero at 3 of 36, 4 of 28 and 2 of 32, close to the 1.8, 1.4 and 1.6 layers expected by chance at the `95%` level. On the drop metric many layers stay significant after matching (18 of 36, 16 of 28, 21 of 32), which is the slope of Section 5.5, not a difference in how the layers act.

**Caveat: matching keeps fewer FP.** In qwen and internvl the two lowest-margin FP bins have no TP (TP per bin 0/0/11/11/47 and 0/0/4/5/34), so the matched contrast uses 14 of 24 qwen FP and 28 of 47 internvl FP. Fewer significant layers after matching therefore partly reflects lower power, and the answers that are dropped are the least confident hallucinations.

### 5.7 Attention mass (descriptive only, R2.5)

Attention mass is descriptive: it shows where the answer position looks, not what the answer uses; only the knockout supports causal statements (R2.5). The share of the answer position's attention on the image tokens peaks at qwen layer 27 (0.257, all questions) and internvl layer 16 (0.328). FP vs TP differences are small: the largest are 0.029 [0.016, 0.042] at qwen layer 27 and -0.029 [-0.037, -0.020] at qwen layer 35, and 0.044 [0.027, 0.061] at internvl layer 20. At internvl layer 16, where both the attention mass and the FP knockout effect are largest, FP and TP attention do not differ (0.011 [-0.011, 0.032]). In llava, the share is highest at the first two layers (0.682 at layer 0 and 0.386 at layer 1, all questions), with a later peak at layer 14 (0.195). Unlike internvl, llava's FP answers attend more to the image than its TP answers at the layer of its largest FP knockout effect: at layer 14, 0.246 vs 0.199, a difference of 0.047 [0.024, 0.069] (n_FP = 44, n_TP = 115), the largest FP vs TP attention difference in llava. As attention is descriptive, this shows only that hallucinated answers look more at the image there, not that they use it. Across the three models, attention mass differs by a few hundredths at most between hallucinated and correct answers; the knockout drop differs much more, in the margin-confounded way described in Section 5.5.

![Figure 10](figures/rq2_attention_fp_vs_tp.png)

**Figure 10.** Attention mass from the answer position to the image tokens per layer (mean over heads, eager attention) for FP and TP, left, and FP minus TP, right; qwen (n_FP = 24, n_TP = 115), internvl (n_FP = 47, n_TP = 115) and llava (n_FP = 44, n_TP = 115). Descriptive only (R2.5).

### 5.8 Caveats

- The knockout is single-layer and blocks the image keys only for the answer position (and later positions). Other text positions still read the image at that layer and can pass it on, so a small single-layer drop does not show that a layer ignores the image. Multi-layer windows were not tested.
- The primary knockout metric is log p(gt), which saturates for confident answers and responds more strongly to any incorrect answer (slope `1 − p(gt)`, Section 5.5). The gap-shift contrast of Section 5.6 avoids this, but its matched version drops the lowest-margin FP of qwen and internvl.
- `pope_rq2_300` is enriched for FP and has no FN, so the "all questions" statistics, including the band, are not POPE-representative; the band is mostly driven by the "no"-truth questions (exception: llava layer 15, Section 5.5). The R2.3 rule counts only positive drops, so the largest effects in internvl (layer 16) and llava (layer 14) are outside their bands by construction.
- RQ2 groups come from the eager unmasked prediction (qwen: 24 FP vs 23 in the manifest; internvl and llava: as in the manifest).
- internvl ran in `fp32` (its eager `fp16` probe gave NaN/inf logits); qwen and llava ran in `fp16`.
- **`fp16` logit resolution (llava).** In llava, 30.5% of the 9,600 knockout rows have a Δ log p(gt) of exactly zero, against 2.5% of 10,800 for qwen (`fp16`) and 0.0 of 8,400 for internvl (`fp32`). Many of llava's per-question knockout effects are smaller than the `fp16` logit step and are recorded as exactly zero. llava's small per-layer effects, and therefore its all-question drops of a few thousandths of a nat and its band, are partly invisible to this measurement.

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

## 7 RQ3: detecting hallucinated answers

**Answer to RQ3.** On held-out POPE images, a logistic regression on the seven features of the answer pass itself (the *cheap* set, no extra forward pass) separates hallucinated "yes" answers (FP) from all other answers far better than top-1 confidence alone, in all three models: test AUROC 0.948 vs 0.849 for qwen (paired difference +0.099 [+0.073, +0.128]; n = 1500, 55 FP), 0.889 vs 0.771 for internvl (+0.117 [+0.026, +0.211]; n = 248, 8 FP) and 0.934 vs 0.810 for llava (+0.124 [+0.060, +0.195]; n = 248, 10 FP). For this task nothing more expensive helps: the RQ1 reliance features (up to 6 extra forward passes) and the attention and logit-lens features (no extra pass) add no AUROC over the cheap set that a CI can distinguish from zero. The gain comes from knowing the answer direction: every FP is a "yes" answer, and top-1 confidence does not know which way the answer went, while the cheap set does (Section 7.3). At equal answer direction, among "yes" answers (FP vs TP), the cheap detector equals confidence (qwen: -0.0002 [-0.0028, +0.0027], n = 647), and for any error it is no better either (+0.001 [-0.016, +0.017], n = 1500). A confidence baseline that knows the answer direction was not run. On AMBER discriminative, which the detector never saw, the cheap FP detector transfers for qwen (0.914 vs 0.778 for confidence; +0.136 [+0.126, +0.146], n = 14216) and llava (0.901 vs 0.724; +0.178 [+0.168, +0.188]) but falls to chance for internvl (0.529), because one answer-pass feature leaves its training range; clipping the test features to the training range restores 0.872. For "any error" on AMBER, confidence alone beats every trained detector in all three models (`cheap` minus `confidence` from -0.081 to -0.335, every CI below zero, n = 14216). We read RQ3 as follows: a cheap detector finds hallucinations mainly by finding low-confidence "yes" answers, which matches the margin-matched reading of RQ1 (Section 4.3); the residual reliance deficit is too small to improve it.

### 7.1 Design (R3.1-R3.4)

**Features (R3.1).** Every feature is tagged with its inference cost in extra forward passes beyond the answer pass.

- *Answer pass* (`0` extra, `7` features): p(yes), top-1 probability, entropy of the two-way yes/no softmax, the yes-no logit gap and its absolute value, the predicted answer, and *yes_no_mass*, the full-vocabulary probability on the yes/no tokens.
- *Counterfactual passes* (`1` extra pass per condition): flip, KL, gap shift and p(yes) under each of the six RQ1 conditions (Section 3.5), computed from the RQ1 rows.
- *One-pass internals* (`0` extra; final detector only, `17` features from an eager-attention run of the answer pass): the answer position's attention mass on the image tokens and the logit-lens (nostalgebraist, 2020) yes-no gap, each averaged over `8` equal bins of relative depth, and the relative depth from which the logit-lens answer stays equal to the final answer.

**Table 21.** Feature sets.

| set | features | extra passes | in |
|---|---|---|---|
| `confidence` (baseline, R3.3) | top-1 probability (1) | 0 | v1 and final |
| `cheap` (one forward pass, R3.3) | the answer-pass features (7) | 0 | v1 and final |
| `cheap_text` | cheap + the four `no_image` features (11) | 1 | v1 and final |
| `full` | cheap + all counterfactual features (31) | 6 | v1 and final |
| `onepass` | cheap + the one-pass internals (24) | 0 | final |
| `full_v2` | full + the one-pass internals (48) | 6 | final |

R3.1 asks for about 60 features; the largest set has 48, with per-layer attention and the logit lens binned by depth.

**Model and split (R3.2).** Standardized logistic regression (scikit-learn), with C chosen by cross-validation grouped by image on the training rows only. The H3a split assigns every POPE image to train or test (Section 3.2): the detector trains on the random and popular questions of the train images and is tested on the adversarial questions of the test images, so no test image is seen in training, and the test questions come from the hardest POPE split. qwen uses `pope_full_9000` (train n = 3000 with 33 FP; test n = 1500 with 55 FP on 250 images); internvl and llava use `pope_analysis_1500` (train n = 504 with 15 and 13 FP; test n = 248 with 8 and 10 FP on 163 images). With fewer than `20` test positives, the internvl and llava FP results are flagged *small n*; their CIs are wide.

**Labels (R3.4).** *FP vs all other answers*: ground truth "no", answered "yes" (the hallucination label). *Any error vs correct*: FP or FN. *FP vs TP among "yes" answers*: the detector analogue of the RQ1 primary contrast, which holds the predicted answer fixed.

**Metrics (R3.3).** AUROC, precision at `90%` recall (P@90R) and expected calibration error (ECE), with `95%` cluster-bootstrap CIs by image (`1000` replicates, seed `0`). Differences between feature sets are paired: both AUROCs are computed on the same resamples.

**AMBER test.** The final detector, trained on POPE only, is also tested on all 14216 AMBER discriminative queries (Section 6), which are never used in training or cross-validation. AMBER has no counterfactual runs, so only the sets without a counterfactual pass are tested there (`confidence`, `cheap`, `onepass`). The labels follow the POPE rules on every query, so AMBER "FP" includes attribute and relation queries answered "yes" against a ground truth "no", not only existence queries.

**From v1 to the final detector.** Detector v1 (Phase 3) had the first four sets of Table 21, a POPE test only, and no attention or logit-lens features. The final detector (Phase 4) adds `onepass` and `full_v2`, the AMBER test and a clipping sensitivity variant (Section 7.4). The four v1 sets give the same POPE results in both runs (for example qwen `confidence` AUROC 0.849 and `cheap` 0.948 in both runs), so Tables 22 and 23 report v1 and final together.

### 7.2 POPE: FP vs all other answers

**Table 22.** POPE H3a test, FP vs all other answers: AUROC [CI] and the paired difference to `confidence` [CI]. qwen n = 1500 (55 FP); internvl n = 248 (8 FP, small n); llava n = 248 (10 FP, small n).

| set | qwen AUROC | qwen − confidence | internvl AUROC | internvl − confidence | llava AUROC | llava − confidence |
|---|---|---|---|---|---|---|
| `confidence` | 0.849 [0.799, 0.892] | | 0.771 [0.630, 0.898] | | 0.810 [0.704, 0.905] | |
| `cheap` | 0.948 [0.926, 0.967] | +0.099 [+0.073, +0.128] | 0.889 [0.822, 0.950] | +0.117 [+0.026, +0.211] | 0.934 [0.890, 0.973] | +0.124 [+0.060, +0.195] |
| `cheap_text` | 0.945 [0.924, 0.964] | +0.096 [+0.057, +0.133] | 0.886 [0.819, 0.947] | +0.115 [+0.041, +0.205] | 0.937 [0.887, 0.980] | +0.127 [+0.064, +0.198] |
| `full` | 0.934 [0.912, 0.953] | +0.085 [+0.042, +0.127] | 0.890 [0.815, 0.955] | +0.118 [+0.038, +0.211] | 0.935 [0.895, 0.972] | +0.125 [+0.032, +0.227] |
| `onepass` | 0.943 [0.915, 0.966] | +0.094 [+0.067, +0.125] | 0.891 [0.803, 0.967] | +0.119 [+0.035, +0.231] | 0.919 [0.847, 0.975] | +0.109 [+0.050, +0.177] |
| `full_v2` | 0.932 [0.912, 0.951] | +0.083 [+0.041, +0.126] | 0.912 [0.849, 0.967] | +0.141 [+0.045, +0.259] | 0.948 [0.908, 0.979] | +0.138 [+0.057, +0.228] |

**Every trained set beats confidence alone, and none beats `cheap`.** All five trained sets improve on `confidence` with CIs excluding zero in all three models. Against `cheap`, no set adds AUROC with a CI excluding zero, in any model: for qwen, `cheap_text` -0.003 [-0.023, +0.013], `full` -0.015 [-0.039, +0.006], `onepass` -0.006 [-0.020, +0.008] and `full_v2` -0.016 [-0.038, +0.004] (n = 1500); the largest point gains are internvl `full_v2` +0.024 [-0.029, +0.077] and llava `full_v2` +0.014 [-0.017, +0.048] (n = 248 each). The six counterfactual passes of `full` (one per RQ1 condition) and the attention and logit-lens internals of `onepass` therefore buy nothing measurable over the answer pass.

**Precision stays low at high recall.** At `90%` recall, the qwen `cheap` detector has a precision of 0.265 [0.120, 0.356] (n = 1500, 55 FP): most answers it flags are not hallucinations. FP are rare in the adversarial test split (55 of 1500 for qwen), so even a high AUROC leaves many false alarms. Calibration error is small (qwen `cheap` ECE 0.023 [0.015, 0.031]). Percentile-bootstrap CIs of ECE are biased upward, so we quote no other ECE values.

![Figure 12](figures/rq3_detector_final.png)

**Figure 12.** Final detector test AUROC with 95% cluster-bootstrap CIs by feature set (confidence, cheap, onepass, full_v2) per model. Columns: test POPE H3a (left) and test AMBER discriminative (right); rows: FP vs all other answers (top) and any error vs correct (bottom). Positives / n: POPE FP qwen 55/1500, internvl 8/248, llava 10/248; POPE errors 213/1500, 32/248, 44/248; AMBER FP 733, 1228 and 1155 of 14216; AMBER errors 1649, 2001 and 2715 of 14216. Hollow markers: fewer than 20 test positives. full_v2 is not tested on AMBER (it needs counterfactual passes).

### 7.3 POPE: any error, and FP vs TP among "yes" answers

**Table 23.** POPE H3a test AUROC by set for the other two labels (CIs in the registry and in Figure 12).

| label | model (n test, positives) | `confidence` | `cheap` | `cheap_text` | `full` | `onepass` | `full_v2` |
|---|---|---|---|---|---|---|---|
| any error | qwen (1500, 213) | 0.818 | 0.819 | 0.827 | 0.818 | 0.804 | 0.814 |
| any error | internvl (248, 32) | 0.792 | 0.789 | 0.794 | 0.815 | 0.807 | 0.829 |
| any error | llava (248, 44) | 0.772 | 0.807 | 0.812 | 0.830 | 0.787 | 0.812 |
| FP vs TP ("yes" answers) | qwen (647, 55) | 0.883 | 0.883 | 0.891 | 0.874 | 0.885 | 0.871 |
| FP vs TP ("yes" answers) | internvl (110, 8; small n) | 0.805 | 0.768 | 0.805 | 0.799 | 0.831 | 0.841 |
| FP vs TP ("yes" answers) | llava (102, 10; small n) | 0.825 | 0.834 | 0.845 | 0.857 | 0.855 | 0.867 |

**For any error, nothing beats confidence reliably.** `cheap` minus `confidence` is +0.001 [-0.016, +0.017] for qwen (n = 1500, 213 errors), -0.003 [-0.047, +0.037] for internvl (n = 248, 32) and +0.035 [-0.012, +0.077] for llava (n = 248, 44). Three paired differences have CIs excluding zero, in different directions and models, and we do not interpret them: llava `cheap_text` over `confidence` (+0.040 [+0.005, +0.071]), internvl `full_v2` over `cheap` (+0.039 [+0.010, +0.070]; over `confidence` it is +0.036 [-0.012, +0.087]), and qwen `onepass` *below* `cheap` (-0.015 [-0.026, -0.004]).

**Among "yes" answers, the cheap features add nothing to confidence.** For qwen (n = 647, 55 FP), `cheap` minus `confidence` is -0.0002 [-0.0028, +0.0027], `cheap_text` +0.008 [-0.018, +0.031], `full` -0.009 [-0.046, +0.025], `onepass` +0.002 [-0.003, +0.007] and `full_v2` -0.012 [-0.050, +0.024]. For internvl and llava every difference to `confidence` has a CI that includes zero (largest: llava `full_v2` +0.042 [-0.003, +0.093], n = 102; internvl `full_v2` +0.036 [-0.024, +0.120], n = 110).

**What the cheap detector learns.** An FP is by definition a "yes" answer, but top-1 confidence does not know which way the answer went; the cheap set does (the predicted answer, p(yes) and the signed gap). The cheap detector's large gain over confidence on the FP-vs-all task, and its absence among "yes" answers, are both consistent with a detector that flags *low-confidence "yes" answers*. Within the "yes" answers, confidence already carries what the answer pass knows about hallucination. This agrees with RQ1 (Section 4.3): after margin matching, FP and TP answers differ only slightly in how much they rely on the image, and the counterfactual reliance features, which measure exactly that, add no detection power here.

### 7.4 AMBER discriminative: transfer, the shift diagnosis and the clipping variant

**Table 24.** AMBER discriminative test (all 14216 queries; POPE-trained detectors), AUROC [CI], for the sets with no counterfactual pass, as trained (left) and with test features clipped to the training range (right). FP vs all: 733 (qwen), 1228 (internvl) and 1155 (llava) FP among 14216; any error: 1649, 2001 and 2715 errors; FP vs TP among "yes" answers: n = 4606, 5244 and 4384 "yes" answers.

| model | label | `confidence` | `cheap` | `onepass` | `cheap`, clipped | `onepass`, clipped |
|---|---|---|---|---|---|---|
| qwen | FP vs all | 0.778 [0.763, 0.792] | **0.914** [0.908, 0.919] | 0.884 [0.875, 0.892] | 0.914 [0.908, 0.920] | 0.888 [0.879, 0.895] |
| qwen | any error | **0.828** [0.819, 0.839] | 0.736 [0.723, 0.750] | 0.708 [0.694, 0.720] | 0.736 [0.723, 0.750] | 0.707 [0.694, 0.720] |
| qwen | FP vs TP ("yes") | **0.713** [0.695, 0.731] | 0.693 [0.673, 0.712] | 0.698 [0.679, 0.717] | 0.702 [0.683, 0.721] | 0.708 [0.689, 0.727] |
| internvl | FP vs all | **0.792** [0.782, 0.802] | 0.529 [0.508, 0.550] | 0.532 [0.510, 0.552] | 0.872 [0.866, 0.879] | 0.849 [0.841, 0.857] |
| internvl | any error | **0.815** [0.806, 0.825] | 0.480 [0.464, 0.495] | 0.721 [0.709, 0.735] | 0.704 [0.693, 0.716] | 0.768 [0.756, 0.779] |
| internvl | FP vs TP ("yes") | **0.749** [0.736, 0.763] | 0.461 [0.442, 0.480] | 0.695 [0.677, 0.713] | 0.636 [0.619, 0.653] | 0.765 [0.752, 0.779] |
| llava | FP vs all | 0.724 [0.710, 0.737] | **0.901** [0.895, 0.908] | 0.842 [0.833, 0.851] | 0.903 [0.897, 0.909] | 0.844 [0.835, 0.853] |
| llava | any error | **0.794** [0.784, 0.802] | 0.713 [0.702, 0.723] | 0.736 [0.725, 0.746] | 0.714 [0.703, 0.724] | 0.737 [0.726, 0.747] |
| llava | FP vs TP ("yes") | 0.644 [0.628, 0.663] | **0.649** [0.632, 0.667] | 0.625 [0.608, 0.642] | 0.650 [0.633, 0.668] | 0.626 [0.610, 0.643] |

Bold: the highest AUROC among the three sets as trained. Clipping does not change `confidence` (top-1 probability stays inside its training range).

**FP detection transfers for qwen and llava.** Trained on POPE existence questions only, the cheap FP detector keeps a high AUROC on AMBER's existence, attribute and relation queries: 0.914 for qwen (+0.136 [+0.126, +0.146] over `confidence`, n = 14216) and 0.901 for llava (+0.178 [+0.168, +0.188]). `onepass` is below `cheap` in both (qwen -0.030 [-0.038, -0.023], llava -0.059 [-0.064, -0.053]).

**For any error, confidence alone is best in every model.** `cheap` minus `confidence` on AMBER is -0.092 [-0.099, -0.086] for qwen, -0.335 [-0.354, -0.319] for internvl and -0.081 [-0.086, -0.075] for llava (n = 14216 each); `onepass` is also below `confidence` (qwen -0.121 [-0.132, -0.112], internvl -0.094 [-0.104, -0.084], llava -0.057 [-0.063, -0.052]). The trained error detectors do not transfer from POPE to AMBER, while confidence does. Among AMBER "yes" answers, the trained sets as trained are at best equal to confidence: qwen `cheap` -0.020 [-0.023, -0.017] (n = 4606), llava `cheap` +0.004 [-0.001, +0.009] (n = 4384).

**internvl's collapse is a feature shift.** For internvl, the trained detectors fall to chance on AMBER (`cheap` FP 0.529 [0.508, 0.550]) or below it (`cheap` any error 0.480 [0.464, 0.495]), while confidence keeps 0.792 and 0.815. For `cheap`, the cause is one answer-pass feature, yes_no_mass (Table 25): of the seven answer-pass features, it is the only one with more than 0.05 of AMBER items outside its training range. Under POPE's single-word prompt it is almost exactly `1` with a tiny spread, so standardisation divides by a very small standard deviation. AMBER queries are sent as they appear in the manifest (Section 3.4), and 0.286 of internvl's AMBER queries fall below the smallest training value, some of them thousands of training standard deviations away. On those queries the standardized yes_no_mass dominates the linear score and overrides the other features. `onepass` also collapses (0.532 [0.510, 0.552]), and for it the diagnosis is not one feature: its logit-lens bins shift as well, with `lens_bin3` below the training range on 0.460 of AMBER items, `lens_bin2` on 0.115 and `lens_bin4` on 0.0960, and the attention bin `attn_bin2` on 0.0694 (yes_no_mass: 0.286). Clipping acts on every feature at once, so its effect on `onepass` (below) does not isolate yes_no_mass.

**Table 25.** yes_no_mass on the training rows (FP vs all task) and on AMBER discriminative, on the training scale (z = standardized value).

| model | train n | train mean | train sd | AMBER share below the training range | AMBER share above | AMBER z min | AMBER z median | POPE test share below |
|---|---|---|---|---|---|---|---|---|
| qwen | 3000 | 0.998501 | 0.0011 | 0.0096 | 0.0004 | -129.5 | -0.020 | 0 |
| internvl | 504 | 0.999989 | 2.18e-5 | 0.286 | 0.0001 | -3928.7 | -0.619 | 0.0081 |
| llava | 504 | 0.99994 | 3.58e-5 | 0.0112 | 0.0006 | -4400.5 | -1.237 | 0 |

**Clipping restores FP transfer but not error transfer.** The sensitivity variant clips every test feature to the range seen in the training rows (bounds from training rows only; the scaler, C and the fit are unchanged). For internvl, the cheap FP detector rises from 0.529 to 0.872 [0.866, 0.879], now above confidence (+0.080 [+0.070, +0.090], n = 14216). The cheap error detector rises from 0.480 to 0.704 [0.693, 0.716] but stays below confidence (-0.111 [-0.118, -0.105]). Among "yes" answers, clipped `onepass` (0.765) is just above confidence (+0.016 [+0.012, +0.020], n = 5244), while clipped `cheap` stays below it (0.636; -0.113 [-0.130, -0.097]). For qwen and llava, with 0.0096 and 0.0112 of AMBER queries below the training range, clipping changes little (qwen cheap FP 0.914 both ways; llava 0.901 to 0.903). llava has an even more extreme minimum z than internvl (-4400.5), yet its detector transfers: what breaks internvl is the large share of out-of-range queries, not one extreme value. On POPE, few test rows leave the training range: for yes_no_mass, 0.0081 of internvl's test rows lie below it and none of qwen's or llava's (Table 25, last column); among internvl's other features, `attn_bin2` is outside it on 0.0121 (below) and 0.0202 (above) of the test rows. Clipping leaves the POPE results essentially unchanged (for example qwen `full` FP 0.934 in both runs).

### 7.5 Null results and limitations (I5)

- **Reliance features do not help detection.** No set with counterfactual passes (`cheap_text`, `full`, `full_v2`) beats `cheap` on POPE with a CI excluding zero, for any model or label, except internvl `full_v2` for any error (+0.039 [+0.010, +0.070], n = 248, 32 errors). RQ1's image-reliance measures cost one to six extra forward passes and add no detection power.
- **Internals do not help either.** The attention-mass and logit-lens features (`onepass`) add nothing on POPE and are below `cheap` for FP on AMBER in qwen and llava (Section 7.4). Attention mass is descriptive (R2.5); here, together with the logit-lens features, it is not predictive either.
- **Small test counts.** internvl and llava have 8 and 10 FP in the POPE test (15 and 13 in training); every FP-label result for them is flagged small n, and their paired CIs are much wider than qwen's (`cheap` minus `confidence`: internvl +0.117 [+0.026, +0.211] and llava +0.124 [+0.060, +0.195] vs qwen +0.099 [+0.073, +0.128]).
- **AMBER scope.** The AMBER test covers only the sets without counterfactual passes, and its FP label covers attribute and relation queries as well as existence queries, which is broader than R3.4's existence-question definition.
- **Transfer is fragile.** A single feature with a near-constant training distribution can break the transfer of `cheap` (internvl); `onepass` has shifted logit-lens features as well. Clipping is a post-hoc repair chosen after seeing the AMBER failure; we report it as a sensitivity variant, not as the detector.
- **Usefulness.** At `90%` recall, the precision of every POPE FP detector is low (qwen `cheap` 0.265), so a deployed detector would raise mostly false alarms on a POPE-like distribution.

## 8 RQ4: do VCD and PAI reduce hallucination?

**Answer to RQ4.** Not under greedy decoding with a matched control. Our VCD lands within about 1 point of the published llava POPE accuracy and F1 in most splits, although its precision and recall miss the published values in every split (Section 8.1). PAI's published accuracy and F1 are matched too, but greedy decoding alone matches them as well, so that check tests our harness, not PAI's attention boost. On the 8500 non-tuning POPE questions, VCD lowers pooled accuracy for qwen by 0.85 points [0.30, 1.32] and for llava by 1.42 points [0.73, 2.13] (paired, n = 8500). VCD also says "yes" more often than greedy, and a constant shift of greedy's yes-no logit to the same yes rate (the R4.3 control, which uses no image information) beats VCD by 1.14 points [0.61, 1.65] (qwen) and 1.81 points [1.14, 2.53] (llava). PAI at its published settings is close to a no-op on yes/no questions: pooled POPE accuracy +0.00 [-0.15, +0.14] for qwen (McNemar discordant pairs 9 and 9) and +0.04 [-0.11, +0.19] for llava (10 and 7), because under the official code its attention boost never reaches the first answer token (Section 8.7). On CHAIR-500, where every method writes captions of nearly the same length, both methods *increase* qwen's hallucination (CHAIR_s +4.40 points [+1.19, +7.80] for VCD and +6.00 [+2.60, +9.40] for PAI, n = 500) and leave llava's CHAIR_s unchanged (VCD +1.00 [-3.60, +5.21], PAI -0.60 [-4.21, +3.20]). On AMBER generative, PAI also raises qwen's Hal at about the greedy length (+4.38 [+1.20, +7.77], n = 1004); VCD's larger Hal increase (+13.55 [+10.36, +16.73]) comes with much longer descriptions (mean 245.1 vs 151.1 new tokens) and is confounded by length. VCD fails the VQAv2 regression check in both models (-3.63 and -6.09 points, n = 1000). VCD's one improvement is on llava's HallusionBench question-pair accuracy: +3.96 points [+1.68, +6.36] over greedy and +3.74 [+1.32, +6.39] over the matched control (n = 1129). On llava's AMBER, where all three methods write descriptions of about the same length (89.6, 93.4 and 91.9 new tokens), VCD again lowers discriminative accuracy (-2.62 [-3.07, -2.16], n = 14216) and raises Hal (+5.68 [+1.99, +9.27], n = 1004), while PAI lowers CHAIR (-1.19 [-1.89, -0.39]) and raises Cover (+1.30 [+0.59, +2.02]) with Hal unchanged (-1.49 [-4.18, +1.20]); PAI's one caption gain does not appear on llava's CHAIR-500 or in qwen (Section 8.8).

Methods and settings (VCD, PAI and the rebalancing control) are described in Section 3.7; statistics in Section 3.8. Differences are method minus reference on the same items, in points for fractions (fraction × `100`) and in points of the MME perception total; CIs are `95%` paired bootstrap CIs.

### 8.1 Reproduction of the published llava POPE numbers (R4.1, R4.2) and the scope decision (R4.7)

Before the full evaluation we ran VCD and PAI on llava over all 9000 POPE questions (`pope_full_9000`, 3000 per split) and compared each method's own numbers with the published ones. R4.1 and R4.2 count a reproduction as passed if it is within about 1 point of the published accuracy and F1 on the matching split.

**Table 26.** VCD on llava vs Leng et al. (2024), Table 1 (MSCOCO, LLaVA-1.5, row VCD), in points; n = 3000 per split. `vcd` scores the yes/no answer from the VCD scores at the first answer position; `vcd_sample` samples the answer as the official POPE script does. Gap = ours minus published. R4.1 judges accuracy and F1; precision and recall are shown because they miss in every split. The random-split gap -0.997 keeps three decimals because it decides the pass.

| split | metric | published | ours `vcd` | gap | within 1 pt | ours `vcd_sample` | gap | within 1 pt |
|---|---|---|---|---|---|---|---|---|
| random | accuracy | 87.73 | 87.30 | -0.43 | yes | 86.73 | -0.997 | yes |
| random | F1 | 87.16 | 86.40 | -0.76 | yes | 85.69 | -1.47 | **no** |
| random | precision | 91.42 | 93.01 | +1.59 | **no** | 92.98 | +1.56 | **no** |
| random | recall | 83.28 | 80.67 | -2.61 | **no** | 79.47 | -3.81 | **no** |
| popular | accuracy | 85.38 | 85.97 | +0.59 | yes | 85.07 | -0.31 | yes |
| popular | F1 | 85.06 | 85.26 | +0.20 | yes | 84.15 | -0.91 | yes |
| popular | precision | 86.92 | 89.76 | +2.84 | **no** | 89.67 | +2.75 | **no** |
| popular | recall | 83.28 | 81.20 | -2.08 | **no** | 79.27 | -4.01 | **no** |
| adversarial | accuracy | 80.88 | 83.30 | +2.42 | **no** | 82.40 | +1.52 | **no** |
| adversarial | F1 | 81.33 | 82.94 | +1.61 | **no** | 81.95 | +0.62 | yes |
| adversarial | precision | 79.45 | 84.76 | +5.31 | **no** | 84.08 | +4.63 | **no** |
| adversarial | recall | 83.29 | 81.20 | -2.09 | **no** | 79.93 | -3.36 | **no** |

**Table 27.** PAI on llava vs Liu, Zheng and Chen (2024), mean of the three splits, in points; n = 9000. PAI Table 2: greedy decoding, LLaVA, single-turn; PAI Table S3: appendix comparison of intervention methods. `pai` follows the official code (boost from the second generated token); `pai_always` boosts the first token too (Section 3.7).

| source | metric | published | ours `pai` | gap | within 1 pt | ours `pai_always` | gap | within 1 pt |
|---|---|---|---|---|---|---|---|---|
| PAI Table 2 | accuracy | 85.82 | 86.99 | +1.17 | **no** | 86.83 | +1.01 | **no** |
| PAI Table 2 | F1 | 85.97 | 86.03 | +0.06 | yes | 85.72 | -0.25 | yes |
| PAI Table S3 | accuracy | 86.13 | 86.99 | +0.86 | yes | 86.83 | +0.70 | yes |
| PAI Table S3 | F1 | 86.42 | 86.03 | -0.39 | yes | 85.72 | -0.70 | yes |

**VCD lands near the published accuracy and F1, but not on precision and recall.** VCD (`vcd`) is within 1 point on accuracy and F1 in the random and popular splits; in the adversarial split it misses because our scores are *higher* than published (+2.42 and +1.61). Precision and recall miss by more than 1 point in every split: our VCD has higher precision (+1.59 to +5.31) and lower recall (-2.61 to -2.08) than published VCD, consistent with saying "yes" less often than published VCD. The recall misses are worse than published, not better. On accuracy and F1, every miss of `vcd` and `pai` is in the direction of a *better* score than published; `vcd_sample` also misses random-split F1 from below (-1.47). VCD changes many greedy answers (pooled McNemar 183/304 on the 8500 RQ4 questions, Table 28), so its accuracy and F1 match does test the VCD implementation.

**PAI's match says little about PAI.** PAI is within 1 point on F1 against both PAI tables and on accuracy against PAI Table S3; its accuracy is 1.17 points above PAI Table 2. This does not show that PAI's attention boost works as published. PAI changes no greedy answer on the Phase 3 subset (McNemar b = 0, c = 0, n = 1500) and 10 and 7 answers among the 8500 RQ4 questions (Table 28), and our greedy llava already scores 86.94 pooled accuracy and 85.98 mean-of-splits F1 on all 9000 questions (Section 4.1). Greedy alone would therefore pass the same 1-point tolerance against PAI Table S3 accuracy (86.13) and against both PAI F1 values (85.97 and 86.42). The PAI check tests our harness and our greedy baseline, not the boost, which under the official code never reaches the answer token (Section 8.7).

**The published gains do not reproduce, because the baselines differ.** VCD's main POPE table measures its gains against sampled decoding ("Regular": accuracy 83.29, 81.88 and 78.96 in the random, popular and adversarial splits; gains +4.44, +3.50 and +1.92 points). The VCD paper also reports a greedy variant in its sampling-strategy ablation (the VCD paper's Table 7, POPE random only; `external/README.md`), which we did not record and do not compare with. Our baseline is greedy, a different and, under our protocol, higher-scoring baseline: llava greedy accuracy on the 8500 RQ4 questions is 88.57, 87.29 and 85.07 (Table 28), above the published VCD accuracy in all three splits (87.73, 85.38 and 80.88). This comparison crosses protocols and question selections: our logit-scored greedy uses our prompt and question set, while VCD's sampled "Regular" uses its own prompt, text parsing and the mean of five runs (protocol differences below). Against our greedy, VCD's accuracy change is negative in every split (Section 8.3). PAI's published baseline is greedy, as ours is (accuracy 84.76, F1 85.51 in PAI Table 2), with published gains of +1.06 accuracy and +0.46 F1 points; our greedy already scores above the published PAI accuracy, and PAI changes almost none of its answers (Section 8.7).

**Protocol differences** (listed in `external/README.md`): we use our single-word prompt and letterbox canvas, read the answer from the logits instead of parsing text, run one seeded draw per question (VCD reports the mean of five sampled runs), use the Hugging Face conversion of the LLaVA-1.5 checkpoint, and use the official-script settings (Section 3.7), which differ from the settings stated in the papers (VCD: β = `0.1`, `T` = `999`; PAI: α = `0.5`). Neither paper says which settings produced its tables. Whether our 3000 questions per split are the papers' questions is not stated in either paper.

**Scope decision (R4.7).** At the Phase 3 scope check, R4.1 and R4.2 were judged on the absolute values (the SPEC criterion), and the official-script settings were kept without reruns. On the Phase 3 paired subset (llava greedy on `pope_analysis_1500`, n = 1500), PAI changed none of llava's greedy answers (McNemar b = 0, c = 0). A layer-targeted PAI variant would have had little room to show an effect, so R4.4 (layer-targeted PAI) was dropped under R4.7, and the full evaluation below compares greedy, VCD, PAI and the matched rebalancing control. Without R4.4, no RQ4 setting is tuned on `pope_tune_500`.

### 8.2 Full evaluation: design (R4.5, R4.6)

- **Models.** qwen (RTX 5070 Ti Laptop GPU) and llava (two Kaggle `T4` GPUs). internvl was a stretch goal for RQ4 and was not run.
- **POPE questions.** R4.5 asks for the 8,500 non-tuning questions: `pope_full_9000` minus the 500 questions of `pope_tune_500`, matched by (split, question_id). This leaves 8500 questions (random 2834, popular 2833, adversarial 2833). The stricter I4 rule in the manifests, which excludes every question sharing an item_key with `pope_tune_500`, would leave 7975 (1025 excluded). We apply the R4.5 selection, as `results/rq4_full/rq4_full.md` states: no Phase 4 setting was tuned on `pope_tune_500` (VCD and PAI run at their published settings, and R4.4 was dropped), so the leakage that I4 guards against cannot occur. Per-split statistics resample questions; pooled statistics resample item_keys (Section 3.8).
- **Benchmarks.** MME perception (2114 items), HallusionBench (1129), AMBER discriminative (14216), AMBER generative (1004), CHAIR-500 (500) and VQAv2-1000 (1000), as in Section 6. Yes/no items are scored from each method's yes/no scores at the first answer position. VCD's generated outputs (captions and VQAv2 answers) are sampled from the VCD scores and PAI's are decoded greedily, as published (Section 3.7), so the VCD comparisons on generative benchmarks include the switch from greedy decoding to sampling. Every method decodes up to the benchmark's token cap (`2048` new tokens for AMBER generative, `64` for CHAIR-500, `16` for VQAv2; Section 3.3). The `max_new_tokens` values recorded in the VCD and PAI method settings (`1024` and `512`, the caps of the official scripts) are not used by our benchmark runner (`vlmhall/bench.py`); the longest qwen AMBER description has 941 new tokens under VCD and 2048 under PAI.
- **Matched control (R4.3).** For each method and scope, greedy's yes-no gap plus one constant, chosen so that its yes ratio equals the method's on the same items. It shifts a yes/no logit, so it is defined only on the yes/no benchmarks (POPE, MME, HallusionBench, AMBER discriminative) and is N/A on the generative ones.
- **Paired tests (R4.6).** Method vs greedy and method vs the matched control on the same items: paired bootstrap over the benchmark's unit and an exact McNemar test on correctness for yes/no items (b = right only under the method, c = right only under the reference). R4.6 also asks for layer-targeted PAI vs uniform PAI; that comparison was dropped with R4.4.
- **Regression checks (R4.6).** VQAv2 accuracy may move by at most 1 point and the MME perception total by at most 20 points. SPEC says "1 point" for both; we read it for MME as 1 percentage point of the `2000`-point maximum. A cell is flagged on its point estimate.
- **Latency (R4.5).** Mean runtime per item on the items both methods have, method minus greedy with a paired CI, only between runs on the same GPU type.

![Figure 13](figures/rq4_vs_greedy.png)

**Figure 13.** VCD (left) and PAI (right) minus greedy, paired on the same items, in points (fraction × `100`; MME in points of the perception total), per model and headline metric: POPE pooled accuracy (n = 8500), MME perception total (n = 2114), HallusionBench pair accuracy (n = 1129), AMBER discriminative accuracy (n = 14216), AMBER generative Hal (n = 1004), CHAIR-500 CHAIR_s (n = 500) and VQAv2-1000 accuracy (n = 1000). Bars: paired bootstrap 95% CIs. Dashed lines: the R4.6 regression bounds (MME 20 points, VQAv2 1 point). Lower is better for Hal and CHAIR_s; VCD's AMBER Hal difference is confounded by caption length (Section 8.4).

### 8.3 POPE (8500 questions)

**Table 28.** POPE accuracy (points): greedy, the method, the paired difference to greedy and to the matched control [CI], McNemar b/c and exact p; and the change in yes ratio vs greedy [CI]. n = 2834 (random), 2833 (popular), 2833 (adversarial) and 8500 (pooled; item_key clusters). The pooled McNemar p-values treat the 8500 questions as independent and ignore the item_key clustering (Section 3.8); for the pooled rows, the cluster-bootstrap CI governs.

| model | method | scope | greedy | method | method − greedy | McNemar b/c, p | yes ratio − greedy | method − control | McNemar b/c, p |
|---|---|---|---|---|---|---|---|---|---|
| qwen | VCD | random | 88.57 | 87.76 | -0.81 [-1.41, -0.18] | 31/54, 0.0165 | +0.11 [-0.53, +0.74] | -0.85 [-1.45, -0.18] | 31/55, 0.0127 |
| qwen | VCD | popular | 87.33 | 86.59 | -0.74 [-1.45, -0.07] | 39/60, 0.0439 | +1.38 [+0.74, +2.08] | -1.41 [-2.19, -0.78] | 31/71, 9.31e-05 |
| qwen | VCD | adversarial | 85.42 | 84.43 | -0.99 [-1.73, -0.25] | 43/71, 0.0111 | +0.92 [+0.21, +1.66] | -1.27 [-2.05, -0.53] | 42/78, 0.0013 |
| qwen | VCD | pooled | 87.11 | 86.26 | **-0.85 [-1.32, -0.30]** | 113/185, 3.6e-05 | +0.80 [+0.27, +1.30] | **-1.14 [-1.65, -0.61]** | 108/205, 4.53e-08 |
| qwen | PAI | random | 88.57 | 88.57 | +0.00 [-0.18, +0.18] | 3/3, 1 | -0.14 [-0.32, +0.00] | +0.07 [+0.00, +0.18] | 2/0, 0.5 |
| qwen | PAI | popular | 87.33 | 87.29 | -0.04 [-0.18, +0.11] | 2/3, 1 | -0.11 [-0.25, +0.04] | +0.07 [+0.00, +0.18] | 2/0, 0.5 |
| qwen | PAI | adversarial | 85.42 | 85.46 | +0.04 [-0.14, +0.21] | 4/3, 1 | -0.18 [-0.39, +0.00] | +0.14 [+0.04, +0.32] | 4/0, 0.125 |
| qwen | PAI | pooled | 87.11 | 87.11 | **+0.00 [-0.15, +0.14]** | 9/9, 1 | -0.14 [-0.30, +0.00] | +0.12 [+0.01, +0.25] | 10/0, 0.00195 |
| llava | VCD | random | 88.57 | 87.30 | -1.27 [-2.08, -0.46] | 55/91, 0.00362 | +1.91 [+1.09, +2.75] | -1.98 [-2.75, -1.13] | 43/99, 2.96e-06 |
| llava | VCD | popular | 87.29 | 86.13 | -1.16 [-2.12, -0.35] | 60/93, 0.00945 | +2.51 [+1.69, +3.39] | -1.84 [-2.68, -1.06] | 49/101, 2.63e-05 |
| llava | VCD | adversarial | 85.07 | 83.23 | -1.84 [-2.72, -0.95] | 68/120, 0.000183 | +2.82 [+1.94, +3.85] | -1.55 [-2.47, -0.60] | 73/117, 0.00174 |
| llava | VCD | pooled | 86.98 | 85.55 | **-1.42 [-2.13, -0.73]** | 183/304, 4.63e-08 | +2.41 [+1.70, +3.18] | **-1.81 [-2.53, -1.14]** | 165/319, 2.33e-12 |
| llava | PAI | random | 88.57 | 88.64 | +0.07 [-0.11, +0.25] | 4/2, 0.688 | +0.00 [-0.18, +0.18] | +0.07 [-0.11, +0.25] | 4/2, 0.688 |
| llava | PAI | popular | 87.29 | 87.33 | +0.04 [-0.11, +0.21] | 3/2, 1 | +0.04 [-0.11, +0.21] | +0.04 [-0.11, +0.21] | 3/2, 1 |
| llava | PAI | adversarial | 85.07 | 85.07 | +0.00 [-0.14, +0.18] | 3/3, 1 | +0.00 [-0.18, +0.18] | +0.00 [-0.14, +0.18] | 3/3, 1 |
| llava | PAI | pooled | 86.98 | 87.01 | **+0.04 [-0.11, +0.19]** | 10/7, 0.629 | +0.01 [-0.13, +0.17] | +0.04 [-0.11, +0.19] | 10/7, 0.629 |

F1 follows accuracy: pooled VCD minus greedy is -0.80 [-1.37, -0.17] for qwen and -1.14 [-1.93, -0.34] for llava; PAI minus greedy is -0.02 [-0.20, +0.15] and +0.04 [-0.13, +0.22] (n = 8500). All F1 and yes-ratio cells are in `results/rq4_full/rq4_full.md` and the registry.

**VCD lowers POPE accuracy in every split of both models.** All eight VCD-minus-greedy accuracy differences are negative with CIs excluding zero. llava's adversarial split, built from co-occurring absent objects (the language-prior errors that VCD targets), has the largest point estimate (-1.84 [-2.72, -0.95], n = 2833), but its CI overlaps those of the other llava splits.

**VCD's yes shift is not what costs accuracy.** VCD raises the yes ratio (pooled +0.80 [+0.27, +1.30] points for qwen, +2.41 [+1.70, +3.18] for llava). A constant shift of greedy's gap to the same yes ratio *improves* on greedy for qwen (pooled +0.29 [+0.01, +0.58], n = 8500) and is null for llava (+0.39 [-0.06, +0.90]). A shift can help because greedy's yes ratio (41.32 percent for qwen, 43.02 for llava) is below the share of "yes" questions in POPE, which is half of each full split (Section 3.2). VCD falls further behind this control than behind greedy (pooled -1.14 for qwen and -1.81 for llava, with 205 vs 108 and 319 vs 165 discordant answers in the control's favour). The question-specific changes that VCD makes on top of its yes shift are therefore net wrong.

**A constant shift alone is a strong baseline.** Shifting greedy's gap to a yes ratio of `0.5` (the fixed R4.3 control of Phase 3, fitted on the same questions; it uses POPE's known yes share of one half, but no image information) raises qwen's pooled POPE accuracy by 1.04 points [0.11, 1.94] and F1 by 2.25 [1.25, 3.32] (n = 9000). For internvl and llava on `pope_analysis_1500` the same shift gives +0.47 [-1.26, +2.30] and +0.93 [-1.27, +3.21] pooled accuracy points (n = 1500), null at that sample size. The gain is pooled only: in the adversarial split, the same shift changes accuracy by -0.50 [-1.40, +0.47] for qwen (n = 3000), -1.40 [-3.20, +0.40] for internvl and -0.40 [-3.00, +2.00] for llava (n = 500 each). Because its target is the known label balance, this fixed control is not a deployable baseline on data with another balance; the matched control instead copies the method's own yes rate. Any method that moves the yes rate must beat such a shift before it can claim better image use (Yin et al., 2025).

**PAI barely moves POPE answers.** PAI changes the pooled yes ratio by -0.14 [-0.30, +0.00] points (qwen) and +0.01 [-0.13, +0.17] (llava), and McNemar finds 9 and 9 (qwen) and 10 and 7 (llava) discordant answers among 8500. For llava the matched control is identical to greedy (no discordant pairs), so PAI vs control equals PAI vs greedy. For qwen, PAI beats its control by +0.12 [+0.01, +0.25] (10 vs 0 discordant answers), but PAI itself does not differ from greedy (+0.00 [-0.15, +0.14]). The difference reflects the control's small downward shift in yes ratio, whose own accuracy change is null (control minus greedy -0.12 [-0.28, +0.01]); it is not evidence that PAI improves on anything.

### 8.4 Other benchmarks

**Table 29.** Method minus greedy and method minus the matched control [paired CI] on the headline metrics (points; MME in points of the perception total). Lower is better for Hal, CHAIR, Cog, CHAIR_s and CHAIR_i. "n/a": the control is defined on yes/no benchmarks only.

| model | benchmark (n) | metric | greedy | VCD − greedy | PAI − greedy | VCD − control | PAI − control |
|---|---|---|---|---|---|---|---|
| qwen | MME perception (2114) | perception total | 1576.2 | -29.7 [-64.6, +7.4] | -1.1 [-13.8, +7.2] | -39.5 [-72.1, -4.8] | -0.6 [-12.6, +8.1] |
| qwen | HallusionBench (1129) | all-question accuracy | 63.06 | +0.44 [-1.17, +2.15] | +0.89 [-0.17, +2.06] | +0.18 [-1.44, +1.80] | +0.89 [-0.17, +2.06] |
| qwen | HallusionBench (1129) | question-pair accuracy | 29.89 | +0.00 [-2.70, +2.86] | +0.00 [-1.35, +1.29] | +0.22 [-2.58, +2.98] | +0.00 [-1.35, +1.29] |
| qwen | AMBER discriminative (14216) | accuracy | 88.39 | -1.35 [-1.68, -1.01] | +0.07 [-0.05, +0.19] | -1.36 [-1.71, -1.01] | +0.04 [-0.08, +0.16] |
| qwen | AMBER generative (1004) | Hal | 42.93 | +13.55 [+10.36, +16.73] | +4.38 [+1.20, +7.77] | n/a | n/a |
| qwen | AMBER generative (1004) | CHAIR | 7.40 | +2.32 [+1.48, +3.15] | +1.59 [+0.71, +2.57] | n/a | n/a |
| qwen | AMBER generative (1004) | Cover | 65.80 | +3.38 [+2.40, +4.37] | +0.89 [-0.05, +1.90] | n/a | n/a |
| qwen | AMBER generative (1004) | Cog | 4.04 | +2.09 [+1.36, +2.85] | +0.16 [-0.45, +0.77] | n/a | n/a |
| qwen | CHAIR-500 (500) | CHAIR_s | 11.60 | +4.40 [+1.19, +7.80] | +6.00 [+2.60, +9.40] | n/a | n/a |
| qwen | CHAIR-500 (500) | CHAIR_i | 4.59 | +2.48 [+1.06, +3.92] | +2.48 [+0.99, +3.90] | n/a | n/a |
| qwen | CHAIR-500 (500) | object recall | 46.09 | -4.73 [-6.94, -2.52] | +1.51 [-0.25, +3.37] | n/a | n/a |
| qwen | VQAv2-1000 (1000) | VQA accuracy | 77.94 | -3.63 [-5.48, -2.04] | -0.07 [-0.70, +0.61] | n/a | n/a |
| llava | MME perception (2114) | perception total | 1514.1 | -17.0 [-55.2, +21.3] | -12.9 [-33.8, +2.7] | -5.4 [-42.4, +33.1] | +4.7 [-2.8, +12.3] |
| llava | HallusionBench (1129) | all-question accuracy | 49.51 | +0.80 [-0.51, +2.14] | +0.09 [-0.36, +0.53] | +0.89 [-0.61, +2.48] | +0.18 [-0.28, +0.65] |
| llava | HallusionBench (1129) | question-pair accuracy | 12.31 | **+3.96 [+1.68, +6.36]** | +0.66 [-0.44, +1.80] | **+3.74 [+1.32, +6.39]** | +0.44 [-0.60, +1.53] |
| llava | AMBER discriminative (14216) | accuracy | 80.93 | -2.62 [-3.07, -2.16] | -0.05 [-0.23, +0.12] | -2.95 [-3.40, -2.50] | +0.01 [-0.15, +0.17] |
| llava | AMBER generative (1004) | Hal | 37.45 | +5.68 [+1.99, +9.27] | -1.49 [-4.18, +1.20] | n/a | n/a |
| llava | AMBER generative (1004) | CHAIR | 8.98 | +1.81 [+0.87, +2.68] | **-1.19 [-1.89, -0.39]** | n/a | n/a |
| llava | AMBER generative (1004) | Cover | 50.01 | +0.43 [-0.48, +1.36] | **+1.30 [+0.59, +2.02]** | n/a | n/a |
| llava | AMBER generative (1004) | Cog | 4.47 | +0.16 [-0.51, +0.79] | **-0.63 [-1.14, -0.04]** | n/a | n/a |
| llava | CHAIR-500 (500) | CHAIR_s | 25.20 | +1.00 [-3.60, +5.21] | -0.60 [-4.21, +3.20] | n/a | n/a |
| llava | CHAIR-500 (500) | CHAIR_i | 8.35 | -0.08 [-1.53, +1.35] | -0.78 [-1.92, +0.45] | n/a | n/a |
| llava | CHAIR-500 (500) | object recall | 66.65 | -2.08 [-3.99, -0.12] | -1.77 [-3.17, -0.37] | n/a | n/a |
| llava | VQAv2-1000 (1000) | VQA accuracy | 75.54 | -6.09 [-8.13, -4.28] | -0.50 [-1.34, +0.27] | n/a | n/a |

**Yes/no benchmarks.** VCD lowers qwen's AMBER discriminative accuracy (-1.35 [-1.68, -1.01], n = 14216; McNemar 199/391, p = 2.13e-15), by the same amount against the matched control (-1.36 [-1.71, -1.01]). On MME, VCD's point estimates are negative for both models; for qwen the CI vs greedy includes zero (-29.7 [-64.6, +7.4]) but the difference to the matched control does not (-39.5 [-72.1, -4.8]). PAI changes few yes/no answers on any benchmark (qwen McNemar 8/3 on MME, 16/6 on HallusionBench, 45/35 on AMBER discriminative), and no PAI accuracy difference vs greedy on a yes/no benchmark has a CI excluding zero.

**VCD's one gain: llava's HallusionBench pairs.** VCD raises llava's question-pair accuracy from 12.31 to 16.26 (+3.96 [+1.68, +6.36], n = 1129), and the matched control does not explain it (+3.74 [+1.32, +6.39]). The all-question accuracy does not move significantly (+0.80 [-0.51, +2.14]; McNemar 40/31, p = 0.342): VCD changes few individual answers on net, but more of its changes complete a question across all of its figures. qwen shows no such effect (+0.00 [-2.70, +2.86]). We report this gain as found; it is one of several metrics and two models, and it is not mirrored in any other hallucination metric.

**Table 30.** Mean generated length (new tokens) per method, from the same runs as Table 29. Caps: `2048` new tokens for AMBER generative, `64` for CHAIR-500 (Section 8.2).

| model | benchmark (n) | greedy | VCD | PAI |
|---|---|---|---|---|
| qwen | AMBER generative (1004) | 151.1 | 245.1 | 147.4 |
| qwen | CHAIR-500 (500) | 64 | 64 | 63.98 |
| llava | AMBER generative (1004) | 89.6 | 93.4 | 91.9 |
| llava | CHAIR-500 (500) | 63.81 | 63.91 | 63.91 |

**Captions at equal length (CHAIR-500): both methods hallucinate more for qwen, neither changes llava.** On CHAIR-500, every method writes nearly the same length (Table 30), so it is the clean caption test. For qwen, VCD raises CHAIR_s by +4.40 [+1.19, +7.80] and CHAIR_i by +2.48 [+1.06, +3.92] and lowers object recall (-4.73 [-6.94, -2.52], n = 500). Its caption comparison mixes VCD's contrast with sampling (Section 8.2), so we cannot attribute the increase to the contrast alone. PAI decodes greedily, as greedy does, and still raises qwen's CHAIR_s (+6.00 [+2.60, +9.40], n = 500) and CHAIR_i (+2.48 [+0.99, +3.90]). PAI's settings were published for the `32`-layer LLaVA-1.5, and qwen runs them unchanged (Section 3.7). For llava, neither method changes CHAIR_s or CHAIR_i (all four CIs include zero), and both lower object recall (VCD -2.08 [-3.99, -0.12], PAI -1.77 [-3.17, -0.37], n = 500).

**AMBER generative: VCD's increase is confounded by length.** AMBER Hal and Cover grow with the number of objects a description names (Section 6.2), so the within-model reading of AMBER generative holds only if the method keeps the description length. qwen's VCD descriptions average 245.1 new tokens against 151.1 under greedy (Table 30), and VCD raises Cover (+3.38 [+2.40, +4.37]) together with Hal (+13.55 [+10.36, +16.73]), CHAIR (+2.32 [+1.48, +3.15]) and Cog (+2.09 [+1.36, +2.85], n = 1004), the signature of longer descriptions. We therefore do not read VCD's AMBER Hal and Cover changes as evidence about grounding. PAI's descriptions keep about the greedy length (147.4 new tokens), so its AMBER Hal increase (+4.38 [+1.20, +7.77], n = 1004) and CHAIR increase (+1.59 [+0.71, +2.57]) are not explained by length; they agree with its CHAIR-500 result.

### 8.5 Regression checks (R4.6)

**Table 31.** General-ability regression checks: method minus greedy, and matched control minus greedy [paired CI]. Bounds: MME perception |Δ| ≤ 20 points, VQAv2 |Δ| ≤ 1 accuracy point, flagged on the point estimate. The control is not defined on VQAv2.

| model | benchmark (n) | VCD | PAI | matched control (VCD) − greedy | matched control (PAI) − greedy |
|---|---|---|---|---|---|
| qwen | MME perception (2114) | -29.7 [-64.6, +7.4] **fail** | -1.1 [-13.8, +7.2] pass | +9.8 [-7.7, +29.0] pass | -0.6 [-15.8, +11.5] pass |
| qwen | VQAv2-1000 (1000) | -3.63 [-5.48, -2.04] **fail** | -0.07 [-0.70, +0.61] pass | n/a | n/a |
| llava | MME perception (2114) | -17.0 [-55.2, +21.3] pass | -12.9 [-33.8, +2.7] pass | -11.6 [-31.1, +4.2] pass | -17.5 [-38.1, -2.2] pass |
| llava | VQAv2-1000 (1000) | -6.09 [-8.13, -4.28] **fail** | -0.50 [-1.34, +0.27] pass | n/a | n/a |

**VCD fails three of the four checks; PAI passes all.** VCD costs 3.63 (qwen) and 6.09 (llava) VQAv2 accuracy points, with CIs entirely beyond the 1-point bound, and qwen's MME point estimate (-29.7) is beyond 20 points. VCD's VQAv2 answers are sampled from its scores (Section 8.2), so this loss mixes the contrast with sampling; on MME, which is scored from the logits like POPE, the qwen loss has no sampling component. "Pass" means only that the point estimate is inside the bound: several passing cells have CIs that reach beyond it (llava VCD MME down to -55.2, llava PAI VQAv2 down to -1.34), and the llava PAI control's MME loss excludes zero (-17.5 [-38.1, -2.2]) although it passes.

### 8.6 Latency (R4.5)

**Table 32.** Mean seconds per item: greedy, and the time each method adds [paired CI], on the same items and GPU type (qwen: RTX 5070 Ti Laptop GPU; llava: Tesla `T4`). The matched control reuses greedy's logits and adds no forward pass.

| model | benchmark (n) | greedy s/item | VCD added | PAI added |
|---|---|---|---|---|
| qwen | POPE (8500) | 0.1334 | +0.1413 [+0.1382, +0.1440] | +0.0409 [+0.0380, +0.0438] |
| qwen | MME perception (2114) | 0.1425 | +0.1180 [+0.1169, +0.1189] | +0.0223 [+0.0212, +0.0231] |
| qwen | HallusionBench (1129) | 0.1312 | +0.0996 [+0.0970, +0.1022] | +0.0160 [+0.0152, +0.0169] |
| qwen | AMBER discriminative (14216) | 0.1532 | +0.1146 [+0.1141, +0.1151] | +0.0122 [+0.0120, +0.0124] |
| qwen | AMBER generative (1004) | 4.2183 | +9.598 [+9.022, +10.181] | +6.788 [+6.195, +7.399] |
| qwen | CHAIR-500 (500) | 1.8883 | +1.8989 [+1.6804, +2.3274] | +3.0474 [+3.0176, +3.0695] |
| qwen | VQAv2-1000 (1000) | 0.1791 | +0.1646 [+0.1612, +0.1679] | +0.1099 [+0.1063, +0.1133] |
| llava | POPE (8500) | 0.4820 | +0.4512 [+0.4510, +0.4514] | +0.2010 [+0.2006, +0.2013] |
| llava | MME perception (2114) | 0.4986 | +0.5171 [+0.5165, +0.5178] | +0.1558 [+0.1548, +0.1567] |
| llava | HallusionBench (1129) | 0.4376 | +0.4385 [+0.4275, +0.4496] | +0.1302 [+0.1269, +0.1335] |
| llava | AMBER discriminative (14216) | 0.4952 | +0.5082 [+0.5080, +0.5084] | +0.1598 [+0.1595, +0.1600] |
| llava | AMBER generative (1004) | 5.9687 | +6.401 [+6.243, +6.558] | +7.264 [+7.123, +7.408] |
| llava | CHAIR-500 (500) | 4.3769 | +4.2874 [+4.2775, +4.2968] | +4.9348 [+4.9251, +4.9436] |
| llava | VQAv2-1000 (1000) | 0.6179 | +0.6131 [+0.6086, +0.6178] | +0.2586 [+0.2537, +0.2634] |

VCD runs a second image forward pass at every step, so on yes/no items it adds about as much time as greedy itself takes (qwen POPE 0.1334 s greedy, +0.1413 s for VCD). PAI's extra pass is text-only, which is cheap on yes/no items (qwen POPE +0.0409 s), but on captions it adds more than VCD on CHAIR-500 for both models (qwen +3.0474 vs +1.8989 s; llava +4.9348 vs +4.2874 s). On generative benchmarks, the per-item times also include the differences in caption length between methods (Table 30); qwen's VCD descriptions on AMBER are much longer than greedy's. The llava times come from `T4` GPUs and are not comparable with the qwen times.

### 8.7 Why PAI is close to a no-op on yes/no questions

Under the official PAI code, the attention boost starts at the second generated token (Section 3.7). A yes/no answer is decided at the first answer token, which receives only the guidance step against the text-only pass, with γ = `1.1` and with log-probabilities from the unboosted image pass. That step moves the yes-no gap only slightly further from the text-only prediction, so very few answers cross zero: 9 and 9 discordant answers among 8500 qwen POPE questions, 10 and 7 for llava (Table 28), and none at all among llava's 1500 Phase 3 paired questions (Section 8.1). Boosting the first token as well (`pai_always`, llava only) does not change this. On the Phase 3 subset (n = 1500), `pai_always` minus greedy is +0.13 accuracy points [-0.46, +0.61] (McNemar 5/3), and on all 9000 questions its pooled accuracy (86.83) is close to that of `pai` (86.99; two separate runs, not a paired test).

A protocol difference may explain why the published PAI gain on POPE does not appear here: the official PAI POPE script sends the question with no answer-format instruction (`external/README.md`), so the yes/no word need not be the first generated token, and the boost can reach it. Under our single-word prompt it is always the first token. We did not test this. On captions, where the boost does act from the second token on, PAI changes qwen's outputs measurably (Section 8.4).

### 8.8 llava AMBER (filled after the freeze)

The llava AMBER runs with VCD and PAI (R22) were made on Kaggle `T4` GPUs on 2026-12-01, after the Phase 4 freeze, from the same code as the other llava runs; they fill the llava AMBER cells of Tables 29, 30 and 32 and Figure 13. llava's three methods write AMBER descriptions of about the same length (89.6, 93.4 and 91.9 new tokens for greedy, VCD and PAI, Table 30), so unlike qwen's, llava's AMBER generative comparison is not confounded by length.

**VCD repeats the qwen pattern.** It lowers llava's AMBER discriminative accuracy (-2.62 [-3.07, -2.16], n = 14216; McNemar 366/739), and by more against the matched control (-2.95 [-3.40, -2.50]). On descriptions it raises Hal (+5.68 [+1.99, +9.27]) and CHAIR (+1.81 [+0.87, +2.68], n = 1004) at nearly the greedy length. As for qwen, VCD's caption comparison also mixes the contrast with sampling (Section 8.2).

**PAI's one caption gain.** PAI leaves AMBER discriminative accuracy unchanged (-0.05 [-0.23, +0.12]; McNemar 76/83, p = 0.634), as on every yes/no benchmark (Section 8.7). On AMBER descriptions it lowers CHAIR (-1.19 [-1.89, -0.39]) and Cog (-0.63 [-1.14, -0.04]) and raises Cover (+1.30 [+0.59, +2.02]), at about the greedy length; Hal does not move significantly (-1.49 [-4.18, +1.20]). This is the only benchmark where PAI improves a hallucination metric. It is not mirrored on llava's CHAIR-500 (CHAIR_s -0.60 [-4.21, +3.20], CHAIR_i -0.78 [-1.92, +0.45], n = 500), and on qwen PAI raises AMBER CHAIR (+1.59 [+0.71, +2.57]). There is no matched control for captions, and we report the gain as found, one of several metrics and two models.

### 8.9 Null results and limitations (I5)

- **No method reduces POPE hallucination.** No VCD or PAI cell in Table 28 improves on greedy with a CI excluding zero; VCD is worse in every split.
- **PAI is a null intervention on yes/no items** under the official code and our prompt (Section 8.7). Its yes/no results say nothing about whether the attention boost helps; they show that it does not reach the answer token.
- **Two positive results.** PAI lowers CHAIR and raises Cover on llava's AMBER descriptions (Section 8.8), with no matched control for captions and no counterpart on CHAIR-500 or in qwen. VCD's gain on llava's HallusionBench pair accuracy (+3.96 [+1.68, +6.36], n = 1129) is the only improvement over both greedy and the matched control; it is not accompanied by a gain in all-question accuracy and has no counterpart in qwen.
- **Settings transferred to qwen.** No VCD or PAI settings are published for Qwen2.5-VL; qwen runs the LLaVA-1.5 settings (Section 3.7). The qwen results show what the published settings do on a newer model, not what tuned settings could do. Nothing was tuned, by design (R4.4 dropped).
- **VCD results on generative benchmarks mix the contrast with sampling** (captions and VQAv2, Section 8.2).
- **Caption length.** VCD lengthens qwen's AMBER descriptions (Table 30), so its AMBER Hal and Cover changes are confounded by length; llava's AMBER descriptions and CHAIR-500, with its `64`-token cap, are not affected.
- **Regression flags use point estimates**; passing cells can have CIs beyond the bound (Section 8.5).
- **Missing cells.** internvl was not evaluated in RQ4. llava's AMBER runs were made after the freeze (Section 8.8).
- **Different hardware.** qwen ran on the laptop GPU and llava on Kaggle `T4` GPUs; latencies are comparable within a model only.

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

## 10 Conclusion

We asked how much hallucinated answers of three small open VLMs (Qwen2.5-VL-3B, InternVL3-2B, LLaVA-1.5-7B) rely on the image, where in the language model the answer reads the image, whether cheap signals can detect hallucinations, and whether two published inference-time methods reduce them.

- **RQ1.** Hallucinated "yes" answers move less than correct "yes" answers when the image is removed or replaced, but most of that gap goes with the lower confidence of hallucinated answers. After margin matching, a small reliance deficit remains in qwen, across most removal and replacement cells, and in llava in one cell (`no_image` KL difference -0.056 [-0.079, -0.035] and -0.066 [-0.124, -0.022]); it is not distinguishable from zero in internvl. Because weak visual evidence can itself lower confidence, matching compares answers at equal confidence and does not separate confidence from image neglect (Section 4).
- **RQ2.** Single-layer knockout of the image keys barely changes the average answer; its larger, sign-changing effects on hallucinated answers move correct "yes" answers alike, and after margin matching no layer treats hallucinations differently. Attention maps are descriptive only; the knockout carries the causal claims (Section 5).
- **RQ3.** A logistic regression on the answer pass alone detects hallucinated answers on held-out POPE images (qwen AUROC 0.948 vs 0.849 for confidence, paired difference +0.099 [+0.073, +0.128], n = 1500), and nothing more expensive improves it. Its advantage comes from knowing the answer direction, which top-1 confidence does not, and so recognising low-confidence "yes" answers: at equal answer direction, among "yes" answers, it equals confidence. FP detection transfers to AMBER for qwen and llava; for internvl it needs the features clipped to their training range, and for any error, confidence alone transfers best (Section 7).
- **RQ4.** Our VCD lands within about 1 point of its published llava POPE accuracy and F1 in most cells, and PAI's published numbers are matched as well, although greedy alone already matches them. Neither method reduces hallucination consistently on a strong greedy baseline. VCD lowers POPE accuracy (pooled -0.85 points [-1.32, -0.30] for qwen and -1.42 [-2.13, -0.73] for llava, n = 8500), loses to a constant yes-rate shift that uses no image information (-1.14 [-1.65, -0.61] and -1.81 [-2.53, -1.14]), raises qwen's caption hallucination at equal caption length (CHAIR-500 CHAIR_s +4.40 [+1.19, +7.80], n = 500) and fails the VQAv2 regression check in both models (-3.63 [-5.48, -2.04] and -6.09 [-8.13, -4.28], n = 1000). PAI is close to a no-op on yes/no questions (pooled POPE accuracy +0.00 [-0.15, +0.14] for qwen and +0.04 [-0.11, +0.19] for llava, n = 8500) because its attention boost never reaches the answer token under the official code, and it raises qwen's caption hallucination (CHAIR_s +6.00 [+2.60, +9.40], n = 500). The gains are single cells: VCD on llava's HallusionBench pair accuracy, +3.96 points [+1.68, +6.36] (n = 1129), and PAI on llava's AMBER descriptions, CHAIR -1.19 [-1.89, -0.39] (n = 1004), neither repeated in qwen (Section 8).

Across the four questions, the evidence fits object hallucination on yes/no probes as mainly a problem of low-confidence answers near the yes/no boundary, with a small remaining deficit in image reliance in qwen and, in one cell, in llava (RQ1), better than it fits answers that ignore the image; it does not exclude that weak use of the image is what makes those answers unsure. Evaluations of hallucination mitigations should therefore compare against greedy decoding and a matched yes-rate control, report caption length next to caption hallucination, and test detectors for feature shift across prompt formats. The llava AMBER runs with VCD and PAI are the main gap in the evaluation; every result above, including the null and negative ones, is in the results registry with the command that produced it.

## References

Works are cited in the text by author and year; the bracketed tags mark the sources of published POPE numbers in Tables 5 and 6.

- S. Bai et al. Qwen2.5-VL Technical Report. `arXiv:2502.13923`, 2025.
- C. Fu et al. MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models. `arXiv:2306.13394`, 2023.
- M. Geva, J. Bastings, K. Filippova, and A. Globerson. Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP, 2023.
- Y. Goyal et al. Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering. CVPR, 2017.
- T. Guan et al. HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models. CVPR, 2024.
- X. Hou et al. VES-RFT: Rewarding Visual Evidence Sensitivity to Mitigate Hallucinations in Large Vision-Language Models. CVPR, 2026.
- N. Jiang et al. Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations. ICLR, 2025.
- S. Leng et al. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. CVPR, 2024.
- Y. Li et al. Evaluating Object Hallucination in Large Vision-Language Models. EMNLP, 2023.
- [L15] H. Liu, C. Li, Y. Li, and Y. J. Lee. Improved Baselines with Visual Instruction Tuning. CVPR, 2024. Per-split POPE F1 in `arXiv:2310.03744` v2, Table 4; the combined value in v1, Table 2, and in haotian-liu/LLaVA `docs/MODEL_ZOO.md`.
- S. Liu, K. Zheng, and W. Chen. Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs. ECCV, 2024.
- nostalgebraist. interpreting GPT: the logit lens. LessWrong blog post, 2020.
- [OC] OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json, snapshot time=20250917132916; https://huggingface.co/spaces/opencompass/open_vlm_leaderboard.
- A. Rohrbach et al. Object Hallucination in Image Captioning. EMNLP, 2018.
- J. Wang et al. AMBER: An LLM-free Multi-dimensional Benchmark for MLLMs Hallucination Evaluation. `arXiv:2311.07397`, 2023.
- H. Yin, G. Si, and Z. Wang. The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs? `arXiv:2504.10020`, 2025.
- [LMMS] Zhang et al. LMMs-Eval: Reality Check on the Evaluation of Large Multimodal Models. `arXiv:2407.12772` v2, POPE in Table 27; and the lmms-eval sheet "Comprehensive Evaluation Results of LLaVA Family Models", linked from the EvolvingLMMs-Lab/lmms-eval README (sheet header "Update: Mar. 8th, 2024").
- Z. Zhang et al. Cross-modal Information Flow in Multimodal Large Language Models. CVPR, 2025.
- [IVL3] J. Zhu et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. `arXiv:2504.10479`, 2025. The internvl published value in our Table 5 (H9) is "POPE (avg)" in the InternVL3 report's own Table 5 (v3); the same value appears on the OpenGVLab/InternVL3-2B model card and in the `InternVL3.5` report (`arXiv:2508.18265` v2).
