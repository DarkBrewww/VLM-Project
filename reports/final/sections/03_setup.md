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
