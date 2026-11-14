# Midterm Video Script: Looking Without Seeing

CSE 590-01 · Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa · Oct 28, 2026

About 840 spoken words: about 6.2 minutes at a calm 135 words per minute, or about 6.5 minutes with short pauses between slides, with each person speaking for about two minutes. It uses the corrected slide numbers and dates (Nov 21 freeze, 3-5.5x). The speaker assignment is a suggestion: Adwait presents the result his analysis produced.

| Slide | Speaker | Time |
| --- | --- | --- |
| 1. Title and motivation | Manush | 0:00-0:55 |
| 2. Method | Manush | 0:55-2:20 |
| 3. Key result | Adwait | 2:20-4:25 |
| 4. Roadblock and fix | Vignesh | 4:25-5:35 |
| 5. What's next | Vignesh | 5:35-6:35 |

## Slide 1 · Manush (0:00-0:55)

Hi, I'm Manush Patel, and with me are Adwait Mali and Vignesh Mulbagal Venkataravanappa. Our project is called Looking Without Seeing. Small open vision-language models, the two-to-seven-billion-parameter ones you can run on a laptop, have a well-known failure: ask whether an object is in a photo, and they often say yes when it isn't there. The usual explanation is that the language model's prior wins over the visual evidence. We test that directly with two questions. First: does a hallucinated yes depend on the image less than a correct yes? Second: where inside the network does the answer actually read the image? We study three models: Qwen2.5-VL-3B, InternVL3-2B and LLaVA-1.5-7B.

## Slide 2 · Manush (0:55-2:20)

Here's our method. We use POPE, which asks 9,000 yes-or-no questions about 500 COCO images. Qwen answers all 9,000; InternVL and LLaVA answer a balanced subset of 1,500. Every image is letterboxed onto a fixed square canvas, so every condition gives the model the same number of image tokens. Each question is then shown under seven views of the image: the original, a gray canvas, a light and a strong blur, a four-by-four tile shuffle, a random other image, and no image at all. Instead of parsing generated text, we read the yes and no logits at the answer position, which gives a probability of yes for every question; greedy decoding agrees with that score on 209 of 210 checked items. For RQ1, we measure whether the answer flips and how far its distribution moves, as a KL divergence, and compare hallucinated yes answers, the false positives, with correct yes answers, the true positives. Every comparison has a 95% bootstrap confidence interval. For RQ2, on 300 shared questions, we block the answer token's attention to the image at one layer at a time and measure how much the correct answer's log-probability drops.

## Slide 3 · Adwait (2:20-4:25)

This is our key result. When we remove the image, correct yes answers move a lot: the KL divergence is 0.41 nats for Qwen, 0.25 for InternVL and 0.52 for LLaVA. Hallucinated yes answers barely move: under 0.1 nats in all three models. That is three to five and a half times less, and the confidence intervals exclude zero for every model. So a hallucinated yes looks a lot like what the model would say with no image at all. Local changes show the mirror image: shuffling the image tiles flips hallucinated answers 28 to 38 percent of the time, against 3 to 8 percent for correct ones.

We ran two validity checks. First, hallucinated answers start much closer to 50/50, and answers near 50/50 move more under any change. When we compare only answers with similar starting confidence, the no-image gap shrinks by 80 to 84 percent. It stays significant for Qwen and LLaVA, but not for InternVL. So the effect is real but smaller than the raw numbers suggest, and we report both. Second, in about 4 percent of random-image swaps, the replacement photo actually contained the object we asked about. Removing those swaps erases the flip difference for random images, but the KL difference remains.

For RQ2, blocking the image at any single layer moves the average answer by at most about a hundredth of a nat, so no single layer is critical. The larger effects at single layers push every answer the same way, toward yes or toward no, rather than singling out hallucinations.

## Slide 4 · Vignesh (4:25-5:35)

Our main roadblock was compute. The smoke test ran at 6.5 seconds per image pass, against an expected tenth of a second or so, because the model didn't fit in GPU memory and spilled into system RAM. At that speed, Qwen's 63,000 RQ1 passes alone would have taken about five days. We moved the runs to a 12-gigabyte laptop GPU, and LLaVA, the seven-billion-parameter model, to Kaggle's free T4 GPUs, split across two cards. A second problem appeared mid-run: one numerical overflow in half precision switched Qwen to full precision for the rest of the run, which slowed every pass to 1.7 seconds. Now we rescore only the failing question in full precision, and a run stops cleanly if memory runs low. Status: resolved. Qwen runs at 0.12 to 0.14 seconds per pass, all RQ1 and RQ2 runs are finished, and the 40 questions scored in full precision are labelled.

## Slide 5 · Vignesh (5:35-6:35)

Here's what's next. From October 28 to November 8, we add the remaining benchmarks, AMBER, HallusionBench, CHAIR, MME and VQAv2, with baselines for all three models, and we train our first hallucination detector on internal signals like attention to the image and the reliance scores you just saw. Our success criterion is an AUROC of at least 0.80 on held-out images, against the roughly 0.65 we expect from model confidence alone. Through November 21, we reproduce two published decoding fixes, VCD and PAI, on LLaVA within one point of their POPE results, and then test a version of PAI that boosts image attention only at selected layers, against a simple yes-or-no rebalancing control. Experiments freeze on November 21, and the final report is due December 10. Thanks for watching.

## Recording tips

- Record each slide as its own take and join them, so a stumble costs one slide, not the whole video.
- Read numbers slowly, and leave a one-second pause when the slide changes.
- Keep the slide on screen while you speak; the script follows the slide order.
