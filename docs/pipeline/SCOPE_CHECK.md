# Phase 3 scope check (R4.7): inputs for the user

**Outcome (2026-11-15):** the user replied "Do the next steps" to the recommendations below, and the lead recorded them as adopted:
1. R4.1/R4.2 are judged on absolute values, which is the SPEC criterion (within about 1 point of published).
2. The official-script settings are accepted; no reruns.
3. A1 (P3-8/R17) is deferred.
4. Layer-targeted PAI (R4.4) is dropped under R4.7.

The decision is written to HANDOFF.md. Pushing to GitHub still needs an explicit "push".

Drafted by the lead on 2026-11-15, after all Phase 3 runs (R11-R16) finished; only R17/P3-8 (optional) is open.
Every number below is in docs/pipeline/RESULTS.md. Source tables are `results/llava/rq4/rq4_repro.md` and `results/bench_baselines/bench_baselines.md`.

## Requirement status
| ID | Status | Evidence |
|---|---|---|
| H2, H3 | met | loaders + frozen manifests (P3-1); all 18 model x benchmark cells complete (R12-R14) |
| R3.1-R3.4 | met as in PR #2, fits stabilised | P3-7; still partial: no attention/logit-lens features, no AMBER test |
| R4.1 (VCD) | depends on criterion (decision 1) | absolute: 4 of 6 split x metric cells within 1 pt; gain over greedy: 0 of 6 |
| R4.2 (PAI) | depends on criterion (decision 1) | absolute: 3 of 4 cells within 1 pt; PAI changes 0 of 1,500 greedy answers |
| R4.3 | met | matched rebalancing control for every method (rq4_repro, section paired) |
| A1 | open, optional | decision 3 |
| R4.7 | open | this page; the decision goes into HANDOFF.md |

## Decision 1: what counts as "reproduced" for R4.1 / R4.2
POPE, llava, our run alone (3,000 questions per split), accuracy / F1 in points:

| | random | popular | adversarial |
|---|---|---|---|
| VCD ours | 87.30 / 86.40 | 85.97 / 85.26 | 83.30 / 82.94 |
| VCD published (Table 1) | 87.73 / 87.16 | 85.38 / 85.06 | 80.88 / 81.33 |
| VCD minus our greedy, accuracy (paired, n=500 per split) | -0.20 | -0.80 | -2.40 [-4.80, -0.20] |
| VCD minus matched yes-ratio control, accuracy | -0.80 | -0.80 | -2.80 [-5.00, -0.60] |

- PAI (mean of splits): ours 86.99 / 86.03, against Table 2 85.82 / 85.97 and Table S3 86.13 / 86.42. Paired with greedy, it changes none of the 1,500 answers (McNemar b = c = 0), so its gain is 0.
- The published VCD gains (+4.44 / +3.50 / +1.92 accuracy) are measured against sampled decoding. Our baseline is greedy, which is much stronger.
- **Option A, absolute.** VCD passes random and popular. Adversarial fails because our score is 2.4 above the paper's. PAI passes 3 of 4 cells; Table 2 accuracy is +1.17.
- **Option B, gain.** Both methods fail.
- **Lead recommendation: A.** The implementations land on the published numbers, so they work. Report the missing gain over greedy as a finding: under greedy decoding with a matched control, neither method reduces hallucination on POPE.

## Decision 2: paper settings or official-script settings
- We ran the settings from the official scripts:
  - VCD: alpha 1, beta 0.2, noise step 500.
  - PAI: alpha 0.2, from the README command.
- The papers state VCD beta 0.1 with T 999, and PAI alpha 0.5. All protocol differences are listed in external/README.md, "Protocol differences" item 5.
- Rerunning with the paper settings costs about 5 h of Kaggle GPU per method.
- **Lead recommendation:** accept the script settings and state the difference in the report.

## Decision 3: A1 API reference (P3-8 / R17, optional)
- api_500, with and without the image, on GPT-4o-mini or Gemini 2.5 Flash; under $50. It needs your API key.
- **Lead recommendation:** skip unless the report needs a large-model reference point.

## R4.7: layer-targeted PAI
- SPEC R4.7 says to drop layer-targeted PAI if R4.1 fails at the scope check.
- At the published setting, PAI moves p_yes but flips none of the 1,500 paired greedy answers. A layer-targeted variant has little room to show an effect.
- **Lead recommendation:** drop it, and spend the time on the final report (due Dec 10).

## Benchmark baselines: points for the report
- **Hallucination benchmarks:** qwen scores best on HallusionBench and AMBER yes/no, and has the lowest CHAIR. Its CHAIR recall is also the lowest (46.1, against 57.6 internvl and 66.6 llava), so it names fewer objects overall. internvl is best on MME perception (1628.7). llava is lowest on every yes/no benchmark.
- **AMBER descriptions are length-confounded.** Descriptions run until the model stops, and mean length differs a lot: llava 89.6 tokens, qwen 151.1, internvl 618.2. internvl's Hal 73.7 and Cover 75.1 reflect length as much as grounding. CHAIR-500 is capped at 64 tokens, so it compares the models at equal length.
- **AMBER relation questions are the weakest category for every model.** Relation accuracy: qwen 79.5%, internvl 76.1%, llava 57.7%. llava's attribute accuracy is 80.4% and its existence accuracy 89.7%.

## Also open
- Push the local commits (main is ahead of origin).
- Ask Vignesh whether he has VCD/PAI notes.
