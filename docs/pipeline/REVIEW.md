# REVIEW: independent review of the final draft (task B2)

Reviewed: `reports/final/report.md` (identical to `reports/final/sections/*.md`; checked line by line, ignoring line endings) and `reports/final/slides.md`, at the state of 2026-11-23.
Refs used: SPEC I1, I5, R2.5, D2, D3; `docs/pipeline/RESULTS.md`; `results/`; `figures/`.

**How the claims were checked.**
- The number checker, run read-only (`.venv/Scripts/python scripts/check_report_numbers.py --src reports/final/report.md reports/final/slides.md`), reports 4495 numeric tokens and 0 unmatched. The findings below are therefore about context: the wrong row, the wrong reading, a missing caveat, or a claim that the registry contradicts.
- Every number quoted below comes from the RESULTS.md line given, or from the `results/` file named. Values that are not yet in RESULTS.md are marked **(not registered)**. They have to be registered before the report can use them (D3).
- I opened 12 of the 13 report figures. Figure 6 was not opened.

Locations are given as `report.md:LINE` (the section file named in brackets) and `slides.md:LINE`.

## Summary

| severity | count | items |
|---|---|---|
| must-fix | 4 | 1-4 |
| should-fix | 19 | 5-23 |
| nit (incl. 7 cut candidates for the page limit) | 27 | 24-50 |
| **total** | **50** | |

## Lead decisions (2026-11-23)

B3 applies every item marked accept (sections and slides); B6 applies the figure items. Each applied item gets a "resolved in <file>" note under it.

- **1-13, 15-20, 22, 23: accept** as written, with these notes:
  - 4: the caption lengths are now registered: RESULTS.md 3440 (qwen VCD AMBER mean 245.121), 3441 (qwen PAI AMBER 147.421), 3442-3443 (qwen CHAIR-500 VCD 64, PAI 63.978), 3444-3445 (llava CHAIR-500 VCD 63.912, PAI 63.906); greedy at 3036, 3037, 3041. Lead RQ4's caption claim with CHAIR-500 and mark the VCD AMBER Hal/Cover change as length-confounded.
  - 7: state in 3.8 that pooled McNemar p-values ignore the item_key clustering and that the cluster bootstrap CIs govern; do not cite a pooled McNemar p as evidence where the cluster CI includes zero.
  - 11: the internvl feature-shift summary is now registered at RESULTS.md 3446 (lens_bin3 below the training range on 0.459764 of AMBER items, lens_bin2 0.115152, lens_bin4 0.0960186, attn_bin2 0.069359; yes_no_mass 0.285875).
  - 13: say the FP-vs-all gain comes from knowing the answer direction; at equal answer direction the detector equals confidence. No new run.
  - 15(c): check SPEC R1.2/R1.3 for a pre-specified primary metric and state what is true. If none was pre-specified, say the matched analysis was added after the midterm (Oct 27-28) and why no_image KL is highlighted, pointing to Tables 5-7 for all cells.
- **14: accept, softened** (no external sources are fetched in this phase):
  - (a) replace "we add that" with "consistent with Yin et al. (2025)", and claim no new point about their paper beyond what the draft already cites;
  - (b) say VCD's paper also reports a greedy variant in its sampling ablation (Table 7; `external/README.md:212`) that we did not compare, with no number;
  - (c) as written.
- **21, 31, 32: accept via B6** (make_figures.py):
  - Figures 11 and 13 will plot percent / points (MME in points), matching Tables 15 and 25-27;
  - Figure 10 gets non-overlapping axis labels;
  - Figure 8 marks the three-family overlap.
  
  B3 writes the captions and slide text for those units.
- **24-30, 33-40, 43: accept.**
- **41: accept partly.** Add the VLMEvalKit citation and the [LMMS] initials only if `external/` records them; otherwise leave as is.
- **42: accept.** B3 writes every section file with LF line endings.
- **44-49 (cuts): deferred** to B5, which waits for the page limit.
- **50: deferred** to the final version (the status note stays while the owners revise).

Integrity checks that passed:
- D3: 0 unmatched numbers.
- R2.5 is stated in Section 5 (`report.md:437`), Section 5.6, Section 9 and Section 10, and on the RQ2 slide.
- I5: null results are kept in every RQ section. Items 8 and 9 below are the exceptions.
- Tables 5-7 match the matched-contrast rows (RESULTS 2790-2843) cell by cell.
- The RQ2 bands, relative depths and overlap arithmetic (Tables 13-14, Section 5.4) match the band and band-rule rows (RESULTS 1231-1232, 1813-1814, 2268-2269) and the cross-family row (2787).
- The Table 12 composition matches the `pope_rq2_300 composition` rows.
- The attention peaks and the largest FP vs TP attention differences in Section 5.6 match the attention rows.
- The RQ4 Table 25 pooled cells match RESULTS 3310, 3318, 3344, 3352, 3369 and 3383.

---

## Must-fix

**1. [must-fix] The RQ4 numbers in the abstract do not match the body or the slides (units and precision).**
- Location: `report.md:18` (00_front.md, abstract RQ4).
- Problem: the abstract quotes fractions, while Section 8, Section 10 and the slides quote points for the same quantities:

  | quantity | abstract | body / slides |
  |---|---|---|
  | VCD minus greedy, POPE pooled | -0.0085, -0.0142 | -0.85, -1.42 |
  | VCD minus control | -0.0114, -0.0181 | -1.14, -1.81 |
  | VQAv2 | -0.036, -0.061 | -3.63, -6.09 (also less precise in the abstract) |
  | PAI, POPE pooled | 0, 0.0004 | +0.00, +0.04 |
  | CHAIR_s | levels 0.16 / 0.176 / 0.116 | 11.60 greedy, +4.40, +6.00 |

  The abstract also has no CIs and no n for any RQ4 comparison. Without a CI, the llava PAI value (0.0004) reads like an effect, although it is null.
- Fix: restate the abstract RQ4 sentence in points with the paired CIs and n, copied from Table 25, Table 26 and Table 27. Example: "-0.85 points [-1.32, -0.30] (qwen) and -1.42 [-2.13, -0.73] (llava), n = 8500".
- Evidence: RESULTS 3310 (qwen VCD diff -0.00847059 [-0.0132436, -0.00304993]), 3344, 3369, 3383, 3318, 3352, 3336, 3364, 3334, 3335.
- **Resolved (B3)** in `reports/final/sections/00_front.md` (abstract RQ4 in points with paired CIs and n, copied from Tables 28, 29 and 31).

**2. [must-fix] "On HallusionBench, MME and VQAv2, the model CIs overlap, so these baselines do not rank the models" is false for HallusionBench and partly false for MME.**
- Location: `report.md:610` (06_benchmarks.md, 6.3, first bullet) and `slides.md:134` ("MME, HallusionBench and VQAv2 CIs overlap: no ranking").
- Problem:
  - llava's HallusionBench CIs do not overlap those of internvl or qwen on any of the three metrics:
    - all-question: 0.495128 [0.468687, 0.52112] vs internvl 0.577502 [0.540073, 0.61368];
    - pair: 0.123077 [0.0929152, 0.160468] vs internvl 0.21978 [0.176599, 0.264234];
    - figure: 0.199422 [0.160436, 0.24189] vs internvl 0.320809 [0.267418, 0.371014].
  - On MME, llava's upper bound 1569.65 lies below internvl's lower bound 1569.82.
  - The draft's own Section 6.1 (`report.md:574`) and Figure 11 show llava lowest on HallusionBench.
- Fix: "On VQAv2 the CIs overlap. On MME only llava vs internvl is separated, barely. On HallusionBench llava is separated from both other models on all three metrics, while qwen and internvl overlap." Correct the slide bullet the same way.
- Evidence: RESULTS 2995-2997, 3009-3011, 3023-3025 (HallusionBench); 2994, 3008, 3022 (MME); `figures/bench_baselines.png`.
- **Resolved (B3)** in `reports/final/sections/06_benchmarks.md` (6.1 HallusionBench and MME bullets, 6.3 first bullet) and `reports/final/slides.md` (benchmark slide).

**3. [must-fix] The PAI "reproduction" cannot show that PAI is implemented correctly, because PAI barely changes greedy answers and our greedy baseline already scores near the published PAI numbers.**
- Location:
  - `report.md:732` ("so the results below are not implementation failures");
  - `report.md:760` ("The implementations land on the published numbers");
  - `report.md:917` ("A method can be implemented correctly and still not help");
  - `report.md:970`;
  - `slides.md:172`.
- Problem:
  - Our llava PAI accuracy is 86.9889 and our llava greedy accuracy on the same 9000 questions is 86.9444.
  - PAI changes 0 answers on the Phase 3 subset (b 0, c 0) and 10/7 answers on the 8500 questions.
  - Greedy alone would therefore pass the same tolerance against Table S3 accuracy (86.13) and against both F1 values. The pass measures our greedy baseline, not the PAI boost; Section 8.7 explains why the boost never reaches the answer token.
  - For VCD the reproduction is more informative, because VCD does change answers (b 183, c 304), but see item 8.
- Fix:
  - Drop "not implementation failures" for PAI.
  - Say that PAI's absolute numbers match because greedy already does, so the reproduction tests the harness, not the PAI boost.
  - Keep the VCD part with item 8's qualification.
  - In 9.1, restrict "implemented correctly" to VCD, or remove it.
- Evidence: RESULTS 2986-2989 (PAI ours 86.9889 / F1 86.0334; published 85.82 and 86.13; published greedy baseline 84.76); 3439 (llava greedy accuracy 86.9444, n 9000); 3433 (greedy mean-of-splits F1 vs 85.9); 2955 (Phase 3 b 0 c 0); 3352 (b 10 c 7); 3344 (VCD b 183 c 304).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (Answer to RQ4; 8.1 split into a VCD paragraph and "PAI's match says little about PAI"), `reports/final/sections/09_discussion_limitations.md` (9.1, "implemented correctly" now limited to VCD), `reports/final/sections/10_conclusion.md` (RQ4) and `reports/final/slides.md` (RQ4 slide).

**4. [must-fix] The qwen VCD increase in AMBER Hal is confounded by caption length, which is the confound the draft itself identifies in Section 6.2.**
- Location:
  - `report.md:732` (RQ4 answer: "AMBER Hal +13.55");
  - `report.md:845` (8.4 captions);
  - `report.md:889` (8.8);
  - `report.md:972` (Conclusion recommends reporting caption length next to caption hallucination, but RQ4 does not);
  - `slides.md:186`.
- Problem:
  - Section 6.2 argues that Hal and Cover grow with the number of objects named and reads AMBER generative "only within a model (method vs greedy)". That within-model reading assumes the methods do not change length.
  - qwen VCD descriptions average 245.12 new tokens against 151.12 for greedy and 147.42 for PAI (not registered).
  - VCD also raises Cover (+0.033756 [0.0239711, 0.0437184]), which is the signature of longer descriptions.
  - CHAIR-500 is not affected: VCD 64.0 and PAI 63.978 mean new tokens. The qwen CHAIR-500 increases (CHAIR_s +4.40, +6.00) are therefore the clean evidence.
  - PAI's AMBER Hal increase is not explained by length (147.42 vs 151.12).
- Fix:
  - Register the per-method AMBER and CHAIR-500 caption lengths from the existing `scores.json` files. This needs no new run.
  - Report length next to Hal in Table 26.
  - State that the VCD AMBER Hal and Cover changes are confounded by length.
  - Lead RQ4's caption claim with CHAIR-500.
- Evidence: `results/qwen/bench/amber_gen/scores.json`, `amber_gen_vcd/scores.json` and `amber_gen_pai/scores.json` (`latency.mean_new_tokens`); `results/qwen/bench/chair_500_vcd/scores.json` and `chair_500_pai/scores.json` (all not registered except greedy: RESULTS 3036, 151.123); RESULTS 3332 (Cover diff).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (new Table 30 with the per-method lengths from RESULTS 3036, 3037, 3041 and 3440-3445, next to Table 29; 8.4 leads with CHAIR-500 and marks VCD's AMBER Hal and Cover changes as length-confounded; Answer, 8.6, 8.8, 8.9, Figure 13 caption), `reports/final/sections/00_front.md`, `reports/final/sections/06_benchmarks.md` (6.2), `reports/final/sections/09_discussion_limitations.md`, `reports/final/sections/10_conclusion.md` and `reports/final/slides.md`.

## Should-fix

**5. [should-fix] The 10-bin sensitivity check is misdescribed for internvl: its matched differences grow, they do not "shrink further".**
- Location: `report.md:319` ("the matched `no_image` differences shrink further but keep their signs"), `report.md:913` and `slides.md:205` ("finer matching shrinks it further"), and `slides.md:79` ("shrinks further but keeps its sign").
- Problem:
  - internvl no_image KL: -0.0336469 (5 bins, share 0.203) becomes -0.0362082 (10 bins, share 0.219).
  - internvl no_image gap shift: 0.170355 [-0.0781741, 0.457498] becomes 0.221533 [0.00133151, 0.455727]. It grows and its CI moves off zero.
  - The statement holds for qwen and llava only.
- Fix: "With 10 bins, the qwen and llava differences shrink but keep their signs. internvl's do not shrink (KL -0.036, null; gap shift 0.22, lower bound just above zero)." Apply the same correction in 9.1 and in the slide notes.
- Evidence: RESULTS 2824-2825 vs 2869-2870; 2866, 2872.
- **Resolved (B3)** in `reports/final/sections/04_rq1.md` (4.3 sensitivity paragraph), `reports/final/sections/09_discussion_limitations.md` (9.1) and `reports/final/slides.md` (matched-RQ1 and summary notes).

**6. [should-fix] "A constant shift of greedy's gap to the same yes ratio *improves* on greedy" is stated for both models, but the llava CI includes zero.**
- Location: `report.md:807` (08_rq4.md, 8.3).
- Problem: llava control minus greedy is 0.00388235 [-0.000593781, 0.00903926]. Only qwen is supported: 0.00294118 [0.000117706, 0.00582007].
- Fix: "improves on greedy for qwen (...) and is null for llava (...)".
- Evidence: RESULTS 3311, 3345.
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.3: improves for qwen, null for llava).

**7. [should-fix] The pooled-scope McNemar p-values treat the 8500 questions as independent, but pooled questions are clustered by item_key (Section 3.8).**
- Location: Table 25 pooled rows (`report.md:789`, `793`, `797`, `801`); `report.md:811` ("p = 0.00195"); `report.md:139`.
- Problem:
  - The exact McNemar test on pooled scopes ignores the clustering that Section 3.8 says makes pooled questions dependent. Its p-values are anti-conservative.
  - The cluster bootstrap and McNemar visibly disagree:
    - llava control vs greedy: McNemar b 118 c 85, p 0.0244668, while the cluster CI includes zero;
    - qwen PAI control vs greedy: McNemar b 2 c 12, p 0.0129395, CI [-0.00279755, 0.000117037].
- Fix: say in 3.8 that pooled McNemar p-values ignore item_key clustering and that the cluster CIs govern. Alternatively, report McNemar per split only.
- Evidence: RESULTS 3345, 3319.
- **Resolved (B3)** in `reports/final/sections/03_setup.md` (3.8) and `reports/final/sections/08_rq4.md` (Table 28 caption; the pooled PAI-control p-value is no longer cited in 8.3).

**8. [should-fix] (I5) The VCD reproduction misses precision and recall by more than 1 point in every split. Table 23 omits this, and "every miss … is in the direction of a better score" is false for recall.**
- Location: `report.md:740-749` (Table 23), `report.md:760`, `slides.md:172`.
- Problem:
  - The registry marks all six `vcd` precision and recall cells "absolute fail":
    - precision gaps 1.58538, 2.83682 and 5.30992;
    - recall gaps -2.61333, -2.08 and -2.09.
  - The report says only "higher precision and lower recall … consistent with saying 'yes' less often". The recall misses are worse than published, not better.
- Fix: add precision and recall rows to Table 23 (or one sentence with the gaps). Restrict "every miss is toward a better score" to accuracy and F1.
- Evidence: RESULTS 2963-2964, 2967-2968, 2971-2972 (and the `vcd_sample` rows 2975-2984).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (Table 26 gains precision and recall rows for `vcd` and `vcd_sample`; "toward a better score" limited to accuracy and F1), `reports/final/sections/09_discussion_limitations.md` (9.1) and `reports/final/slides.md`.

**9. [should-fix] (I5) The cross-GPU regression check against the smoke-test CSV is recorded as failed (`pass=False`), and the report does not say so.**
- Location: `report.md:143` (03_setup.md, 3.9).
- Problem: the report gives "maximum p(yes) difference 0.0036 (35/40 within 1e-3) … answers still agree on 40/40" without saying that this fails the check's tolerance.
- Fix: add "this fails the check's 1e-3 tolerance (recorded pass=False); the same-machine check passes".
- Evidence: RESULTS 13 (`pass=False`), 14 (same machine, pass=True).
- **Resolved (B3)** in `reports/final/sections/03_setup.md` (3.9).

**10. [should-fix] "On POPE, the test features stay inside the training range (Table 22, last column)" is contradicted by Table 22 itself.**
- Location: `report.md:719` (07_rq3.md, 7.4).
- Problem:
  - internvl yes_no_mass is below the training range on 0.00806452 of POPE test rows.
  - Other features are also out of range on the POPE test split. For example, internvl attn_bin2 is below on 0.0120968 and above on 0.0201613, and llava attn_bin2 is below on 0.0282258 (not registered).
- Fix: "On POPE, at most about 1% of test rows fall outside the training range for yes_no_mass (internvl 0.0081), and clipping leaves the POPE results essentially unchanged."
- Evidence: RESULTS 3162; `results/internvl/rq3/detector_final_shift_pope_analysis_1500.csv` and `results/llava/rq3/detector_final_shift_pope_analysis_1500.csv` (columns `pope_h3a_test_frac_below_min` and `pope_h3a_test_frac_above_max`).
- **Resolved (B3)** in `reports/final/sections/07_rq3.md` (7.4: yes_no_mass shares from Table 25 and internvl attn_bin2 from RESULTS 3446; the unregistered llava attn_bin2 share is not quoted).

**11. [should-fix] "The cause is one answer-pass feature, yes_no_mass" holds for `cheap` but not for `onepass`.**
- Location: `report.md:709` (7.4) and the abstract RQ3 (`report.md:16`).
- Problem:
  - Among the seven cheap features, only yes_no_mass is far out of range on AMBER (below on 0.285875).
  - `onepass` also collapses (0.532), and its logit-lens bins shift too: lens_bin3 is below the range on 0.459764 of AMBER items, lens_bin2 on 0.115152 and lens_bin4 on 0.0960186 (not registered).
  - Clipping clips every feature, so the clipping result does not isolate yes_no_mass for `onepass`.
- Fix: limit the single-feature diagnosis to `cheap`, and add that `onepass` also has shifted logit-lens bins. Register the lens_bin rows if they are quoted.
- Evidence: RESULTS 3162; `results/internvl/rq3/detector_final_shift_pope_analysis_1500.csv` (label `fp`, population `all`, column `amber_disc_frac_below_min`).
- **Resolved (B3)** in `reports/final/sections/07_rq3.md` (Answer, 7.4, 7.5; onepass lens_bin and attn_bin2 shares from RESULTS 3446), `reports/final/sections/00_front.md` (RQ3) and `reports/final/slides.md` (RQ3 AMBER slide).

**12. [should-fix] Several model rankings break the draft's own rule, "we name a ranking only where the CIs do not overlap" (`report.md:572`).**
- Location: `report.md:575-576` (6.1), `report.md:602` and `604` (6.2), `slides.md:133`.
- Problem:
  - CHAIR_s: qwen 0.116 [0.09, 0.14605] and internvl 0.158 [0.126, 0.19] overlap. CHAIR_i (Table 15: 4.6 [3.5, 5.8] vs 5.3 [4.2, 6.4]) also overlaps. Yet the text ranks qwen < internvl < llava, and the slide lists the three as a ranking.
  - AMBER Hal: "llava … has the lowest AMBER Hal", but llava [0.344622, 0.405378] overlaps qwen [0.395418, 0.460159].
  - MME: "llava is lowest", but llava overlaps qwen.
- Fix: rank only the separated pairs. On CHAIR-500, llava is highest. On AMBER Hal, internvl is highest. On MME, llava is below internvl. Phrase the "ranking changes" point as llava vs internvl, which flips clearly.
- Evidence: RESULTS 3018, 3032, 3004 (CHAIR_s); 3002, 3016, 3030 (Hal); 2994, 3008, 3022 (MME); `results/bench_baselines/bench_baselines.csv` (CHAIR_i).
- **Resolved (B3)** in `reports/final/sections/06_benchmarks.md` (6.1 and 6.2 rank only separated pairs; llava vs internvl flip), `reports/final/sections/09_discussion_limitations.md` (9.1) and `reports/final/slides.md` (benchmark slide).

**13. [should-fix] The RQ3 headline gain over `confidence` on FP vs all is largely a property of the baseline, and the abstract, conclusion and slide title overstate it.**
- Location: `report.md:16` (abstract), `report.md:616`, `report.md:969`, `slides.md:141` (title "a one-pass detector beats confidence, and nothing beats it").
- Problem:
  - An FP is by definition a "yes" answer, and `confidence` (top-1 probability) does not know the answer direction. Any feature set that includes the predicted answer or p(yes) gains on FP vs all by construction.
  - Section 7.3 (`report.md:685`) says exactly this, and among "yes" answers the gain is -0.0002 [-0.0028, +0.0027].
  - The abstract and conclusion still present it as better hallucination detection.
- Fix: state in the abstract and on the slide that the gain comes from knowing the answer direction, and that at equal answer direction the detector equals confidence. Retitle the slide, for example "A one-pass detector finds FP by finding unsure 'yes' answers". Optionally note that a direction-aware confidence baseline was not run; results are frozen, so a rerun needs the user's go.
- Evidence: RESULTS 3078-3079 (qwen confidence 0.849085 vs cheap 0.948336); the FP vs TP rows of the same block (cheap minus confidence -0.0002).
- **Resolved (B3)** in `reports/final/sections/00_front.md`, `reports/final/sections/07_rq3.md` (Answer; a direction-aware confidence baseline is noted as not run), `reports/final/sections/09_discussion_limitations.md`, `reports/final/sections/10_conclusion.md` and `reports/final/slides.md` (RQ3 title, bullet and notes).

**14. [should-fix] RQ4 vs sampled-decoding papers: novelty, the VCD greedy ablation, and a cross-protocol comparison.**
- Location: `report.md:762`, `report.md:915` ("We therefore support the conclusion of Yin et al. (2025) … and add that the published VCD gains were measured against sampled decoding, a much weaker baseline than greedy"), `slides.md:179`, `slides.md:205`.
- Problem:
  - (a) Yin et al. (2025) already attribute contrastive-decoding gains to output-distribution shifts and to the plausibility constraint, which turns sampling into near-greedy decoding. "Add that" may claim as new a point they make. Check their paper and cite it for this point.
  - (b) `external/README.md:212` records that VCD's Table 7 (sampling-strategy ablation, POPE random) includes a greedy variant, which was not recorded. "VCD's published gains are measured against sampled decoding" needs this qualification, and the Table 7 greedy number is the more apt published comparison.
  - (c) "Much weaker baseline" compares our logit-scored greedy (our prompt, our question set) with VCD's sampled "Regular" (their prompt, text parsing, 5-run mean). The draft says "different question selection" but not the protocol difference.
- Fix:
  - Attribute the sampled-baseline point to Yin et al. if they make it.
  - Record VCD Table 7 greedy in `external/published_pope.csv` and register it, or say it exists and was not compared.
  - Replace "much weaker" with "a different and, under our protocol, weaker-scoring baseline".
- Evidence: RESULTS 2962, 2966, 2970 (published baseline 83.29, 81.88 and 78.96); 3266-3268 (our llava greedy per split); `external/README.md:212`, `:216`, `:224`.
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.1: VCD Table 7 greedy variant named, not compared; protocol difference stated; "higher-scoring under our protocol"), `reports/final/sections/09_discussion_limitations.md` (9.1: "consistent with Yin et al. (2025)", no new claim about their paper) and `reports/final/slides.md` (RQ4 and summary notes).

**15. [should-fix] RQ1 interpretation: matching on the starting margin may adjust away part of the effect, and the llava residual rests on one cell.**
- Location: `report.md:12` and `147` ("Most of the raw RQ1 effect is therefore a confidence effect"), `report.md:913` ("less like an answer that ignored the image and more like an answer that the model was unsure of"), `report.md:972`, `slides.md:76`, `slides.md:198`.
- Problem:
  - (a) The starting yes-no margin is not clearly a pre-treatment confounder. Weak visual evidence can be the cause of a low margin, which makes the margin a mediator. Matching then answers "given equal confidence, do FP rely less on the image?" It does not show that hallucinations are "not" image-neglect. The "unsure vs ignored the image" contrast in 9.1 is a false dichotomy under this reading.
  - (b) For llava, the only matched cell that supports a reliance deficit is no_image KL (-0.0660504 [-0.123858, -0.021961]). The other llava matched cell that excludes zero, shuffle4 gap shift -0.899883, points the other way (FP move more). Its CI is "slightly narrow" by construction (3.8).
  - (c) The draft does not say why no_image KL is the headline cell among 18 condition × metric cells.
- Fix:
  - Add one sentence in 4.3 and 9.1 that the margin may partly mediate low reliance, so the matched contrast is a conditional, not a decomposition.
  - Replace "small deficit … in two of the three models" with "in qwen across most removal and replacement cells, in llava in one cell (no_image KL)".
  - State whether no_image KL was named as the headline cell before matching.
- Evidence: RESULTS 2842 and the llava block of the matched rows (2826-2843); 2806.
- **Resolved (B3)** in `reports/final/sections/00_front.md`, `reports/final/sections/04_rq1.md` (Answer; new 4.3 paragraphs on the conditional reading and on the highlighted cell: SPEC R1.2/R1.3 pre-specify no primary metric or condition, the matched analysis was added on Oct 27-28), `reports/final/sections/09_discussion_limitations.md`, `reports/final/sections/10_conclusion.md` and `reports/final/slides.md`.

**16. [should-fix] The mechanism given for the margin confound does not fit the KL metric.**
- Location: `report.md:127` (3.6: "near 0.5 it flips after a smaller push, but its yes/no distribution also has less room to move"), `slides.md:65`.
- Problem:
  - For a two-way softmax, the KL caused by a given logit shift is largest near p = 0.5: to second order it is p(1-p)Δ²/2. So "less room to move" predicts larger, not smaller, KL for low-margin answers.
  - The registered gap shifts show what actually happens. Under no_image, TP gaps move -3.85 logits against -0.41 for FP (qwen). The counterfactual pulls every answer toward a common output, the text-only prior, so answers that start far from that output move further.
- Fix: explain the confound as the distance to the counterfactual output, not as room to move.
- Evidence: RESULTS 37-38 (qwen no_image FP vs TP: KL FP 0.0767585990112245 vs TP 0.4099956870103659; gap shift FP -0.413110763148259 vs TP -3.851847299452316); Bernoulli KL algebra.
- **Resolved (B3)** in `reports/final/sections/03_setup.md` (3.6) and `reports/final/slides.md` (raw-RQ1 notes).

**17. [should-fix] RQ2: the FP vs TP size difference is partly mechanical. The issue is not only "FP lie nearer 0.5": log p(gt) responds more strongly for any incorrect answer.**
- Location: `report.md:524` ("what sets FP apart is the size of the shift"), `report.md:526` (margin caveat), `slides.md:118`.
- Problem:
  - The draft's own metric is Δ log p(gt) on the two-way softmax. Its sensitivity to a gap shift is 1 − p(gt): at least 0.5 for every incorrect answer (FP have p(gt) < 0.5) and near 0 for confident correct ones.
  - FP drops are therefore larger than TP and TN drops for the same logit movement, whatever their margin. Matching on margin alone would not remove this.
  - The draft's 5.7 already proposes a yes-no logit-difference metric.
- Fix: rewrite the caveat as follows. log p(gt) responds with slope 1 − p(gt), which is large for every wrong answer. The FP vs TP size difference is therefore partly built into the metric, and the sign pattern is the robust part. Soften "what sets FP apart is the size of the shift".
- Evidence: RESULTS 1284-1285 (qwen layer 8: FP 0.0879415101981658 vs TN 0.0101033441204948); Table 14; log-softmax derivative.
- **Resolved (B3)** in `reports/final/sections/05_rq2.md` (Answer, 5.5 margin caveat rewritten around the slope 1 - p(gt), 5.7), `reports/final/sections/00_front.md` (RQ2) and `reports/final/slides.md` (RQ2 FP slide).

**18. [should-fix] Slide wording overclaims beyond the report.**
- Location: `slides.md:56`, `slides.md:79`, `slides.md:141`.
- Problem:
  - Title "RQ1 raw: hallucinated 'yes' answers barely depend on the image" states the raw midterm reading as fact, on the slide just before the slide that refutes most of it.
  - Notes at `slides.md:79`: "Where a matched difference excludes zero, the direction never reverses: FP answers still move less than TP answers". This is false outside removal and replacement: the matched shuffle4 KL (0.138644 qwen, 0.550327 internvl) and the internvl blur_low KL (0.72908) are positive, meaning FP move more. The report limits the sentence to removal and replacement (`report.md:315`); the slide does not.
  - RQ3 title: see item 13.
- Fix:
  - "RQ1 raw: hallucinated 'yes' answers move less when the image is removed".
  - Limit the notes sentence to gray, blur_high, random_image and no_image.
- Evidence: RESULTS 2800 (qwen shuffle4 kl), 2818 (internvl shuffle4 kl), 2812 (internvl blur_low kl).
- **Resolved (B3)** in `reports/final/slides.md` (raw-RQ1 title; matched-RQ1 notes limited to gray, blur_high, random_image and no_image; RQ3 title per item 13).

**19. [should-fix] "The all-question band is driven by the 'no'-truth questions" (5.7) has a counter-example: llava band layer 15.**
- Location: `report.md:540` (5.7, third bullet); compare `report.md:524`, which lists only qwen 8/12/14/17/26 and llava 13/25/27/29/30.
- Problem: at llava layer 15 the TP drop is positive with a CI excluding zero (0.0025642669351601 [8.49932367954925e-06, 0.0061025526597448]), while FP (0.0038023075155795 [-0.0056091425991558, 0.012922517704746]) and TN (0.0004096177010413 [-0.0004549401549407, 0.0013939442123975]) are null. That band layer is driven by TP. It is also part of the qwen-llava overlap at 0.472-0.500.
- Fix: "mostly driven by the 'no'-truth questions (exception: llava layer 15, where masking lowers log p(gt) for TP)".
- Evidence: RESULTS 2361-2364.
- **Resolved (B3)** in `reports/final/sections/05_rq2.md` (5.5 and 5.7, llava layer 15 exception from RESULTS 2361-2364).

**20. [should-fix] Table references collide: "Table 2" and "Table S3" are PAI's tables, but readers will take "Table 2" as this report's Table 2 (H9).**
- Location: `report.md:751` (Table 24 caption and rows), `report.md:760` ("against both tables … Table 2 accuracy"), `report.md:762` ("accuracy 84.76, F1 85.51 in Table 2"), `report.md:996` ([IVL3] "The POPE value in Table 2 …").
- Fix: write "PAI Table 2" and "PAI Table S3" throughout Section 8.1 and Table 24. In [IVL3], write "the internvl value in our Table 2".
- Evidence: the text itself.
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` ("PAI Table 2" / "PAI Table S3" in 8.1 and Table 27) and `reports/final/sections/12_references.md` ([IVL3]).

**21. [should-fix] Units differ between the figures and the tables or text in Sections 6 and 8, and on the RQ4 slide.**
- Location: Figure 13 (`report.md:778`) and Figure 11 (`report.md:570`) vs Tables 15 and 25-27; `slides.md:168-176`.
- Problem: Figure 13 plots fractions (for example a VCD POPE point near -0.0085, and VQAv2 bounds ±0.01), while Section 8 and the RQ4 slide bullets use points (-0.85, bound 1 point). Figure 11 plots fractions while Table 15 uses percent. A reader comparing slide bullets with the slide figure sees numbers that differ by a factor of 100.
- Fix: change the FigureSpecs in `scripts/make_figures.py` to plot points or percent (D4: change the figure, not the file). Or say "fraction scale" in both captions and on the slide.
- Evidence: `figures/rq4_vs_greedy.png`, `figures/bench_baselines.png`.
- **Resolved (B3)** in `reports/final/sections/06_benchmarks.md` (Figure 11 caption) and `reports/final/sections/08_rq4.md` (Figure 13 caption) state percent / points (MME in points); `reports/final/slides.md` notes say the same for the benchmark and RQ4 slides. The figures themselves: B6.

**22. [should-fix] The abstract's H9 sentence omits the internvl caveat.**
- Location: `report.md:10`.
- Problem: "all three are within 3 points of every published accuracy and F1 value … on their largest evaluated sample". For internvl, the largest sample is the 1500-question subset, whose sampling effect Section 4.1 warns about. Its pooled F1 gap is -2.99, and two published values lie above its CI.
- Fix: add "(internvl on the 1500-question subset only; two published values lie above its CI)".
- Evidence: RESULTS 99-100 (internvl pooled F1 and accuracy vs OpenCompass); Table 2.
- **Resolved (B3)** in `reports/final/sections/00_front.md` (abstract H9 sentence).

**23. [should-fix] The fixed 0.5 yes-ratio control uses POPE's known class balance, and its gain is pooled-only.**
- Location: `report.md:809` ("no image information"), `report.md:915` ("any method that raises the yes rate can gain POPE accuracy without reading the image better"), `slides.md:179`.
- Problem:
  - The 0.5 target is POPE's label balance. The control uses no image, but it does use label-distribution knowledge, so it is not a deployable baseline on unbalanced data.
  - In the adversarial split it does not gain: qwen -0.005 [-0.0140083, 0.004675], internvl -0.014 [-0.032, 0.004], llava -0.004 [-0.03, 0.02].
- Fix: say "uses the known 50% yes share of POPE, no image information". Qualify "can gain" as pooled, not in the adversarial split.
- Evidence: RESULTS 2886 and 2889 (qwen adversarial and pooled), 2902 (internvl adversarial), 2918 (llava adversarial).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.3: known label balance, adversarial-split nulls from RESULTS 2886, 2902, 2918), `reports/final/sections/09_discussion_limitations.md` (9.1) and `reports/final/slides.md`.

## Nits

**24. [nit] Section 3 has three unnumbered tables**, while numbering starts at Table 1 in 4.1. Location: `report.md:57` (models), `report.md:81` (benchmarks), `report.md:105` (conditions). Fix: number them, or renumber all tables from Section 3. Evidence: the text.
- **Resolved (B3)** in `reports/final/sections/03_setup.md` (Tables 1-3). Every later table moved by +3 in all sections (old 1-26 are now 4-29, the new length table is 30, old 27 and 28 are now 31 and 32); table numbers elsewhere in this review are the old ones.

**25. [nit] The Table 4 caption says the CIs are "in Figure 2", but Figure 2 is `pope_analysis_1500` only**, so the qwen `pope_full_9000` CIs are not in it. Location: `report.md:221`, `219`. Fix: say "qwen full-set CIs in the registry", or add `figures/rq1_reliance_pope_full_9000.png`, which already exists and is unused. Evidence: `figures/rq1_reliance_pope_analysis_1500.png`.
- **Resolved (B3)** in `reports/final/sections/04_rq1.md` (Table 7 caption).

**26. [nit] Table 27's columns "VCD control" and "PAI control" mean control minus greedy, but the caption says "method minus greedy".** Location: `report.md:849-851`. Fix: name the columns "matched control (VCD) − greedy" and "matched control (PAI) − greedy". Evidence: −29.7 vs −39.5 implies a control − greedy value of +9.8 (RESULTS 3374).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (Table 31 column names and caption).

**27. [nit] "The four llava AMBER cells are missing in Tables 26 to 28" is imprecise.**
- Location: `report.md:889`.
- Problem: Table 26 has 4 method cells and 2 control cells marked "not run". Table 27 has no AMBER rows at all. Table 28 simply omits llava AMBER.
- Fix: "missing in Table 26 and Figure 13; Table 28 has no llava AMBER rows".
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.8).

**28. [nit] Cross-references.** `report.md:952` "(Section 5)" should be "(Section 5.7)". `report.md:31` "every reported number is traced to a script output (Section 3)": Section 3 does not describe the registry, so point to the front-matter note or to RESULTS.md.
- **Resolved (B3)** in `reports/final/sections/09_discussion_limitations.md` (Section 5.7) and `reports/final/sections/01_introduction.md` (points to the registry and the front-matter note).

**29. [nit] Table 15 does not say that AMBER F1 counts "no" as the positive class**, while POPE F1 uses "yes". Table 16 does say so. Location: `report.md:551`, `560`. Evidence: RESULTS 3042 ('F1 ("no" positive)'); `vlmhall/bench_metrics.py:196`.
- **Resolved (B3)** in `reports/final/sections/06_benchmarks.md` (Table 18 caption).

**30. [nit] Terminology varies.** The report says "margin-matched". The registry, file names and the Figure 3 title ("confidence-confound check") say "confidence-matched". The abstract says "confidence effect". Fix: use one term, and note the alias once in 3.6. Evidence: RESULTS 2806 claim text; `figures/rq1_confidence_matched.png`.
- **Resolved (B3)** in `reports/final/sections/03_setup.md` (3.6 alias note: confidence-matched / confidence-confound check); "margin effect" in `reports/final/sections/00_front.md`, `reports/final/sections/01_introduction.md`, `reports/final/sections/04_rq1.md` and `reports/final/slides.md`.

**31. [nit] Figure 10's left-column y-axis labels overlap between panels** (the long two-line label collides with the adjacent panel's label). Fix in the FigureSpec, for example with a shorter label or one shared label. Evidence: `figures/rq2_attention_fp_vs_tp.png`.
- **Resolved (B3)** in B6 (figure labels in scripts/make_figures.py); the Figure 10 caption needed no change.

**32. [nit] Figure 8 does not mark the three-family overlap** (0.406-0.417), the slice that Section 5.4 and the abstract emphasise. Its grey bar shows "≥ 2 families" only. Fix: add a "3 families" row or a hatch. Evidence: `figures/rq2_cross_family.png`.
- **Resolved (B3)** in `reports/final/sections/05_rq2.md` (Figure 8 caption names the three-family slice); the figure mark itself: B6.

**33. [nit] Two slide inaccuracies.**
- The slide title "POPE baselines match published numbers on the full set" (`slides.md:42`) is wrong for internvl, which has no full-set run, and the figure shows qwen only.
- The method-slide notes say weights "run in fp16" (`slides.md:38`), but internvl RQ2 ran in fp32.
- **Resolved (B3)** in `reports/final/slides.md` (POPE slide title and notes; method notes mention internvl's fp32 RQ2).

**34. [nit] Display precision is inconsistent.**
- Table 2 gap -0.0006 (`report.md:189`) sits among 2-decimal gaps.
- Table 23 -0.997 (`report.md:744`).
- 7.1 uses six decimals, "0.849085 and 0.948336" (`report.md:647`).
- Table 26 llava CHAIR_s "+5.20" and "-4.21" (`report.md:836`) round registry values 0.05205 and -0.04205 in opposite directions.
- Fix: one convention per table. Keep the extra digits only where they decide a pass, and say so.
- **Resolved (B3)** in `reports/final/sections/04_rq1.md` (Table 5 gap -0.00), `reports/final/sections/08_rq4.md` (Table 26 says why -0.997 keeps three decimals; llava CHAIR_s upper bound +5.21, rounded like -4.21), `reports/final/sections/07_rq3.md` (7.1) and `reports/final/slides.md`.

**35. [nit] Two point-estimate readings in 8.3.**
- "The losses are largest in llava's adversarial split" (`report.md:805`) compares point estimates whose CIs overlap.
- "The control's small downward shift … costs accuracy (-0.12 [-0.28, +0.01])" (`report.md:811`): that CI includes zero, and see item 7 for the McNemar p.
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.3: largest point estimate with overlapping CIs; control-minus-greedy called null).

**36. [nit] "Among AMBER 'yes' answers, the trained sets are at best equal to confidence"** (`report.md:707`) is true as trained only. internvl clipped `onepass` is above confidence (+0.016 [+0.012, +0.020], `report.md:719`). Fix: add "as trained".
- **Resolved (B3)** in `reports/final/sections/07_rq3.md` (7.4, "as trained").

**37. [nit] Two "yes rate" statements look contradictory.** 8.1 says our VCD is "consistent with saying 'yes' less often" (`report.md:760`, meaning less often than *published* VCD). 8.3 says "VCD also says 'yes' more often" (`report.md:732`, `807`, meaning more often than *greedy*). Fix: name the reference in 8.1.
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.1 "less often than published VCD"; Answer "more often than greedy").

**38. [nit] "The raw contrasts … overstate the reliance gap several-fold"** (`report.md:147`) holds for removal and replacement KL and gap shift. It does not hold for the shuffle4 KL shares (0.672 and 0.844) or for the qwen random_image flip share (1.037). Fix: add "under removal and replacement".
- **Resolved (B3)** in `reports/final/sections/04_rq1.md` (Answer to RQ1, "under removal and replacement").

**39. [nit] The percentile-bootstrap ECE CIs are biased upward.** For llava `full` (any error), the point estimate lies outside its own CI: 0.0406161 [0.0441228, 0.100004]. The report quotes only qwen's ECE, which is fine. If more ECE values are added, note the bias or drop the CIs. Evidence: RESULTS 3177.
- **Resolved (B3)** in `reports/final/sections/07_rq3.md` (7.2: note that ECE CIs are biased upward; still only qwen's ECE is quoted).

**40. [nit] The abstract omits RQ4's single positive result** (VCD on llava HallusionBench pairs, +3.96 [+1.68, +6.36] over greedy and +3.74 over the control). Section 8 and the conclusion include it. Add half a sentence for balance. Evidence: RESULTS 3358, 3390.
- **Resolved (B3)** in `reports/final/sections/00_front.md` (abstract RQ4, HallusionBench pair gain).

**41. [nit] References.**
- VLMEvalKit is named (`report.md:49`, `215`) but not cited (Duan et al., 2024).
- The [LMMS] entry lacks initials ("Zhang et al.", `report.md:994`).
- Both LLaVA-1.5 and PAI are "Liu … 2024". They are distinguishable by author list, but [L15] could be used in the running text too.
- **Resolved (B3)** in `reports/final/sections/03_setup.md` ([L15] used in the 3.1 running text). Not changed: `external/` records neither a VLMEvalKit citation nor the [LMMS] author initials, so both stay as they were.

**42. [nit] Line endings are mixed across section files.** 04_rq1, 08_rq4, 09_discussion_limitations and 10_conclusion are CRLF; the others are LF. This makes teammates' diffs noisy. Fix in the build or with `.gitattributes`; this is a lead decision, outside B2's scope. Evidence: `file reports/final/sections/*.md`.
- **Resolved (B3)** in every `reports/final/sections/*.md` and `reports/final/slides.md` (LF line endings; report.md is built with LF).

**43. [nit] State the effective token cap per method.**
- `method_settings.max_new_tokens` is 1024 in qwen `amber_gen_vcd/scores.json` and 512 in `amber_gen_pai/scores.json`, while Section 3.3 gives 2048 for AMBER.
- PAI's `max_new_tokens_seen` of 2048 suggests that 2048 was the effective cap. VCD's 941 cannot tell.
- Fix: state the cap used per method in 8.2 (not registered).
- **Resolved (B3)** in `reports/final/sections/08_rq4.md` (8.2: every method uses the benchmark cap; the 1024 / 512 method-setting caps are not used by vlmhall/bench.py).

### Cut candidates for the page limit (nits; numbers are report.md lines)

**44. [nit, cut] Each result is stated four times:** abstract, the "Answer to RQx" paragraph, 9.1 and 10.
- Example: the qwen no_image matched KL `-0.056 [-0.079, -0.035]` appears at lines 12, 147, 264, 908 and 967, and in the slides.
- Suggestion: keep the abstract and the per-section answers. Reduce 9.1 to the synthesis sentences (drop the four RQ bullets). Make 10 number-light.
- Section 10 (499 words) largely duplicates the abstract (562 words incl. status note).

**45. [nit, cut] The null-result lists are duplicated.** 4.3/4.4 (lines 321-325, 360-366), 6.3, 7.5 and 8.9 are repeated in 9.3 (lines 954-961). Keep the per-section lists and replace 9.3 with one sentence pointing to them; I5 is still met.

**46. [nit, cut] The limitations are duplicated.** 9.2 (lines 925-952) restates 5.7, 7.5 and 8.9 almost item by item (single-layer knockout, fp16 resolution, the VCD sampling mix, the PAI settings on qwen, the missing llava AMBER, hardware). Merge them into 9.2 and drop the section-level caveat lists, or the reverse.

**47. [nit, cut] The R2.5 statement appears seven times** (lines 14, 437, 532, 724, 909, 941 and 968), plus the Figure 10 caption. Keep it at 437, and once in 9 or 10.

**48. [nit, cut] Repeated caveats:**
- "VCD outputs are sampled": 3.7, 8.2, 8.4, 8.5, 8.9, 9.2.
- "PAI settings were published for the 32-layer LLaVA": 3.7, 8.4, 8.9, 9.2.
- "latencies comparable within a model only": 3.9, 5.2, 8.6, 8.9, 9.2.
- "greedy yes ratio below one half": 8.3, 9.1, slides.

State each once in its home section and refer back.

**49. [nit, cut] Appendix candidates:**
- Table 3 (midterm subset H9, line 198), keeping one sentence in 4.1;
- Table 8 (per-split, line 341), which duplicates Figures 4 and 5;
- Tables 9 and 10 (secondary contrasts, lines 380 and 399);
- Table 28 (latency, line 862);
- Table 4 (line 221), which duplicates Figure 2.

Also, the raw patterns in 4.4 (lines 333-335) repeat the raw column of Tables 5-7. Section 4 alone is 6709 words; Section 8 is 4821.

**50. [nit, cut] Front-matter text to remove before submission.** The status note (line 6) and "Literals in `code` are …", which is repeated at line 53, are review scaffolding. Remove the status note in the final version, and keep the literals sentence once, in 3.
