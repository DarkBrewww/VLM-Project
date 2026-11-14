# Midterm Submission Review

Oct 28, 2026 · Manush Patel

The slides and report cover everything the assignment asks for, and every number in them traces to a script output. A handful of fixes, listed first, will make them airtight before the Oct 30, 2026 11:59 PM deadline.

## Fix before submitting

Five changes matter for correctness; the rest are polish, listed in each section below.

1. **Merge PR #1 into main.** The report's Table 2 and the slide 3 caveat cite its confidence-matched numbers, which exist only on Adwait's branch. Merging puts them in the project's results registry, as the project rules require.
2. **Use one freeze date everywhere: Nov 21.** The report and proposal say Nov 21; slide 5's title says "Oct 28 to Nov 24" and its speaker notes say "Experiments freeze on November 24".
3. **Report section 2: do not say all first-half objectives are complete.** The proposal's first half also had AMBER and HallusionBench baselines and a first detector (Oct 19-27). Those moved to Oct 28-Nov 8, which section 6 already says. The template asks for this transparency.
4. **Report section 5: add forward-looking risks with Red/Yellow/Green status tags.** The template asks for tags and a contingency per risk; the current table lists only risks that are already handled.
5. **Report section 6: add the RQ3 and RQ4 success criteria from the proposal.** Only RQ1 and RQ2 are stated now. Exact wording is in the report section below.

Page 4 of the report has about a quarter page free, so all of the report fixes fit within the 4-page limit if kept to the wording suggested here.

## PR #1 review (for Adwait)

**Verdict: approve and merge before submission; the follow-ups below can come after Oct 30.** PR #1 "Add confidence-matched FP vs TP contrasts and random_image swap check" (1 commit, 22 files, +53,627 lines) is careful work: every number reproduces exactly, and both scripts check themselves against existing results.

**What was verified**

| Check | Result |
| --- | --- |
| New tests (tests/test_midterm_checks.py) | 6 passed |
| Lint (ruff) on the 3 new files | Clean |
| Re-ran both scripts for qwen, internvl and llava from the committed code and data | All 9 output CSVs identical in content to the committed ones (only line endings differ on Windows) |
| Raw FP vs TP CIs re-derived inside the confidence-matched script | Match the existing contrasts to within 2e-15 |
| Rebuilt random_image swaps vs the harness's own RandomImagePool.choose | Identical: 1,500/1,500 (llava; internvl uses the same sample) and 9,000/9,000 (qwen) |
| COCO object list file | sha256 724dfb21... matches the README; agrees with every POPE yes/no label (1.0) |
| Registry rows added to RESULTS.md | Format matches; values match the output CSVs |

**Findings, most important first**

1. **The top confidence bin is not balanced.** In bins 1-4 the mean starting logit gap of FP and TP agrees within about 0.05, but in the top bin it does not (qwen: FP 3.20 vs TP 4.34; llava: 2.02 vs 2.62), and that bin holds most TPs (qwen 2,008 of 2,632 used). Some confidence confounding remains. A 10-bin rerun for qwen (no-image KL) gives matched -0.039 [-0.058, -0.021], 88% shrink instead of 83%, still significant. Suggest reporting the shrink as "about 80-90%, depending on binning" in the final report, and adding a 10-bin sensitivity row for qwen.
2. **Docstring vs code.** The docstring says "bins recomputed on every replicate", but the bin edges are fixed from the full FP sample; only the bin means are recomputed. Reword it. Fixed edges make the CI slightly narrow, which is worth one sentence in the method.
3. **Reuse the harness instead of copies.** sha256_file, kl_two_way, the unpaired cluster bootstrap and the random-image rule are reimplemented rather than imported from vlmhall (io, scoring, stats, conditions.RandomImagePool). They match today; importing them prevents silent drift later.
4. **Project conventions.** Neither script has --limit, records the git commit in its meta.json, or logs through vlmhall.io.setup_logging, as the other scripts do (CONTEXT.md conventions; SPEC H4).
5. **Platform-dependent CSV bytes.** to_csv uses the OS line ending, so a Windows rerun changes every byte. Pass `lineterminator="\n"`.
6. **One vacuous test assertion.** In test_question_object_and_rng_are_stable, `(a != c or True)` is always true; drop it or assert a real property.
7. **Data file size (optional).** The 4.4 MB COCO list covers all 40,504 val2014 images; only 500 are used. Fine to keep, since its sha256 and source are documented.

**A result worth adding to the write-up:** for qwen, the random-image flip difference disappears once the 4.2% contaminated swaps are removed (FP-TP flip -0.056 [-0.103, -0.015] on all questions, +0.003 [-0.019, +0.021] on clean swaps), while the KL difference stays (-1.86 [-2.07, -1.65]). The report's validity paragraph already says this, and the video script mentions it.

## Slide deck check

All five required slides are present, in order, with the content the assignment asks for, and every number on them checks out except one date and two wordings.

| Required slide | Deck | Status |
| --- | --- | --- |
| Title and motivation (short description) | Slide 1: title, team, one-sentence question | Met |
| Method (one diagram) | Slide 2: four-step pipeline plus RQ1 and RQ2 boxes | Met |
| Key preliminary result (one table or plot; headline the takeaway) | Slide 3: FP vs TP bar chart; title states the takeaway | Met |
| Roadblock and fix (problem, attempted fix, current status) | Slide 4: three labelled columns, status Resolved | Met |
| What's next (3 bullets; one quantified success criterion) | Slide 5: three dated rows; AUROC at least 0.80 | Met |

**Numbers verified:** KL 0.077/0.410, 0.087/0.253, 0.095/0.518 and n FP 190, 47, 44 (CIs exclude zero for all three); the 80-84% shrink (no-image KL, from PR #1); tile-shuffle flips 28-38% vs 3-8%; greedy agreement 209 of 210 (69/70 + 70/70 + 70/70); 6.5 s and 1.7 s per pass; 40 fp32 questions; 63,000 passes at 6.5 s is about 4.7 days.

**Fixes**

1. **Slide 5 dates.** Title "What's next, Oct 28 to Nov 24" and the notes' "freeze on November 24" should be Nov 21, matching the report and the proposal.
2. **Slide 5 success criterion.** "against about 0.65 for confidence alone" is the proposal's expectation, not a measurement yet. Write "against the confidence-only baseline (expected about 0.65)".
3. **Slide 3 headline number.** The ratios are 5.3x (Qwen), 2.9x (InternVL) and 5.5x (LLaVA), so "3-5x" understates two of them. Use "3-5.5x".
4. **Slide 3 caveat.** Say which measure shrinks: "Matched on starting confidence, the no-image KL gap shrinks 80-84%...".
5. **Slide 2 POPE box.** "9,000 yes/no questions ... letterboxed to 448 px" reads as if all three models saw all 9,000 at 448 px. Suggest: "9,000 yes/no questions on 500 COCO images (Qwen: all; InternVL, LLaVA: 1,500); 448 px canvas (LLaVA 336)".
6. **Slide 4 "about 7 GPU-hours".** Not in the results registry. The run metadata records 6.2 hours for the final run segments (Qwen's earlier slow segments are not included). Either say "about 6-7 GPU-hours" and register it, or drop the number.
7. **RQ2 has a method but no result on the slides.** That is fine for a 5-slide brief; the video script covers it in two sentences on slide 3.

**Visual polish (rendered in PowerPoint)**

- Slide 1: letter spacing breaks words ("M IDTERM PRO GRESS", "VLM s", "M ulbagal"), probably a substituted font. Set those text boxes to a font installed on every machine (Calibri or Arial) or remove character spacing.
- Slide 4: the title is letter-spaced with a gap after the apostrophe ("Qwen'   s"). The titles on slides 2, 3 and 4 also use three different fonts; use one.
- Slide 5: the success-criterion line runs to the right edge; widen its box or break the line.

## Report check

The report is 4 pages (limit 3-4) with all seven template sections, and every number in Tables 1-2 and the text matches the results; the gaps are in sections 5 and 6, which the template expects to look forward.

| Template section | Report | Status |
| --- | --- | --- |
| 1. Title, team, abstract (120-150 words) | 143-word abstract covering problem, approach, progress, key result, next steps | Met |
| 2. Problem and goal recap (about 0.5 page) | Background, four RQs, objectives as bullets | Met; fix 1 |
| 3. Methods (about 0.5-0.75 page) | Figure 1 pipeline, design decisions, statistics, reproducibility | Met; planned ablations not named (fix 4) |
| 4. Results (about 1-1.25 pages) | Setup, Tables 1-2 with captions, 3 interpretation bullets, validity checks | Met; fixes 2-5 |
| 5. Roadblocks, risks, mitigations (about 0.5 page) | Three roadblocks with causes and actions; risk table | Partly: no Red/Yellow/Green tags, no forward risks (fix 6) |
| 6. Updated plan and milestones | Timeline delta, dated milestone table, RQ1-RQ2 criteria | Partly: no RQ3-RQ4 criteria, no final evaluation plan (fix 7) |
| 7. References | 18 references: datasets, models, toolkits, baselines | Met; fix 8 |

**Numbers verified:** Table 1 (87.2/86.0, 87.9/87.1, 84.3/82.5; published 85.9, 90.1, 85.9; gaps +0.1, -3.0, -3.4); Table 2 (all FP/TP counts, means, raw and confidence-matched CIs); 66-82% lower reliance (1 - FP/TP KL); largest knockout drops 0.011 and 0.004 nats; 209 of 210; 70 FP-union questions; Qwen 38% vs 7%.

**Fixes, with replacement text**

1. **Section 2, first-half objectives** (transparency the template asks for). Replace the line and bullets with: "First-half objectives. Four of five are complete. Smoke test (planned Sep 26-28; done Oct 11). Harness for three models with POPE baselines (planned Sep 28-Oct 4; done Oct 17-19). RQ1 for three models (planned Oct 5-11; done Oct 19). RQ2 on 300 questions (planned Oct 12-18; done Oct 19). Not yet done: AMBER and HallusionBench baselines and a first detector (planned Oct 19-27; moved to Oct 28-Nov 8)."
2. **Section 4 setup, seeds** (the template asks for mean +/- std over seeds). Add: "Each model is run once: scoring reads logits with no sampling or training, so we report 95% bootstrap CIs instead of variation over seeds."
3. **Table 1 caption** ("small gaps" undersells a 3.4-point gap). Replace with: "POPE on the original image. Our F1 is within 0.1 (Qwen), 3.0 (InternVL) and 3.4 (LLaVA) points of published scores. The gaps are in recall, not precision (LLaVA: precision 92.7 vs. 92.1, recall 74.4 vs. 80.9), consistent with reading logits at one fixed resolution instead of parsing generated text."
4. **Interpretation and validity checks.**
    - "3 to 5 times less" becomes "3 to 5.5 times less" (ratios 5.3, 2.9, 5.5).
    - In the confidence bullet, name the measure: "the no-image KL gap shrinks by 80-84%".
    - Add a RQ2 bullet: "At single layers, the larger effects move every answer toward 'yes' or toward 'no', most for false positives (e.g., InternVL layer 16: -0.41 nats), so they reflect a yes/no bias of the layer rather than image use specific to hallucinations."
    - Add to validity checks: "Scoring Qwen at native resolution instead of our 448 px canvas does not change recall detectably (0.75 vs. 0.705 on 300 questions; difference 0.045 [-0.045, 0.137]). The attention mode needed for knockout changes p(yes) by at most 0.0097 relative to the RQ1 runs."
    - "In 4.2% of random-image swaps" becomes "In 4.2-4.3% of random-image swaps".
    - Planned ablations (section 3 or 4): "Planned ablation: a 10-bin confidence-matching sensitivity check." (Suggested from the PR review; only list ablations the team agrees to run.)
5. **Reproducibility.** "PyTorch 2.14" was the laptop; the Kaggle LLaVA runs used PyTorch 2.11. Write "PyTorch 2.14 (laptop) and 2.11 (Kaggle)". "About 7 GPU-hours" is not in the results registry (metadata records 6.2 h for the final run segments): write "about 6-7 GPU-hours" and register it, or drop the number.
6. **Section 5, risk table.** Add a Status column (Red/Yellow/Green) and three forward risks:

| Risk | Probability / impact | Mitigation | Status |
| --- | --- | --- | --- |
| Confidence confound inflates the FP vs. TP gap | High / Medium | Done: confidence-matched contrasts (Table 2) | Green |
| Random image contains the queried object | Medium / Low | Done: affected swaps removed; contrasts recomputed | Green |
| fp16 overflow in long runs | Low / Low | Re-run only the failed question in fp32 | Green |
| VCD or PAI does not reproduce within about 1 point by Nov 15 | Medium / High | Scope rule: drop layer-targeted PAI; report the reproductions with the RQ1-RQ2 analysis | Yellow |
| Too few hallucinations to train the detector (190 Qwen FPs; 44-47 for the others) | Medium / Medium | Train on Qwen's 9,000 questions with image-disjoint splits; also report the any-error label | Yellow |
| Kaggle GPU queue delays LLaVA runs (one run waited 95 min) | Medium / Low | Submit early; cancel and resubmit a stuck run; Qwen and InternVL run on the laptop | Yellow |

7. **Section 6, success criteria and evaluation plan.** Append to the success-criteria paragraph: "RQ3: the detector reaches an AUROC of at least 0.80 on held-out images, against about 0.65 expected for confidence alone. RQ4: VCD and PAI reproduce within about one point of their published POPE results, and layer-targeted PAI beats uniform PAI and the rebalancing control on POPE F1 under a paired test, while moving MME and VQAv2 by at most one point." Replace the RQ2 sentence with: "For RQ2, the band rule is formally met (all three bands overlap at relative depth 0.41-0.42), but the effects are tiny (at most 0.011 nats), so we do not yet count it as a clear band." Add: "The final evaluation adds CHAIRs/CHAIRi, AMBER Hal/Cog, HallusionBench pair accuracy, MME perception and VQAv2 accuracy, compares greedy decoding, VCD, PAI, layer-targeted PAI and the rebalancing control, and adds a larger API model as a reference on 500 POPE questions."
8. **Reference [12].** Add the location and date: "huggingface.co/spaces/opencompass/open_vlm_leaderboard, POPE tab, snapshot Sep 17, 2025."

Optional: in the abstract, "Masking attention to the image at any single layer changes the answer very little" is true on average but not for false positives at a few layers; "changes the average answer very little" is more precise.
