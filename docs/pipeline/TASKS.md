# TASKS: Buffer phase (review, polish, presentation; PLAN "Buffer (Nov 15 - Dec 10)"). Planned 2026-11-23
Status: STARTED 2026-11-23 on the user's "go" (the lead's proposal: fix the PDF grey bars, condense to the course page limit once known, merge and check teammates' revisions, final number check and rebuild, rehearsal-ready slide pass). This approves B1-B4, no package installs, and commits plus a push of main (standing approval 2026-11-15). No runs.
Open user decisions: course page limit (B5 waits on it); author order and presenters; A1 (API reference): drop or run; confirm the Geva et al. 2023 and logit-lens citations. R22 (llava AMBER VCD/PAI) was not decided before the Nov 21 freeze, so the gap stays as the report states it.

Phase 5 files: docs/pipeline/archive/phase5_{CONTEXT,TASKS,RUNS}.md (first full draft, HANDOFF 2026-11-18).

## Document notes
- PLAN's buffer: "Team review, rerunning anything a reviewer questions, slides, rehearsal." No teammate revisions are on GitHub yet (git fetch 2026-11-23: origin/main = fde01ba). B2 is an independent review in their place, not a replacement: owners still revise their sections.
- Results are frozen (Nov 21). A review finding that needs a new number is answered from existing results/ files through a script (I1), or listed as a limitation; no new GPU runs unless the user asks.

## B1: PDF grey-bar artifact
- Type: BUILD
- Goal: `scripts/build_report.py` output shows thin light-grey filled bars (fill about 0.93, under 6 pt tall) at the top of some text lines: 5,160 in reports/final/report.pdf, 1,396 in the midterm PDF. Find the cause (CSS or markdown-pdf rendering) and remove them without changing the text, tables, figures or page structure otherwise.
- Files: scripts/build_report.py, tests/test_build_report.py
- Refs: SPEC D2; CONTEXT
- Approved deps: none
- Quick check: rebuild reports/final into checks/b1/report.pdf and the midterm into checks/b1/midterm.pdf (`scripts/build_report.py --src ... --out checks/b1/...`); count the thin grey bars per PDF with pymupdf (`page.get_drawings()`); render pages 8 and 48 of the final draft to PNG and look at them.
- Acceptance: 1. 0 thin grey bars outside intended backgrounds (code spans, table headers) in both PDFs; 2. the extracted text of every page is unchanged, or any change is listed and explained; 3. same images list; page counts reported; 4. a test pins the fix; pytest and ruff clean.
- Dependencies: none
- Status: DONE (2026-11-23).
  - Builder: cause = a MuPDF Story bug (each later page redraws earlier th/pre backgrounds as empty, padding-tall boxes), not the CSS. build_report.py deletes those empty-box fills after rendering (fills in the th/pre colour whose height equals that element's padding, 4 or 8 pt); CSS unchanged (now from constants); meta gains empty_box_fills_removed; 3 tests; pytest 1144 passed, 1 skipped; ruff clean. Versus a fresh build with the old code: page text, word positions, other drawings, images, TOC and links identical.
  - Lead recount (pymupdf): thin grey bars 0 in checks/b1/report.pdf (was 5,160 in reports/final/report.pdf) and 0 in checks/b1/midterm.pdf; taller grey fills (table headers, code blocks) 645 and 281, the same as before. reports/*.pdf are rebuilt in B3 (final) only; the submitted midterm PDF stays as submitted.

## B2: Independent review of the full draft
- Type: WRITE (review document)
- Goal: an adversarial reviewer's pass over reports/final/report.md and reports/final/slides.md, written to docs/pipeline/REVIEW.md as a numbered list (severity: must-fix / should-fix / nit; location; the problem; the fix; the RESULTS.md line or results/ file that settles it). Check: every claim against its RESULTS.md line in context (the number checker only finds a value somewhere in the registry); the same number quoted identically everywhere (abstract, sections, slides); CIs and n on every comparison; overclaims and causal language (R2.5; RQ1 margin-matched reading; RQ4 vs sampled-decoding papers); null results kept (I5); table/figure/section numbering and cross-references; figure captions vs figures/; citations used vs listed; repetition worth cutting (for the page-limit cut later).
- Files: docs/pipeline/REVIEW.md (new)
- Refs: SPEC I1, I5, R2.5, D2, D3; docs/pipeline/RESULTS.md; results/; figures/
- Approved deps: none
- Quick check: none beyond the review itself (read-only on everything except REVIEW.md).
- Acceptance: 1. every finding names its location and its evidence; 2. a summary count by severity; 3. no file other than REVIEW.md changed.
- Dependencies: none
- Status: DONE (2026-11-23).
  - Builder: docs/pipeline/REVIEW.md, 50 findings (4 must-fix, 19 should-fix, 27 nits incl. 7 cut candidates), each with location, fix and evidence. Must-fix: abstract RQ4 in fractions vs points elsewhere; 6.3 'no ranking' false for HallusionBench (and MME llava vs internvl); the PAI reproduction only reflects greedy (86.99 vs 86.94); qwen VCD AMBER Hal is length-confounded (245.1 vs 151.1 tokens).
  - Lead: decisions recorded in REVIEW.md ('Lead decisions'); 4 must-fix and 19 should-fix accepted (14 softened: no external fetch), 21/31/32 moved to B6, cuts 44-49 deferred to B5, 50 to the final version. Registered 7 rows the fixes need from existing script outputs: RESULTS.md 3440-3445 (caption lengths, scores.json latency) and 3446 (internvl feature-shift summary, detector_final_shift csv).

## B3: Apply the review
- Type: WRITE
- Goal: fix every must-fix and should-fix finding of REVIEW.md that the lead accepts (the lead marks each in REVIEW.md: accept / reject with a reason), in reports/final/sections/*.md and reports/final/slides.md; nits at the builder's judgement. Rebuild report.md/report.pdf and slides.pptx; keep sections as separate files.
- Files: reports/final/sections/*.md, reports/final/slides.md, reports/final/report.md, report.pdf, report.meta.json, slides.pptx, slides.meta.json (built)
- Refs: SPEC D2, D3, I1, I5, R2.5; docs/pipeline/REVIEW.md
- Approved deps: none
- Quick check: `check_report_numbers.py --src reports/final/report.md reports/final/slides.md` -> 0 unmatched, 0 placeholders; builds succeed.
- Acceptance: 1. every accepted finding resolved (REVIEW.md gets a "resolved in <file>" note per item); 2. 0 unmatched; 3. builds succeed with d4_all_ok.
- Dependencies: B1 (builds with the fixed renderer), B2 (+ the lead's accept/reject marks)
- Status: DONE (2026-11-23).
  - Builder: applied items 1-30, 32-40, 41 (partly: external/ records no VLMEvalKit citation or [LMMS] initials, so unchanged), 42 (all section files LF), 43; Section 3 tables numbered 1-3 (later tables +3); new Table 30 (caption length per method); slide fixes; REVIEW.md has 43 'Resolved (B3) in <file>' notes. report.pdf rebuilt (57 pages), slides.pptx rebuilt, d4_all_ok both; check_report_numbers on report.md + slides.md 4709 tokens, 0 unmatched, 0 placeholders; pytest 1148 passed, 1 skipped; ruff clean.
  - Lead in-context check: abstract RQ4 now in points with CIs and n, incl. the llava HallusionBench gain; 8.1 says PAI's published match 'tests our harness, not PAI's attention boost'; 8.4 marks the qwen VCD AMBER Hal/Cover increase as length-confounded (245.1 vs 151.1 tokens, RESULTS 3440, 3036) and leads with CHAIR-500.

## B4: Slide render check
- Type: WRITE
- Goal: export reports/final/slides.pptx to one PNG per slide with the installed PowerPoint (COM automation from powershell; read-only on the .pptx; images to checks/b4/), look at every slide, and fix text that overflows its frame, figures too small to read, or crowded slides in reports/final/slides.md; rebuild slides.pptx. Add a per-slide timing column to the speaker notes for a 15-minute talk (presenters not yet assigned).
- Files: reports/final/slides.md, reports/final/slides.pptx, reports/final/slides.meta.json
- Refs: SPEC D2, D3
- Approved deps: none (PowerPoint 2019 is installed)
- Quick check: export, look, fix, re-export; check_report_numbers on slides.md -> 0 unmatched.
- Acceptance: 1. no overflowing text or unreadable figure in the final export (list what was fixed); 2. 0 unmatched; 3. timings sum to about 15 minutes.
- Dependencies: B3 (slides.md edits must not overlap)
- Status: DONE (2026-11-23).
  - Builder: exported with PowerPoint COM (checks/b4/before, after); nothing overflowed; removed two unreadable figures (RQ1 12-panel grid on slide 5, RQ4 14-panel forest plot on slide 13; notes point to report Figures 4 and 13); fixed CIs split across lines (slides 6, 9, 13), moved CIs to notes (9, 14), model-name wrap (2), canvas bullet (3); every slide's notes start with a Time line, total 900 s. slides.pptx 16 slides, 6 figures; check_report_numbers 355 tokens, 0 unmatched; pytest 1148/1; ruff clean; PowerPoint closed.
  - Lead look (contact sheet of the 16 exports): clean, but text-heavy; both RQ4 slides now have no figure and the remaining figures are small. -> B7 (slide-sized figures).

## B6: Figure fixes from the review (REVIEW items 21, 31, 32)
- Type: ANALYZE
- Goal: in `scripts/make_figures.py`: (1) `rq4_vs_greedy` (report Figure 13) plots paired diffs in points (fraction x 100; MME perception in points as now) with the regression bounds in the same units (VQAv2 +/-1 point, MME +/-20 points); (2) `bench_baselines` (Figure 11) plots fractions as percent (x 100), MME in points, matching Table 15; axis labels name the unit; (3) `rq2_attention_fp_vs_tp` (Figure 10): the left-column y-axis labels no longer overlap the neighbouring panel; (4) `rq2_cross_family` (Figure 8): mark the relative-depth range where all three families overlap (0.406-0.417 per RESULTS.md line 2787, computed from the same inputs, not typed) distinctly from the >= 2 families band. Other figures unchanged. Values still come from results/ only.
- Files: scripts/make_figures.py, tests/test_make_figures.py, tests/fixtures/figures/*
- Refs: SPEC D4, I1; docs/pipeline/REVIEW.md items 21, 31, 32
- Approved deps: none
- Quick check: `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/make_figures.py --out checks/b6_figs` (16/16, 0 skipped); look at the four changed PNGs.
- Acceptance: 1. the four figures changed as stated; tests check plotted values = source x 100 where scaled and the three-family range against the source rows; 2. the other 12 PNGs byte-identical to figures/; 3. pytest and ruff clean.
- Dependencies: B2
- Status: DONE (2026-11-23).
  - Builder: Figure 13 (rq4_vs_greedy) in points with bounds +/-1 / +/-20; Figure 11 (bench_baselines) in percent, MME in points, units on the axes; Figure 10 shorter left label (full wording in the footnote); Figure 8 adds an 'all 3 families overlap' row from rq2_cross_model.json overlap_regions; units in manifest.json; tests for x100 scaling, bounds, labels fitting, the 3-family bars. Quick check 16/16; only the 4 target PNGs differ; Fig 8 range [0.40625, 0.416667] = the source row. pytest 1148 passed, 1 skipped; ruff clean.
  - Lead: looked at Figures 8 and 13 (qwen VCD POPE -0.85, llava -1.42 points, as in the text). Regenerated figures/ (16/16; only the 4 target figures changed in git), rebuilt report.pdf (57 pages, 13 figures, 0 thin grey bars) and slides.pptx (16 slides); check_report_numbers on report.md + slides.md: 4709 tokens, 0 unmatched, 0 placeholders.

## B7: Slide-sized figures (from B4)
- Type: ANALYZE
- Goal: two slide versions in `scripts/make_figures.py`, readable at slide size (16:9, fonts >= 14 pt at the size build_slides places them, few panels): (1) `slide_rq4`: VCD and PAI minus greedy, in points with paired CIs, for qwen and llava on four headline metrics (POPE pooled accuracy, CHAIR-500 CHAIR_s, HallusionBench pair accuracy, VQAv2 accuracy), from results/rq4_full/rq4_full.csv (section vs_greedy); (2) `slide_rq1`: FP minus TP no_image KL, raw vs margin-matched, three models, one panel, from the rq1_confidence_matched CSVs. Place them on the RQ4 POPE slide (13) and the RQ1 matched slide (6) of reports/final/slides.md, rebuild slides.pptx, export with PowerPoint as in B4 and look at both slides. The 16 report figures stay byte-identical.
- Files: scripts/make_figures.py, tests/test_make_figures.py, tests/fixtures/figures/*, reports/final/slides.md, reports/final/slides.pptx, reports/final/slides.meta.json
- Refs: SPEC D2, D4, I1; B4 notes
- Approved deps: none
- Quick check: `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/make_figures.py --out checks/b7_figs` (18/18); export slides 6 and 13 to PNG and look; check_report_numbers on slides.md -> 0 unmatched.
- Acceptance: 1. both figures plot values equal to the source (tests); 2. readable at slide size (looked at in the export); 3. the 16 report figures byte-identical; 4. pytest and ruff clean; 0 unmatched.
- Dependencies: B4
- Status: DONE (2026-11-23).
  - Builder: slide_rq4 and slide_rq1 registry entries (SLIDE_STYLE, 14-16 pt at the placed size); 7 tests; slide 6 uses figures/slide_rq1.png, slide 13 figures/slide_rq4.png (its CIs moved to the notes); 18/18 rendered; the 32 report figure files byte-identical; PowerPoint export of slides 6 and 13 checked; pytest 1155/1; ruff clean; check_report_numbers slides 358 tokens, 0 unmatched. Note: bench_baselines.pdf differs in a last float digit in about 1 run in 6 depending on PYTHONHASHSEED (HEAD too); the PNG never changes.
  - Lead look at both exported slides: readable, nothing overflows. Regenerated figures/ (18/18; the 16 report figures unchanged in git), rebuilt slides.pptx with image_root '.' (16 slides, 7 images, d4 ok).

## B5: Condense to the course page limit
- Type: WRITE
- Status: WAITING (needs the user's page limit). Plan: a main text within the limit plus an appendix, built from the same section files.

## Order
- Round 1: B1 + B2 (no shared files). Lead marks REVIEW.md. Round 2: B3 + B6 (no shared files). Round 3: B4. The lead regenerates figures/ after B6 and rebuilds the report after B3 and B6. Then the lead: verification, HANDOFF, commit and push.

## Integration (lead, 2026-11-23)
- check_report_numbers on reports/final/report.md + slides.md: 4732 tokens, 0 unmatched, 0 placeholders. report.pdf 57 pages, 13 figures, 0 renderer bars; slides.pptx 16 slides, 7 figures, 15:00 timing.
- Verification: pytest 1155 passed, 1 skipped; `ruff check vlmhall scripts tests demo` clean.
- Open: B5 (page-limit cut; REVIEW items 44-50) waits for the user's page limit; author order, presenters, A1, and the Geva / logit-lens citations wait for the user; teammates' section revisions not yet on GitHub.

## Incident log
(task | cause | action)
