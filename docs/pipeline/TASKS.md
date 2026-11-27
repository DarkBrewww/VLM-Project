# TASKS: Buffer phase (review, polish, presentation; PLAN "Buffer (Nov 15 - Dec 10)"). Planned 2026-11-23
Status: STARTED 2026-11-23 on the user's "go" (the lead's proposal: fix the PDF grey bars, condense to the course page limit once known, merge and check teammates' revisions, final number check and rebuild, rehearsal-ready slide pass). This approves B1-B4, no package installs, and commits plus a push of main (standing approval 2026-11-15). No runs.
2026-11-24, user: "6-8 pages and also can you start preparing the script, slide deck". This sets the page limit (B5 unblocked) and adds B9 (presentation deck) and B8 (speaker script). Lead defaults, stated to the user: the 6-8 page paper is a new short report (reports/final/paper.pdf) built from its own section files, at most 8 pages including references so it fits however the limit is counted; the 57-page report.pdf stays as the full technical report the paper points to. Speakers are proposed from the team doc's section owners (Manush: intro to RQ1; Adwait: RQ2, benchmarks, RQ3; Vignesh: RQ4 to the end) until the team decides.
2026-11-24, user (later): "talk length is 10 mins and we 3 have to make a video presentation from slide deck". B9 and B8 changed to a recorded 10:00 video by the three speakers: at most 10:00 of timed slides (9:30 planned), no Questions or backup slides, a closing slide, and a recording plan in the script. B9 was told by message while running.
2026-11-26, user: "you can divide the script anyway you like just keep me the first part". Speaker split agreed: Manush slides 1-4, Adwait 5-8, Vignesh 9-12 (B11).
Open user decisions: author order; A1 (API reference): drop or run; confirm the Geva et al. 2023 and logit-lens citations. R22 (llava AMBER VCD/PAI) was not decided before the Nov 21 freeze, so the gap stays as the report states it.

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

## B5: The 6-8 page paper
- Type: WRITE
- Goal: a short final report of 6-8 pages (the course limit, user 2026-11-24): reports/final/paper.pdf, at most 8 pages in total including references, at least 6. It is condensed from the full report (reports/final/sections/, report.md), which stays unchanged as the full technical report that the paper points to for details ("the full technical report, reports/final/report.pdf in the project repository").
- Files (exclusive): create reports/final/paper/ with one file per section (00_front.md: title, authors, abstract; 01_introduction.md; 02_related_work.md; 03_setup.md; 04_rq1.md; 05_rq2.md; 06_rq3.md; 07_rq4.md; 08_discussion_conclusion.md; 09_references.md), so each owner can still revise their own file; reports/final/paper.md (assembled), reports/final/paper.pdf, reports/final/paper.meta.json; scratch in checks/b5/. Read only: everything else. Do not edit scripts/, figures/, tests/ or reports/final/sections/.
- Refs: SPEC D2, D3, D4, I1, I5, R2.5; docs/pipeline/REVIEW.md (the "Lead decisions" section; cut items 44-49 apply here; item 50: the paper has no visible draft-status note); reports/final/sections/*.md (source text, already checked).
- Approved deps: none
- Build: `.venv/Scripts/python scripts/build_report.py --src reports/final/paper/*.md --assembled reports/final/paper.md --out reports/final/paper.pdf` (A4, 10.5 pt, as the builder is; no script changes). Figure width can be set with `<img src="figures/x.png" width="...">`, which the builder resolves like `![]()`.
- Content:
  - Abstract at most 200 words. Authors in the midterm order (Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa).
  - Introduction with the four RQs and a short contribution list; related work in one compact paragraph per theme.
  - Setup: models, harness, logit scoring, counterfactual images, reliance metrics, benchmarks and statistics, at the level a reader needs to trust the results. Benchmark baselines (full report Section 6) fold into Setup and RQ4 as one compact table or a few sentences.
  - Each RQ: the question, the method in 2-3 sentences, the main result with its CIs, a one-sentence answer.
  - RQ1 leads with the margin-matched result (raw first, then matched, as the full report does).
  - Discussion with limitations, then the conclusion.
  - At most 4 figures, taken from the report figures in figures/ (not slide_*), e.g. rq1_confidence_matched, rq2_cross_family, rq3_detector_final, rq4_vs_greedy, and at most 3 tables.
  - References: only the entries the paper cites, taken from 12_references.md. Keep the full report's handling of the two citations still to be confirmed (Geva et al. 2023, logit lens).
- Must keep (I5, review): null and negative results; the R2.5 sentence (attention maps are descriptive; knockout carries the causal claim); RQ2 knockout is not margin-matched; the matching caveat (matching compares answers at equal confidence; it does not separate confidence from image neglect); the PAI reproduction only reflects greedy; the qwen VCD AMBER length confound (CHAIR-500 leads); llava has no VCD/PAI on AMBER; three small models, one prompt, one canvas.
- Integrity: every number is copied, as printed, from reports/final/sections/*.md or docs/pipeline/RESULTS.md; no new rounding.
- Quick check: build the PDF; `.venv/Scripts/python scripts/check_report_numbers.py` on reports/final/paper.md; render every page to PNG with pymupdf into checks/b5/ and look at each page (figure text readable, no table running off the page, no renderer bars).
- Acceptance criteria:
  1. paper.pdf has 6 to 8 pages in total, references included (meta page count).
  2. check_report_numbers on paper.md: 0 unmatched, 0 placeholders.
  3. Every item under "Must keep" is present; list the line of each in the report.
  4. At most 4 figures and 3 tables; every image has D4 status ok in the meta; empty_box_fills_removed recorded and the rendered pages show no grey bars.
  5. No section, figure or table reference points to something the paper does not contain (pointers to the full report say so).
  6. B5 wrote nothing outside its Files list; reports/final/sections/, report.md and report.pdf are unchanged. B9 changes figures/ and the slide files in parallel; those are not B5's.
- Dependencies: none (B1-B3, B6 DONE)
- Status: DONE (2026-11-24).
  - Builder: 10 section files (abstract 168 words), 3 figures (rq1_confidence_matched, rq2_cross_family, rq3_detector_final) and 2 tables; paper.pdf 8 pages including references, d4_all_ok, 25 empty-box fills removed; check_report_numbers 316 tokens, 0 unmatched, all 316 also verbatim in sections/; must-keep lines listed (paper.md 61-131); sections/, report.md, report.pdf sha256 unchanged; pytest 1165/1; ruff E501 at make_figures.py:2737 is B9's in-progress edit.
  - Lead: reran check_report_numbers on paper.md (316 tokens, 0 unmatched); looked at all 8 rendered pages (title to references; figures readable; Table 1 and 2 inside the margins; no bars). Nit for the owners: two bracket tags ([L15], [OC]) sit among author-year citations.

## B9: Presentation deck
- Type: BUILD + WRITE
- Goal: turn the draft deck (reports/final/slides.md -> slides.pptx, 16 dense text slides with small report figures; see checks/b4/contact_sheet.png) into a deck for a recorded 10:00 video presentation by the three team members, still generated from slides.md by scripts/build_slides.py so every number stays checkable.
- Files (exclusive): scripts/build_slides.py; tests/test_build_slides.py (create if missing); scripts/make_figures.py and tests/test_make_figures.py, only to add new slide_* FigureSpecs (SLIDE_STYLE, as B7 did); figures/ (regenerate only with make_figures.py); reports/final/slides.md, slides.pptx, slides.meta.json; scratch in checks/b9/. Do not edit scripts/build_report.py (B5 runs in parallel and uses it; build_slides.py imports it read-only).
- Refs: SPEC D2, D3, D4, I1, I5, R2.5; docs/pipeline/REVIEW.md (slide findings); TASKS B4 and B7 notes; reports/final/sections/*.md (source text).
- Approved deps: none (python-pptx and PowerPoint COM export are already used; B4 exported slides with PowerPoint).
- Design (one consistent theme in build_slides.py):
  - 16:9 layout, white background, one dark title colour and one accent colour. Model colours match the figures.
  - A small section tag on each content slide (e.g. "RQ1 · Visual reliance"), set from slides.md.
  - A footer with the short title and "i / n".
  - A title slide with title, subtitle, authors and course (CSE 590). The last slide is a short closing slide (main takeaway; where the paper, full technical report and code are). No Questions slide and no backup slides (a recorded video has no live Q&A).
  - Body text at least 18 pt, footers and figure sources at least 11 pt. Titles are one-line claims.
  - Each slide reads on its own at a glance while someone talks over it: a claim title, the figure or one big number, at most 3 bullets, about 40 words of slide text when a figure is present. Detail moves to the notes.
  - Figures as large as the slide allows. Where a report figure is unreadable at slide size (e.g. rq2_cross_family, rq2_knockout_fp_vs_tp, bench_baselines, rq3_detector_final), add a slide_* figure spec that shows only what the slide claims, at slide font sizes; report figure files must stay byte-identical.
  - A big-number callout or a simple method diagram drawn with native shapes is welcome where slides.md can express it simply; document any new slides.md syntax in the script docstring and test it.
- Content: keep the story and the claims of the current deck (with the review fixes from B3), trimmed for speaking. Same speaker order as the proposed split: Manush intro to RQ1, Adwait RQ2, benchmarks and RQ3, Vignesh RQ4 to the end. Every slide's notes start with `Time: m:ss (clock at end m:ss)` and `Speaker: <name> (proposed)`. Timed slides total at most 10:00, planned as 9:30 plus 0:30 slack (about 10-12 slides, about 3:10 per speaker); cut or merge slides rather than cram text. Keep the technical notes, which B8 turns into the spoken script.
- Integrity: numbers only as printed in reports/final/sections/*.md or RESULTS.md; the R2.5 statement stays on the RQ2 slide; null and negative results stay.
- Quick check: build the deck; check_report_numbers on slides.md; export every slide to PNG with PowerPoint COM into checks/b9/ plus a contact sheet; look at every slide image.
- Acceptance criteria:
  1. slides.pptx builds from slides.md; check_report_numbers on slides.md: 0 unmatched, 0 placeholders.
  2. In the exported PNGs, no text overflows or overlaps and every figure's text is readable; list per slide what was checked.
  3. Timed slides sum to at most 10:00 (from the notes), each with a Speaker line, ending with the closing slide.
  4. The 16 report figure files are byte-identical to HEAD; new slide_* figures are listed in figures/manifest.json with status ok.
  5. New or changed build_slides.py behaviour has tests; `.venv/Scripts/python -m pytest -q` and `ruff check vlmhall scripts tests demo` pass. If a failure is in a file owned by B5, rerun once and report it rather than fixing it.
- Dependencies: none
- Status: DONE (2026-11-24).
  - Builder: one theme in build_slides.py with new slides.md directives (Kind, Section, Footer, Callout, Flow), timing and style checks in the meta; 4 new slide figures (slide_rq2_depth, slide_rq2_fp, slide_bench, slide_rq3_pope); tests/test_build_slides.py (31 tests); 12 slides, 9:30 timed (3:10 per speaker), no Questions or backup slides, closing slide with paper, report and repository; check_report_numbers 365 tokens, 0 unmatched; pytest 1196/1; ruff clean; all figure files already in git match HEAD; PowerPoint export of all 12 slides in checks/b9/export.
  - Lead: looked at all 12 exported slides (readable, no overflow, figures large; model colours consistent). Slide 6 says masking "raises" log p(correct) with the magnitude (internvl 0.414, llava 0.209) while its figure plots the drop as negative; meaning is right, B8 may make the wording explicit.

## B10: Full report figure captions and Table 5 (found by B5)
- Type: WRITE
- Goal: report.pdf (the full technical report) shows no figure captions: every caption in reports/final/sections/*.md is the image's alt text (`![Figure N. ...](figures/x.png)`), which the renderer does not print. Table 5 runs off the right edge of page 10.
- Files (exclusive): reports/final/sections/*.md (caption and Table 5 markup only; no wording or number changes), reports/final/report.md, report.pdf, report.meta.json; scratch in checks/b10/.
- Refs: SPEC D2, D3, D4; B5 note (a bare `<img>` block that starts a page loses that page's text; keep images inside a paragraph, as `![]()` on its own line is).
- Approved deps: none
- Do: under every figure, a visible caption paragraph `**Figure N.** <the current alt text without the "Figure N." prefix>`, with a short alt text left in the image (e.g. `![Figure N](figures/x.png)`). Make Table 5 fit the page width (shorter column headers, a line break in long cells, or splitting the table), keeping every cell's text and number.
- Build: `.venv/Scripts/python scripts/build_report.py --src reports/final/sections/*.md --assembled reports/final/report.md --out reports/final/report.pdf`
- Quick check: check_report_numbers on report.md; render every page with pymupdf into checks/b10/ and look at each page that holds a figure or Table 5.
- Acceptance criteria:
  1. Every figure in report.pdf has its caption visible directly below it (list figure number and page).
  2. Table 5 fits within the page margins; no other table runs off the page (check every table page).
  3. check_report_numbers on report.md: 0 unmatched, 0 placeholders; the token count changes only by the caption text moving (same numbers).
  4. No page lost text (page word counts compared with the current report.pdf; differences explained).
  5. d4_all_ok; empty-box fills removed recorded; no grey bars.
- Dependencies: none
- Status: DONE (2026-11-24).
  - Builder: 13 alt-text captions moved to visible `**Figure N.**` paragraphs in 04_rq1, 05_rq2, 06_benchmarks, 07_rq3, 08_rq4 (reverse transform gives the old files exactly); Table 5 headers split; report.pdf 58 pages (was 57), d4_all_ok, 5786 empty-box fills removed; check_report_numbers 4374 tokens, 0 unmatched, same token multiset; captions on pages 10-46 (Figures 1-13); Table 5 now ends at 530.5 pt (was 558.6, clipped); +683 words = captions; pytest 1196/1; ruff clean.
  - Lead: looked at pages 10, 13, 39, 46 (captions under the figures; Table 5 inside the margin). Left as is: Table 7 (pp13-14) is 1.9 pt past the right margin but fully on the page.

## B8: Speaker script
- Type: WRITE
- Goal: the narration script for the recorded 10:00 video made from the B9 deck: what each speaker says on each slide, timed to the deck, plus a recording plan.
- Files (exclusive): reports/final/script.md, reports/final/script.pdf (+ script.meta.json), and the Notes sections of reports/final/slides.md (rebuild slides.pptx after). Scratch in checks/b8/.
- Refs: SPEC D2, D3, I1, I5, R2.5; the B9 deck; reports/final/sections/*.md.
- Approved deps: none
- Content:
  - script.md header: video length (at most 10:00), the proposed speakers (team decision pending), the speaking rate used (140 words per minute).
  - Per slide: number and title, speaker, time budget, the words to say (spoken English, short sentences), and a hand-off line at each change of speaker.
  - Numbers in digits exactly as on the slide or in RESULTS.md, never spelled out, so the number check covers them.
  - A recording plan: which slides each speaker records; two ways to record (one recorded video call with the deck shared, each speaker talking over their slides; or PowerPoint's Record per speaker with the notes as a teleprompter, then one export to MP4 with recorded timings and narrations); a short checklist (quiet room and headset mic, 1080p, final length at most 10:00, one rehearsal run with a timer).
  - A timing table (words, estimated time, cumulative clock per slide) computed by a short script in checks/b8/, not by hand.
- Each slide's Notes in slides.md: the spoken text first (after the Time and Speaker lines), the technical notes after it under "Details:".
- Quick check: check_report_numbers on script.md and slides.md; build script.pdf with build_report.py; rebuild slides.pptx.
- Acceptance criteria:
  1. 0 unmatched, 0 placeholders on script.md and slides.md.
  2. Every timed slide's words are within ±15% of its time budget at 140 wpm; the total estimated time is at most 9:30, leaving room for hand-offs under 10:00.
  3. Every slide of the deck appears in the script in the same order; the speaker changes match the slides' Speaker lines.
  4. The recording plan names each speaker's slides, matching the Speaker lines.
  5. script.pdf and slides.pptx build; pytest and ruff still pass.
- Dependencies: B9
- Status: DONE (2026-11-24).
  - Builder: reports/final/script.md (header, timing table, 12 slides with speaker, budget and hand-offs, recording plan with 2 options and a checklist), script.pdf (6 pages); slides.md Notes now Time, Speaker, spoken text, then "Details:"; slide 6 bullet reworded ("raises it, by ..."), numbers unchanged; slides.pptx rebuilt with the B9 command; 1218 words, 8:42 estimated against 9:30 (9:34 with every number read out), each slide 0.87-1.01 of its budget; check_report_numbers 0 unmatched; pytest 1196/1; ruff clean.
  - Lead: read the header, timing table and slides 1-4 of the script (spoken, numbers as on the slides).

## B11: Speaker split agreed (user, 2026-11-26)
- Type: WRITE
- Goal: the user agreed the speaker split ("keep me the first part"): Manush slides 1-4, Adwait 5-8, Vignesh 9-12, as proposed. Remove every "(proposed)" / "team decision pending" marking of the speakers from the deck and the script; no other change.
- Files (exclusive): tests/test_build_slides.py (the speaker expectations only; added 2026-11-26 after the first attempt), reports/final/slides.md (Speaker lines only), reports/final/slides.pptx, slides.meta.json; reports/final/script.md (header speaker line, per-slide Speaker lines, timing-table speaker column, recording plan wording), reports/final/script.pdf, script.meta.json. Scratch in checks/b11/.
- Refs: SPEC D2, D3; B8, B9.
- Approved deps: none
- Build: the commands recorded in reports/final/slides.meta.json and reports/final/script.meta.json.
- Quick check: check_report_numbers on slides.md and script.md; `grep -n -i "proposed\|pending" reports/final/slides.md reports/final/script.md` shows no speaker marking left; tests/test_build_slides.py passes.
- Acceptance criteria:
  1. No "(proposed)" or "decision pending" remains for speakers in slides.md or script.md; the split is exactly Manush 1-4, Adwait 5-8, Vignesh 9-12.
  2. check_report_numbers: 0 unmatched, 0 placeholders on both files.
  3. slides.pptx (12 slides, timing 9:30, 0 style warnings) and script.pdf rebuild; the diff touches only speaker wording.
  4. pytest tests/test_build_slides.py passes.
- Dependencies: none
- Status: DONE (2026-11-26).
  - Builder: "(proposed)" removed from the 12 Speaker lines (slides.md) and from script.md (header "Speakers (agreed)", Speaker lines, both tables, "Manush hosts the call"); tests/test_build_slides.py speaker expectations updated (reassignment 1 after the first attempt failed one test); slides.pptx 12 slides, 9:30, 0 style warnings; script.pdf 6 pages; check_report_numbers 0 unmatched; pytest 1196/1; ruff clean; compare log shows only speaker wording and footer changes.
  - Lead: grep finds no "proposed"/"pending" in slides.md or script.md; diff limited to the B11 files.

## Order
- Round 1: B1 + B2 (no shared files). Lead marks REVIEW.md. Round 2: B3 + B6 (no shared files). Round 3: B4. The lead regenerates figures/ after B6 and rebuilds the report after B3 and B6. Then the lead: verification, HANDOFF, commit and push.
- Round 4 (2026-11-24): B5 + B9 in parallel (no shared files; B5 changes no code; only B9 regenerates figures/). Then B8 after B9. Then the lead: verification, HANDOFF, commit and push.

## Integration (lead, 2026-11-23)
- check_report_numbers on reports/final/report.md + slides.md: 4732 tokens, 0 unmatched, 0 placeholders. report.pdf 57 pages, 13 figures, 0 renderer bars; slides.pptx 16 slides, 7 figures, 15:00 timing.
- Verification: pytest 1155 passed, 1 skipped; `ruff check vlmhall scripts tests demo` clean.
- Open: B5 (page-limit cut; REVIEW items 44-50) waits for the user's page limit; author order, presenters, A1, and the Geva / logit-lens citations wait for the user; teammates' section revisions not yet on GitHub.

## Integration (lead, 2026-11-24)
- check_report_numbers on report.md + paper.md + slides.md + script.md: 5142 tokens, 0 unmatched, 0 placeholders.
- Verification: pytest 1196 passed, 1 skipped; `ruff check vlmhall scripts tests demo` clean. Report figure files unchanged in git (only make_figures.log and manifest.json change; 8 new slide_* files).
- Deliverables: paper.pdf 8 pages (submission), report.pdf 58 pages (full technical report, captions visible), slides.pptx 12 slides at 9:30, script.pdf 6 pages. The PDFs are rebuilt on the committed tree so their footers name a clean commit.
- Open: author order and the speaker split (proposed); repository link on the closing slide (if the repo is public); A1; Geva / logit-lens citations; teammates' revisions (now of the paper sections, reports/final/paper/); recording the video; Table 7 of the full report 1.9 pt past the margin.

## Teammate pull requests
- PR #3 (Adwait, "RQ2 margin-matched FP vs TP", commits acf275d, f280783 of Nov 21; main 59ec56b merged in e1517fd on Nov 27). Lead review 2026-11-27: adds vlmhall/matching.py (the RQ1 matching functions moved unchanged), scripts/analyze_rq2_margin_matched.py, tests/test_rq2_margin_matched.py, results/<m>/rq2/rq2_margin_matched_pope_rq2_300{,_bins10}.{csv,meta.json} and 66 RESULTS.md rows; no existing file in results/ changed. In a scratch copy of the PR: all 12 analyses rerun (RQ1 matched x6, RQ2 matched x6) give byte-identical CSVs to the committed ones (the refactor leaves every RQ1 number unchanged); pytest 1197 passed, 4 skipped; ruff clean; spot-check qwen layer 3 gap_shift matched -0.00763624 [-0.0130229, -0.00175265] = its RESULTS row. Fast-forward onto main possible. MERGED 2026-11-27 (user: "merge it"): main fast-forwarded to e1517fd.
  - Finding: on the primary signed gap-shift metric, matched layers whose CI excludes 0 drop to 3/36 (qwen), 4/28 (internvl), 2/32 (llava), near the chance counts 1.8/1.4/1.6; on the drop metric many layers remain (18/36, 16/28, 21/32).
  - Caveat for any text that uses it: the lowest-margin FP bins have no TP in qwen and internvl (TP per bin 0/0/11/11/47 and 0/0/4/5/34), so the matched contrast drops those FP (qwen uses 14 of 24 FP, internvl 28 of 47); fewer significant layers is partly lower power.

## Incident log
(task | cause | action)
- B5 | MuPDF drops a page's text when a bare `<img>` HTML block starts that page | paper wraps each image in a paragraph; noted in B10 for the full report.
- B11 | tests/test_build_slides.py pins the deck's "(proposed)" speaker lines (lines 339, 354) and was not in B11's Files; 1 test failed | Files widened to that test file; same builder continues (reassignment 1).
- B5 | full report figure captions exist only as image alt text, which is not printed (missed by B2 and the lead's integration); Table 5 runs off page 10 | fix task B10.
