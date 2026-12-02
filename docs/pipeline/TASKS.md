# TASKS: Buffer phase (review, polish, presentation; PLAN "Buffer (Nov 15 - Dec 10)"). Planned 2026-11-23
Status: STARTED 2026-11-23 on the user's "go" (the lead's proposal: fix the PDF grey bars, condense to the course page limit once known, merge and check teammates' revisions, final number check and rebuild, rehearsal-ready slide pass). This approves B1-B4, no package installs, and commits plus a push of main (standing approval 2026-11-15). No runs.
2026-11-24, user: "6-8 pages and also can you start preparing the script, slide deck". This sets the page limit (B5 unblocked) and adds B9 (presentation deck) and B8 (speaker script). Lead defaults, stated to the user: the 6-8 page paper is a new short report (reports/final/paper.pdf) built from its own section files, at most 8 pages including references so it fits however the limit is counted; the 57-page report.pdf stays as the full technical report the paper points to. Speakers are proposed from the team doc's section owners (Manush: intro to RQ1; Adwait: RQ2, benchmarks, RQ3; Vignesh: RQ4 to the end) until the team decides.
2026-11-24, user (later): "talk length is 10 mins and we 3 have to make a video presentation from slide deck". B9 and B8 changed to a recorded 10:00 video by the three speakers: at most 10:00 of timed slides (9:30 planned), no Questions or backup slides, a closing slide, and a recording plan in the script. B9 was told by message while running.
2026-11-26, user: "you can divide the script anyway you like just keep me the first part". Speaker split agreed: Manush slides 1-4, Adwait 5-8, Vignesh 9-12 (B11).
2026-11-30, user: course announcement screenshots + the report template zip; "verify everything that you made for deliverables and then create everything that is missing and at last check and verify the submittables and update deliverables folder and delete older ones". New requirements in CONTEXT.md (2026-11-30). Lead check of the existing deliverables against them: paper.pdf is not in the LaTeX template (headings differ) -> B14; deck has 12 slides / 9:30, needs ~5-6 slides / 5-7 min with a midterm-roadblocks slide -> B13; no code zip -> B12; no TeX engine on this machine (pdflatex, tectonic, MiKTeX not found) -> asked the user. Round 5 = B12 + B13 in parallel, then B14. The deletion of the old files in deliverables/ is approved by this message.
2026-11-30, user: compile on Overleaf through Claude in Chrome ("you can use claude in chrome to access overleaf from bookmark"); later: "if you want you can download latex compiler if overleaf limit reaches and then delete compiler after completing everything". Fallback approved only if Overleaf's limit is hit: Tectonic 0.17.0 (official GitHub release, tectonic-0.17.0-x86_64-pc-windows-msvc.zip, 21.1 MB) into tools/tectonic/ (git-ignored), deleted with its package cache after the deliverables are final.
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

## B12: Submission packaging tools (LaTeX build, Overleaf zip, .tex number check, code zip)
- Type: BUILD
- Goal: tools for the Nov 30 submission format (CONTEXT.md 2026-11-30): build the course-template LaTeX report into a PDF and an Overleaf-ready zip, check its numbers, and package the code as a zip.
- Files (exclusive): scripts/build_latex_report.py (new), scripts/make_code_zip.py (new), scripts/check_report_numbers.py, tests/test_build_latex_report.py (new), tests/test_make_code_zip.py (new), tests/test_check_report_numbers.py (or the existing test file for the checker; add to it); scratch in checks/b12/. Do not create or edit anything under reports/ (B13 edits reports/final/slides* and script* in parallel; B14 writes reports/final/latex/ later).
- Refs: SPEC D2, D3, D4, I1; the course template, extracted read-only at C:/Users/Manush/AppData/Local/Temp/claude/996ea9225ccda9f7/2b53bbf8-3087-4732-a35b-a87b32b3d15c/scratchpad/template_extract/ (main.tex, bibliography/sample.bib, figures/placeholder.jpg): 12pt article, `\graphicspath{{figures/}}`, `\bibliography{bibliography/...}` with `\bibliographystyle{plain}`.
- Approved deps: none. No TeX engine is installed yet (the user decides); the build must work without one.
- build_latex_report.py: `--src reports/final/latex` (folder with main.tex and bibliography/*.bib) `--out reports/final/final_report.pdf --zip reports/final/final_report_overleaf.zip`:
  - Collect every `\includegraphics` target, resolve it in the source folder or in figures/ (the repo's make_figures.py output; D4: no figure from anywhere else), and copy the files into the zip's figures/ so the zip is an Overleaf project that compiles as uploaded (main.tex, bibliography/, figures/). A main.tex may set `\graphicspath{{figures/}{../../../figures/}}` so it also compiles in place.
  - Compile when an engine exists: tectonic (PATH or tools/tectonic/tectonic.exe), else pdflatex + bibtex (pdflatex, bibtex, pdflatex, pdflatex) on PATH; compile in a temp copy of the zip content so the zip and the PDF come from the same files. Without an engine: write the zip, skip the PDF, say so and exit 0 with `pdf_built: false` in the meta.
  - Meta (vlmhall.io.write_meta, next to --out): command, git commit and dirty flag, engine and version, page count (pymupdf), figures with D4 status (each in figures/manifest.json with status ok), section headings found in main.tex in order, LaTeX warnings count (undefined references or citations, overfull boxes over 1 pt) from the log.
  - `--expect-sections` option (default: the template's 8 headings in order) and `--max-pages 8 --min-pages 6`: the meta records pass/fail of each; nonzero exit when a check fails and a PDF was built.
- check_report_numbers.py: accept .tex sources. Mask what is not prose: comments (`%` not preceded by `\`), the preamble before `\begin{document}`, command names, the arguments of \label \ref \eqref \cite* \url \href(first arg) \includegraphics \input \bibliography* \graphicspath, optional args `[...]` of \includegraphics and environments, tabular column specs, length arguments (\vspace, \hspace, width=...), and `\texttt{...}` / `\verb|...|` (the LaTeX counterpart of Markdown code spans: constants that are not results). `\%` reads as a percent sign; numbers inside math are checked like prose. Markdown behaviour must not change (existing tests unchanged and passing).
- make_code_zip.py: `--out <zip>`; contents = `git ls-files` (read-only git), read from the working tree; record `dirty` in the meta when `git status --porcelain` is not empty. Excluded: .claude/; files under results/ larger than `--max-result-mb` (default 2); nothing else unless the builder reports why. Add ZIP_CONTENTS.md at the zip root: what is included, every excluded file with its size and the reason, and that the excluded per-row files are regenerated by the commands in README.md. Put everything under one top folder (looking_without_seeing/). Meta: file count, total and zip size, excluded list.
- Tests: tiny fixtures only, no TeX engine and no git needed (inject the file list / engine runner).
- Quick check: `.venv/Scripts/python scripts/make_code_zip.py --out checks/b12/code.zip` (report size and excluded count); build_latex_report.py on a copy of the template in checks/b12/ (zip written; PDF skipped with no engine); check_report_numbers on a small .tex sample with a registered and an unregistered number.
- Acceptance criteria:
  1. The template copied to checks/b12/ gives a zip whose main.tex, bibliography/ and figures/ match an Overleaf upload layout; meta records pdf_built false and the 8 headings found.
  2. check_report_numbers on .tex flags an unregistered number in prose and ignores preamble, labels, cites, lengths and \texttt; all existing checker tests pass.
  3. The code zip opens, has looking_without_seeing/README.md, excludes .claude/ and results files over the limit, lists them in ZIP_CONTENTS.md; size reported.
  4. `.venv/Scripts/python -m pytest -q` and `ruff check vlmhall scripts tests demo` pass.
- Dependencies: none
- Status: DONE (2026-11-30).
  - Builder: build_latex_report.py (Overleaf zip, engine detection tectonic / pdflatex+bibtex, meta with headings, pages, warnings, D4), check_report_numbers.py .tex support (mask_tex by suffix; Markdown path unchanged), make_code_zip.py (git ls-files, ZIP_CONTENTS.md, one top folder); 3 test files (8 LaTeX checker tests added). Code zip: 867 files, 95.88 MB unzipped, 29.74 MB zipped, 33 excluded (3 .claude/, 30 results/ over 2 MB). Template build: 8 headings found, pdf_built false, exit 0. pytest 1243 passed, 1 failed (test_build_slides reads slides.md, which B13 is rewriting), 1 skipped; ruff clean. reference/lws_harness has 5 files over 2 MB (largest 9.47 MB), included.
  - Lead: code zip has looking_without_seeing/ with README.md and ZIP_CONTENTS.md, no .claude/; the .tex sample flags 77777 in prose and ignores \vspace, \texttt and the comment. The failing slide test is rechecked after B13.

## B13: Deck and script for the 5-7 minute video
- Type: BUILD + WRITE
- Goal: replace the 12-slide 10:00 deck and script with the course format (CONTEXT.md 2026-11-30): 6 slides for a 5-7 minute recorded video by the three members.
- Files (exclusive): reports/final/slides.md, slides.pptx, slides.meta.json; reports/final/script.md, script.pdf, script.meta.json; scripts/build_slides.py and tests/test_build_slides.py (only as the new deck needs; update tests that pin the old 12-slide content); scripts/make_figures.py, tests/test_make_figures.py and figures/ only to add a slide_* FigureSpec if a slide needs one (SLIDE_STYLE; existing figure files byte-identical). Scratch in checks/b13/. Do not edit scripts/check_report_numbers.py (B12) or anything under reports/final/latex/.
- Refs: SPEC D2, D3, D4, I1, I5, R2.5; TASKS B8, B9, B11 (the theme, directives, notes format and build commands in slides.meta.json / script.meta.json); midterm roadblocks: reports/midterm/report.md sections 5.6, 6 and 7 (and slides.md last slide); how they were solved: reports/final/sections/*.md, reports/final/paper/*.md, HANDOFF.md; the RQ2 margin-matched result: TASKS "Teammate pull requests" (finding + caveat) and its RESULTS.md rows (rq2_margin_matched_*).
- Slides (one each, in this order; titles are one-line claims):
  1. Title & motivation (title, authors, CSE 590; the problem in one line and the four questions in short form). Speaker: Manush, 1:00.
  2. Method: one diagram (Flow), the pipeline from question + image to logit-scored yes/no, counterfactual images (RQ1), layer knockout (RQ2), detector (RQ3), decoding fixes vs a yes-rate control (RQ4). Speaker: Manush, 0:45 (course: 30-45 s).
  3. Solutions for the midterm roadblocks: 3-4 roadblocks named in the midterm report, each with what we did and its outcome (e.g. margin confound -> margin-matched FP vs TP for RQ1 and now RQ2; few FP per split -> qwen on all 9000 questions and pooled cluster bootstrap; POPE-only scope -> AMBER and CHAIR; RQ3/RQ4 planned -> done). Speaker: Adwait, 1:00.
  4. Final results I: RQ1 and RQ2 (one figure, e.g. slide_rq1; RQ2 in one line incl. the margin-matched knockout with its caveat). Speaker: Adwait, 1:10.
  5. Final results II: benchmarks, RQ3 and RQ4 (one figure, e.g. slide_rq4 or slide_rq3_pope, plus a callout). Speaker: Vignesh, 1:10.
  6. Conclusion and future scope (main takeaway; 2-3 future directions grounded in the reports' limitations and next steps; where the paper and code are). Speaker: Vignesh, 0:55.
  Planned total 6:00 (inside 5:00-7:00, with slack for hand-offs).
- Each slide's notes: `Time: m:ss (clock at end m:ss)`, `Speaker: <name>`, the spoken text, then "Details:". Body text at least 18 pt; at most 3 bullets per slide with a figure; no Questions or backup slides.
- script.md (rewrite): header (video 5-7 min, planned 6:00; speakers Manush 1-2, Adwait 3-4, Vignesh 5-6; 140 wpm), timing table computed by a script in checks/b13/, per slide the words to say with hand-offs, the recording plan and checklist as before but with the new length (final video 5:00-7:00).
- Integrity: numbers only as printed in reports/final/sections/*.md, paper/*.md or RESULTS.md; R2.5 stays on the RQ2 content; null and negative results stay; the RQ2 matched result carries its caveat (lowest-margin FP bins have no TP; qwen uses 14 of 24 FP, internvl 28 of 47).
- Quick check: build the deck and script with their recorded commands; check_report_numbers on slides.md and script.md; export every slide to PNG with PowerPoint COM into checks/b13/ and look at each.
- Acceptance criteria:
  1. 6 slides in the order above; timed total between 5:00 and 7:00 (planned 6:00); slide 2 at most 0:45; speakers exactly Manush 1-2, Adwait 3-4, Vignesh 5-6.
  2. check_report_numbers: 0 unmatched, 0 placeholders on slides.md and script.md.
  3. Exported PNGs: no overflow or overlap, figures readable; list per slide what was checked.
  4. Script words per slide within ±15% of the budget at 140 wpm; estimated total within 5:00-6:30.
  5. Existing report figure files byte-identical; pytest and ruff pass.
- Amendment (2026-11-30, sent to the running builder): midterm grading feedback (user): "Presentation structure and visuals: 8/10 ... make the slides less heavy on text for your final presentation (e.g., add qualitative examples)". So: at most about 25 words of visible text besides the title on figure slides; slide 3 as a compact roadblock -> fix -> outcome layout; a new `slide_qualitative` figure spec (real POPE image via vlmhall.data.pope from the local HF cache, numbers only from results/ rows registered in RESULTS.md, example chosen by a stated deterministic rule, D4 note in the manifest; tests with a fake image) used on slide 1 and/or slide 4.
- Dependencies: none
- Status: DONE (2026-11-30).
  - Builder: 6 slides, 6:00 timed (Manush 1-2, Adwait 3-4, Vignesh 5-6), figure slides 25-28 words, slide 3 a 4-row roadblock/fix/outcome grid; script.md rewritten (5:47 estimated at 140 wpm; timing table from checks/b13/sync_script.py); build_slides.py: stacked Flow rows, Columns headings, cards, title-slide picture, word limit 28; new slide_qualitative figure (qwen FP "backpack" vs TP "person" on COCO_val2014_000000418471, popular split, lower-median-FP rule; pixels from the POPE dataset, D4 note in the manifest); tests updated (old 12-slide pins replaced); pytest 1247 passed, 1 skipped; ruff clean; check_report_numbers 0 unmatched on slides.md and script.md; existing figure files byte-identical.
  - Lead: recomputed the selection rule and the four p(yes) values from results/qwen/rq1/rows.csv (190 FP; question 1962 popular 0.7257093790749188 / 0.7042761474402464; question 1957 0.9964247427722362 / 0.4786268856822957; question_id repeats across splits) and registered them in RESULTS.md (last row). Looked at all 6 exported slides: readable, no overflow; the RQ3 caveat (detector equals confidence among "yes" answers) is in slide 5's spoken text.

## B14: Final report in the course LaTeX template
- Type: WRITE
- Goal: the submission report (CONTEXT.md 2026-11-30) in the course template: reports/final/latex/main.tex + bibliography/references.bib -> reports/final/final_report.pdf (6-8 pages) and final_report_overleaf.zip, built with B12's build_latex_report.py.
- Files (exclusive): reports/final/latex/ (create: main.tex started from the template, bibliography/references.bib); reports/final/final_report_overleaf.zip (+ the meta B12's script writes); README.md (only the layout row for reports/ and the "Regenerating tables, figures, the report and the slides" section: add the LaTeX report build, the Overleaf zip, the code zip command, and say the course submission is final_report.pdf, the 6-slide deck and the code zip); scratch in checks/b14/. The PDF (reports/final/final_report.pdf) comes from Overleaf (user 2026-11-30: "you can use claude in chrome to access overleaf"): the lead uploads the zip, compiles, and sends back page count and log warnings; the builder fixes and rebuilds the zip.
- Refs: SPEC D2, D3, D4, I1, I5, R2.5; CONTEXT.md 2026-11-30; the template (read-only copy: C:/Users/Manush/AppData/Local/Temp/claude/996ea9225ccda9f7/2b53bbf8-3087-4732-a35b-a87b32b3d15c/scratchpad/template_extract/main.tex); source text, already checked: reports/final/paper/*.md (8-page paper), reports/final/sections/*.md (full report); TASKS B5 ("Must keep"); RQ2 margin-matched: TASKS "Teammate pull requests" and RESULTS.md 3447-3512; midterm roadblocks: reports/midterm/report.md 5.6, 6, 7 (Challenges must agree with B13's slide 3: reports/final/slides.md).
- Approved deps: none (no TeX engine locally; use only packages Overleaf's TeX Live has: e.g. booktabs, tikz, xcolor, caption, natbib not needed).
- Template rules (course): keep `\documentclass[12pt]{article}`, the margin settings and the bibliography style (plain, BibTeX); do not change the section headings: Abstract, then `\section{Introduction}`, `\section{Related Works}`, `\section{Method}`, `\section{Implementation Details}`, `\section{Results}`, `\section{Conclusion}`, `\section{Challenges Experienced}`, `\section{Broader Impact and Limitations}`, in that order; subsections are free. Remove every bold instruction paragraph, `\lipsum` and the template examples. No spacing hacks (no negative \vspace, no font shrinking of body text); tables may use \small. `\graphicspath{{figures/}{../../../figures/}}`.
- Front: title "Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models"; authors Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa (paper order); abstract at most 200 words.
- Content per heading (condense from paper/*.md; the full report fills gaps):
  - Introduction: motivation, problem, how prior work approaches it (one sentence each), our approach, RQ1-RQ4, contributions.
  - Related Works: subsections by theme (benchmarks; language priors and visual reliance; attention, knockout and interpretability; decoding-time mitigation).
  - Method: a method figure drawn in TikZ (question + image -> VLM -> logit yes/no score; counterfactual images -> RQ1 reliance; layer knockout -> RQ2; features -> RQ3 detector; VCD/PAI vs a yes-rate control -> RQ4), matching B13's slide 2; subsections for scoring, counterfactual conditions and reliance metrics, margin matching, knockout, detector, decoding interventions. R2.5 sentence here or in Results.
  - Implementation Details: models and checkpoints, precision (internvl fp32 for RQ2), canvas and prompt, datasets and manifests with sizes (POPE, AMBER, CHAIR-500), statistics (cluster bootstrap by item_key), detector training choices, hardware (RTX 5070 Ti 12 GB; Kaggle T4 x2 for llava), code and tests (from README / HANDOFF).
  - Results: baselines, RQ1 (raw then matched), RQ2 (incl. the margin-matched knockout and its caveat: lowest-margin FP bins have no TP; qwen uses 14 of 24 FP, internvl 28 of 47; fewer significant layers is partly lower power), benchmarks, RQ3, RQ4; null and negative results stay.
  - Conclusion: the main takeaway.
  - Challenges Experienced: the midterm roadblocks and how each was addressed (same set as slide 3), plus the engineering ones (internvl fp16 NaN -> fp32; llava compute -> Kaggle; fp16 logit resolution).
  - Broader Impact and Limitations: broader view (evaluating mitigations against greedy and a yes-rate control; reliability of small VLMs), the "Must keep" limitations of B5 with RQ2 now matched (state its caveat instead of "not matched"), what we could not explore (multi-layer knockout, llava AMBER VCD/PAI, larger models).
- At most 4 figures from figures/ (report figures, not slide_*; exception: B13's qualitative example figure may be used in Results for the template's "qualitative result discussions", if it reads well at text width) plus the TikZ method figure; at most 3 tables. References: BibTeX entries for exactly the works cited, from 09_references.md / 12_references.md (keep the full report's handling of the Geva et al. 2023 and logit-lens citations).
- Page budget: 6-8 pages in total including references (letter, 12pt: about 600-650 words per full text page). Aim for about 7.5 pages; the lead's Overleaf compile is the judge.
- Integrity: every number copied as printed from paper/*.md, sections/*.md or RESULTS.md; non-result constants (0.5, 448, prompt text) in \texttt{} so the checker masks them as Markdown code spans are masked.
- Quick check: `.venv/Scripts/python scripts/build_latex_report.py --src reports/final/latex --out reports/final/final_report.pdf --zip reports/final/final_report_overleaf.zip` (zip only, no engine); check_report_numbers on reports/final/latex/main.tex; check that every \ref has a \label, every \cite key is in references.bib and every figure resolves (the meta). Then report DONE-PENDING-COMPILE; the lead compiles on Overleaf and messages you the page count and warnings to fix.
- Acceptance criteria:
  1. Headings exactly the template's, in order; no template instruction text or lipsum left.
  2. check_report_numbers on main.tex: 0 unmatched, 0 placeholders.
  3. Overleaf compile (lead): 6-8 pages including references, no undefined references or citations, no overfull box over 1 pt that is visible in the PDF.
  4. Every "Must keep" item present (list its line in main.tex); the Challenges section agrees with slide 3.
  5. Zip builds with every figure D4 ok; reports/final/paper/, sections/ and report.pdf unchanged.
- Compile v1 (lead, Overleaf via Chrome, 2026-11-30): project "Looking Without Seeing: ..." created from final_report_overleaf.zip in the user's Overleaf; TeX Live 2026 pdfTeX: 8 pages, 0 errors, 2 warnings (OMS/cmtt font: \textbackslash in \texttt), no over/underfull boxes, no undefined refs/cites; page 8 about half free. PDF in checks/b14/v1/. Sent back: fontenc fix; `\const{}` (normal font) for non-result constants with the checker masking it (Files widened: scripts/check_report_numbers.py, tests/test_check_report_numbers.py); add the qualitative figure in RQ1; Figure 2 at full width if it fits.
- Compile v2 (lead, 2026-11-30): main.tex replaced in the same Overleaf project, figures/slide_qualitative.pdf added: 8 pages, 0 errors, 0 warnings, no over/underfull or undefined lines; all 8 pages looked at (headings in order; Figures 1-3, Table 1 inside the margins; references fill page 8, so no room left). Challenges section = slide 3's four roadblocks + engineering. Recompiled after moving the figure into figures/: still 8 pages. PDF in checks/b14/v2/; builder copies it to reports/final/final_report.pdf and records the compile in the meta.
- Dependencies: B12 (build_latex_report.py, .tex number check). B13 runs in parallel (no shared files): the builder reads slides.md as it stands; the lead checks the Challenges section against the final slide 3 and adds the qualitative figure in a follow-up message if B13 produces one.
- Status: DONE (2026-11-30).
  - Builder: main.tex in the template (8 headings in order, TikZ method figure, qualitative Figure 2, rq1_confidence_matched Figure 3 at full width, RQ4 Table 1, RQ2 margin-matched result with its caveat), references.bib (17 entries, all cited), `\const{}` for non-result constants (checker masks it; 1 new test); README reports/ row and submission/LaTeX/code-zip commands; final_report.pdf = byte copy of the Overleaf v2 output, meta records the Overleaf compile (8 pages, 0 warnings, sha256 of PDF and main.tex). check_report_numbers main.tex 220 tokens, 0 unmatched; pytest 1248/1; ruff clean. paper/, sections/, report.md, report.pdf unchanged.
  - Lead: two Overleaf compiles (v1 8 pages + 2 font warnings -> fixes; v2 8 pages, 0 warnings); final_report.pdf byte-identical to the v2 output; all pages looked at.

## Integration (lead, 2026-11-30)
- check_report_numbers on latex/main.tex + slides.md + script.md + report.md + paper.md: 5164 tokens, 0 unmatched, 0 placeholders (registry 32768 numbers, incl. the qualitative example row).
- Verification: pytest 1248 passed, 1 skipped; `ruff check vlmhall scripts tests demo` clean.
- Submittables against the Nov 30 announcement: (1) report final_report.pdf, course template, 8 headings unchanged, 8 pages incl. references, Overleaf-compiled, file named per member in deliverables/ (LastName_FirstName_SBUID; the user's copy only, SBUID kept out of git); (2) code zip from make_code_zip.py on the clean commit; (3) slides.pptx: 6 slides (title & motivation, method diagram 0:45, midterm roadblocks, results x2, conclusion & future scope), qualitative example, at most about 28 words of text per figure slide; (4) video: to be recorded by the team from script.pdf (6:00 planned, inside 5-7 min).
- Overleaf: the user's account has the project "Looking Without Seeing: ..." matching reports/final/latex (main.tex, bibliography/, figures/). Tectonic fallback not needed (not downloaded).

## B15: Submission deck without speaker notes (user, 2026-11-30)
- Type: BUILD
- Goal: user: "clear the notes from original ppt". The submitted deck must carry no speaker notes; the deck with notes stays for recording (the user records with PowerPoint's recorder from a copy of it; teammates record into that copy).
- Files (exclusive): scripts/build_slides.py (add a `--no-notes` option: build the same slides without writing any notes slide), tests/test_build_slides.py, reports/final/slides_submission.pptx (+ its meta, new), README.md (only the slides bullet of the regenerating section: the submission-deck command). Scratch in checks/b15/. reports/final/slides.md, slides.pptx and slides.meta.json stay byte-identical.
- Refs: SPEC D2, D3; B9/B13 (build_slides.py directives, timing checks); slides.meta.json (the build command).
- Approved deps: none.
- Build: the slides.meta.json command plus `--no-notes --out reports/final/slides_submission.pptx`. Timing and style checks still run from slides.md (the meta records them); only the notes are not written.
- Quick check: python-pptx: every slide of slides_submission.pptx has `has_notes_slide == False` and the package has no notesSlide or notesMaster parts; slide count 6. PowerPoint COM export of both decks to PNG into checks/b15/: every slide pixel-identical between slides.pptx and slides_submission.pptx (report the max pixel difference).
- Acceptance criteria:
  1. slides_submission.pptx: 6 slides, no notes (no notesSlide parts), slides render pixel-identical to slides.pptx.
  2. slides.md, slides.pptx, slides.meta.json unchanged (sha256 before/after).
  3. A test covers `--no-notes` (no notes slides in the output, same slide count and shapes as the default build).
  4. `.venv/Scripts/python -m pytest -q` and `ruff check vlmhall scripts tests demo` pass; check_report_numbers on slides.md still 0 unmatched.
- Dependencies: none
- Status: DONE (2026-11-30).
  - Builder: `--no-notes` in build_slides.py (meta field notes_written; timing and lint still read the source notes); test for it; reports/final/slides_submission.pptx (+ meta): 6 slides, no notes parts; PowerPoint PNG export max pixel difference 0 on all 6 slides vs slides.pptx; slides.md/.pptx/.meta sha256 unchanged; README slides bullet + the submission sentence; pytest 1250 passed, 1 skipped; ruff clean; check_report_numbers slides.md 0 unmatched.
  - Lead: python-pptx: slides_submission.pptx 0 notes parts, has_notes_slide False on all 6; slides.pptx still has its notes (14 parts). deliverables/Looking_Without_Seeing_Slides.pptx replaced with the notes-free deck. The user's recording copy (Recording.pptx, outside the repo) keeps the notes for the teleprompter. User's own recording (slides 1-2) checked from frames: 1920x1080, 1:36, sharp, no borders.

## Round 6 (2026-12-02): PR #5 (llava AMBER), Vignesh's proposed fix, final check
User, 2026-12-02: "ok merge adwait's pr i think it has the llava tested on amber. update the docs and deliverables folder. If possible can you not change the slides 1,2 as I have already made the video ... vignesh proposed a fix in the report look into it. If there is a genuine fix, fix it if not then ignore the proposed fix ... at last check and verify every deliverable is up to date and ready to be submitted."
- PR #5 (Adwait, head 6d7bd62, on main 41f2323): R22 run on Kaggle Dec 1 (llava AMBER disc + gen with VCD and PAI), imported, scored, rq4_full rerun, RESULTS rows, report/paper/LaTeX/deck/script updated. Lead review in a scratch worktree: 4 row sets 14216/14216/1004/1004, keys equal to the manifests, 0 NaN, 0 duplicates, import validation passed; `run_bench.py --score-only` re-scoring gives identical scores (only env and the manifest's absolute path differ); `analyze_rq4_full.py --model qwen --model llava --data-cache checks/data_cache` reproduces rq4_full.csv byte-identical; vs main only the 64 llava AMBER rows changed (status missing -> filled); spot-check from rows: llava AMBER disc accuracy VCD 78.31 vs greedy 80.93 = -2.62 (registered -0.026238); PAI AMBER gen CHAIR 0.0779 vs 0.0898 = -1.19 points (registered). Deck: slides 1-2 XML and media byte-identical to 41f2323 (the user's recorded video stays valid); slides 3 and 5 text changed. MERGED 2026-12-02 (fast-forward to 6d7bd62).
- Vignesh's proposed fix (user upload, a PDF compiled from the pre-PR main.tex): page-by-page text diff vs final_report.pdf shows (1) the date (\today), (2) a line break around the prompt (his TeX build's layout, no source change), (3) Limitations: adds "FP and TP also differ in ground truth (object absent vs present), which margin matching cannot remove." and deletes "We could not explore multi-layer knockout, llava's AMBER runs with VCD and PAI, or larger models." Lead decision: (3a) is a genuine, unstated confound of the RQ1 primary contrast (FP = absent object, TP = present object; removing the image removes real evidence only for TP; matching on margin does not touch it) -> adopt in the LaTeX report and the full report; (3b) the "could not explore" sentence stays (the template asks for it), without llava AMBER (now run); (1)-(2) ignored.

## B16: Report limitation (Vignesh) after PR #5
- Type: WRITE
- Files (exclusive): reports/final/latex/main.tex (Limitations paragraph only); reports/final/final_report_overleaf.zip (+ meta via build_latex_report.py); reports/final/sections/09_discussion_limitations.md (one bullet), reports/final/report.md, report.pdf, report.meta.json (rebuild with the command in report.meta.json); scratch in checks/b16/.
- Do: in main.tex Limitations, after "...with 47 and 44 FP for internvl and llava." insert "FP and TP also differ in ground truth (object absent vs present), which margin matching cannot remove." Replace "We could not explore multi-layer knockout or larger models; llava's AMBER runs with VCD and PAI were made after the freeze." with "We could not explore multi-layer knockout or larger models." Nothing else in main.tex. In sections/09, add the same limitation as one bullet next to the matching caveat (RQ1 FP vs TP), in the section's style.
- Quick check: check_report_numbers on latex/main.tex and report.md (0 unmatched); build_latex_report.py zip (no engine; it rewrites final_report.meta.json with pdf_built false, which the lead's Overleaf compile then replaces via checks/b14/record_overleaf_pdf.py); report.pdf rebuilt, page count reported.
- Acceptance: the two sentences exactly as above; numbers 0 unmatched; zip main.tex = source; report.pdf builds. Report DONE-PENDING-COMPILE; the lead compiles on Overleaf (page limit 8) and sends back the PDF path to record.
- Builder (first pass): both sentences in; sections/09 bullet under "Confounds that remain"; report.pdf 59 pages; check_report_numbers main.tex + report.md 4794 tokens, 0 unmatched; pytest 1250 passed, 1 skipped.
- Compile v3 (lead, Overleaf, 2026-12-02): the Overleaf main.tex was still the v2 upload (20264 chars, no external edits) -> replaced; TeX Live 2026: 0 errors, 0 warnings, no over/underfull, but 9 pages (only reference [17] on page 9). Sent back: drop the Limitations clause that repeats the RQ4 paragraph (PAI-greedy, qwen length), tighten one more repeated sentence if needed.
- Builder (trim): Limitations keeps only "and internvl was not run in RQ4" of the clause that repeated the RQ4 paragraph (PAI-greedy and the qwen length caveat stay in RQ4); Broader impact "flagged cheaply; mitigations must beat greedy and a yes-rate control"; check_report_numbers main.tex 236 tokens, 0 unmatched.
- Compile v4 (lead, Overleaf): 8 pages, 0 errors, 0 warnings, no over/underfull or undefined lines; pages 5, 7, 8 looked at (RQ4 paragraph with llava AMBER, Table 1 with the llava AMBER disc row inside the margins, Limitations with the ground-truth sentence, references end on page 8). PDF checks/b16/v4/overleaf.pdf -> final_report.pdf (builder records it).
- Status: DONE (2026-12-02). final_report.pdf byte-identical to the Overleaf v4 output; meta records the compile.

## Integration (lead, 2026-12-02)
- check_report_numbers on latex/main.tex + slides.md + script.md + report.md + paper.md: 5411 tokens, 0 unmatched, 0 placeholders (registry 33042 numbers). Script timing: 824 words, 5:53 estimated against 6:00.
- Verification: pytest 1250 passed, 1 skipped; ruff clean.
- Submittables: final_report.pdf 8 pages (Overleaf, 0 warnings, template headings unchanged); slides_submission.pptx 6 slides, 0 notes parts, slides 1-2 byte-identical to the deck the user recorded from; code zip from the final clean commit; video: Manush slides 1-2 recorded (1:36), Adwait 3-4 and Vignesh 5-6 to record into deliverables/Recording_v2.pptx, then export Full HD with recorded timings and narrations.

## B17: Recording file with the updated slides 3-6 (for Adwait and Vignesh)
- Type: BUILD (one-off, PowerPoint COM; no repo code)
- Why: the user's deliverables/Recording.pptx (deck copy with notes; the user's narration on slides 1-2 from PowerPoint's recorder) was made before PR #5, so its slides 3 and 5 carry the old text. Teammates record slides 3-6 into it; the video must show the submitted slides.
- Files (exclusive): deliverables/Recording_v2.pptx (new; the only file a builder may write in deliverables/), scratch in checks/b17/. Read only: deliverables/Recording.pptx (never modify or move it; it may be open in the user's PowerPoint: copy it to checks/b17/ first and work on the copy), reports/final/slides.pptx.
- Do: open the copy via PowerPoint COM (the user's PowerPoint may be running: do not close or touch the user's open presentations), delete slides 3..end, `Slides.InsertFromFile(<abs path of reports/final/slides.pptx>, 2, 3, 6)`, SaveAs deliverables/Recording_v2.pptx, close only that presentation.
- Checks: 6 slides; slides 1-2 of Recording_v2 keep the user's narration (same audio media hashes and timing/transition settings as Recording.pptx slides 1-2; compare slide XML and rels); slides 3-6 text and notes equal to reports/final/slides.pptx slides 3-6 (python-pptx text compare); PowerPoint PNG export of slides 3-6 vs slides.pptx export: report the max pixel difference; Recording.pptx sha256 unchanged.
- Status: DONE (2026-12-02).
  - Builder: Recording_v2.pptx = slides 1-2 from a copy of Recording.pptx (same audio hashes, advance timings 52787 and 43541 ms, no transitions; XML equal after C14N) + slides 3-6 inserted from slides.pptx (text and notes equal); PNG export of slides 3-6 vs slides.pptx max_abs_diff 0; Recording.pptx sha256 unchanged; PowerPoint had not been running and was quit after.
  - Lead: looked at v2 slides 3 and 5 (the PR #5 text: "no fix beats greedy consistently"; "PAI ≈ greedy; gains only in two llava cells").

## Order
- Round 1: B1 + B2 (no shared files). Lead marks REVIEW.md. Round 2: B3 + B6 (no shared files). Round 3: B4. The lead regenerates figures/ after B6 and rebuilds the report after B3 and B6. Then the lead: verification, HANDOFF, commit and push.
- Round 5 (2026-11-30): B12 + B13 in parallel; B14 after B12 (parallel with B13, no shared files). Then the lead: Overleaf compile loop with B14, number check of every submittable, pytest/ruff, commit and push, code zip from the clean commit, deliverables/ rebuilt (old files deleted, user-approved).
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

- PR #4 (Adwait, "RQ2: report the margin-matched gap-shift result", 6 commits of Nov 30 on top of 5b3c4ba, head 74f6b20). Merged 2026-11-30 on the user's "can you merge it and update any deliverables if needed". Content: full report Section 5.6 "Margin-matched FP vs TP on the yes-no gap shift" (+ front, 09, 10), paper 05_rq2/08 (paper.pdf still 8 pages), slide_rq2_fp figure on the gap shift with matched markers (make_figures.py + tests), rebuilt PDFs. Conflicts: slides.md/.pptx/.meta and script.md/.pdf/.meta were the old 12-slide deck's slide 6, superseded by B13's 6-slide deck -> kept main's (its slide 4 already states the matched RQ2 result: 3/36, 4/28, 2/32 layers, near chance, with the 14-of-24 caveat); figures/manifest.json regenerated with make_figures.py (23 of 23 figures; every file byte-identical except slide_rq2_fp, pixel-identical to the PR's). Lead checks: check_report_numbers on latex/main.tex + slides + script + report + paper 5233 tokens, 0 unmatched; spot-check internvl layer 16 gap_shift FP -0.513927 / TP -0.628565 from results/internvl/rq2/rq2_margin_matched_pope_rq2_300.csv = the text's -0.51 vs -0.63; pytest 1249 passed, 1 skipped; ruff clean. Deliverables: final_report.pdf, slides and script unchanged (the LaTeX report already reports the matched RQ2 contrast near chance); the code zip is rebuilt from the merge commit.

## Incident log
(task | cause | action)
- B5 | MuPDF drops a page's text when a bare `<img>` HTML block starts that page | paper wraps each image in a paragraph; noted in B10 for the full report.
- B11 | tests/test_build_slides.py pins the deck's "(proposed)" speaker lines (lines 339, 354) and was not in B11's Files; 1 test failed | Files widened to that test file; same builder continues (reassignment 1).
- B5 | full report figure captions exist only as image alt text, which is not printed (missed by B2 and the lead's integration); Table 5 runs off page 10 | fix task B10.
