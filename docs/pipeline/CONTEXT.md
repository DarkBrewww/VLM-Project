# CONTEXT: Buffer phase (review, polish, presentation). Planned 2026-11-23; Phase 5 context below still applies.
Goal: turn the Phase 5 first draft (reports/final/, HANDOFF 2026-11-18) into the final deliverables: fix the PDF renderer artifact, independent review and fixes, slide render check, page-limit cut when the limit is known, teammates' revisions merged.
2026-11-24: course page limit is 6-8 pages (user). The submission is a new short paper (reports/final/paper/ -> paper.pdf, at most 8 pages including references); report.pdf stays as the full technical report. The user also asked for the talk: a presentation-ready deck (B9) and a narration script (B8) for a recorded 10:00 video by the three team members (user), speakers proposed from the section owners.
2026-11-30: course announcement (user screenshots + template zip) SUPERSEDES the formats above. Submit (each member): (1) the report in the course LaTeX template (12pt article; section headings fixed: Introduction, Related Works, Method, Implementation Details, Results, Conclusion, Challenges Experienced, Broader Impact and Limitations; 6-8 pages; PDF named LastName_FirstName_SBUID.pdf), (2) code as a zip, (3) a deck of ~5-6 slides (title & motivation; method, one diagram, 30-45 s; solutions for the midterm roadblocks; final results; conclusion; future scope), (4) a 5-7 minute video. Due Dec 11, 11:59 PM. Template copy: reports/final/latex/ (B14). paper.pdf (markdown) and the 12-slide 10:00 deck are superseded.
Dates: results frozen since Nov 21 (no new runs; a reviewer-requested rerun only with the user's go); final due Dec 11 (extended).
Team: Adwait Mali, Manush Patel (user), Vignesh Mulbagal Venkataravanappa. Team roadmap doc: memory "team-update-doc". Teammates own their report sections; the lead's draft is a first draft for them to revise.
## Documents
HANDOFF.md (Phase 4 section, 2026-11-18) · docs/PLAN.md (Phase 5) · docs/SPEC.md (§1, R2.5, D2-D5) · proposal PDF (references only)
Past phases: docs/pipeline/archive/phase*_*.md. State: docs/pipeline/{CONTEXT,TASKS,RUNS,RESULTS}.md · logs: docs/pipeline/logs/
## Layout
vlmhall/ · scripts/ · tests/ (+ fixtures/) · manifests/ (frozen) · external/ · kaggle/ · results/ (frozen; scripts only) · figures/ (make_figures.py only) · reports/midterm/ (submitted; read-only) · reports/final/ (sections/NN_*.md -> report.md, report.pdf = full technical report; paper/NN_*.md -> paper.md, paper.pdf = the 6-8 page submission; slides.md -> slides.pptx; script.md -> script.pdf; latex/ = the course-template report source -> final_report.pdf, the SUBMISSION from 2026-11-30) · deliverables/ (git-ignored share bundle, lead only) · demo/ (new) · README.md (new) · checks/ (scratch, git-ignored)
## Conventions
- Python 3.12 .venv; type hints; pathlib; forward slashes; read rows with keep_default_na=False ("None" is an answer).
- Every script: --limit and --out; logs its command; writes meta via vlmhall.io.write_meta. Tests: tiny fixtures or tiny random-weight models; no downloads, network or GPU; < 60 s per file.
- Report text: every number is copied from RESULTS.md (or the results/ file a RESULTS line names) and must pass scripts/check_report_numbers.py with 0 unmatched. No hand-typed or hand-rounded results; display rounding only as the source table prints it. Negative and null results stay (I5). Attention maps are descriptive; knockout carries the causal claim (R2.5).
- Figures: only scripts/make_figures.py, only from results/ (D4); a FigureSpec per figure in its registry.
- Never edit results/, manifests/, smoke_test/, reports/midterm/, docs/PLAN.md, docs/SPEC.md. Builders run no git commands that write.
## Shared modules and tools (existing)
- vlmhall: device, io, stats, scoring, conditions, manifests, models (load_model -> ModelBundle), rq1, attention, rq2, features (FEATURE_SETS), detector, rebalance, bench, bench_metrics, decoding (vcd, pai; KV cache)
- scripts: run_pope, run_rq1, run_rq2, run_bench, run_rq3_features, train_detector, analyze_rq1, analyze_confidence_matched (margin-matched RQ1, Adwait), analyze_rq2, analyze_bench, analyze_rq4_repro, analyze_rq4_full, baseline_table, rebalance_control, make_figures, build_report (md -> pdf; markdown-pdf), build_slides (md -> pptx; python-pptx), check_report_numbers, make_kaggle_bundle, import_kaggle_results
- Key result files: results/rq4_full/rq4_full.{csv,md}; results/baselines_phase4/; results/bench_baselines/; results/<m>/rq3/detector_final_*; results/<m>/rq1/rq1_confidence_matched_*; results/<m>/rq2/; figures/manifest.json
## Verification
.venv/Scripts/python -m pytest -q   (1074 passed, 1 skipped at Phase 4 end)
.venv/Scripts/python -m ruff check vlmhall scripts tests
## Requirements this phase
- D2: final report, code, presentation and demo (full draft by Dec 1; due Dec 10)
- D3: every report and slide number is in RESULTS.md (check_report_numbers.py: 0 unmatched)
- D4: every figure from scripts/make_figures.py, from results/ only; fresh clone regenerates them
- D5: README with setup (Windows CUDA, macOS MPS, Kaggle) and one command per experiment
- R2.5: the report states that attention maps are descriptive and knockout carries the causal claim
- PLAN acceptance: fresh-clone check (install from README, pytest passes, make_figures.py regenerates every figure)
## Machines
- Manush laptop, RTX 5070 Ti 12 GB: the only GPU here (demo quick check only; the user games on it: GPU work only when idle). Everything else in Phase 5 is CPU.
- Kaggle T4 x2: only for the optional llava AMBER VCD/PAI run (R22), if the user approves it.
- CPU-only on Windows: CUDA_VISIBLE_DEVICES=-1.
