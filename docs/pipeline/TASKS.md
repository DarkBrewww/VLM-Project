# TASKS: Phase 3 (Benchmarks, detector v1, VCD/PAI reproduction)
Phase 0 and Phases 1-2 tasks: docs/pipeline/archive/phase0_TASKS.md, archive/phase1_2_TASKS.md.
Status: STARTED 2026-11-13 on the user's "start the next phase ... just start" (= go: approves P3-1..P3-7 and the nltk/spacy installs in P3-2;
runs still need "run <ID>"). Not approved yet: P3-8 / R17 (A1 API, needs the user's choice and key); P3-7 rewriting results/<model>/rq3 (code fix and checks/ verification only).
Already in main before this phase: PR #1 (confidence-matched contrasts, random_image swap check) and PR #2 (RQ3 detector v1 via
vlmhall/features.py + detector.py + scripts/train_detector.py; R4.3 tool vlmhall/rebalance.py + scripts/rebalance_control.py).
Order: {P3-1, P3-4} in parallel (no shared files; P3-4 uses the GPU, P3-1 the network) -> P3-2 -> P3-3, P3-5 -> runs -> P3-6. P3-7 any time (CPU). P3-8 only if the user opts in.
Max 2 builders in parallel. One GPU job at a time on the laptop.

## Dates (decision for the user)
PLAN put Phase 3 at Oct 28-Nov 3 and the freeze at Nov 10; the submitted midterm report moved the scope check to Nov 15 and the
freeze to Nov 21. Today is Nov 13 and no VCD/PAI code exists, so a Nov 15 scope check would trigger R4.7 by default.
Lead proposal: Phase 3 Nov 13-18 (scope check Nov 18), Phase 4 Nov 18-24 (freeze Nov 24), draft Dec 1, final Dec 10.
User decision 2026-11-13: "don't worry about the dates, we are falling behind, just start". Work proceeds as fast as possible; the R4.7 scope
check happens as soon as R15/R16 results exist (target Nov 18); remaining dates are set at Phase 3 integration.

## STATE (2026-11-15): Phase 3 COMPLETE
- All tasks DONE except P3-8 (DEFERRED). All runs (R11-R16) DONE; R17 DEFERRED. Scope decision written to HANDOFF.md (section 2026-11-15), with inputs in docs/pipeline/SCOPE_CHECK.md: R4.4 layer-targeted PAI dropped.
- Verification: pytest 867 passed, 1 skipped; ruff clean. Commits are local only (main ahead of origin/main); pushing needs the user's "push".
- Next: Phase 4 at reduced scope, which needs the user's approval of a plan via /lead. Archive these pipeline files to archive/phase3_* when it starts.

## Resume point (saved 2026-11-13, about 22:20 local; user: "save the progress for now, we will continue later"; superseded by STATE above)
- DONE: P3-1, P3-2, P3-3, P3-4, P3-5, P3-7; R11. TODO: P3-6 (needs R12-R16). P3-8 / R17 not approved.
- R12 (qwen) STOPPED at the user's request at chair_500 311/500 (MME, HallusionBench, AMBER-d, AMBER-g complete; vqav2 0);
  R13 (internvl) never started. On resume: rerun R12 with the resume command in RUNS.md (about 20 min, log R12_resume.log),
  then R13 (about 2 h). Then validate rows/NaN, spot-check one score, register in RESULTS.md, commit the logs and
  results/<model>/bench/.
- R14-R16 (updated 2026-11-14 about 20:25 UTC): Kaggle datasets and notebooks set up; LIMIT checks passed (RUNS.md R14, R15).
  R16 RUNNING (notebookcb32997497 v1, expected done about 22:55 UTC); R15 RUNNING (notebook013b8743cf v2, about 7.2 h, expected
  about 03:40 UTC Nov 15); R14 READY in notebook1f2595afdb (full cell in place) - commit it once R16 frees a batch slot.
  On resume: commit R14, then download each finished version's results.zip and import (kaggle/README.md 6.4, 7.4).
  Monitoring paused at the user's request (no local CPU/GPU use); R12/R13 still need the user's "run R12" / "run R13".
- Open asks to the user: push the local commits to GitHub (main is ahead of origin/main); A1 API decision (P3-8); the R4.1 pass
  criterion (absolute vs paired gain) at the scope check; whether Vignesh has VCD/PAI notes.

---
## P3-1: Benchmark loaders and manifests (H2, H3)
- Type: BUILD
- Goal: uniform loaders and frozen manifests for MME perception, HallusionBench, AMBER (discriminative and generative), CHAIR-500 and VQAv2-1000, from sources documented in external/benchmarks.md.
- Files: vlmhall/data/{mme,hallusionbench,amber,vqav2,coco}.py, vlmhall/data/__init__.py, scripts/build_bench_manifests.py, manifests/{mme_perception,hallusionbench,amber_disc,amber_gen,chair_500,vqav2_1000}.csv (+ .meta.json), manifests/README.md (append a section), external/benchmarks.md, tests/test_bench_data.py, tests/fixtures/bench/*
- Refs: docs/SPEC.md H2, H3, I3; docs/PLAN.md Phase 3 deliverables; vlmhall/data/pope.py and vlmhall/manifests.py as the pattern
- Details: each loader returns {benchmark, split, question_id, image_id, image, question, answer, meta} and loads images lazily from a local cache. Sources: prefer Hugging Face datasets (e.g. lmms-lab/MME, lmms-lab/HallusionBench) and the official files (COCO val2014 annotations + images by URL for CHAIR-500 and VQAv2; the AMBER repo's json + images); record dataset id, revision/URL, sha256 and licence per source in external/benchmarks.md. chair_500 = 500 COCO val2014 images, seed 0, disjoint from the 500 POPE images. vqav2_1000 = 1,000 VQAv2 val questions, seed 0, stratified by answer type, images disjoint from POPE. MME uses its 10 perception subtasks (cognition excluded). If a source needs a manual download (e.g. Google Drive), stop and report it; do not work around it.
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/build_bench_manifests.py --limit 20 --out checks/bench_manifests` (downloads only what 20 items need), then load 5 records per benchmark and print them.
- Acceptance: tests pass offline; every loader yields the uniform record; manifests built with seed and sha256 in meta; sources documented; downloads needed for full runs listed for R11.
- Dependencies: none
- Status: DONE (2026-11-13; builder PARTIAL only for an external manual step). Loaders for MME, HallusionBench, AMBER, COCO/CHAIR, VQAv2; scripts/build_bench_manifests.py (--limit, --prefetch, refuses to overwrite); frozen manifests mme_perception 2,114 (10 perception subtasks), hallusionbench 1,129, amber_disc 14,216, amber_gen 1,004, chair_500 500 (seed 0), vqav2_1000 1,000 (seed 0); 0 duplicate keys and 0 POPE-image overlap (lead check); sources, sha256 and licences in external/benchmarks.md; data cache checks/data_cache (VLMHALL_DATA_CACHE). pytest 691 passed, 1 skipped; ruff clean. Open, HUMAN: AMBER's 1,004 images exist only on Google Drive (link in external/benchmarks.md) and must be extracted to checks/data_cache/amber/image/ before any AMBER run; R11 --prefetch exits 3 until then. Manifest meta records git_dirty (code not yet committed); rebuilds give identical bytes.

---
## P3-2: Benchmark scorers (H2, Phase 3 acceptance "scorer checked on a tiny fixture with a known answer")
- Type: BUILD
- Goal: official-equivalent metrics, each checked on a hand-built fixture whose answer is known.
- Files: vlmhall/bench_metrics.py, external/chair_synonyms.txt (+ provenance in external/benchmarks.md), tests/test_bench_metrics.py, tests/fixtures/bench_metrics/*
- Refs: SPEC H2, R4.5 metric list; PLAN Phase 3 ("CHAIR with the standard synonym list; AMBER official scorer; HallusionBench pair metrics")
- Details: MME (accuracy and accuracy+ per subtask, perception total); HallusionBench (all-question accuracy, question-pair accuracy, figure accuracy); AMBER discriminative (accuracy, precision, recall, F1 per dimension) and generative (CHAIR, Cover, Hal, Cog as in the official scorer); CHAIRs and CHAIRi (Rohrbach et al., COCO synonyms list, instances + captions annotations); VQAv2 accuracy (official answer normalisation, min(#matches/3, 1) averaged over the 10 leave-one-out subsets). Each scorer cites the official code it follows.
- Approved deps: `.venv/Scripts/python -m pip install nltk==3.10.4 spacy==3.8.18`, then `.venv/Scripts/python -m spacy download en_core_web_lg` (about 560 MB) and nltk data (punkt, averaged_perceptron_tagger, wordnet), only as far as the official AMBER and CHAIR scorers need them; pin the exact versions in requirements.txt.
- Quick check: tests only
- Acceptance: every scorer matches its fixture's known answer; tests offline (nltk/spacy data skipped with a clear message if absent).
- Dependencies: none (dispatched as soon as a builder slot is free)
- Status: DONE (2026-11-13; vlmhall/bench_metrics.py: MME, HallusionBench, AMBER disc+gen, CHAIR, VQAv2, each citing its official code at a pinned commit; external/chair_synonyms.txt byte-exact with sha256 check; 6 hand-worked fixtures, 22 tests incl. real nltk/spaCy; pytest 771 passed, 1 skipped; ruff clean; nltk, spacy, en_core_web_lg installed and pinned in requirements.txt as approved. Limitation: the official scorer scripts were not executed for a cross-check (running downloaded code was denied by the permission system; not routed around), so the fixtures are the only check. Lead decision: VQAv2 predictions are always normalised with the official answer processor before scoring (EvalAI / lmms-eval practice), i.e. normalize_unanimous=True; the raw official script skips normalisation when all 10 answers agree, so "Yes" would score 0.)

---
## P3-3: Benchmark runner (greedy baselines)
- Type: BUILD
- Goal: one resume-safe runner for every benchmark x model, greedy now, with a --method hook that P3-4's methods plug into.
- Files: scripts/run_bench.py, vlmhall/bench.py, scripts/make_kaggle_bundle.py (add --job bench), kaggle/run_llava_bench.sh, tests/test_run_bench.py, tests/test_kaggle_bundle.py (bench cases), kaggle/README.md (bench section), scripts/import_kaggle_results.py + tests/test_import_kaggle_results.py (only to accept --experiment bench)
- Refs: SPEC H2, H4, H5, H6, R4.5 (latency per sample); scripts/run_pope.py as the pattern
- Details: VQAv2 scoring uses vlmhall.bench_metrics with normalize_unanimous=True (lead decision, see P3-2). AMBER images are in checks/data_cache/amber/image (1,004). yes/no benchmarks are scored from the logits (H5 greedy check on 10 items); generative ones decode greedily (CHAIR-500 max 64 new tokens as PLAN; AMBER generative and VQAv2 per their official prompts, documented). Rows keyed (benchmark, split, question_id, method); per-sample latency recorded. --method takes vlmhall.decoding names once P3-4 exists (greedy default). Scores via vlmhall.bench_metrics into results/<model>/bench/.
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --limit 5 --out checks/bench_qwen` on the GPU (no run active), then score it.
- Acceptance: --limit 5 works for all six benchmarks on qwen; resume works; meta has git state, env, manifest sha; Kaggle bundle builds.
- Dependencies: P3-1, P3-2, P3-5 (shares make_kaggle_bundle.py)
- Status: DONE (2026-11-14; vlmhall/bench.py, scripts/run_bench.py (--method greedy|vcd|pai, --limit, --no-score, --score-only; one folder per benchmark and method under --out), make_kaggle_bundle --job bench, kaggle/run_llava_bench.sh, import --experiment bench; 13 new tests, pytest 844 passed, 1 skipped; ruff clean. Quick check qwen --limit 5 on all six benchmarks (greedy, vcd, pai): scored, exit 0, 0.119 s per image forward, greedy check 5/5 on each yes/no benchmark, rerun byte-identical. Lead spot-check: VQAv2 accuracy recomputed from the official annotations independently = 0.66 (runner 0.66). Lead decisions: AMBER generative uses lmms-eval's 2048-token cap (AMBER publishes none); VQAv2 uses lmms-eval's prompt with 16 new tokens; both cited in code. Phase 4 note: VCD/PAI generation is cache-free and slow (one CHAIR caption: VCD 17.6 s, PAI 12.3 s on qwen); HallusionBench text-only items get plain logits (method_applied=0).)

---
## P3-4: VCD and PAI (R4.1, R4.2) for POPE
- Type: BUILD
- Goal: VCD and PAI as published, usable from run_pope.py as --method vcd|pai, for llava (primary) and qwen.
- Files: vlmhall/decoding/{__init__,vcd,pai}.py, scripts/run_pope.py (add --method and method parameters), tests/test_decoding.py, external/README.md (append VCD/PAI settings with repo, commit and file:line)
- Refs: SPEC R4.1, R4.2, I6; proposal refs [1] VCD, [2] PAI; vlmhall/attention.py for attention hooks
- Details: VCD: contrastive logits (1 + alpha) * logit(v) - alpha * logit(v'), v' = the image after the published diffusion-noise steps, adaptive plausibility constraint beta; PAI: amplify attention to image tokens by alpha in the published layers, plus its classifier-free guidance gamma. Use the official repos' POPE settings (sampling vs greedy, alpha, beta, noise steps, layers). Score POPE both ways the published protocol needs: from the first answer token (our logit scoring) and, if the paper samples, by generation with a fixed seed. Model-specific attention code goes through ModelBundle, not copies of transformers code. Ask Vignesh's notes (HANDOFF to-do) first if the user supplies them.
- Approved deps: none
- Quick check: `.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --method vcd --limit 10 --out checks/vcd_qwen` and the same with pai (GPU, no run active); llava is checked on Kaggle (P3-5 LIMIT run).
- Acceptance: tests offline on a tiny fake model (contrastive formula, plausibility mask, attention boost only on image keys at the chosen layers); greedy path unchanged (existing tests pass); settings cited.
- Dependencies: none
- Status: DONE (2026-11-13; vlmhall/decoding/{vcd,pai}.py, run_pope.py --method greedy|vcd|pai; 42 new tests, pytest 733 passed, 1 skipped; ruff clean; settings from the official repos at pinned commits with file:line in external/README.md: VCD alpha 1, beta 0.2 (bash script; argparse default 0.1), noise step 500, sampling T=1 seed 55; PAI alpha 0.2, gamma 1.1, layers 2-31, greedy. Quick check qwen --limit 10: vcd 0.124 s/forward, pai 0.141 s, greedy check 10/10 each. Lead spot-check of the rows: VCD's plausibility cutoff makes the losing answer -inf (expected; answer decided outright); PAI rows are CFG log-probs. Lead decisions: (1) PAI reproduction uses --pai-first-token official (published: with CFG on, the first answer token is NOT boosted, so on POPE PAI acts through CFG only); an ablation with --pai-first-token always runs in the same Kaggle session (R16) because R4.4 needs the boost on the answer token. (2) Our prompt and letterbox are kept (consistent with every other result); llava greedy is already 3.4 F1 below published, so P3-6 reports absolute numbers AND the paired gain over our greedy vs the published gain; the R4.1 pass criterion (absolute vs gain) goes to the user at the scope check. Not published for qwen: LLaVA VCD values and PAI layers 2-35 are used.)

---
## P3-5: Kaggle bundle for llava VCD/PAI POPE (R15, R16)
- Type: BUILD
- Goal: ship R15/R16 the way R7/R10 were shipped.
- Files: scripts/make_kaggle_bundle.py (add --job rq4repro), kaggle/run_llava_rq4repro.sh, kaggle/README.md (section), tests/test_kaggle_bundle.py (cases)
- Refs: PLAN Machines; archive/phase1_2_TASKS.md P1-4, P2-7 (LF line endings, device_map auto, resume, MAX_HOURS)
- Approved deps: none
- Quick check: tests only, plus building the zip into dist/
- Details (lead, 2026-11-13): the job runs METHOD in {vcd, pai, pai_always}; pai_always = run_pope.py --method pai --pai-first-token always written to its own output folder (results/llava/rq4/pai_always/) so its rows never collide with the official pai rows; a LIMIT=1 check per method first; MAX_HOURS and resume as in kaggle/run_llava_rq2.sh; one session may run several methods in sequence.
- Acceptance: bundle builds from a clean commit; LIMIT=1 path documented; import_kaggle_results.py accepts --experiment rq4 (extend if needed, in this task's files).
- Dependencies: P3-4
- Status: DONE (2026-11-13; make_kaggle_bundle --job rq4repro, kaggle/run_llava_rq4repro.sh (METHOD=vcd,pai,pai_always, one folder per method results/llava/rq4/<method>/, LIMIT=1 check folder, per-method resume, one MAX_HOURS budget), import_kaggle_results --experiment rq4 --method (checks published settings, first-token policy, -inf only where the plausibility flag is 0, greedy check passed); pytest 794 passed, 1 skipped; ruff, bash -n clean. Lead committed ff3c68f and built the bundle from a clean worktree of it: dist/kaggle_llava_rq4repro.zip, 51 files, 445,922 B, sha256 922aff00315e624aed5c594b88c05b49d5ddbce4b47dd4e383875bb5c8fd2053, git_dirty=False.)

---
## P3-6: Phase 3 analysis (baselines, reproduction check, matched rebalancing, scope input)
- Type: ANALYZE
- Goal: the tables Phase 3's acceptance names, all from results/.
- Files: scripts/analyze_bench.py, scripts/analyze_rq4_repro.py, external/published_vcd_pai.csv (+ a new section appended to external/README.md), tests/test_analyze_phase3.py, tests/fixtures/phase3/*
- Refs: SPEC H9, R4.1-R4.3, R4.7, I1-I5; PLAN Phase 3 acceptance; external/README.md "VCD and PAI: published POPE settings"; vlmhall/bench_metrics.py, vlmhall/stats.py, vlmhall/rebalance.py, scripts/rebalance_control.py as the building blocks
- Details:
  (1) scripts/analyze_bench.py: baseline table model x benchmark (headline metric per benchmark as bench_metrics defines it) with 95% bootstrap CIs over items (seeded), from <dir>/<benchmark>/rows.csv (+ scores.json when present) for each `--in <model>=<dir>`; writes <out>/bench_baselines.{csv,md,meta.json}. Missing models/benchmarks, or rows fewer than the manifest, appear as flagged rows (status partial/missing with n_rows vs n_manifest), never silently dropped.
  (2) scripts/analyze_rq4_repro.py: for one model, POPE per split (random, popular, adversarial) and pooled: accuracy, precision, recall, F1, yes ratio for greedy (`--greedy-rows`, e.g. results/<m>/rq1/rows.csv condition original) and each `--method <name>=<rows.csv>[:<condition>]` (llava: vcd, vcd_sample, pai, pai_always), with paired bootstrap CIs of method minus greedy on the same questions. Published comparison (llava only): absolute method value vs published, and our paired gain (method minus our greedy) vs the published gain (method minus the paper's own baseline); verdict per split and metric on both criteria at a 1.0-point tolerance (`--tol`). Matched rebalancing (R4.3): for each method, vlmhall.rebalance / rebalance_control's --match-rows logic gives the constant-shift control at the method's yes ratio; report method minus matched control, paired CI. Scope summary (R4.7): a short markdown listing, per method, pass/fail under each criterion, without choosing the criterion (the user picks at the scope check). Writes <out>/rq4_repro.{csv,md,meta.json}. Missing inputs are flagged, not fatal.
  (3) external/published_vcd_pai.csv: published POPE MSCOCO numbers for LLaVA-1.5-7B from the VCD paper (Leng et al., CVPR 2024, arXiv 2311.16922, main POPE table: Regular and VCD per split) and the PAI paper (Liu et al., ECCV 2024, arXiv 2407.21771, POPE table: baseline and PAI under greedy), same columns as external/published_pope.csv (one row per value, with table/row/column location and protocol notes such as sampling vs greedy, 500 images x 3 splits). Read-only fetches of the papers' arXiv HTML/abs pages with curl are allowed; no code is downloaded or run. If a value cannot be located exactly, write the row with status "not found"; never guess or round. README section: sources, retrieval date, protocol differences from ours (prompt, letterbox, cache-free decoding, VCD baseline is sampling).
  Lead registers RESULTS.md rows from the outputs; the builder does not edit docs/pipeline/.
- Approved deps: none
- Quick check (CPU only, no GPU; runs are pending, so use the existing check outputs and write only to checks/):
  `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_bench.py --in qwen=checks/bench_qwen --out checks/p3_6_bench` (5-row outputs; expect status partial for every benchmark)
  `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_rq4_repro.py --model qwen --greedy-rows results/qwen/rq1/rows.csv --method vcd=checks/vcd_qwen/rows.csv --method pai=checks/pai_qwen/rows.csv --manifest manifests/pope_full_9000.csv --out checks/p3_6_rq4` (10-row outputs; qwen has no published VCD/PAI values, so the published columns are empty with a reason). Print both .md tables.
- Acceptance: tests pass offline (fixtures with hand-computed metrics, a published-vs-ours verdict case on each side of the tolerance, a partial-input case); ruff clean; both quick checks exit 0 and write csv/md/meta.json; published_vcd_pai.csv has a cited location for every "found" value; nothing under results/ is written.
- Dependencies: P3-3, P3-5 (DONE). Final tables need runs R12-R16; the lead reruns the scripts on them.
- Status: DONE (scripts; 2026-11-14 after reassignment 1: method-alone table on all method rows, absolute verdict from it, paired gain labelled "paired on n=1500 (greedy subset)"; 3 new tests; lead verification pytest 867 passed, 1 skipped, ruff clean; lead spot-check on the real R16 rows: pai and pai_always per-split accuracy and F1 equal the lead's independent pandas values, e.g. pai accuracy 88.67 / 87.27 / 85.03. Final tables: the lead reruns both scripts with --out under results/ once R12-R15 are in, then registers RESULTS.md rows. Checks-only outputs in checks/p3_6_* are not reportable.) Previous state: 2026-11-14 builder DONE: analyze_bench.py, analyze_rq4_repro.py, external/published_vcd_pai.csv (44 rows: 32 found, 12 not found = PAI per-split values not printed), README section; 20 tests, pytest 864 passed, 1 skipped; ruff clean; quick checks on checks/ outputs. Lead checks: published values match the cited tables (VCD Table 1 per split; PAI Table 2 and Table S3 averages). Lead spot-check on the real R16 rows failed (incident below); reassigned with a narrower fix. Open for the scope check: the papers' stated settings differ from the official scripts we ran (VCD paper beta 0.1, T 999 vs script beta 0.2, step 500; PAI paper alpha 0.5 vs README alpha 0.2; external/README.md 'Protocol differences' item 5).

---
## P3-7: Detector v1 stability + layout test fix (fix task)
- Type: BUILD
- Goal: make detector fits platform-stable and the test suite pass on a fresh clone.
- Files: vlmhall/detector.py, vlmhall/features.py (only if dropping duplicate features), tests/test_rq3_rebalance.py, tests/test_layout.py
- Refs: PR #2 review (archive/phase1_2_TASKS.md, 2026-11-13 note): qwen error/all/full fit at C=100 differs across machines (near-collinear features)
- Details: cap the C grid at 10 or drop deterministic duplicates (top1, entropy, abs_gap, p_yes vs gap), whichever keeps CV AUROC; document the choice. test_layout: create or skip the git-ignored checks/ folder instead of failing.
- Approved deps: none
- Quick check: rerun scripts/train_detector.py for qwen into checks/rq3_qwen twice with different thread counts (OMP_NUM_THREADS=1 and default) and confirm identical outputs.
- Acceptance: deterministic outputs; tests pass on a fresh clone. Rewriting results/<model>/rq3/ needs the user's OK (overwrites files with rows).
- Dependencies: none
- Status: DONE (2026-11-13; C_GRID capped at 1 (logspace(-3, 0, 7)): a cap at 10 still left qwen fits unstable, dropping duplicate features cut CV AUROC by up to 0.029; test_layout skips when checks/ is absent and requires it git-ignored; grid-cap and row-order tests added; pytest 796 passed, 1 skipped; ruff clean. Quick check: qwen outputs byte-identical across thread counts; row-permutation shifts <= 3.1e-9 for C <= 1 (1.1e-2 at C = 10). Lead comparison with committed results/<model>/rq3 (new outputs in checks/rq3_{qwen,internvl,llava}): 10 of 36 rows change, all where C was > 1; the headline FP-vs-TP among yes answers is unchanged for qwen (0.883262) and llava; internvl fp/pred_yes cheap_text 0.790 -> 0.805 (8 test FPs); internvl fp/all/full 0.858 -> 0.890; qwen fp/all/full P@90R 0.195 -> 0.160; qwen error/all/full P@90R 0.262 -> 0.247. Conclusions unchanged. Rewriting results/<model>/rq3 and re-registering the 36 rows in RESULTS.md waits for the user's OK.)

---
## P3-8 (optional, user decides): A1 API reference
- Type: BUILD
- Goal: api_500 with and without the image on GPT-4o-mini or Gemini 2.5 Flash (or the current successor), logged cost < $50.
- Files: scripts/run_api_reference.py, vlmhall/api_client.py, tests/test_api_reference.py
- Refs: SPEC A1, I1
- Approved deps: one SDK (`openai` or `google-genai`), chosen by the user
- Quick check: --limit 5 with the user's key, cost printed
- Acceptance: rows + meta with model id, date, cost; no key stored in the repo.
- Dependencies: the user's decision and API key
- Status: DEFERRED (2026-11-15: the lead recommended skipping it in docs/pipeline/SCOPE_CHECK.md; the user replied "Do the next steps", taken as adopting the recommendations; reopen if the report needs a large-model reference)

---
## Incident log
(task | cause | action)
- P3-6 | lead spot-check on real llava PAI rows: analyze_rq4_repro restricted every method to the questions greedy covers (llava greedy = pope_analysis_1500), so the absolute value vs published was computed on 1,500 of PAI's 9,000 questions and flagged provisional | reassigned (1/2): add a method-alone table on all method rows; absolute verdict from it; paired gain and R4.3 stay on the overlap, labelled as a greedy subset
