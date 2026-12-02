# HANDOFF: Looking Without Seeing (CSE 590, Fall 2026)

Team: Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa.
Read this first. The lead agent (`/lead`) appends one dated section at the end of each phase.

## Start here (new Claude Code session)
1. Open a terminal in the project folder and start Claude Code there. Commands only load from the folder Claude Code starts in:
   ```
   cd "C:\Users\Manush\Desktop\VLM Project"
   claude
   ```
   In the desktop app, use the **Code** tab with `VLM Project` as the folder. Do not type `/lead` in a claude.ai chat; it only exists in Claude Code.
2. Type `/model` and pick **Fable** or **Opus** for the leader.
3. Type `/lead`. It reads this file, plans Phase 0 as 4–8 tasks in `docs/pipeline/TASKS.md`, lists the packages to install and the runs to queue, then **waits for your "go"**.
4. If `/lead` is missing from the `/` menu: check that Claude Code was started in this folder, then restart it.

## Project documents
- `docs/PLAN.md`: phase plan, Oct 15 → Nov 14 (buffer to the Dec 10 final); compute budget; backup-runner rules; risks
- `docs/SPEC.md`: requirement IDs (I, H, R1–R4, A, D); §0 holds the rules from the smoke test (S1–S4)
- `docs/CSE590_Project_Proposal.pdf`: original proposal (read only when PLAN/SPEC leave a question open)
- `smoke_test/`: original smoke-test code and results; frozen reference, do not edit
- These files in this folder are the source of truth. The copies in the claude.ai "VLM Project" are for reading only.

## Agent workflow
- `.claude/commands/lead.md`: the `/lead` command (leader = Fable or Opus, chosen with `/model`). It plans, dispatches, checks results and diagnoses; it does not write project code.
- `.claude/agents/vlm-builder.md`: the builder subagent, pinned to **Opus**. It implements one scoped task per dispatch.
- State lives in `docs/pipeline/` (CONTEXT.md, TASKS.md, RUNS.md, RESULTS.md). The lead creates it on the first run, and later runs resume from it.
- Agents never start a command over 10 minutes. Full experiment runs go in `docs/pipeline/RUNS.md` with the exact command, machine and estimated time. Say "run <ID>" to let the lead start one in the background, or run it yourself and tell the lead when it's done.

## Current state (updated 2026-10-20)
- **Phases 0, 1 and 2 are complete.** Phase 3 (Benchmarks, detector v1, VCD/PAI reproduction; PLAN Oct 28 - Nov 3) has not started and needs the user's go.
- The latest state is in the dated sections at the end of this file (newest last) and in `docs/pipeline/TASKS.md` (STATE block at the top).
- To continue: start Claude Code in this folder and type `/lead`. It resumes from `docs/pipeline/`, reports Phase 2 complete, and waits for the open decisions listed in the last section.
- Midterm (RQ1 + RQ2) report and slides are built in `reports/midterm/`; the user submits them on Tue Oct 27.
- Original setup notes (Oct 15) stay below for reference; the S1 speed issue was resolved on Manush's laptop in Phase 0.

## Machines
| Person | Machine | Role |
|---|---|---|
| Manush | Windows 11, Core Ultra 9 275HX, 32 GB RAM, **RTX 5070 Ti Laptop 12 GB** (driver 592.01, CUDA 13.1) | Runs the agent pipeline and builder quick checks. **Backup runner** for qwen and internvl (not llava); see PLAN "Backup runner". The GPU also drives the display (≈ 2.3 GB used by apps), so close Chrome, games and video before long runs. |
| Adwait | Windows + NVIDIA GPU (VRAM unknown) | Ran the smoke test; S1 fix; planned qwen full runs |
| Vignesh | Unknown | llava on Kaggle T4 |
The proposal assumed three Apple-silicon laptops; that is no longer accurate.

## Setup commands (for the lead's setup task, or run them yourself first)
The lead must list these in its plan, and your "go" approves them:
```
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install -r smoke_test/requirements.txt
.venv/Scripts/python -m pip install pytest ruff scikit-learn matplotlib
```
Python 3.12 or 3.13. The cu130 torch build supports the RTX 50-series.

## Open to-dos (people)
- [x] Agent files installed in `.claude/`.
- [x] Manush's GPU recorded (RTX 5070 Ti Laptop, 12 GB).
- [ ] **Manush:** NVIDIA Control Panel → Manage 3D Settings → *CUDA – Sysmem Fallback Policy* → *Prefer No Sysmem Fallback*.
- [ ] **Manush:** once the venv exists, run a `--limit 5` speed check of `smoke_test.py`. Target: < 0.5 s per image forward.
- [ ] **Adwait:** run `nvidia-smi` (GPU name and VRAM), set the same sysmem policy, rerun the `--limit 5` speed check. If his GPU has ≤ 8 GB, qwen full runs move to Manush's laptop (PLAN rerouting rule).
- [ ] **Vignesh:** Kaggle account with phone verification (GPU access); confirm llava-1.5-7b-hf loads on a T4; collect the official VCD and PAI code and published POPE settings.
- [ ] **Team decision:** should the midterm also include AMBER + HallusionBench baselines and a first detector (proposal timeline Oct 19–27)? The plan currently puts them in Phase 3 (Oct 28 – Nov 3). If yes, add qwen-only versions to Phase 2 (≈ 2–3 extra GPU-h); that change to PLAN needs Manush's approval.

---

## 2026-10-17: Phase 0 (Foundations) complete (lead, /lead session)
**Phase completed:** Phase 0, on its planned end date (Sat Oct 17, local). Pipeline state: `docs/pipeline/` (CONTEXT, TASKS, RUNS, RESULTS). Tasks T1, T2, T3, T4a, T4b, T5, T6a, T6b, T6c and T7 are DONE. Runs R0 (venv + packages) and R1 (qwen + POPE download) are DONE. R2 (Adwait speed check) was deferred to Phase 1 by Manush.

**Built:** `vlmhall/` (device, io, scoring, stats, conditions, manifests, models with the qwen branch, data/pope), `scripts/` (run_pope.py, build_manifests.py, check_regression.py), `tests/` (218 tests, 1 opt-in GPU test via `--run-gpu`), `manifests/` (frozen), `pyproject.toml`, `requirements.txt` (exact pins), `.venv` (Python 3.12, torch 2.14.1+cu130). `reference/lws_harness/` holds a teammate's Mac harness unpacked from `lws_harness.zip`. It is read-only, and its results are not reportable (I1).
Verification: `.venv/Scripts/python -m pytest -q` → 217 passed, 1 skipped (218 passed with `--run-gpu`); `.venv/Scripts/python -m ruff check vlmhall scripts tests` → clean.

**Requirements:**
- Met: H1 (qwen branch), H2 (POPE only), H3a, H4, H5 (qwen), H6, H7, H8, H10 (on Manush's laptop); I1–I6 respected.
- Partly met: H3. pope_full_9000, pope_analysis_1500, pope_tune_500 and api_500 are frozen. pope_rq2_300 exists only as a builder and needs each model's FPs (Phase 1/2). chair_500 and vqav2_1000 belong to their own phases.
- Open (later phases by plan): H1 for internvl and llava; H2 for the other benchmarks; H9.

**Key results** (each with its line in `docs/pipeline/RESULTS.md`):
- qwen image forward on the RTX 5070 Ti Laptop (fp16): 0.11881299999999999 s mean; text-only 0.026033 s (lines 11–12). H10 passes. S1 is resolved on this machine (smoke run: 6.5 s per forward on Adwait's laptop).
- **Machines (speed result for the Machines table):** Manush, RTX 5070 Ti Laptop 12 GB: qwen fp16 peak allocation 7.07124137878418 GiB (line 16), image forward as above. qwen and internvl full runs are assigned here; llava stays on Kaggle T4. Adwait: not measured (R2 deferred).
- Port fidelity: harness vs the frozen `smoke_test.py` on the same machine, max abs p_yes diff 0.0, answers 40/40 (line 14). Harness vs `smoke_test/results/smoke_qwen25vl3b.csv` (other GPU): max abs p_yes diff 0.0035574979122808825, 35/40 pairs within 1e-3, answers 40/40 (line 13).
- Greedy agreement (H5): 20/20 (line 15).
- Manifests: the adversarial order equals the smoke sample, 500/500 (line 6); 258 distinct yes items among the 750 yes rows of pope_analysis_1500 (line 7); 330 images and 916 item_keys (line 8); the RQ4 test set excludes 1025 rows by tune item_key, leaving 7975 (line 9); the H3a partition is 250 train / 250 test images (line 10).

**Incidents:**
1. T1: `unzip -x` patterns were ignored, so the builder removed the extra paths it had just extracted. The zip is untouched.
2. T7: the literal 1e-3 regression against Adwait's CSV failed. Diagnosis (T6c): every difference is about 1 fp16 ulp per logit, caused by cross-GPU numerics; the port is bit-exact on the same machine.

**Deviations from the plan:**
- The regression criterion is applied as "bit-exact vs `smoke_test.py` on the run machine, plus answers 40/40 and a cross-GPU max diff ≤ 5e-3". Manush approved this on 2026-10-17; PLAN text is unchanged. The same rule should replace the backup-runner check "`--limit 5` reproduces the smoke p_yes within 1e-3".
- T4 and T6 were split (code vs real-data/GPU step), and T6c was added as a diagnostic.
- The venv was created with `py -3.12`, because `python` is not on PATH and `py` defaults to 3.14.
- The speed result is recorded in this section instead of the Machines table (the lead only appends to HANDOFF).
- The H3a split (50/50 by image, seed 0), api_500 (= the smoke sample) and pope_tune_500 (250/250, stratified, disjoint from analysis) use the lead's defaults, accepted with "go".
- Slack: none used. Phase 1 can start Oct 18 as planned; 24 days remain to the Nov 10 freeze.

**Known limitations:**
- POPE repeats each image's yes questions across splits, so pooled statistics over pope_analysis_1500 must resample by item_key (`stats.bootstrap_ci(groups=...)`), or CIs are too narrow.
- On different GPUs, p_yes differs by up to about 0.004 near p = 0.5. Run each model's experiments on one machine, or record the machine per row.
- There is no git repository, so SPEC I1 ("committed script") and the H4 git hash (null in meta) can't be satisfied yet.
- Phase 1 carry-overs (in TASKS.md): stats needs an unpaired bootstrap of a difference (R1.3 FP vs TP); `mcnemar` keeps a smoke-test quirk in `chi2_cc` (report `p_exact`); `build_rq2_manifest` fills non-FP rows TP/TN; per-model vs shared pope_rq2_300 (I3) needs a decision before Phase 2.
- SPEC R1.1 says "six conditions" but names seven; PLAN's budget assumes six passes per question.
- Run meta files store some absolute paths (Python executable, reference CSV path).

**Recommended next step:** start Phase 1 (needs Manush's go):
- Initialize git so I1 and H4 can be met (git writes need approval).
- Add the internvl and llava loaders and the five counterfactual conditions, and resolve the six-vs-seven condition count.
- Add the unpaired bootstrap.
- Queue the RQ1 runs: qwen on pope_full_9000 here (about 2 h estimated from the measured forward times for 7 conditions); internvl on pope_analysis_1500 here; llava on Kaggle.

---

## 2026-10-17 (late): Phase 1 in progress, paused (lead, /lead session)
Phase 1 started on Manush's "go" on Oct 17 and was paused at about 22:00 local at his request. **The resume point is `docs/pipeline/TASKS.md` (section "PAUSED") and `docs/pipeline/RUNS.md`.** Type `/lead`; it resumes from those files.
- Done: git repo (local only), all seven RQ1 conditions, run_rq1.py, qwen native-resolution mode, the internvl loader, RQ1 analysis scripts, the H9 comparison script plus published POPE numbers with citations (`external/`), and the R5 native-resolution rows.
- Partial: llava loader done; Kaggle bundle still to build.
- Paused: R4 (qwen RQ1 on all 9,000 questions), 894 questions done. It is resumable with the same command.
- Verification at pause: 333 tests passed, ruff clean; all work committed.
- No new results are reported yet. Phase 1 numbers will go into `docs/pipeline/RESULTS.md` after the analysis runs.

---

## 2026-10-18: Phases 1 and 2 in progress, paused (lead, /lead session)
**The resume point is the "PAUSED" section at the top of `docs/pipeline/TASKS.md`.** Type `/lead` to continue from it.
- Phase 1: all tasks are done, plus runs R4 (qwen, 9,000 questions × 7 conditions), R5 (native resolution) and R6 (internvl, 1,500 × 7). The only thing left is R7, llava on Kaggle, which you run.
- Phase 2 (started early, with your approval): attention capture and knockout, the RQ2 runner, the shared RQ2 manifest builder, the RQ2 analysis, the figures and the Kaggle RQ2 bundle tooling are done. The RQ2 runs (R8–R10) wait on R7.
- All numbers so far are in `docs/pipeline/RESULTS.md`. These include the qwen and internvl baselines, RQ1 contrasts, R1.5, and the H9 comparison: qwen F1 85.99 vs a published 85.90 on all 9,000 questions; internvl within 3 points.
- The repository is pushed to GitHub (ManushPatel08/VLM-Project). The commit history was rewritten before the first push to remove the co-author trailers; the old-to-new hash map is in `docs/pipeline/git_history_map.md`.

---

## 2026-10-19: Phase 1 (Three-model harness + RQ1) complete (lead, /lead session)
**Phase completed:** Phase 1, three days ahead of its Oct 22 end. Tasks P1-1 to P1-10 are DONE. Runs R3 (weights), R4 (qwen RQ1, 9,000 × 7), R5 (qwen native resolution, 300), R6 (internvl RQ1, 1,500 × 7) and R7 (llava RQ1, 1,500 × 7) are DONE. R7 ran on Kaggle T4 x2: the lead drove it through Chrome after the user phone-verified the Kaggle account, and its output was imported with `scripts/import_kaggle_results.py`, which validates rows and writes provenance to `import.json`. Pipeline state is in `docs/pipeline/`; the history map is `docs/pipeline/git_history_map.md`.
Verification: `.venv/Scripts/python -m pytest -q` → 642 passed, 1 skipped; ruff clean.

**Requirements:**
- Met: H1 (qwen, internvl, llava loaders); H2 (POPE); H5 (greedy agreement 69/70 qwen, 70/70 internvl, 70/70 llava; RESULTS.md lines 63, 94, 937); R1.1–R1.5.
- H9: met for qwen on all 9,000 questions; internvl is within 3 points; llava F1 trails by 2.80–3.89 points, and the gap is explained in the registry (see below).
- Still open in later phases: H2 for the other benchmarks; H3 chair_500, vqav2_1000, api_500 use.

**Key results** (each with its RESULTS.md line):
- POPE pooled baselines (original condition):
  - qwen (all 9,000 questions): accuracy 0.8719, F1 0.8599, recall 0.786, 190 FP (line 20).
  - internvl (1,500): accuracy 0.8787, F1 0.8711, 47 FP (line 71).
  - llava (1,500): accuracy 0.8427, F1 0.8254, recall 0.744, 44 FP (line 914).
- H9: qwen F1 85.99 vs 85.9 published, on the matched 9,000 questions (line 66). internvl gaps are −2.48 to −2.99 points (lines 96–100). llava F1 trails by −2.80 to −3.89 points (lines 1209–1218). Where a gap exceeds 3 points it sits in recall, not precision. For llava, precision is 0.927 vs 92.1 published and recall 0.744 vs 80.9, consistent with a lower yes-rate under our logit, single-word-prompt, single-canvas protocol (lines 1219–1221).
- RQ1, primary contrast FP vs TP, pooled with a cluster bootstrap by item_key:
  - Removing the image moves hallucinated "yes" answers much less than correct ones. KL for FP vs TP: qwen 0.077 vs 0.410 (line 37); internvl 0.087 vs 0.253 (line 92); llava 0.095 vs 0.518 (line 935).
  - Local perturbations flip hallucinated answers more often. shuffle4 flip rate for FP vs TP: qwen 0.379 vs 0.070 (line 30); llava 0.364 vs 0.075 (line 928).
  - Several contrasts are null and are reported as such (the midterm draft, Section 4.3, lists them).
- R1.5: qwen recall at native resolution vs the 448 canvas is 0.75 vs 0.705; difference 0.045 [−0.045, 0.137], a null result (line 61).

**Incidents** (detail in TASKS.md):
- R4 slowed to 1.7 s per forward. The cause was a sticky fp16→fp32 fallback, not a memory leak; P1-9 fixed it with a per-question fallback and a memory guard. 40 qwen questions are fp32, labelled per row.
- Lead spec errors, caught and fixed:
  - the P1-7 independent per-split bootstrap;
  - git state recorded at the end of a run instead of the start (P1-8);
  - CRLF line endings in the Kaggle `.sh` script (P1-4);
  - attention capture across 2 GPUs (P2-2);
  - bf16 eager attention too imprecise for RQ2.
- Twice, backticks in lead inline commands were run by the shell. There was no lasting effect; edit scripts now go through scratch files.
- The harness blocked a subagent from writing `reports/midterm/report.md`; the user approved the lead saving it.

**Deviations from the plan:**
- Phase 2 started early (user approval, Oct 18). pope_rq2_300 is a single shared manifest built from the union of all models' FPs (user decision, Oct 18); frozen with 70 FP and 230 fill questions.
- The git history was rewritten before the first push to drop the co-author trailers (user request); the old→new map is in `docs/pipeline/git_history_map.md`.
- The midterm format is Markdown → PDF plus PPTX (user, Oct 19), which needed two new packages (python-pptx, markdown-pdf).
- Slack: three days gained on Phase 1; 22 days remain before the Nov 10 freeze.

**Known limitations:**
- The FP vs TP results may partly reflect a smaller original yes/no margin for FP answers; this is not yet controlled.
- Per-split FP counts are small (qwen has 1 FP on the random split of the 1,500 sample).
- POPE "yes" items repeat across splits.
- fp16 results differ slightly across GPUs; llava ran on T4s.
- The H9 gaps are protocol-driven, and lie in recall.
- The midterm draft's related-work citations were written without the proposal and must be verified.
- The report number checker matches values anywhere in a large registry, so claims still need spot-checks in context.

**Recommended next step:** finish Phase 2:
1. R8 (qwen RQ2, running), R9 (internvl RQ2, local) and R10 (llava RQ2, Kaggle, set up).
2. analyze_rq2, figures and RESULTS rows.
3. Fill the midterm placeholders, verify the citations, then build the PDF and PPTX; due Tue Oct 27.

## 2026-10-19: Phase 2 complete (RQ2 + midterm)

**Phase completed:** Phase 2, RQ2 and the midterm report. All tasks are DONE: P2-1 to P2-5, P2-6a to P2-6e, P2-7 and P2-8. All runs are DONE: R8 (qwen, local), R9 (internvl, local) and R10 (llava, Kaggle T4 x2). Phase 2 finished 8 days before its planned end (Oct 27).

**Requirements:**
- Met: R2.1 to R2.5, D1, D3 and D4.
  - D1: `reports/midterm/report.md`, `report.pdf` (27 pages) and `slides.pptx` (13 slides). The footers show commit 6b38ffe.
  - D3: `check_report_numbers.py` finds 2,142 numbers with 0 unmatched and 0 placeholders.
  - D4: 12 figures, made from results/ only.
- Open, decisions for the user: the course page limit (is a 27-page report acceptable?); the author list; and one citation not in the proposal, Geva et al. 2023, the source of attention knockout.
- Submission on Tue Oct 27 is done by the user.

**Verification:** pytest passed 642, with 1 skipped. ruff is clean.

**Key results** (RESULTS.md line numbers):
- pope_rq2_300: 70 FP-union questions plus 230 fill questions, 264 item_keys (lines 1222-1223).
- Image-access bands (R2.3, from the all-question knockout drop).
  - qwen: layers 8, 12, 14, 17, 20-21 and 26 of 36. The largest drop is 0.0113 nats (lines 1231-1232).
  - internvl: layers 1-4, 11, 17 and 19 of 28. The largest drop is 0.0040 (lines 1813-1814).
  - llava: layers 2, 13, 15, 25, 27 and 29-30 of 32. The largest drop is 0.0043 (lines 2268-2269).
- Cross-family verdict (R2.3): "consistent" under the rule, but weak.
  - All three bands overlap only at relative depth 0.406-0.417, and other overlaps involve only pairs of models (line 2787).
  - The all-question drops are a few thousandths of a nat.
- FP vs TP (R2.4). For hallucinated answers, the knockout effect is much larger and changes sign with depth. At these layers, masking the image raises log p("no"):
  - internvl layer 16: -0.414 [-0.504, -0.330] (line 1914).
  - llava layer 14: -0.209 [-0.251, -0.168] (line 2357).
  - qwen layer 25: -0.076 (line 1386).
  - At some earlier layers the drop is positive, e.g. qwen layer 8: 0.088 (line 1284).
- The sign pattern is a yes/no direction effect of the layer, not something specific to hallucinations.
  - TN drops share the FP sign, and TP drops have the opposite sign. The one exception is llava layer 31.
  - FPs move the most because they sit nearer p = 0.5.
- RQ1 key results are unchanged from the Phase 1 section (lines 20, 37, 30, 61, 71, 92, 914, 928, 935).

**Incidents** (details in TASKS.md and RUNS.md):
- R9: internvl's fp16 probe gave NaN under eager attention, so the run fell back to fp32. The rows are valid, and the max difference from RQ1 p_yes is 0.0097.
- R10: Kaggle Version 1 sat in Queued for about 95 min. Quota was not the cause (1:46 of 30 h used). On the user's request, the lead cancelled it and resubmitted. Version 2 started at once and ran in 6,159 s.
- R10 ran without `--rq1-rows`, so the lead checked it against the llava RQ1 rows: max |dp_yes| 0.0039, and 0 answers changed (line 2784).
- A lead bash heredoc failed to parse. Nothing ran. Lead edit scripts now go through the Write tool.
- P2-6d: the builder corrected the lead's brief. The "pushes toward hallucinated yes" reading was a yes/no direction effect shared by TN, and the report says so.

**Deviations from the plan:**
- Mixed dtypes across models: internvl RQ2 ran in fp32, while qwen and llava ran in fp16.
- RQ2 groups come from each model's own eager unmasked prediction. As a result, qwen has 24 FP instead of the manifest's 23 (popular/436).
- The midterm has 13 slides, versus about 12 planned.
- Slack: Phase 2 ended Oct 19 instead of Oct 27. 22 days remain before the Nov 10 freeze.

**Known limitations:**
1. Margin confound, in both RQ1 and RQ2: FPs sit nearer p = 0.5, so the same perturbation moves them more. Nothing yet controls for this; a margin-matched comparison would be a protocol change and needs the user.
2. Precision limits in the knockout measurements:
   - 30.5% of llava's knockout deltas are exactly 0 at fp16 logit resolution, so small effects are invisible (line 2785). For comparison, qwen has 0.025 and internvl 0 (lines 2788-2789).
   - fp16 results differ slightly between machines (laptop vs Kaggle T4).
3. Limits of the knockout design:
   - Only single-layer knockout was run, and only of the image-token keys for the answer query.
   - The 300 questions are enriched for FPs, so the "all" curves are not POPE-representative.
   - Attention mass is descriptive only (R2.5).
4. The report checker matches values anywhere in a registry of about 20,000 numbers, so claims still need in-context spot-checks. The lead spot-checked about 12 claims in this phase.

**Recommended next step:**
1. The user reviews the midterm PDF and slides and answers the three open questions above. The lead or a builder then condenses the report if the course sets a page limit.
2. Submit on Oct 27.
3. Phase 3 (benchmarks, detector v1, VCD/PAI reproduction; PLAN says it starts Oct 28) can start early, with the user's approval of a plan via `/lead`.

## 2026-10-20: session wrap-up after Phase 2 (lead, /lead session)

**State:** Phases 0-2 complete; nothing running or queued; everything committed and pushed (GitHub ManushPatel08/VLM-Project, main). `docs/pipeline/TASKS.md` starts with a STATE block for the next `/lead` session.

**Done since the Phase 2 section:**
- Team progress update for Adwait and Vignesh: `reports/team_updates/VLM_Team_Progress_Update_2026-10-19.pdf` (10 pages) and `.md` (same text, for pasting into an LLM). It covers phase status, key results, caveats, decisions needed, and Appendices A-E: rules, existing code, data and runs, decisions and solved problems, and work not started yet (so nobody rebuilds existing work). A live, editable copy exists as a private Claude Doc owned by Manush ("Looking Without Seeing: Team Progress Update"); teammates can open it only if Manush shares it.
- Manush's machine, Claude Code: the npm-installed CLI was stuck at 2.1.280 because `autoUpdates` was false in `~/.claude.json`. It is now 2.1.304 with auto-updates on (backup `~/.claude.json.bak-before-autoupdate`). `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1` is set in the user environment, and six claude-code-mods plugins (context-bar, where-am-i, usage-meter, agent-radar, mission-control, browser-lanes) are installed and working. This does not affect the harness or any result.

**Open decisions (user):**
1. Course page limit for the midterm (report is 27 pages).
2. Author list and order; keep or drop Geva et al. 2023; who presents which of the 13 slides.
3. Start Phase 3 early or on Oct 28.
4. Control FP vs TP contrasts for the answer margin before the final report (protocol change).

**Recommended next step:** in a new session, `/lead` resumes, posts the 5-line update and stops for the decisions above. On the user's go for Phase 3, archive the Phase 1-2 pipeline files (`docs/pipeline/archive/phase1_2_*.md`) and plan Phase 3 from PLAN (H2 loaders, R3.1-R3.4 detector v1, R4.1-R4.3 VCD/PAI on llava with the rebalancing control, A1, R4.7 scope check Nov 3). If the user sets a page limit, add a WRITE task to condense `reports/midterm/report.md` (numbers stay registry-checked) before Oct 27.

## 2026-11-15: Phase 3 complete (benchmarks, detector v1, VCD/PAI reproduction; lead, /lead session)

**Phase completed:** Phase 3. All tasks are done except P3-8 (deferred):
- P3-1: loaders and manifests.
- P3-2: scorers.
- P3-3: benchmark runner.
- P3-4: VCD and PAI.
- P3-5: Kaggle bundle.
- P3-6: analysis.
- P3-7: detector stability fix.

All runs are done except R17 (deferred):
- R11: data prefetch.
- R12, R13: qwen and internvl benchmarks on the laptop.
- R14: llava benchmarks on Kaggle.
- R15: llava VCD on Kaggle.
- R16: llava PAI and pai_always on Kaggle.

Verification on 2026-11-15: `pytest -q` gives 867 passed and 1 skipped; `ruff check vlmhall scripts tests` is clean. Everything is committed locally on main, which is ahead of origin/main. It is **not pushed**: that needs the user's "push".

**Scope decision (R4.7).** Inputs and outcome are in `docs/pipeline/SCOPE_CHECK.md`. On 2026-11-15 the lead recommended the following; the user replied "Do the next steps", and the lead recorded the recommendations as adopted:
1. R4.1/R4.2 are judged on absolute values, per the SPEC criterion (within about 1 point of published acc/F1 on the matching split).
2. The official-script settings are accepted, with no reruns at the papers' stated settings:
   - VCD: alpha 1, beta 0.2, noise step 500 (paper: beta 0.1, T 999).
   - PAI: alpha 0.2 (paper: 0.5).
3. A1 (P3-8/R17) is deferred.
4. **Layer-targeted PAI (R4.4) is dropped.** At the published setting, PAI flips none of the 1,500 paired greedy answers, which leaves a layer-targeted variant little room. Per PLAN, Phase 4 therefore runs the full evaluation of the reproductions and the final detector only.

**Requirements:**

| ID | Status |
|---|---|
| H2, H3 | met. Loaders and frozen manifests for MME perception, HallusionBench, AMBER (discriminative and generative), CHAIR-500 and VQAv2-1000. All 18 model x benchmark cells are complete. |
| R3.1-R3.4 | met as in PR #2, with fits stabilised by P3-7. Still partial: no attention or logit-lens features, and no AMBER test. |
| R4.1 (VCD) | partially met. 4 of 6 split x metric cells (acc/F1) are within 1 point; adversarial is above the published value. |
| R4.2 (PAI) | met. 3 of 4 cells are within 1 point; Table 2 accuracy is +1.17. |
| R4.3 | met. Matched rebalancing control for every method. |
| R4.7 | met (decision above). |
| A1 | open, deferred. |

**Acceptance (PLAN Phase 3):**
- Each scorer is checked on a tiny fixture with a known answer (P3-2): met.
- Detector AUROC with CI vs the confidence-only baseline on image-disjoint test data (RESULTS.md lines 2874-2917): met.
- VCD/PAI POPE numbers on llava sit next to the published ones (`results/llava/rq4/rq4_repro.md`): met.
- Scope decision written here: met.

**Key results** (each value is in `docs/pipeline/RESULTS.md` at the line given):

VCD and PAI reproduction on llava POPE:
- **VCD vs published, accuracy:**
  - random: ours 87.30, published 87.73 (line 2962).
  - adversarial: ours 83.30, published 80.88 (line 2970).
- **VCD vs our greedy baseline** (paired, n=500 per split):
  - adversarial accuracy diff -2.40 points, CI [-4.80, -0.20] (line 2944).
  - pooled diff -1.13 points (line 2945).
- **PAI vs published** (mean of splits): accuracy 86.99 vs 85.82 (line 2986); F1 86.03 vs 85.97 (line 2987).
- **PAI vs greedy:** 0 of 1,500 answers change, McNemar b = c = 0 (line 2955).
- **The published VCD gains are measured against sampled decoding.** Against greedy and the matched yes-ratio control, neither method reduces hallucination on POPE.

Detector v1:
- **qwen, FP vs all other answers, H3a split** (lines 2874-2875): AUROC 0.948 with the cheap 7-feature set vs 0.849 for confidence alone; paired diff +0.099, CI [0.073, 0.128].
- **internvl** (lines 2890-2891) and **llava** (lines 2906-2907) show the same pattern.

Benchmark baselines (`results/bench_baselines/bench_baselines.md`):
- **MME perception:** internvl 1628.7 (line 3022), llava 1514.1 (line 2994).
- **qwen is best on hallucination:**
  - HallusionBench all-question accuracy 63.1% (line 3009).
  - AMBER yes/no accuracy 88.4% (line 3012).
  - Lowest CHAIR_s: qwen 11.6, internvl 15.8, llava 25.2 (lines 3018, 3032, 3004).
- **AMBER relation questions** are the weakest category for every model; llava scores 57.7% (line 3050).

**Incidents:**
- **P3-6:** the reproduction analysis compared each method to published values only on the 1,500 questions that greedy covers. The lead caught it in a spot-check. One reassignment added a method-alone table on all 9,000 questions.
- **Lead errors, not code incidents:**
  - A VCD spot-check grouped rows by `method`, which mixed vcd and vcd_sample.
  - A NaN check read the literal VQAv2 answer "None" as missing, because pandas parses "None" as NA by default; the scorer uses csv and was unaffected.
- **Operations:** Chrome connection problems delayed the Kaggle runs by about half a day. Kaggle allows 2 batch GPU sessions at once, so R14 waited for R16 to finish.

**Deviations from the plan:**
- **Schedule:** Phase 3 ran Nov 13-15, not Oct 28-Nov 3. The user said on 2026-11-13: "don't worry about the dates, we are falling behind, just start".
- **Slack:** the submitted midterm moved the scope check to Nov 15 (met today) and the freeze to Nov 21, which leaves 6 days. The final report is due Dec 10.
- **Compute:**
  - R13 took 4 h 13 min against a 2 h estimate, because InternVL writes AMBER descriptions of about 618 tokens.
  - llava benchmarks ran on Kaggle T4 x2 (fp16, device_map auto).
  - qwen's chair_500 has one float32 row (q477671), from the designed per-item NaN fallback.

**Known limitations:**
1. **AMBER generative is length-confounded.** Mean description length: llava 89.6, qwen 151.1, internvl 618.2 tokens (lines 3036-3041). internvl's Hal 73.7 (line 3030) reflects length as much as grounding. CHAIR-500 is capped at 64 tokens.
2. **Our VCD/PAI baseline and settings differ from the papers'.** We compare against greedy, not the paper's sampled "Regular" baseline. The settings differ too (external/README.md, "Protocol differences" item 5), as do the prompt, letterbox image handling and cache-free decoding.
3. **The llava benchmark rows come from Kaggle T4s, and the qwen and internvl rows from the laptop RTX 5070 Ti.** fp16 differences between the two machines are small but not zero.
4. **The margin confound from Phases 1-2 is still uncontrolled** (FPs sit nearer p = 0.5).

**Recommended next step:**
1. The user says "push" to publish the local commits.
2. With the user's approval via `/lead`, start **Phase 4 at reduced scope** (R4.4 dropped). It covers:
   - the full R4.5 metric set for greedy / VCD / PAI / rebalance on qwen and llava (internvl if time);
   - paired tests;
   - MME/VQAv2 deltas;
   - the R3 final detector with the R1 and R2 features;
   - the H9 recheck.
   VCD/PAI on qwen run on the laptop GPU; anything more on llava needs Kaggle.
3. Freeze Nov 21, then Phase 5 (report, figures, demo) toward Dec 10.

## 2026-11-18: Phase 4 complete (full VCD/PAI evaluation, final detector, H9 recheck; lead, /lead session)

**Phase completed:** Phase 4 at reduced scope (R4.4 dropped at the Phase 3 scope check). All tasks are done:
- P4-1: KV-cached generation for VCD and PAI.
- P4-2: one-pass RQ3 features (per-layer image-attention mass and logit lens).
- P4-3: Kaggle bundle for llava.
- P4-4: full evaluation table (`scripts/analyze_rq4_full.py`) and H9 recheck.
- P4-5: final detector.
- P4-6: detector clipping variant and feature-shift diagnostics.

All runs are DONE:
- R18: qwen POPE with VCD and PAI.
- R19: qwen benchmarks with VCD and PAI, on the laptop.
- R20: llava on Kaggle (greedy POPE 9000, features, VCD/PAI benchmarks).
- R21: qwen and internvl one-pass features.

One planned piece was not run: llava VCD/PAI on AMBER (R20's quota fallback).

Verification on 2026-11-18: `pytest -q` gives 1074 passed and 1 skipped; `ruff check vlmhall scripts tests` is clean. Committed and pushed to origin/main.

**Requirements:**

| ID | Status |
|---|---|
| R4.5 | mostly met. greedy, VCD, PAI and rebalancing are evaluated on qwen and llava across POPE (the 8,500 non-tuning questions), MME perception, HallusionBench, AMBER, CHAIR-500 and VQAv2-1000, with added latency (`results/rq4_full/rq4_full.md`). Open: llava VCD/PAI on AMBER (Kaggle quota) and internvl (stretch, not run). |
| R4.6 | met. Paired diffs vs greedy (paired bootstrap, plus McNemar on yes/no items) and vs the matched rebalancing control on yes/no benchmarks (N/A on generative ones, stated in the table). Regression flags for MME (within 20 points) and VQAv2 (within 1 point), with raw deltas. |
| R3.1-R3.4 final | met. 48-feature (full_v2) and one-pass detectors for all three models, tested on POPE H3a and on AMBER discriminative (POPE-trained). P4-6 adds a clipping sensitivity variant. |
| H9 recheck | met. POPE greedy vs published: 12 of 12 comparisons within 3 points, with the published value inside our 95% CI. qwen pooled F1 85.99 vs 85.9 (line 3428); llava per-split F1 87.52 / 86.23 / 84.20 vs 87.3 / 86.1 / 84.2 (lines 3430-3432), now on pope_full_9000. |
| R4.4 | dropped (R4.7, Phase 3). |
| A1 | open, deferred. |

**Key results** (`docs/pipeline/RESULTS.md` lines 3222-3439; display values from `results/rq4_full/rq4_full.md`, in points; paired 95% CIs):

POPE, pooled over the 8,500 questions:
- **VCD lowers accuracy on both models.**
  - qwen: 86.26 vs greedy 87.11, diff -0.85 [-1.32, -0.30], McNemar b/c 113/185 (line 3310).
  - llava: 85.55 vs 86.98, diff -1.42 [-2.13, -0.73], b/c 183/304 (line 3344).
- **Against the matched yes-ratio control, VCD's loss is larger:** qwen -1.14 [-1.65, -0.61] (line 3369), llava -1.81 [-2.53, -1.14] (line 3383).
- **PAI leaves POPE unchanged.**
  - qwen: diff 0.00 [-0.15, +0.14], b/c 9/9 (line 3318).
  - llava: +0.04 [-0.11, +0.19], b/c 10/7 (line 3352).
  - It agrees with greedy on 99.8% of answers for both models (lead check, RUNS.md R19).
  - Against its control, qwen gains +0.12 [+0.01, +0.25] (line 3373).

Generative hallucination:
- **Both methods raise hallucination on qwen.**
  - CHAIR-500 CHAIR_s: greedy 11.60, VCD 16.00 (+4.40 [+1.19, +7.80]), PAI 17.60 (+6.00 [+2.60, +9.40]) (lines 3334-3335).
  - AMBER Hal: greedy 42.93, VCD 56.47 (+13.55 [+10.36, +16.73]), PAI 47.31 (+4.38 [+1.20, +7.77]) (lines 3332-3333).
- **On llava CHAIR-500, CHAIR_s does not change:** VCD +1.00 [-3.60, +5.20], PAI -0.60 [-4.21, +3.20]. Recall drops by about 2 points under both (lines 3362-3363).

Other benchmarks:
- **HallusionBench:** the only significant gain is llava VCD on pair accuracy, 16.26 vs 12.31, +3.96 [+1.68, +6.36] (line 3358). It holds against the matched control: +3.74 [+1.32, +6.39] (line 3390). qwen pair accuracy does not move (lines 3324, 3326).
- **AMBER discriminative (qwen):** VCD -1.35 [-1.68, -1.01] (line 3328); PAI +0.07 [-0.05, +0.19] (line 3330).

Regression checks (R4.6):
- **VCD fails VQAv2 on both models:**
  - qwen -3.63 [-5.48, -2.04] (line 3396);
  - llava -6.09 [-8.13, -4.28] (line 3402).
- **VCD fails MME on qwen:** -29.7 [-64.6, +7.4] points (line 3392). The flag uses the point estimate; the CI includes 0. It passes on llava: -17.0 (line 3398).
- **PAI passes every check:** MME qwen -1.1, llava -12.9; VQAv2 qwen -0.07, llava -0.50 (lines 3394, 3400, 3397, 3403).

Added latency per item, same machine:
- POPE:
  - qwen (laptop): VCD +0.141 s, PAI +0.041 s, over greedy's 0.133 s (lines 3404-3405).
  - llava (T4): VCD +0.451 s, PAI +0.201 s, over 0.482 s (lines 3418-3419).
- CHAIR-500:
  - qwen: VCD +1.90 s, PAI +3.05 s, over 1.89 s (lines 3414-3415).
  - llava: VCD +4.29 s, PAI +4.93 s, over 4.38 s (lines 3424-3425).

**Reading.** At the official settings and against greedy decoding:
- VCD hurts POPE, AMBER-disc and VQAv2, and it hurts qwen's captions.
- PAI is close to a no-op on yes/no answers and raises qwen's caption hallucination.
- The one robust gain is VCD on llava's HallusionBench pairs.
- Neither method reduces object hallucination on POPE, CHAIR or AMBER for these two models (SPEC I5: reported as found).

Final detector (P4-5), FP vs all other answers, AUROC [95% CI]:
- **POPE H3a test (adversarial questions of test images):**
  - qwen onepass 0.943 [0.915, 0.966] vs confidence 0.849 (lines 3082, 3078);
  - internvl full_v2 0.913 [0.849, 0.967] vs 0.771 (lines 3056, 3051);
  - llava full_v2 0.948 [0.908, 0.979] vs 0.810 (lines 3170, 3165).
- **AMBER discriminative, POPE-trained, onepass vs confidence:**
  - qwen 0.884 vs 0.778 (lines 3086, 3084);
  - llava 0.842 vs 0.724 (lines 3173, 3171);
  - internvl 0.532 vs 0.792 (lines 3059, 3057). Clipping to the training range lifts it to 0.849 (line 3143). The cause is out-of-range yes_no_mass (lines 3162-3164).
- **For any error vs correct, the features do not beat confidence:**
  - POPE: qwen onepass diff -0.014 [-0.036, 0.008] (line 3091).
  - AMBER: below confidence for every model, e.g. qwen 0.708 vs 0.828 (lines 3095, 3093).
  - The gain is specific to FP hallucinations.

**Incidents** (TASKS.md incident log):
- **P4-5:** the AMBER fp label was defined on existence questions only, where every gt is "no". That made fp equal pred_yes and gave a degenerate AUROC of 0.998. One reassignment applied the POPE rule to all items; the degenerate output was overwritten with the user's approval.
- **P4-3:** five old test assertions pinned the pre-Phase-4 job sets. One reassignment added them to Files.
- **P4-1:** PAI's cache speedup is 2.3x, against a 5x target (VCD reaches 5.2x). This is a ceiling of the method: the text-only stream is short. Accepted.
- **Operations (R19/R21):**
  - The first snapshot export had CRLF line endings, so the CHAIR scorer refused the synonym file; re-exported and verified.
  - A paused chain's bash subshell survived "Stop" and later started PAI next to VCD, which ended in an OOM with no rows lost. The pause procedure now kills the bash first.
  - OSError 1455 (Windows commit limit) hit the per-item float32 reload for chair_500 q477671 twice. Fixed by a reboot and a single-item float32 process.
  - The Claude Code session ended once mid-run (2026-11-18 13:39Z) with no rows lost.

**Deviations from the plan:**
- **Schedule:** Phase 4 ran Nov 15-18 (PLAN: Nov 4-10). The submitted midterm moved the freeze to Nov 21, which leaves 3 days of slack. The final report is due Dec 10.
- **Scope:**
  - llava VCD/PAI on AMBER was dropped by the R20 quota fallback.
  - internvl VCD/PAI (stretch) was not run.
  - POPE uses the 8,500 non-tuning questions, per SPEC. The I4 item_key rule would leave 7,975; the table states the gap.
- **Compute:** R19 ran over 3 days of wall time because of the user's pauses (gaming, overnight) and two OSError 1455 crashes. qwen chair_500 q477671 is float32 under greedy, VCD and PAI (the designed per-item fallback; rows carry a dtype column).

**Known limitations:**
1. **llava has no VCD/PAI on AMBER**, so the generative comparison on llava rests on CHAIR-500 alone.
2. **The settings are the official scripts'**, not the papers' stated ones (VCD beta 0.2, T 500; PAI alpha 0.2), and the baseline is greedy, not the papers' sampled decoding. Our negative results do not contradict the papers' gains over sampling.
3. **CHAIR-500 captions are capped at 64 tokens.** For qwen, 1 of 1,500 captions across greedy, VCD and PAI ends on EOS. AMBER generative is length-confounded (Phase 3, limitation 1).
4. **llava rows come from Kaggle T4s**, and qwen's from the laptop RTX 5070 Ti. Latency is compared on the same machine only.
5. **The detector's AMBER transfer depends on feature ranges.** internvl needs clipping, and the error detector stays below confidence on AMBER.

**Recommended next step:**
1. Freeze on Nov 21.
2. Phase 5: report, figures and demo toward Dec 10, every number from RESULTS.md.
3. Optional, on the user's call: llava AMBER VCD/PAI on Kaggle after the quota resets (about 14 GPU-h).

## 2026-11-18: Phase 5 first full draft complete (report, figures, demo, README, slides; lead, /lead session)

**Phase completed:** Phase 5 to a complete first draft, on the user's "Do as much as possible start". All tasks are done:
- P5-1: Phase 3-4 figures.
- P5-2: demo CLI.
- P5-3: README.
- P5-4: multi-file report build.
- P5-5a/b: final report draft in 12 section files.
- P5-6: slides draft.
- P5-7: .gitattributes fix.

No experiment runs; every number comes from the frozen Phase 0-4 results. Deferred to the user: R22 (llava AMBER VCD/PAI on Kaggle) and A1 (API reference). Pipeline files: `docs/pipeline/{CONTEXT,TASKS,RUNS}.md`; Phase 4's are in `docs/pipeline/archive/phase4_*.md`.

Verification on 2026-11-18:
- `pytest -q` gives 1141 passed and 1 skipped; `ruff check vlmhall scripts tests demo` is clean.
- **Fresh-clone check** (PLAN acceptance), on commit f3da99a with `git clone -c core.autocrlf=true`:
  - `external/chair_synonyms.txt` checks out LF and passes its sha256 check.
  - `make_figures.py` regenerates all 16 figures byte-identical to `figures/`.
  - pytest in the clone gives 1140 passed and 2 skipped; the extra skip is the designed `checks/`-absent test.
  - The environment was not reinstalled (no package installs in this phase), but the .venv matches all 21 pins of `requirements.txt`.

**Deliverables:**
- `reports/final/`:
  - `sections/00_front.md` to `12_references.md`, one file per section for its owner to revise;
  - `report.md`, assembled by `build_report.py --assembled`;
  - `report.pdf`, 53 pages with 13 figures;
  - `slides.md` and `slides.pptx`, 16 slides with speaker notes.
- `figures/`: 16 figures. New: `bench_baselines`, `rq1_confidence_matched`, `rq3_detector_final`, `rq4_vs_greedy`.
- `demo/demo.py` and `demo/README.md`: an image + question, or a POPE item, gives:
  - the answer and p_yes;
  - p_yes, flip and KL under the six RQ1 conditions;
  - the final detector's FP score;
  - greedy / VCD / PAI answers.

  On qwen adversarial/556 it reproduces every stored value with |diff| 0.
- `README.md`:
  - setup for Windows CUDA, macOS MPS and Kaggle;
  - one command per experiment (all 28 scripts pass `--help`);
  - rebuild steps, the demo, the integrity rules and the GitHub workflow.

**Requirements:**

| ID | Status |
|---|---|
| D2 | partially met: a complete draft of the report, code, demo and slides. Open: team revision, presentation split and rehearsal, final submission by Dec 10. |
| D3 | met. `check_report_numbers.py` on `report.md` + `slides.md`: 4495 numeric tokens, 0 unmatched, 0 placeholders. |
| D4 | met. Every figure comes from `make_figures.py` and `results/`, and a fresh clone regenerates them byte-identically. |
| D5 | met. README; the install itself was not re-run (see above). |
| R2.5 | met. Section 5 and slide 8 state that attention maps are descriptive and knockout carries the causal claim. |

**Correction to earlier sections:**
- **Margin confound.**
  - The Phase 3 (limitation 4) and Phase 4 sections say the RQ1/RQ2 margin confound is uncontrolled. That is wrong for RQ1.
  - Adwait's `scripts/analyze_confidence_matched.py` (Oct 27-28) is registered at RESULTS.md lines 2790-2873 for all three models.
  - Matching each FP to TP answers with a similar starting yes-no gap keeps 0.168 / 0.203 / 0.156 of the raw no_image KL difference (qwen / internvl / llava; lines 2806, 2824, 2842). The matched difference excludes zero for qwen and llava, not internvl. The shuffle4 flip difference survives only for qwen: 0.114 [0.025, 0.201] (line 2799).
  - The RQ2 knockout contrasts are not matched. The final report leads RQ1 with the matched reading, and the team doc was corrected.
- **Detector on AMBER.** The Phase 4 section quotes onepass AUROCs for the detector on AMBER. The cheap set transfers better (qwen 0.914, llava 0.901; lines 3085, 3172), and the report uses those.

**Key results** (unchanged from Phases 1-4; the report's main messages, with their RESULTS.md lines):
- **RQ1:** hallucinated "yes" answers are mainly low-confidence answers, with a small remaining image-reliance deficit in qwen and llava (lines 2799-2842).
- **RQ2:** the image-access bands are weak and overlap across families only at relative depth 0.406-0.417 (line 2787).
- **RQ3:** the cheap 7-feature detector beats confidence alone on POPE H3a: qwen AUROC 0.948 vs 0.849 (lines 3079, 3078). It transfers to AMBER for qwen and llava, not for internvl.
- **RQ4:** neither VCD nor PAI reduces hallucination against greedy and the matched control (lines 3310-3403). The one gain is VCD on llava's HallusionBench pairs, +3.96 points (lines 3358, 3390).

**Incidents** (TASKS.md):
- **P5-2:** a resumed demo run printed "device cpu" although its rows came from CUDA float16. One reassignment; the results were unaffected.
- **P5-3:** the builder found that `.gitattributes` missed `external/chair_synonyms.txt`, the root cause of the Phase 4 R19/R21 CRLF incident. Fixed by P5-7, with a guard test.
- **P5-5a:** the builder may not read the proposal PDF, so the lead checked the citations. All 15 proposal references are present and identical. Added beyond the proposal: Geva et al. 2023 (knockout) and nostalgebraist 2020 (logit lens).
- **Lead documentation error:** the outdated margin-confound claim above; corrected here and in the team doc.

**Deviations from the plan:**
- Phase 5 ran Nov 18 (PLAN: Nov 11-14).
- The demo is a CLI, not a notebook: Jupyter is not installed and no packages were added. It toggles greedy / VCD / PAI instead of layer-PAI (R4.4 dropped).
- The slides were drafted now instead of in the buffer.
- The report is split into section files so each owner can revise their own.
- Slack: 3 days to the Nov 21 freeze, 13 days to the Dec 1 full-draft target, 22 days to the Dec 10 deadline.

**Known limitations:**
1. **The report is a lead-written first draft (53 pages).**
   - The owners still have to revise their sections.
   - The course page limit is unknown.
   - The author order is the midterm's until the team decides.
2. **The team should confirm the two added citations:** Geva et al. 2023 and the logit-lens post.
3. **The demo refits the cheap detector on CPU**, because the fitted scaler was not saved. The refit matches the stored scores to about 1e-16 on all three models.
4. **The PDF renderer draws thin grey bars** at the top of some lines. The midterm PDF has the same artifact; it is a polish item.
5. **The llava AMBER VCD/PAI gap** and internvl's absence from RQ4 are stated in the report.

**Recommended next step:**
1. The team decides on R22 (before the Nov 21 freeze) and A1, and settles the page limit, author order and presenters (team doc).
2. Each owner revises their section file on a branch and opens a pull request, for the full draft on main by Dec 1.
3. Rebuild with:
   - `scripts/build_report.py --src reports/final/sections/*.md --out reports/final/report.pdf --assembled reports/final/report.md`;
   - `scripts/check_report_numbers.py --src reports/final/report.md reports/final/slides.md` (it must report 0 unmatched);
   - `scripts/build_slides.py --src reports/final/slides.md --out reports/final/slides.pptx`.
4. Dec 2-10: review, polish, a rerun only if a reviewer asks for one, rehearsal, and submission.

## 2026-11-23: Buffer phase, round 1 complete (review, PDF fix, figures, slides; lead, /lead session)

**Done** on the user's "go":
- B1: PDF renderer fix.
- B2: independent review.
- B3: review applied.
- B4: slide render check.
- B6: figure fixes.
- B7: slide-sized figures.

B5 (cut to the course page limit) waits for the limit. No runs. R22 (llava AMBER VCD/PAI) was not decided before the Nov 21 freeze, so the gap stays as the report states it. Pipeline files: `docs/pipeline/{CONTEXT,TASKS,RUNS,REVIEW}.md`; Phase 5's are in `archive/phase5_*.md`.

Verification on 2026-11-23: `pytest -q` gives 1155 passed and 1 skipped; `ruff check vlmhall scripts tests demo` is clean. `check_report_numbers.py` on `report.md` + `slides.md`: 4732 numeric tokens, 0 unmatched.

**State of the deliverables:**
- `reports/final/report.pdf`: 57 pages, 13 figures.
- `slides.pptx`: 16 slides, 7 figures; the speaker notes total 15:00 with no time for questions.
- `figures/`: 16 report figures plus `slide_rq1` and `slide_rq4`.

**What changed and why:**
- **B1, the renderer artifact.** A MuPDF Story bug redraws earlier table-header and code-block backgrounds as thin empty bars on later pages. `build_report.py` now removes them: 5,160 to 0 bars, with page text and images unchanged. The submitted midterm PDF was not rebuilt.
- **B2, the review.** An independent review (`docs/pipeline/REVIEW.md`) found 50 issues: 4 must-fix, 19 should-fix and 27 nits. The lead's decisions are recorded there, and B3 applied every accepted item. The ones that change claims:
  - **PAI reproduction.** The llava PAI result matches the published numbers because greedy alone already does (PAI 86.99 vs greedy 86.94 accuracy; 0 of 1,500 answers changed in Phase 3). The report now says this check tests the harness, not PAI's attention boost.
  - **qwen VCD captions.** The AMBER Hal increase under VCD is confounded by length: 245.1 vs 151.1 new tokens (RESULTS.md 3440, 3036). RQ4's caption claim now leads with CHAIR-500, where every method writes about 64 tokens (3442-3445).
  - **Benchmark rankings.** They are stated only where the CIs separate. The "no ranking on HallusionBench" sentence was false.
  - **RQ3 headline.** The detector's gain over confidence on FP vs all comes from knowing the answer direction. Among "yes" answers it equals confidence.
  - **RQ1 and RQ2 mechanisms.**
    - The margin confound is explained as distance to the counterfactual output, not "room to move".
    - The matched contrast may partly condition on a mediator.
    - The RQ2 FP size difference is partly built into the log p(gt) metric.
  - **Statistics.** Pooled McNemar p-values ignore item_key clustering; the cluster CIs govern.
  - **Units.** The abstract and figures now use the same units as the tables: points, with MME in perception points.
- **B4 and B7, the slides.** PowerPoint exports of all 16 slides were checked: nothing overflows. Two 12- and 14-panel figures were replaced by slide-sized `slide_rq1` and `slide_rq4` figures, and per-slide timings were added.
- **New RESULTS.md rows 3440-3446**, from existing script outputs: caption lengths per method (`scores.json`) and the internvl feature-shift summary (`detector_final_shift` csv). No new runs.

**Incidents:** none in code. The review findings were document corrections.

**Known limitations:**
1. **The report is still lead-written.** No teammate revision is on GitHub yet; the owners in the team doc should revise their section files.
2. **Waiting on the user:**
   - the course page limit (the cut candidates are REVIEW items 44-49);
   - the author order and presenters;
   - A1;
   - the Geva et al. 2023 and logit-lens citations.
3. **`bench_baselines.pdf` is not byte-reproducible:** its last float digit varies with PYTHONHASHSEED in about 1 run in 6. The PNG is stable.
4. **Two review suggestions were not taken,** because they need sources that are not fetched in this phase: a VLMEvalKit citation and the VCD paper's greedy-ablation number. The report says the greedy ablation exists and was not compared.

**Recommended next step:**
1. The user gives the page limit; then run B5, cutting from REVIEW items 44-49, with the full version kept as an appendix.
2. The team revises their sections by Dec 1, one pull request each, following the team doc.
3. Remove the draft status note (REVIEW item 50) before submission.
4. Rebuild, run the number check, rehearse with `slides.pptx`, and submit by Dec 10.

## 2026-11-24: Buffer phase, round 2 (paper, video deck, script)

**Completed:** B5, B9, B10, B8 (docs/pipeline/TASKS.md). User input: the course page limit is 6-8 pages; the presentation is a 10-minute recorded video made by the three team members from the slide deck.

**Deliverables now on main:**
- `reports/final/paper.pdf`: the 6-8 page submission, 8 pages including references. Built from `reports/final/paper/00_front.md` to `09_references.md`, one file per section for its owner. It has 3 figures and 2 tables, and points to the full report for details.
- `reports/final/report.pdf`: the full technical report, 58 pages. Figure captions are now printed under every figure (before this they were alt text only and invisible). Table 5 fits the page.
- `reports/final/slides.pptx`: 12 slides for the video, timed to 9:30 with 0:30 of slack; 3:10 per speaker. It has a new theme in `scripts/build_slides.py` and 4 slide-sized figures (slide_rq2_depth, slide_rq2_fp, slide_bench, slide_rq3_pope). Each slide's notes hold the spoken text first.
- `reports/final/script.md` / `script.pdf`: the narration per slide with hand-offs, a timing table and a recording plan. Two ways to record: one recorded call, or PowerPoint Record and then Export to MP4. At 140 wpm it runs 8:42, or 9:34 with every number read out in full.
- Speakers (proposed from the section owners): Manush slides 1-4, Adwait 5-8, Vignesh 9-12.

**Requirements:**
- D3: met. check_report_numbers on report.md, paper.md, slides.md and script.md gives 5142 tokens, 0 unmatched.
- D4: met. Every figure comes from make_figures.py, and the report figure files are unchanged.
- R2.5: met. It is stated in the paper (Sections 5 and 8) and on slide 5.
- D2: still partial. Open items: the team's revisions, recording the video, and submission.

**Verification:** pytest 1196 passed, 1 skipped; ruff clean.

**Incidents:**
- The full report had no visible figure captions and Table 5 ran off page 10. B2 and the lead's integration missed both; B5 found them. Fixed by B10.
- MuPDF drops a page's text when a bare `<img>` HTML block starts that page. The paper wraps each image in a paragraph.

**Deviations from the plan:**
- The submission is a separate short paper. The long report is kept as the full technical report rather than turned into an appendix.
- There are no Questions or backup slides, since the presentation is a recorded video.

**Schedule:** 7 days to the Dec 1 full draft; 16 to the Dec 10 deadline.

**Known limitations:**
- Every text is still lead-written.
- The talk timing is an estimate; one timed rehearsal is the real check.
- The closing slide names "the project repository" without a URL.
- Table 7 of the full report sits 1.9 pt past the right margin.
- llava has no VCD/PAI results on AMBER.
- Two citations are still to be confirmed (Geva et al. 2023, the logit lens).

**Recommended next step:**
1. The team agrees the speaker split and author order, then each speaker rehearses once with a timer.
2. The team records the video (script.pdf, "Recording plan").
3. Owners revise their paper sections (reports/final/paper/) by Dec 1, one pull request each. After any change: rebuild, run the number check, and keep the paper at 8 pages or fewer.
4. Submit paper.pdf, the video and the code by Dec 10.

## 2026-11-30: Buffer phase, round 5 (course submission format)

**What changed:** the course announcement of Nov 30 set a new format. Due Dec 11 (extended), and every member submits:
1. the report in the course LaTeX template (fixed headings, 6-8 pages, PDF named LastName_FirstName_SBUID.pdf);
2. the code as a zip;
3. a deck of about 5-6 slides with set content;
4. a 5-7 minute video.

The midterm grading feedback also asked for slides with less text and qualitative examples. The 8-page Markdown paper and the 12-slide 10:00 deck are superseded.

**Deliverables:**
- **Report.** `reports/final/final_report.pdf` is built from `reports/final/latex/main.tex` and `bibliography/references.bib` (B14).
  - It has the template's 8 headings, unchanged and in order.
  - Figures: a TikZ method figure, a qualitative example, and the RQ1 raw vs margin-matched figure. Table: the RQ4 results.
  - RQ2 now reports the margin-matched knockout with its caveat. This comes from Adwait's PR #3.
  - It is 8 pages including references, compiled on Overleaf (TeX Live 2026) with 0 warnings.
  - `final_report_overleaf.zip` is the matching Overleaf project, which is also in the user's Overleaf account.
- **Deck and script.** `reports/final/slides.pptx` has 6 slides at 6:00 (B13). Speakers: Manush on slides 1-2, Adwait on 3-4, Vignesh on 5-6.
  - Slide 1 shows a qualitative POPE example picked by a fixed rule; its numbers are in the last row of RESULTS.md.
  - Slide 3 covers the midterm roadblocks: each roadblock, its fix and the outcome.
  - `reports/final/script.pdf` holds the narration, estimated at 5:47.
- **Code.** `scripts/make_code_zip.py` builds the code zip (B12). `scripts/build_latex_report.py` builds the Overleaf zip, the PDF when a TeX engine is installed, and the meta. `check_report_numbers.py` now reads `.tex` files, treating `\texttt{}` and `\const{}` as non-result constants.

**Requirements:**
- D3: met. check_report_numbers on latex/main.tex, slides.md, script.md, report.md and paper.md: 5164 tokens, 0 unmatched.
- D4: met. Every figure comes from make_figures.py. The qualitative figure's pixels come from the POPE dataset through the frozen manifest, as noted in the manifest. The report figure files are unchanged.
- R2.5: met. It is stated in the report (Section 3.4) and in the slide 4 notes.
- D2: report, code and deck ready. The video is still to be recorded.

**Verification:** pytest 1248 passed, 1 skipped; ruff clean.

**Incidents:** none.
- The v1 Overleaf compile had 2 font warnings (`\textbackslash` in `\texttt`). They were fixed in v2 as a normal review step.

**Deviations from the plan:**
- The report is compiled on Overleaf through the browser, because there is no local TeX engine. The user approved a Tectonic fallback, which was not needed.
- The B13 example was added at the user's request, after the midterm feedback.

**Schedule:** 11 days to the Dec 11 deadline.

**Known limitations:**
- Page 8 of the report is full, so any added text needs an equal cut.
- In the report, Table 1 and Figure 3 float a page after their first mention.
- The code zip leaves out the results/ files over 2 MB (per-row files; ZIP_CONTENTS.md lists them).
- The qualitative figure needs `results/qwen/rq1/rows.csv` and the POPE dataset to regenerate.
- llava has no VCD/PAI on AMBER.
- Two citations are still to be confirmed (Geva et al. 2023, the logit lens).
- Every text is lead-written.

**Recommended next step:**
1. Each speaker rehearses their slides once with a timer, then the team records the video from script.pdf. The final video must be 5:00-7:00.
2. Teammates read the report. Any edit goes into `reports/final/latex/main.tex` (or the Overleaf project, then copied back), followed by the number check and a recompile at 8 pages or fewer.
3. Each member renames the report PDF to LastName_FirstName_SBUID.pdf and submits the report, the code zip, the slides and the video by Dec 11, 11:59 PM.

### 2026-11-30 addendum: PR #4 merged, deliverables final

- **Adwait's PR #4 is merged** (main cec3b60). It adds the margin-matched RQ2 contrast on the yes-no gap shift to the full technical report (Section 5.6) and to the Markdown paper, and redraws the slide_rq2_fp figure.
  - Its edits to the old 12-slide deck and script were dropped. The 6-slide deck's slide 4 and the LaTeX report already state the same result: matched FP and TP differ at 3/36, 4/28 and 2/32 layers, near chance, with the 14-of-24 FP caveat.
  - Checks after the merge: check_report_numbers on all five sources, 5233 tokens, 0 unmatched. pytest 1249 passed, 1 skipped. Every figure regenerated byte-identical, except slide_rq2_fp, which is pixel-identical to the PR's.
- **deliverables/** (git-ignored) holds exactly four files:
  - the user's report PDF (LastName_FirstName_SBUID name);
  - Looking_Without_Seeing_Slides.pptx;
  - Looking_Without_Seeing_Code.zip, built from cec3b60;
  - Looking_Without_Seeing_Video_Script.pdf.
  The duplicate neutral report copy was deleted at the user's request. Teammates copy the report and rename it to their own SBUID.
- **Still open:** recording the video (5:00-7:00), each member's submission by Dec 11 11:59 PM, and the two citations to confirm.
- **Later on 2026-11-30 (B15):** the submitted deck is now `reports/final/slides_submission.pptx`. It is built with `build_slides.py --no-notes`, has no speaker notes, and renders pixel-identical to `slides.pptx`, which keeps the notes for recording. The team records with PowerPoint's own recorder (Record tab) in a copy of the deck with notes, then exports a Full HD video with recorded timings and narrations. Manush's slides 1-2 are recorded: 1:36, 1920x1080.

### 2026-12-02 addendum: PR #5 (llava AMBER) merged, Vignesh's limitation, final deliverables

- **Adwait's PR #5 is merged** (fast-forward to 6d7bd62). R22 ran on Kaggle on Dec 1, after the Nov 21 freeze, on Adwait's decision: llava AMBER discriminative and generative with VCD and PAI.
  - Lead checks:
    - The four row sets have 14216, 14216, 1004 and 1004 rows; keys equal the manifests; 0 NaN.
    - Re-scoring gives identical scores, and rq4_full.csv reproduces byte-identically.
    - Only the 64 llava AMBER rows changed.
  - New results:
    - VCD lowers llava's AMBER discriminative accuracy by 2.62 points [2.16, 3.07] and loses to the matched control by 2.95.
    - On AMBER generative, at about the greedy length, VCD raises Hal (+5.68 [+1.99, +9.27]) and PAI lowers CHAIR (−1.19 [−1.89, −0.39]), PAI's only caption gain.
  - The deck's slides 3 and 5 changed; slides 1-2 are byte-identical, so Manush's recorded video stays valid.
- **Vignesh's proposed fix** (a PDF): one genuine point, now in both reports. FP and TP differ in ground truth (object absent vs present), which margin matching cannot remove. His deletion of the "could not explore" sentence was not taken, because the template asks for it.
  - The report was trimmed by cutting text that repeats the RQ4 paragraph.
  - Overleaf compile: 8 pages, 0 warnings.
- **deliverables/** (git-ignored):
  - the user's report PDF (LastName_FirstName_SBUID);
  - Looking_Without_Seeing_Slides.pptx (no notes);
  - Looking_Without_Seeing_Code.zip;
  - Looking_Without_Seeing_Video_Script.pdf;
  - Recording_v2.pptx: the user's narrated slides 1-2 plus the updated slides 3-6, for Adwait and Vignesh to record into.
  - The user's older Recording.pptx and "Slide 1,2 Recording.mp4" are working files, not submittables.
- **Verification:** check_report_numbers on five sources, 5411 tokens, 0 unmatched. pytest 1250 passed, 1 skipped; ruff clean.
- **Still open:** Adwait and Vignesh record slides 3-6. Then a Full HD export of Recording_v2.pptx gives the video (planned 6:00, limit 5-7 min). Each member submits by Dec 11, 11:59 PM.
