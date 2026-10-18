# CONTEXT: Phase 0 (Foundations). Every builder reads this first.
Phase 0, Oct 15–17 2026 (planned Oct 17, slip to Oct 18–19 expected; Phase 1 starts Oct 18). Midterm Oct 27 · freeze Nov 10.
Goal: tested `vlmhall` harness ported from `smoke_test/smoke_test.py`, frozen POPE manifests, qwen regression vs smoke ≤ 1e-3, image forward ≤ 0.5 s.

## Documents
HANDOFF.md · docs/PLAN.md (Phase 0) · docs/SPEC.md (§0, §1, §2) · docs/CSE590_Project_Proposal.pdf
smoke_test/: frozen primary port source and regression reference. Never edit.
reference/lws_harness/: teammate's Mac harness (Oct 15–17), read-only secondary source. Its results are NOT reportable (I1). Created in T1 (approved Oct 17).
State: docs/pipeline/{CONTEXT,TASKS,RUNS,RESULTS}.md · run logs: docs/pipeline/logs/
## Layout
vlmhall/ · vlmhall/data/ · scripts/ (CLIs) · tests/ (+ tests/fixtures/) · manifests/ (frozen CSV + .meta.json)
results/<model>/<experiment>/ (rows.csv, rows.meta.json, rows.log; written by scripts only) · figures/ · reports/ · checks/ (scratch, never reported)
## Conventions
- Python 3.12 venv at .venv; type hints; pathlib only; no absolute paths in code; forward slashes in commands.
- RNG: numpy.random.default_rng(seed); every seed is written to the output's meta.
- Writers (vlmhall.io): append, flush and fsync per row; drop torn rows on open; skip done keys. Key = (benchmark, split, question_id, condition).
- Every script: argparse with --limit and --out, logs its full command, and puts the project root on sys.path (no pip install -e).
- Tests: tiny fixtures, no model/dataset download, no network, no GPU, whole suite < 60 s.
- Condition names follow SPEC R1.1: original, gray, blur_low, blur_high, shuffle4, random_image, no_image. Smoke `with_image` = `original`.
- Never write to results/ by hand. Never edit smoke_test/, reference/, docs/PLAN.md, docs/SPEC.md. No installs beyond the approved list.
## Shared modules (planned, owning task)
- vlmhall.device (T2, DONE): resolve_device, resolve_dtype, DTYPES, finite_probe, all_finite, TimingGate, env_info, check_free_vram (GiB), check_versions
- vlmhall.io (T2, DONE): ResumableCSV (KEY_COLS), read_results, write_meta, sha256_file, git_commit, setup_logging
- vlmhall.stats (T3, DONE): bootstrap_ci, paired_bootstrap_diff, bootstrap_indices, mcnemar (report p_exact), auroc, precision_at_recall, ece, pope_metrics
- vlmhall.scoring (T5, DONE): YES_VARIANTS, NO_VARIANTS, single_token_ids, yes_no_logits, p_yes, kl_two_way, logit_gap, first_word, greedy_agreement
- vlmhall.conditions (T5, DONE): letterbox, CONDITIONS, ALIASES, get_condition, parse_conditions, IMAGE_CONDITIONS, TEXT_CONDITIONS
- vlmhall.manifests (T4a, DONE): source_table, build_full/analysis/tune/api/h3a_partition, build_rq2_manifest, tune_quotas, RULES, load/sha helpers
- vlmhall.data.pope (T4a, DONE): load_pope_split, check_schema, dataset_revision, iter_records (H2 records)
- vlmhall.models (T6a, DONE): load_model(name, device, dtype) -> ModelBundle (qwen only), image-token finder, n_layers, unload()
## Verification (available; GPU tests opt-in with --run-gpu)
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m ruff check vlmhall scripts tests
## Requirements this phase
- H1 (qwen): bundle with build_inputs(question, image|None), image-token positions, n LLM layers, single-token yes/no ids
- H2 (POPE only): records {benchmark, split, question_id, image_id, image, question, answer, meta}
- H3: pope_full_9000, pope_analysis_1500, pope_tune_500, api_500 frozen; pope_rq2_300 builder only (needs FPs, frozen in Phase 1/2)
- H3a: POPE image-ID train/test partition (RQ3)
- H4: resume-safe writer, one file per (model, experiment), meta.json with env, command, manifest hash, git hash (null: no git)
- H5: logit yes/no scoring; greedy agreement ≥ 9/10 on 10 items per run
- H6: auto CUDA/MPS/CPU, fp16 finiteness probe + fallback, warn if CUDA image forward > 1 s, log GPU name + VRAM
- H7: bootstrap CI (≥ 1,000, seeded), paired bootstrap, McNemar, AUROC, precision@90% recall, ECE (15 bins)
- H8: pytest on tiny fixtures with no downloads; ruff clean
- H10: qwen image forward ≤ 0.5 s on the machine used for RQ1
- I1–I6 always. §0 rules: key by (split, question_id); logsumexp over yes/no variants; first assistant position; fsync; fp16 probe.
## Machines
- Manush laptop: RTX 5070 Ti Laptop 12 GB (≈ 10 GB free), Windows. Builder quick checks; backup runner for qwen + internvl; abort if < 9 GB free.
- Adwait laptop: NVIDIA, VRAM unknown, S1 (6.5 s/forward). Runs qwen only if H10 passes there (R2, HUMAN).
- Kaggle T4 16 GB (Vignesh): llava. The teammate's Mac that ran lws_harness is not in HANDOFF; owner unconfirmed.
