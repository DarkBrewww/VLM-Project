# RUNS: Phase 5 (planned 2026-11-18)
Phase 5 needs no experiment runs: every number comes from the frozen Phase 0-4 results. Phase 4 runs: docs/pipeline/archive/phase4_RUNS.md.

## R22: llava AMBER discriminative and generative with VCD and PAI (R4.5 gap; Kaggle; optional)
- Command: Kaggle notebook B pattern from R20 (archive/phase4_RUNS.md) with `JOB=bench_vcd BENCHMARK=amber_disc,amber_gen` and `JOB=bench_pai BENCHMARK=amber_disc,amber_gen`, bundle dist/kaggle_llava_phase4.zip; import with scripts/import_kaggle_results.py; rerun analyze_rq4_full.py.
- Machine: Kaggle T4 x2 · Est.: about 14 GPU-h (R20 fallback estimate) · Must finish before the Nov 21 freeze
- Depends on: user decision (team doc decision 1) and the weekly Kaggle quota reset
- Status: DEFERRED (waiting on the user's decision)

## A1: API reference model (SPEC A1)
- Status: DEFERRED since the Phase 3 scope check (R4.7); needs the user's decision and an API key; not planned.
