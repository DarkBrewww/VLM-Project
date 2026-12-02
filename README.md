# Looking Without Seeing: object hallucination and visual reliance in small open VLMs

This repository studies when and why small open vision-language models say an object is in an image when it is
not. It covers three models: Qwen2.5-VL-3B-Instruct (`qwen`), InternVL3-2B (`internvl`) and LLaVA-1.5-7B (`llava`).
There are four research questions:

- **RQ1** asks how much each answer depends on the image. Every POPE question is rescored under counterfactual
  images (gray, low and high blur, the image cut into a 4 x 4 grid of shuffled tiles, a random other image, no
  image), and the answer shifts
  of hallucinated "yes" answers (false positives) are compared with those of correct answers.
- **RQ2** asks at which decoder layers the image stops mattering. It reads per-layer attention from the answer
  position to the image tokens, and knocks out the image-token keys one layer at a time.
- **RQ3** builds a hallucination detector from these signals. It is trained on POPE and tested on held-out POPE
  images and on AMBER.
- **RQ4** reproduces two training-free mitigations, VCD and PAI. It then evaluates them against greedy decoding
  and a rebalancing control that has no image information, on POPE and six benchmarks: MME perception,
  HallusionBench, AMBER discriminative and generative, CHAIR-500 and VQAv2-1000.

Every number in the report comes from a committed script, a frozen manifest and a logged command. See
[Integrity rules](#integrity-rules).

Contents: [Repository map](#repository-map) · [Setup](#setup) · [Experiments](#experiments-one-command-each) ·
[Tables, figures, report and slides](#regenerating-tables-figures-the-report-and-the-slides) · [Demo](#demo) ·
[Integrity rules](#integrity-rules) · [GitHub workflow](#github-workflow)

## Repository map

| Path | What it holds |
|---|---|
| `vlmhall/` | The harness package. It is not pip-installed: the scripts and tests put the project root on `sys.path`. Modules: `models` (loader for the three models), `conditions` (the RQ1 images on the letterbox canvas), `scoring` (yes/no logit scoring at the first answer token), `device` (CUDA / MPS / CPU selection, fp16 finiteness probe, VRAM guard), `io` (resumable CSV writer, run metadata), `stats`, `manifests`, `data/` (POPE, MME, HallusionBench, AMBER, COCO, VQAv2 loaders), `decoding/` (VCD, PAI), `attention`, `rq1`, `rq2`, `features`, `rq3_features`, `detector`, `rebalance`, `bench`, `bench_metrics`, `demo`. |
| `scripts/` | One command-line script per step: runners, analyses, figures, report and slide builders, Kaggle bundle and import. Every script takes `--help`. |
| `tests/` | The pytest suite, with tiny fixtures (`tests/fixtures/`) and tiny random-weight models. It needs no downloads, network or GPU. |
| `manifests/` | Frozen question samples, each with a seed and a `.meta.json`. Never edited by hand: see [manifests/README.md](manifests/README.md). |
| `external/` | Published reference numbers (`published_pope.csv`, `published_vcd_pai.csv`, with sources in [external/README.md](external/README.md)), benchmark and scorer provenance ([external/benchmarks.md](external/benchmarks.md)), the CHAIR synonym list and the POPE COCO ground truth. |
| `kaggle/` | The llava jobs for Kaggle T4 x2: shell scripts, pinned requirements and [kaggle/README.md](kaggle/README.md). |
| `results/` | Frozen script outputs: rows, `rows.meta.json`, logs, tables. Only scripts write here. |
| `figures/` | Figures written only by `scripts/make_figures.py`. `figures/manifest.json` lists each figure's inputs and the command. |
| `reports/` | `midterm/` (submitted, read-only), `final/`, `team_updates/`. `final/` holds the course submission report in the course LaTeX template (`latex/main.tex`, `latex/bibliography/references.bib` -> `final_report.pdf`, `final_report_overleaf.zip`), the 6-slide deck (`slides.md` -> `slides.pptx`) and its narration script (`script.md` -> `script.pdf`). It also holds the full technical report (`sections/NN_*.md` -> `report.md`, `report.pdf`) and the superseded Markdown paper (`paper/` -> `paper.pdf`). |
| `demo/` | The interactive demo: `demo/demo.py` and [demo/README.md](demo/README.md). |
| `docs/` | `SPEC.md` (requirements), `PLAN.md`, the proposal PDF, and `pipeline/` (`CONTEXT.md`, `TASKS.md`, `RUNS.md`, the results registry `RESULTS.md`, `logs/`, and `archive/` with the earlier phases' TASKS and RUNS). |
| `smoke_test/` | The frozen smoke test the harness was ported from. Never edited. |
| `reference/lws_harness/` | A teammate's earlier Mac harness. Read-only, and its results are not reportable (I1). |
| `HANDOFF.md` | Project state and next steps. Start here when picking the project up. |
| `checks/`, `dist/` | Git-ignored. `checks/` holds scratch output and the data cache (`checks/data_cache`). `dist/` holds the Kaggle bundles and downloaded Kaggle outputs. |

## Setup

Python 3.12 (3.13 is also allowed by `pyproject.toml`). Exact pins are in `requirements.txt`. All commands are for
Git Bash or another POSIX shell, run from the project root.

### Clone

```bash
git clone -c core.autocrlf=false https://github.com/ManushPatel08/VLM-Project.git
cd VLM-Project
```

Keep `core.autocrlf=false` on Windows. The CHAIR scorer checks the sha256 of `external/chair_synonyms.txt` and
refuses a copy with CRLF line endings. `.gitattributes` does not protect that file, and an export made with
`core.autocrlf=true` had CRLF endings (RUNS R19).

### Windows with an NVIDIA GPU (CUDA)

This is how the laptop runs were set up (`requirements.txt` header; RUNS R0):

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
```

- `requirements.txt` pulls the `+cu130` torch builds from the PyTorch index. PyPI's Windows torch is CPU-only.
- The benchmark scorers need nltk data, which pip cannot install. Its home is `.venv/nltk_data`
  (external/benchmarks.md, "Scorers"):

  ```bash
  .venv/Scripts/python -c "import nltk; [nltk.download(r, download_dir='.venv/nltk_data') for r in ('punkt_tab', 'averaged_perceptron_tagger_eng', 'wordnet')]"
  ```

  The spaCy model `en_core_web_lg` is pinned in `requirements.txt`.
- **CPU only** (the analyses, scoring, figures and the report): prefix the command with `CUDA_VISIBLE_DEVICES=-1`.
- In the NVIDIA driver settings, set the CUDA sysmem fallback policy to **Prefer No Sysmem Fallback** (RUNS R2).
  Otherwise a model that overflows VRAM spills into system RAM and runs very slowly instead of failing.
- The runners stop at start if less VRAM is free than `--min-free-gb` (default 9 GiB on CUDA). Run one GPU job at
  a time.

Check the install:

```bash
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m ruff check vlmhall scripts tests
```

### macOS on Apple silicon (MPS)

`requirements.txt` says: on a Mac, drop the `+cu130` suffixes, since the MPS builds come from PyPI. Also drop the
PyTorch index line:

```bash
python3.12 -m venv .venv
mkdir -p checks
grep -v '^--extra-index-url' requirements.txt | sed 's/+cu130//' > checks/requirements-mac.txt
.venv/bin/python -m pip install -r checks/requirements-mac.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
.venv/bin/python -c "import nltk; [nltk.download(r, download_dir='.venv/nltk_data') for r in ('punkt_tab', 'averaged_perceptron_tagger_eng', 'wordnet')]"
```

- Use `.venv/bin/python` wherever this README says `.venv/Scripts/python`.
- `--device auto` (the default) picks CUDA, then MPS, then CPU. Pass `--device mps` to require MPS: it needs Apple
  silicon, macOS 12.3+ and an arm64 Python. `vlmhall/device.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- The MPS path is covered by `tests/test_device.py`, but every frozen result was produced on CUDA (laptop or
  Kaggle) or CPU.

### Kaggle (llava, GPU T4 x2)

llava-1.5-7b in fp16 does not fit one 12 GB laptop GPU, so every llava model run was done on Kaggle, with the model
split over two T4s (`--device-map auto`). Kaggle keeps its own torch, numpy, pandas and Pillow; the script installs
only `kaggle/requirements-kaggle.txt`. The full steps are in [kaggle/README.md](kaggle/README.md). In short:

1. On the laptop, from a clean commit: `.venv/Scripts/python scripts/make_kaggle_bundle.py --job <job>`. This
   writes `dist/kaggle_llava_<job>.zip`.
2. Upload the zip as a private Kaggle dataset. In a notebook, set **Accelerator: GPU T4 x2**, **Internet: On**
   (this needs a phone-verified account) and **Add Input** → the dataset. The AMBER jobs also need the AMBER images
   as a second dataset (kaggle/README.md, section 7.2).
3. Run a `LIMIT` check cell first, then the full cell (table below). For an unattended run, use **Save & Run All
   (Commit)**. The scripts resume from earlier output and stop themselves before the 12 h session limit.
4. Download `results.zip`. Import it with `scripts/import_kaggle_results.py`, `--dry-run` first. The import checks
   every row, and never overwrites. Then score the benchmark rows on the laptop with `--score-only`.

| `--job` | Run | Notebook cell |
|---|---|---|
| `rq1` (default) | R7 | `!bash "$(find /kaggle/input -path '*kaggle/run_llava_rq1.sh' \| head -1)"` |
| `rq2` | R10 | `!bash "$(find /kaggle/input -path '*kaggle/run_llava_rq2.sh' \| head -1)"` |
| `rq4repro` | R15, R16 | `!METHOD=vcd bash "$(find ... '*kaggle/run_llava_rq4repro.sh' ...)"`, then `METHOD=pai,pai_always` |
| `bench` | R14 | `!AMBER_IMAGES=/tmp/amber/image bash "$(find ... '*kaggle/run_llava_bench.sh' ...)"` (after joining and unzipping the AMBER parts: kaggle/README.md, section 7.2) |
| `phase4` | R20 | `!JOB=<greedy9000\|features\|bench_vcd\|bench_pai> bash "$(find ... '*kaggle/run_llava_phase4.sh' ...)"` |

### Data and model weights

- **Model weights** download from Hugging Face on first use. To prefetch them into the default HF cache (RUNS R1,
  R3):

  ```bash
  .venv/Scripts/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct')); from datasets import load_dataset; ds = load_dataset('lmms-lab/POPE', split='test'); print(len(ds), ds.column_names)"
  .venv/Scripts/python -c "from huggingface_hub import snapshot_download as s; print(s('OpenGVLab/InternVL3-2B-hf')); print(s('llava-hf/llava-1.5-7b-hf'))"
  ```

- **POPE** (`lmms-lab/POPE`, test split) comes from Hugging Face.
- **Benchmark data** (COCO val2014 images, AMBER annotations, MME, HallusionBench, VQAv2) goes into the data cache:
  `checks/data_cache`, or `$VLMHALL_DATA_CACHE` if set. The one manual step is the **AMBER images**:
  1. Download them from the AMBER Google Drive link
     (https://drive.google.com/file/d/1MaCHgtupcZUjf007anNl4_MV0o4DjXvl/view). The zip used here had sha256
     `b4b95686f4f562eab09d449c2e6483df4071e312e73394a2741d5f76f851489c`.
  2. Extract them so that `checks/data_cache/amber/image/AMBER_1.jpg` exists.
  3. Prefetch the rest. This also re-checks the frozen manifests and leaves identical ones untouched (RUNS R11):

  ```bash
  .venv/Scripts/python scripts/build_bench_manifests.py --prefetch --out manifests
  ```

## Experiments: one command each

These are the commands that produced the frozen results. Each one comes from `docs/pipeline/archive/phase*_RUNS.md`
and `docs/pipeline/RUNS.md` (run IDs R*) and from the `command` field of each output's `rows.meta.json` or
`.meta.json`. The registry `docs/pipeline/RESULTS.md` names the command behind every reported number. During the
runs, stdout went to `docs/pipeline/logs/<run ID>.log`.

- Model runs need a GPU. Analysis and scoring commands are CPU-only and load no model.
- Every runner is resumable. Rows are fsynced as they are written, so rerunning the same command skips finished
  keys. Use `--limit K` for a quick check, with `--out` under `checks/`.
- Read rows with `pandas.read_csv(..., keep_default_na=False)`, because the string "None" is a valid answer.
- Long runs: the RUNS entry of each run ID gives the machine, time and any resume steps.

### Manifests (frozen; rebuilding refuses to change them)

```bash
.venv/Scripts/python scripts/build_manifests.py --out manifests          # POPE: pope_full_9000, pope_analysis_1500, pope_tune_500, api_500, pope_h3a_partition
.venv/Scripts/python scripts/build_rq2_manifest.py --out manifests       # pope_rq2_300, from the three models' RQ1 rows
.venv/Scripts/python scripts/build_bench_manifests.py --out manifests    # the six benchmark manifests
```

### Harness checks (H5, H10)

```bash
.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original,no_image --limit 20 --out results/qwen/regression20/rows.csv
.venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20/rows.csv --limit 20 --out results/qwen/regression20/regression.json
.venv/Scripts/python smoke_test/smoke_test.py --split adversarial --n 500 --seed 0 --conditions with_image,no_image --device cuda --dtype float16 --limit 20 --out results/qwen/smoke_local20/smoke_local20.csv --summary-out results/qwen/smoke_local20/smoke_local20_summary.json
.venv/Scripts/python scripts/check_regression.py --run results/qwen/regression20/rows.csv --reference results/qwen/smoke_local20/smoke_local20.csv --limit 20 --out results/qwen/regression20/same_machine.json
```

### RQ1: visual reliance (seven conditions)

Runs:

```bash
.venv/Scripts/python scripts/run_rq1.py --model qwen --manifest pope_full_9000 --out results/qwen/rq1/rows.csv              # R4, laptop
.venv/Scripts/python scripts/run_rq1.py --model internvl --manifest pope_analysis_1500 --out results/internvl/rq1/rows.csv  # R6, laptop
.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_analysis_1500 --conditions original --image-mode native --limit-per-split 100 --out results/qwen/rq1_native300/rows.csv  # R5, native resolution
```

llava (R7, Kaggle `--job rq1`). The script runs
`python scripts/run_rq1.py --model llava --manifest pope_analysis_1500 --device cuda --device-map auto --out /kaggle/working/results/llava/rq1/rows.csv --min-free-gb 9`.
The output was imported with:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip checks/kaggle_out/r7_llava_rq1_results.zip --model llava --experiment rq1 --manifest pope_analysis_1500 --source-note "<notebook> Version <n>"
```

Analysis (CPU):

```bash
.venv/Scripts/python scripts/analyze_rq1.py --rows results/qwen/rq1/rows.csv --manifest pope_full_9000 --out results/qwen/rq1/
.venv/Scripts/python scripts/analyze_rq1.py --rows results/qwen/rq1/rows.csv --manifest pope_analysis_1500 --out results/qwen/rq1/
.venv/Scripts/python scripts/analyze_rq1.py --rows results/internvl/rq1/rows.csv --manifest pope_analysis_1500 --out results/internvl/rq1/
.venv/Scripts/python scripts/analyze_rq1.py --rows results/llava/rq1/rows.csv --manifest pope_analysis_1500 --out results/llava/rq1/

# margin-matched FP vs TP contrasts (the same commands with --n-bins 10 give the sensitivity variant)
.venv/Scripts/python scripts/analyze_confidence_matched.py --rows results/qwen/rq1/rows.csv --manifest manifests/pope_full_9000.csv --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv --out results/qwen/rq1
.venv/Scripts/python scripts/analyze_confidence_matched.py --rows results/internvl/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --contrasts results/internvl/rq1/rq1_contrasts_pope_analysis_1500.csv --out results/internvl/rq1
.venv/Scripts/python scripts/analyze_confidence_matched.py --rows results/llava/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --contrasts results/llava/rq1/rq1_contrasts_pope_analysis_1500.csv --out results/llava/rq1

# random_image swap check (does the swapped image contain the asked object?)
.venv/Scripts/python scripts/check_random_image_swaps.py --rows results/qwen/rq1/rows.csv --manifest manifests/pope_full_9000.csv --pool-manifest manifests/pope_full_9000.csv --gt external/pope_coco_ground_truth_segmentation.json --run-meta results/qwen/rq1/rows.meta.json --contrasts results/qwen/rq1/rq1_contrasts_pope_full_9000.csv --out results/qwen/rq1
.venv/Scripts/python scripts/check_random_image_swaps.py --rows results/internvl/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --pool-manifest manifests/pope_full_9000.csv --gt external/pope_coco_ground_truth_segmentation.json --run-meta results/internvl/rq1/rows.meta.json --contrasts results/internvl/rq1/rq1_contrasts_pope_analysis_1500.csv --out results/internvl/rq1
.venv/Scripts/python scripts/check_random_image_swaps.py --rows results/llava/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --pool-manifest manifests/pope_full_9000.csv --gt external/pope_coco_ground_truth_segmentation.json --run-meta results/llava/rq1/rows.meta.json --contrasts results/llava/rq1/rq1_contrasts_pope_analysis_1500.csv --out results/llava/rq1

# native resolution vs the letterbox canvas (R1.5), and POPE vs published numbers (H9)
.venv/Scripts/python scripts/analyze_resolution.py --native results/qwen/rq1_native300/rows.csv --canvas results/qwen/rq1/rows.csv --out results/qwen/rq1_native300/resolution.json
.venv/Scripts/python scripts/baseline_table.py --out results/baselines/
```

### RQ2: attention and layer knockout

```bash
.venv/Scripts/python scripts/run_rq2.py --model qwen --manifest pope_rq2_300 --rq1-rows results/qwen/rq1/rows.csv --out results/qwen/rq2/rows.csv              # R8, laptop
.venv/Scripts/python scripts/run_rq2.py --model internvl --manifest pope_rq2_300 --rq1-rows results/internvl/rq1/rows.csv --out results/internvl/rq2/rows.csv  # R9, laptop
```

llava (R10, Kaggle `--job rq2`). The script runs
`python scripts/run_rq2.py --model llava --manifest pope_rq2_300 --device cuda --device-map auto --dtype float16 --out /kaggle/working/results/llava/rq2/rows.csv --min-free-gb 9`.
Import and analysis:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip checks/kaggle_out/r10_llava_rq2_results.zip --model llava --experiment rq2 --manifest pope_rq2_300 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/analyze_rq2.py --models qwen,internvl,llava     # results/<model>/rq2/ and results/rq2_cross_model.json
```

### Benchmarks: greedy baselines (Phase 3)

```bash
.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --out results/qwen/bench          # R12, laptop
.venv/Scripts/python scripts/run_bench.py --model internvl --benchmark all --out results/internvl/bench  # R13, laptop
```

llava (R14, Kaggle `--job bench`). The script runs
`python scripts/run_bench.py --model llava --benchmark <benchmark> --device cuda --device-map auto --dtype float16 --no-score --out /kaggle/working/results/llava/bench --min-free-gb 9`
once per benchmark, with `--amber-images` for AMBER. Then, on the laptop, the import (one per benchmark: also
`hallusionbench`, `amber_disc`, `amber_gen`, `chair_500`, `vqav2_1000`), the scoring and the table:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_bench_R14/results.zip --model llava --experiment bench --manifest mme_perception --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/run_bench.py --model llava --benchmark all --score-only --out results/llava/bench
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_bench.py --in llava=results/llava/bench --out results/llava/bench/baselines
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_bench.py --in qwen=results/qwen/bench --in internvl=results/internvl/bench --in llava=results/llava/bench --out results/bench_baselines
```

### RQ3: hallucination detector

Detector v1, from the RQ1 rows (CPU):

```bash
.venv/Scripts/python scripts/train_detector.py --rows results/qwen/rq1/rows.csv --manifest manifests/pope_full_9000.csv --out results/qwen/rq3
.venv/Scripts/python scripts/train_detector.py --rows results/internvl/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --out results/internvl/rq3
.venv/Scripts/python scripts/train_detector.py --rows results/llava/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --out results/llava/rq3
```

One-pass features: per-layer image-attention mass and the logit lens, from one eager forward (R21, laptop):

```bash
.venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest pope_full_9000 --out results/qwen/rq3_features/pope_full_9000
.venv/Scripts/python scripts/run_rq3_features.py --model qwen --manifest amber_disc --out results/qwen/rq3_features/amber_disc
.venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest pope_analysis_1500 --out results/internvl/rq3_features/pope_analysis_1500
.venv/Scripts/python scripts/run_rq3_features.py --model internvl --manifest amber_disc --out results/internvl/rq3_features/amber_disc
```

llava features: R20, Kaggle `--job phase4` with `JOB=features` (`pope_analysis_1500`, then `amber_disc`), imported
with:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_R20A/results.zip --model llava --experiment rq3_features --manifest pope_analysis_1500 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_R20A/results.zip --model llava --experiment rq3_features --manifest amber_disc --source-note "<notebook> Version <n>"
```

Final detector (CPU). The same three commands with `--clip-to-train` give the clipping variant, written to
`detector_final_clipped_*` and `detector_final_shift_*`:

```bash
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model qwen --manifest manifests/pope_full_9000.csv --features-rows results/qwen/rq3_features/pope_full_9000/rows.csv results/qwen/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model internvl --manifest manifests/pope_analysis_1500.csv --features-rows results/internvl/rq3_features/pope_analysis_1500/rows.csv results/internvl/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/train_detector.py --model llava --manifest manifests/pope_analysis_1500.csv --features-rows results/llava/rq3_features/pope_analysis_1500/rows.csv results/llava/rq3_features/amber_disc/rows.csv --amber-manifest manifests/amber_disc.csv
```

### RQ4: VCD, PAI and the rebalancing control

**llava reproduction on POPE** (R15, R16, Kaggle `--job rq4repro`). The script runs
`python scripts/run_pope.py --model llava --manifest pope_full_9000 --method vcd --device cuda --device-map auto --dtype float16 --out /kaggle/working/results/llava/rq4/vcd/rows.csv --min-free-gb 9`.
The PAI runs use `--method pai --pai-first-token official` (folder `pai/`) and `--pai-first-token always` (folder
`pai_always/`). Import and analysis:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_rq4_R15/results.zip --model llava --experiment rq4 --method vcd --manifest pope_full_9000 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_rq4_R16/results.zip --model llava --experiment rq4 --method pai --manifest pope_full_9000 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_rq4_R16/results.zip --model llava --experiment rq4 --method pai_always --manifest pope_full_9000 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/analyze_rq4_repro.py --model llava --greedy-rows results/llava/rq1/rows.csv --method vcd=results/llava/rq4/vcd/rows.csv:vcd --method vcd_sample=results/llava/rq4/vcd/rows.csv:vcd_sample --method pai=results/llava/rq4/pai/rows.csv:pai --method pai_always=results/llava/rq4/pai_always/rows.csv:pai --manifest manifests/pope_full_9000.csv --out results/llava/rq4
```

**Rebalancing control**: a constant yes/no logit shift that uses no image information (CPU):

```bash
.venv/Scripts/python scripts/rebalance_control.py --rows results/qwen/rq1/rows.csv --manifest manifests/pope_full_9000.csv --out results/qwen/rq4
.venv/Scripts/python scripts/rebalance_control.py --rows results/internvl/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --out results/internvl/rq4
.venv/Scripts/python scripts/rebalance_control.py --rows results/llava/rq1/rows.csv --manifest manifests/pope_analysis_1500.csv --out results/llava/rq4
```

**qwen on POPE and the benchmarks** (R18, R19, laptop). R19 was paused and resumed several times;
docs/pipeline/archive/phase4_RUNS.md has the steps. The vcd rows were scored at the end with `--score-only`:

```bash
.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_full_9000 --method vcd --out results/qwen/rq4/vcd
.venv/Scripts/python scripts/run_pope.py --model qwen --manifest pope_full_9000 --method pai --out results/qwen/rq4/pai
.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method vcd --out results/qwen/bench
.venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method pai --out results/qwen/bench
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/run_bench.py --model qwen --benchmark all --method vcd --score-only --out results/qwen/bench
```

**llava greedy POPE and benchmarks with VCD and PAI** (R20, Kaggle `--job phase4`). The cells were
`JOB=greedy9000`, `JOB=bench_vcd BENCHMARK=mme_perception,hallusionbench,chair_500,vqav2_1000` and `JOB=bench_pai`
with the same list. AMBER was left out because of the weekly GPU quota. Import one folder per benchmark and method
(kaggle/README.md, section 8.4), then score:

```bash
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_R20A/results.zip --model llava --experiment rq4 --method greedy --manifest pope_full_9000 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_R20B/results.zip --model llava --experiment bench --method vcd --manifest chair_500 --source-note "<notebook> Version <n>"
.venv/Scripts/python scripts/run_bench.py --model llava --benchmark mme_perception,hallusionbench,chair_500,vqav2_1000 --method vcd --score-only --out results/llava/bench
.venv/Scripts/python scripts/run_bench.py --model llava --benchmark mme_perception,hallusionbench,chair_500,vqav2_1000 --method pai --score-only --out results/llava/bench
```

**Full RQ4 table and the H9 recheck** (CPU). This writes `results/rq4_full/` and `results/baselines_phase4/`:

```bash
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_rq4_full.py --model qwen --model llava --data-cache checks/data_cache
```

Not run: llava AMBER with VCD and PAI (R22, optional, waiting on a decision) and the API reference model (SPEC A1,
deferred).

## Regenerating tables, figures, the report and the slides

All of these are CPU-only. They read `results/` and load no model.

The course submission is three files: the report `reports/final/final_report.pdf` (the course LaTeX template, built
below), the 6-slide deck `reports/final/slides_submission.pptx` (no speaker notes) and the code zip.
`reports/final/slides.pptx` is the same deck with speaker notes, used for recording the video. The Markdown paper
(`reports/final/paper.pdf`) is superseded by `final_report.pdf`; the full technical report
(`reports/final/report.pdf`) stays as the reference with every table.

- **Tables.** Each table is written by the analysis command above that produced it: `analyze_rq1`,
  `analyze_confidence_matched`, `analyze_rq2`, `analyze_bench`, `train_detector`, `rebalance_control`,
  `analyze_rq4_repro`, `analyze_rq4_full`, `baseline_table`. To check one without touching the frozen
  `results/`, give it an `--out` under `checks/` and compare the outputs. For example:

  ```bash
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/analyze_rq4_full.py --model qwen --model llava --data-cache checks/data_cache --out checks/rq4_full
  ```

- **Figures** (D4: `scripts/make_figures.py` is the only writer of `figures/`, and it reads only `results/`):

  ```bash
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/make_figures.py --out figures/
  ```

  `figures/manifest.json` records each figure's inputs. Use `--out checks/figs` to compare without overwriting.
- **Submission report (course LaTeX template).** The source is `reports/final/latex/main.tex` with
  `reports/final/latex/bibliography/references.bib`. Check the numbers first, then build. The build always writes
  the Overleaf project zip (`main.tex`, `bibliography/` and the figures it uses, copied from `figures/`). It also
  compiles `final_report.pdf` when a TeX engine is installed (tectonic, or pdflatex and bibtex). Without an engine,
  upload `final_report_overleaf.zip` to Overleaf, compile it with pdfLaTeX and save the PDF as
  `reports/final/final_report.pdf`. The build's meta (`reports/final/final_report.meta.json`) records the section
  headings, each figure's D4 status and, when compiled, the page count and LaTeX warnings:

  ```bash
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/check_report_numbers.py --src reports/final/latex/main.tex
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/build_latex_report.py --src reports/final/latex --out reports/final/final_report.pdf --zip reports/final/final_report_overleaf.zip
  ```

- **Full technical report.** Check the numbers first, then build the PDF. The build joins the sections in file
  order and also writes the assembled Markdown:

  ```bash
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/check_report_numbers.py --src reports/final/sections/*.md
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/build_report.py --src reports/final/sections/*.md --assembled reports/final/report.md --out reports/final/report.pdf
  ```

- **Final slides.** `slides.pptx` keeps the speaker notes (for recording the video). `slides_submission.pptx` is the
  deck to submit: the same slides built with `--no-notes`, so it has no speaker notes:

  ```bash
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/check_report_numbers.py --src reports/final/slides.md
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/build_slides.py --src reports/final/slides.md --out reports/final/slides.pptx
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python scripts/build_slides.py --src reports/final/slides.md --out reports/final/slides_submission.pptx --no-notes
  ```

- **Code zip** (every file `git ls-files` lists, under one top folder `looking_without_seeing/`; `.claude/` and
  `results/` files over 2 MB are left out and listed, with the commands that regenerate them, in the zip's
  `ZIP_CONTENTS.md`). Build it from a clean commit; `dist/` is git-ignored:

  ```bash
  .venv/Scripts/python scripts/make_code_zip.py --out dist/looking_without_seeing.zip
  ```

- **Midterm** (submitted, read-only). It was built with
  `scripts/build_report.py --src reports/midterm/report.md --out reports/midterm/report.pdf` and
  `scripts/build_slides.py --src reports/midterm/slides.md --out reports/midterm/slides.pptx`. To rebuild it, give
  `--out` a path under `checks/`.

## Demo

`demo/demo.py` asks one model a yes/no question about one image. It shows the answer and p_yes, the shifts under
the RQ1 counterfactual images, the detector's score, and the greedy / VCD / PAI answers. It uses the same code paths
as the frozen runs. Options, requirements and how to read the output are in [demo/README.md](demo/README.md).

```bash
.venv/Scripts/python demo/demo.py --model qwen --pope adversarial:556 --method all --out checks/demo_qwen
.venv/Scripts/python demo/demo.py --model internvl --image path/to/photo.jpg --question "Is there a dog in the image?" --method greedy,vcd
```

It needs a GPU for interactive speed. llava needs two GPUs (`--device-map auto`). On CPU, pass `--dtype float32`
with `--method pai` or `all`.

## Integrity rules

These are SPEC §1. They apply to every change, run and report.

- **I1** Numbers in reports and slides come only from files in `results/`. Each file is produced by a committed
  script with a logged command. Nobody types a result by hand.
- **I2** Nobody hand-edits any file in `results/`. Reruns overwrite it through the script.
- **I3** Every sample is drawn from a frozen manifest in `manifests/` with a recorded seed. Every model and
  condition reads the same manifest.
- **I4** No tuning on evaluation items. Tuning sets and test sets are disjoint and listed in their manifests.
- **I5** Negative and null results are reported, never dropped.
- **I6** Attention and knockout measurements use unquantized weights (fp16/bf16/fp32). Quantized weights are
  allowed only for answer-only runs, and are labelled in the results.

How the repository enforces them:

- Every reported number has a line in `docs/pipeline/RESULTS.md` (D3) giving its file and command.
  `scripts/check_report_numbers.py` must report 0 unmatched numbers for the report and the slides.
- Figures come only from `scripts/make_figures.py`, from `results/` only (D4).
- Never edit `results/`, `manifests/`, `smoke_test/` or `reports/midterm/` by hand.
- Display rounding follows the source table.
- Attention maps are descriptive. The causal claim rests on the knockout (R2.5).

## GitHub workflow

`main` is the shared branch. Work on your own branch and open a pull request into `main`:

```bash
git switch main
git pull
git switch -c <your-name>/<topic>          # e.g. a report section, a fix, a figure
# ... edit; then before pushing:
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m ruff check vlmhall scripts tests
git add <the files you changed>
git commit -m "<what and why>"
git push -u origin <your-name>/<topic>
gh pr create --base main                   # or open the pull request on github.com
```

- Each report section is its own file in `reports/final/sections/`, so section owners can revise their file in a
  pull request without conflicts.
- A number in the report or slides needs its RESULTS.md line and the script output behind it (I1, D3). Check with
  `scripts/check_report_numbers.py` before opening the pull request.
- `.venv/`, `checks/` and `dist/` are git-ignored. Do not commit model weights, data caches or Kaggle zips.
