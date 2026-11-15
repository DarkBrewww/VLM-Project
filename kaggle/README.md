# kaggle/: llava RQ1 (run R7), RQ2 (run R10), the VCD / PAI reproduction (runs R15, R16), the benchmark baselines (P3-3) and Phase 4 (run R20) on Kaggle

Sections 1–4 and the exit-status table below are the RQ1 run. The RQ2 run (R10) has its own bundle and script; see
section 5. The VCD / PAI POPE runs (R15, R16) have their own bundle and script too; see section 6. The benchmark
baselines (P3-3) have their own bundle and script as well; see section 7. The Phase 4 runs (R20: POPE greedy on
`pope_full_9000`, the benchmarks with VCD and PAI, the RQ3 features) share one bundle and one script; see section 8.

The RQ1 bundle scores `llava-hf/llava-1.5-7b-hf` on `pope_analysis_1500` (1,500 questions) in all seven RQ1 conditions.
That is 10,500 forwards (9,000 with an image, 1,500 text-only), written as 10,500 rows. The run uses a Kaggle
notebook with two T4 GPUs:
- fp16, no quantization (SPEC I6)
- the model is split over both GPUs with `--device-map auto`
- 336×336 letterbox canvas, 576 visual tokens

The run command is:

```bash
python scripts/run_rq1.py --model llava --manifest pope_analysis_1500 --device cuda --device-map auto \
    --out /kaggle/working/results/llava/rq1/rows.csv --min-free-gb 9
```

`kaggle/run_llava_rq1.sh` runs it after installing the pins and checking the GPUs. It then zips the results.

## Files

| File | What it is |
|---|---|
| `run_llava_rq1.sh` | The whole Kaggle job. It installs the pins, prints the environment and GPUs, resumes, runs, and zips `/kaggle/working/results` into `results.zip`. |
| `run_llava_rq2.sh` | The same steps for the RQ2 run (section 5). It is only in the RQ2 bundle. |
| `run_llava_rq4repro.sh` | The same steps for the VCD / PAI runs (section 6), one method after another (`METHOD=...`). It is only in the rq4repro bundle. |
| `run_llava_bench.sh` | The same steps for the benchmark baselines (section 7), one benchmark after another (`BENCHMARK=...`). It is only in the bench bundle. |
| `run_llava_phase4.sh` | The same steps for the Phase 4 runs (section 8), one `JOB=...` per session. It is only in the phase4 bundle. |
| `requirements-kaggle.txt` | The pinned libraries (`transformers==5.17.0`, `accelerate==1.15.0`, `datasets==5.0.1`, `huggingface-hub==1.33.0`, `hf-xet==1.6.0`, `tokenizers==0.23.2`, `safetensors==0.8.0`). Kaggle's own torch, numpy, pandas and Pillow are kept. |
| `README.md` | This file. |

The bundle `dist/kaggle_llava_rq1.zip` holds:
- `vlmhall/` and `scripts/` (`.py` files only)
- `manifests/pope_analysis_1500.csv` and `manifests/pope_full_9000.csv`, each with its `.meta.json` (`pope_full_9000` is the `random_image` pool)
- `README.md`, `requirements-kaggle.txt` and `run_llava_rq1.sh`

## 1. Build the bundle (on the laptop)

```bash
.venv/Scripts/python scripts/make_kaggle_bundle.py
```

This writes `dist/kaggle_llava_rq1.zip`, plus `dist/kaggle_llava_rq1.meta.json` and `.log`. The meta lists every
file with its sha256, the zip's sha256 and the source git commit. Rows written on Kaggle have no git commit,
because the bundle is not a repository. Note the zip sha256 in the run log (docs/pipeline/RUNS.md, R7) so the rows
can be traced to the code. The lead commits before building.

## 2. Upload and run on Kaggle

1. Go to kaggle.com → **Datasets** → **New Dataset**.
   - Upload `dist/kaggle_llava_rq1.zip`. Kaggle unpacks the zip.
   - Give it a title (e.g. `vlmhall-kaggle-llava-rq1`), keep it **Private**, and click **Create**.
   - To update the bundle later, use **New Version** on the same dataset.
   - If the dataset shows the `.zip` itself instead of its folders, unzip it in the notebook first and run the
     script from there:
     `!unzip -oq /kaggle/input/<dataset>/kaggle_llava_rq1.zip -d /kaggle/working/bundle`, then
     `!bash /kaggle/working/bundle/kaggle/run_llava_rq1.sh`.
2. Go to **Code** → **New Notebook**. In the right-hand panel (**Settings**):
   - **Accelerator: GPU T4 x2**. Do not pick P100: see the GPU note below.
   - **Internet: On**. This needs a phone-verified account. It is used for pip, about 14 GB of llava weights, and the POPE dataset.
   - **Add Input** → your dataset.
3. Optionally, start with a check run (about 10 minutes, mostly downloads). It writes only to `/kaggle/working/results_check/`:
   ```
   !LIMIT=5 bash "$(find /kaggle/input -path '*kaggle/run_llava_rq1.sh' | head -1)"
   ```
   It should print, for every condition, 576 visual tokens (0 for `no_image`), then `greedy 10/10`-style agreement
   and the seconds per forward.
4. For the full run, put this in one cell:
   ```
   !bash "$(find /kaggle/input -path '*kaggle/run_llava_rq1.sh' | head -1)"
   ```
   For an unattended run, use **Save Version** → **Save & Run All (Commit)**. Kaggle then runs the notebook in the
   background and keeps `/kaggle/working` as the version's **Output**. An interactive session stops when it
   sits idle.

### Expected time

These are planning estimates, not measurements:
- docs/PLAN.md assumes about 0.6 s per llava image forward on a T4.
- docs/pipeline/RUNS.md (R7) estimates about 1.5–2.5 h in total, including the downloads.

The log prints seconds per question and an ETA every 25 questions. `rows.meta.json` records the measured
seconds per forward.

### GPU and VRAM notes

- **The T4 is compute capability 7.5 (sm_75).** The script checks that Kaggle's preinstalled torch has kernels for it:
  - it prints `torch.cuda.get_arch_list()` and each GPU's `sm_XY`;
  - it runs a small fp16 matmul on every GPU;
  - it stops with an error ("no kernel image is available") if the torch build lacks sm_75.
- The project's torch 2.14.1+cu130 wheel was built for sm_75 sm_80 sm_86 sm_90 sm_100 sm_120. The P100 (sm_60) is not on that list.
- If the check fails, do not install another torch on your own; report it (a dependency change).
- The T4 has no bf16 tensor cores. The run uses fp16, the default on CUDA.
- If fp16 gave NaN/inf logits, the fp32 fallback would need about 28 GB. That does not fit on two T4s and would stop with an "off the GPUs" error.
- **VRAM guard.** `--min-free-gb 9` is checked on **every** visible GPU when `--device-map auto` is set. It is checked on GPU 0 only otherwise.
  - A T4 shows about 15 GiB. With nothing else running, both GPUs pass.
  - The fp16 weights (about 13 GiB) are split over the two GPUs, so each holds roughly half plus activations. The 9 GiB per GPU therefore leaves headroom.
  - The guard and the meta's per-GPU fields (`gpu.devices_start`, `gpu.max_memory_allocated_gib_end_per_gpu`, `gpu.min_free_gb_checked_on`) record both GPUs.
  - Set `MIN_FREE_GB=…` before `bash` to change the threshold.
- If accelerate would offload any layer to the CPU or disk, the load stops with an error rather than running very slowly.
- With one GPU, the script warns. llava-1.5-7b in fp16 is meant for T4 x2.

## 3. Resume after the 12 h limit, a crash or a stop

The run is resumable. Every question's rows are fsynced as they are written. A rerun skips the keys that are
already done, and drops a torn last row. On a rerun, `rows.meta.json` keeps a list of the sessions.

- **The script stops itself before the session limit.** After `MAX_HOURS` (default 11 h) it sends SIGINT to the
  run, zips `results.zip`, and exits with status 124. A committed version then finishes normally and keeps its output.
- **Same session:** rerun the cell. It continues from `/kaggle/working/results/llava/rq1/rows.csv`.
- **New session or new version:**
  1. **Add Input** → **Your Work** → the notebook → its latest output.
  2. Run the same cell.
  3. With no rows in `/kaggle/working` yet, the script finds `results/llava/rq1/rows.csv` under `/kaggle/input`. It copies it in, with `rows.meta.json` and `rows.log`, and continues.
  4. If more than one earlier copy is attached, it stops and asks you to choose one. Run it with `RESUME_FROM=<that directory>` in front of `bash`.
  5. You can also upload a downloaded `results.zip` as a dataset and point `RESUME_FROM` at it.
- If a session dies without a committed output, download `/kaggle/working/results/llava/rq1/rows.csv` from the
  file browser before it ends, if you can. A partial CSV is a valid starting point.

## 4. Copy the results back (laptop)

1. Download `results.zip` from the notebook's **Output** tab, or with the Kaggle CLI:
   `kaggle kernels output <user>/<notebook> -p dist/kaggle_out`.
2. Unzip it to a scratch place, e.g. `checks/kaggle_out/`. It holds `results/llava/rq1/{rows.csv,rows.meta.json,rows.log}` and `kaggle_env.txt`.
3. Check `rows.meta.json`:
   - `counts.complete` is `true` with `n_rows_done` = 10500;
   - `greedy_check.passed` is `true` (H5);
   - `visual_tokens` shows 576 for every image condition;
   - `device_map` is `"auto"`.
4. The lead copies the three files into the project's `results/llava/rq1/` (this is run output, so it is not edited
   by hand), and records the bundle sha256, the Kaggle GPU and the time in docs/pipeline/RUNS.md (R7):
   ```bash
   mkdir -p results/llava/rq1
   cp checks/kaggle_out/results/llava/rq1/rows.csv checks/kaggle_out/results/llava/rq1/rows.meta.json \
      checks/kaggle_out/results/llava/rq1/rows.log results/llava/rq1/
   ```

## Exit status of `run_llava_rq1.sh`

| Status | Meaning |
|---|---|
| 0 | Done. |
| 1 | Error before scoring. Causes include bad arguments, too little free VRAM, or no GPU. |
| 2 | Finished, but the greedy agreement is below 9/10 (H5). Report it. |
| 124 | Stopped at `MAX_HOURS`. Resume as in section 3. |
| other | A crash. See `rows.log`. |

In every case, `results.zip` is written.

## 5. RQ2: llava on `pope_rq2_300` (run R10)

The RQ2 run measures per-layer attention from the answer position to the image tokens (SPEC R2.1). It also knocks
out the image-token keys at one layer at a time (R2.2). It runs on the shared `pope_rq2_300` manifest (300 questions)
with the RQ1 `original` condition (the 336×336 letterbox canvas). Each question gets one unmasked forward with
attention capture, then one knockout forward per LLM decoder layer. RUNS.md R10 expects 300 × 33 rows. The LLM
decoder uses eager attention, with no quantization (SPEC I6). The dtype is **fp16, never bf16**: the script passes
`--dtype float16` explicitly. The run command is:

```bash
python scripts/run_rq2.py --model llava --manifest pope_rq2_300 --device cuda --device-map auto --dtype float16 \
    --out /kaggle/working/results/llava/rq2/rows.csv --min-free-gb 9
```

`kaggle/run_llava_rq2.sh` runs it with the same steps as `run_llava_rq1.sh`:
- it installs the pins;
- it prints the environment and checks the GPUs (sm_75 and an fp16 matmul);
- it resumes from `/kaggle/input`;
- it stops at `MAX_HOURS`;
- it zips the results.

Its code copy goes to `/tmp/vlmhall_kaggle_rq2`, so it does not clash with an RQ1 copy in the same session.

### 5.1 Build the RQ2 bundle (laptop, after P2-3b)

```bash
.venv/Scripts/python scripts/make_kaggle_bundle.py --job rq2
```

- This writes `dist/kaggle_llava_rq2.zip`, plus `dist/kaggle_llava_rq2.meta.json` and `.log`. It never touches
  `dist/kaggle_llava_rq1.zip`. An `--out` named `kaggle_llava_rq1.zip` is refused for `--job rq2`.
- It holds:
  - `vlmhall/` and `scripts/` (`.py` files only);
  - `manifests/pope_rq2_300.csv` with its `.meta.json`;
  - `kaggle/README.md`, `kaggle/requirements-kaggle.txt` and `kaggle/run_llava_rq2.sh`.
- The RQ1 manifests are not needed: RQ2 shows only the `original` condition, so there is no `random_image` pool.
- **The build refuses to run until `manifests/pope_rq2_300.csv` exists.** P2-3b freezes it after the RQ1 runs of all
  three models (R4, R6, R7). Until then it exits with status 1 and writes nothing.
- As for RQ1, the lead commits before building. Note the zip sha256 in docs/pipeline/RUNS.md (R10).

### 5.2 Upload and run

1. Upload `dist/kaggle_llava_rq2.zip` as a **New Dataset** (e.g. `vlmhall-kaggle-llava-rq2`, **Private**), or as a
   **New Version** of the RQ1 dataset. Prefer a new dataset while R7 may still need to resume from the RQ1 bundle.
   If the dataset shows the `.zip` itself, unzip it first, as in section 2:
   `!unzip -oq /kaggle/input/<dataset>/kaggle_llava_rq2.zip -d /kaggle/working/bundle_rq2`, then
   `!bash /kaggle/working/bundle_rq2/kaggle/run_llava_rq2.sh`.
2. Use the notebook settings from section 2: **GPU T4 x2**, **Internet: On**, and **Add Input** → the RQ2 dataset.
3. Optional check run. It scores 1 question (all its forwards) and writes only to `/kaggle/working/results_check/`:
   ```
   !LIMIT=1 bash "$(find /kaggle/input -path '*kaggle/run_llava_rq2.sh' | head -1)"
   ```
   The log shows the unmasked p_yes, the image attention mass by layer, and the knockout deltas.
4. Full run, in one cell. For an unattended run, use **Save & Run All (Commit)**:
   ```
   !bash "$(find /kaggle/input -path '*kaggle/run_llava_rq2.sh' | head -1)"
   ```

**Expected time: about 1.6 h.** This is the planning estimate in docs/PLAN.md and docs/pipeline/RUNS.md (R10), not a
measurement. The log prints the seconds per question and an ETA every 10 questions. `rows.meta.json` records the
measured seconds per unmasked and per knockout forward.

Notes:
- **fp32 fallback.** A question whose fp16 forwards give NaN/inf is re-scored in fp32. llava-7b in fp32 does not fit
  on two T4s (see the GPU notes in section 2), so such a question stops the run with an error. Report it.
- **No RQ1 comparison on Kaggle.** `run_rq2.py` compares the unmasked (eager) p_yes with RQ1's sdpa p_yes only when
  `results/llava/rq1/rows.csv` is present. The bundle has no `results/`, so on Kaggle `rq1_p_yes` stays empty and
  `rq1_comparison.n_matched` is 0.

### 5.3 Resume

Resuming works as in section 3, with `results/llava/rq2/rows.csv` in place of the RQ1 path. A rerun scores only the
missing keys. It uses the `rq2_unmasked` row that is already in the file as the reference for the knockout deltas.
`RESUME_FROM=<dir>` accepts a directory that holds `rows.csv` or `results/llava/rq2/rows.csv`.

### 5.4 Copy the results back (laptop)

1. Download `results.zip` from the notebook's **Output** tab. Unzip it to a scratch place, e.g.
   `checks/kaggle_out_rq2/`. It holds `results/llava/rq2/{rows.csv,rows.meta.json,rows.log}` and `kaggle_env.txt`.
2. Check `rows.meta.json`:
   - `counts.complete` is `true`, with `n_rows_done` equal to `n_expected_rows`;
   - `dtype` is `"float16"`, and `fallbacks` is empty or lists every fp32 question;
   - `attention.llm_attn_implementation` is `"eager"`;
   - `device_map` is `"auto"`.
3. The lead copies the three files into the project's `results/llava/rq2/`. This is run output, so it is not edited
   by hand. The lead also records the bundle sha256, the Kaggle GPU and the time in docs/pipeline/RUNS.md (R10):
   ```bash
   mkdir -p results/llava/rq2
   cp checks/kaggle_out_rq2/results/llava/rq2/rows.csv checks/kaggle_out_rq2/results/llava/rq2/rows.meta.json \
      checks/kaggle_out_rq2/results/llava/rq2/rows.log results/llava/rq2/
   ```

### 5.5 Exit status of `run_llava_rq2.sh`

| Status | Meaning |
|---|---|
| 0 | Done. |
| 1 | Error. Causes include bad arguments, too little free VRAM, no GPU, or a crash. See `rows.log`. |
| 3 | Stopped by the memory guard between questions. The rows are kept; rerun the same cell to resume. |
| 124 | Stopped at `MAX_HOURS`. Resume as in section 5.3. |
| other | A crash. See `rows.log`. |

In every case, `results.zip` is written.

## 6. RQ4 reproduction: llava POPE with VCD and PAI (runs R15, R16)

These runs score `pope_full_9000` (9,000 questions) with `scripts/run_pope.py --method vcd | pai` (SPEC R4.1, R4.2).
The methods score the `original` condition only, on the 336×336 letterbox canvas. The dtype is fp16, passed as
`--dtype float16`; PAI changes attention under eager attention, so it never runs in bf16. There is no quantization
(SPEC I6), and the model is split over both GPUs with `--device-map auto`. The VCD and PAI settings are the
published POPE settings from the official repos: see `external/README.md` (section "VCD and PAI: published POPE
settings") and `vlmhall/decoding/`. The script passes no setting of its own except the PAI first-token policy.

`kaggle/run_llava_rq4repro.sh` takes the methods from `METHOD`. Each entry writes its own folder, because
`run_pope.py` keeps one rows file per method and setting:

| `METHOD` entry | `run_pope.py` flags | Rows per question | Folder |
|---|---|---|---|
| `vcd` (R15) | `--method vcd` | `vcd` (VCD scores at the first answer token) and `vcd_sample` (VCD's sampled answer, the published protocol) | `results/llava/rq4/vcd/` |
| `pai` (R16) | `--method pai --pai-first-token official` | `pai` (as the official code: with CFG on, the first answer token is not boosted) | `results/llava/rq4/pai/` |
| `pai_always` (R16 ablation) | `--method pai --pai-first-token always` | `pai` (the boost on every step, the first answer token included) | `results/llava/rq4/pai_always/` |

The `pai_always` rows have the same keys as the official `pai` rows, so they only ever go to their own folder.
`run_pope.py` also refuses (status 1) to add rows to a folder whose `rows.meta.json` records other method settings,
so a wrong `RESUME_FROM` cannot mix them. The run command for `METHOD=vcd` is:

```bash
python scripts/run_pope.py --model llava --manifest pope_full_9000 --method vcd --device cuda --device-map auto \
    --dtype float16 --out /kaggle/working/results/llava/rq4/vcd/rows.csv --min-free-gb 9
```

The script runs it with the same steps as `run_llava_rq1.sh` and `run_llava_rq2.sh`:
- it installs the pins;
- it prints the environment and checks the GPUs (sm_75 and an fp16 matmul);
- it resumes from `/kaggle/input`, per method;
- it stops at `MAX_HOURS`;
- it zips the results.

It then runs the listed methods one after another in the same session. Its code copy goes to
`/tmp/vlmhall_kaggle_rq4repro`, so it does not clash with an RQ1 or RQ2 copy.

### 6.1 Build the rq4repro bundle (laptop)

```bash
.venv/Scripts/python scripts/make_kaggle_bundle.py --job rq4repro
```

- This writes `dist/kaggle_llava_rq4repro.zip`, plus `dist/kaggle_llava_rq4repro.meta.json` and `.log`. It never
  touches the RQ1 or RQ2 bundles; an `--out` named like one of them is refused.
- It holds:
  - `vlmhall/` and `scripts/` (`.py` files only, `vlmhall/decoding/` included);
  - `manifests/pope_full_9000.csv` with its `.meta.json`;
  - `kaggle/README.md`, `kaggle/requirements-kaggle.txt` and `kaggle/run_llava_rq4repro.sh`.
- **Build from a clean commit.** The lead commits first. The zip comment and the meta record `git_commit` and
  `git_dirty`, and `git_dirty` must be `false`. Note the zip sha256 in docs/pipeline/RUNS.md (R15, R16). Rows
  written on Kaggle have no git commit of their own.

### 6.2 Upload and run

1. Upload `dist/kaggle_llava_rq4repro.zip` as a **New Dataset** (e.g. `vlmhall-kaggle-llava-rq4repro`, **Private**).
   If the dataset shows the `.zip` itself, unzip it first, as in section 2:
   `!unzip -oq /kaggle/input/<dataset>/kaggle_llava_rq4repro.zip -d /kaggle/working/bundle_rq4`, then
   `!METHOD=vcd bash /kaggle/working/bundle_rq4/kaggle/run_llava_rq4repro.sh`.
2. Use the notebook settings from section 2: **GPU T4 x2**, **Internet: On**, and **Add Input** → the rq4repro
   dataset.
3. **Check run first, one question per method (`LIMIT=1`).** It writes only to
   `/kaggle/working/results_check/llava/rq4_limit1/<method>/` and `results_check.zip`, never into a full run's rows:
   ```
   !LIMIT=1 METHOD=vcd,pai,pai_always bash "$(find /kaggle/input -path '*kaggle/run_llava_rq4repro.sh' | head -1)"
   ```
   The model loads once per method. At the end the script prints one line per method:
   - rows `2 of 2` for `vcd` (`vcd` + `vcd_sample`) and `1 of 1` for `pai` and `pai_always`;
   - `greedy 1/1 (PASS)`, `dtype float16` and `0 fallback(s)`;
   - `first_token official` for `pai` and `first_token always` for `pai_always`;
   - per row condition, the yes ratio and the seconds per forward.

   Each method's `rows.log` shows its settings next to the published defaults and the 576 visual tokens. If a
   method fails here, report it before starting the full runs. To check the files on the laptop, dry-run the
   import of each method with `--limit 1` (section 6.4).
4. **Full runs.** Put one cell per session, for example:
   ```
   !METHOD=vcd bash "$(find /kaggle/input -path '*kaggle/run_llava_rq4repro.sh' | head -1)"
   ```
   for R15, and `METHOD=pai,pai_always` in the same cell for R16. Entries can be separated by commas or spaces, and
   `METHOD=vcd,pai,pai_always` runs all three in one session, in that order. For an unattended run, use **Save &
   Run All (Commit)** with that cell.

**Expected time.** docs/pipeline/RUNS.md estimates about 3–3.5 h for `vcd` (R15) and about 3–4 h for `pai` and
`pai_always` together (R16). These are planning estimates, not measurements. A `vcd_sample` row samples up to
1,024 new tokens (the published cap), so a long answer makes its question slower. The log prints the seconds per
question and an ETA every 25 questions. `rows.meta.json` records the measured seconds per forward per row condition
(`method_summary`).

Notes:
- **Sequence.** After status 0, or 2 (greedy check below 9/10; the rows are complete), the next method starts.
  Any other status stops the sequence: no further method starts and `results.zip` is written.
- **`MAX_HOURS` is the session's budget.** It counts from the script's start, for all methods together. The running
  method gets the time that is left, and a method is not started once the budget is used up.
- **fp32 fallback.** A question whose fp16 logits are NaN/inf is re-scored in fp32. llava-7b in fp32 does not fit on
  two T4s (see the GPU notes in section 2), so such a question stops the run with an error. Report it.

### 6.3 Resume

Every method resumes as in section 3, with `results/llava/rq4/<method>/rows.csv` in place of the RQ1 path. A rerun
scores only the missing keys, and a method that is already complete loads no model.
- **Same session:** rerun the cell. Each method continues from its own folder in `/kaggle/working`.
- **New session or new version:** **Add Input** → the earlier notebook's output, and run the same cell. For every
  listed method with no rows in `/kaggle/working` yet, the script looks for `results/llava/rq4/<method>/rows.csv`
  under `/kaggle/input`. It copies the one it finds, with `rows.meta.json` and `rows.log`. If it finds more than
  one, it stops and asks for `RESUME_FROM`. A method with no earlier rows starts from its first question.
- **`RESUME_FROM=<dir>`** accepts a directory that holds `results/llava/rq4/<method>/` or `<method>/` for each
  method. With a single `METHOD` entry, it may also be the method folder itself (`rows.csv` directly inside).
  A method with no rows there starts from its first question (the script says so); if none of the listed methods
  has rows there, it stops with an error.

### 6.4 Copy the results back (laptop)

1. Download `results.zip` from the notebook's **Output** tab into a scratch place, e.g. `dist/kaggle_out_rq4/`.
   It holds `results/llava/rq4/<method>/{rows.csv,rows.meta.json,rows.log}` for every method run so far, and
   `kaggle_env.txt`.
2. Check each method's `rows.meta.json`:
   - `counts.complete` is `true`, with `n_rows_done` equal to `n_expected_rows`;
   - `greedy_check.passed` is `true` (H5);
   - `dtype` is `"float16"`, and `fallbacks` is empty;
   - `device_map` is `"auto"`;
   - `method_params.matches_published` is `true` for `vcd` and `pai` (`false` for `pai_always` by design: its
     `first_token` is `always`).
3. Import each method with `scripts/import_kaggle_results.py`; the lead does not copy the files by hand. Run it with
   `--dry-run` first, then without:
   ```bash
   .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_rq4/results.zip --model llava \
       --experiment rq4 --method vcd --manifest pope_full_9000 --source-note "<notebook> Version <n>"
   ```
   Use `--method pai` and `--method pai_always` for the other folders. Each import writes
   `results/llava/rq4/<method>/` and its `import.json`, and it never overwrites. It refuses the import (nothing
   written) unless:
   - every question has the method's rows (`vcd`: `vcd` and `vcd_sample`; `pai` and `pai_always`: `pai`);
   - `p_yes` is finite on every row;
   - `yes_logit` / `no_logit` are -inf only where the method masked every yes / no variant (`yes_plausible` /
     `no_plausible` 0);
   - every row has 576 visual tokens and the right `method` column;
   - the manifest sha256 matches and the greedy check passed;
   - `method_settings` are the published settings of that folder (for `pai_always`, `first_token` is `always`).

   A `LIMIT=1` check run is imported with `--limit 1` (folder `rq4_limit1/<method>/`); use `--dry-run` for it.
4. The lead records the bundle sha256, the Kaggle GPU and the time in docs/pipeline/RUNS.md (R15, R16).

### 6.5 Exit status of `run_llava_rq4repro.sh`

| Status | Meaning |
|---|---|
| 0 | Every listed method is done. |
| 1 | Error. Causes include a bad `METHOD`, `LIMIT` or `MAX_HOURS`, the wrong bundle, too little free VRAM, no GPU, or rows of other settings in the method's folder. See that method's `rows.log`. |
| 2 | Every listed method ran, but at least one greedy check is below 9/10 (H5). Report it before using those rows. |
| 3 | Stopped by the memory guard between questions. The rows are kept; rerun the same cell to resume. |
| 124 | Stopped at `MAX_HOURS`. Resume as in section 6.3. |
| other | A crash. See that method's `rows.log`. |

The last lines of the output list each method's status. Once the methods have run, `results.zip` is written in
every case (`results_check.zip` for a `LIMIT` run). An error in `METHOD`, `LIMIT`, `MAX_HOURS` or the bundle stops
the script before anything runs, so then nothing is zipped.

## 7. Benchmark baselines: llava greedy on the six benchmarks (task P3-3)

This run scores `llava-hf/llava-1.5-7b-hf` on the six benchmark manifests with `scripts/run_bench.py` (greedy, SPEC
H2 and R4.5). The prompts, token caps and their sources are in `vlmhall/bench.py` and in each `rows.meta.json`
(`benchmark_spec`, `generation`):

| `BENCHMARK` entry | Items | Scored from | Folder |
|---|---|---|---|
| `mme_perception` | 2,114 | yes / no logits at the first answer token (+ H5 greedy check on 10) | `results/llava/bench/mme_perception/` |
| `hallusionbench` | 1,129 (178 asked without an image) | yes / no logits (+ H5 check) | `results/llava/bench/hallusionbench/` |
| `amber_disc` | 14,216 | yes / no logits (+ H5 check) | `results/llava/bench/amber_disc/` |
| `amber_gen` | 1,004 | greedy description, up to 2,048 new tokens | `results/llava/bench/amber_gen/` |
| `chair_500` | 500 | greedy caption, up to 64 new tokens | `results/llava/bench/chair_500/` |
| `vqav2_1000` | 1,000 | greedy short answer, up to 16 new tokens | `results/llava/bench/vqav2_1000/` |

The dtype is fp16 (`--dtype float16`), with no quantization (SPEC I6). The model is split over both GPUs with
`--device-map auto`, on the 336×336 letterbox canvas (576 visual tokens; 0 for HallusionBench's text-only questions).
Kaggle writes rows only (`--no-score`): the scorers need nltk, spaCy and the COCO annotations, which the Kaggle
pins do not include, so scoring is done on the laptop after the import (section 7.4). The run command for
`BENCHMARK=chair_500` is:

```bash
python scripts/run_bench.py --model llava --benchmark chair_500 --device cuda --device-map auto --dtype float16 \
    --no-score --out /kaggle/working/results/llava/bench --min-free-gb 9
```

The AMBER entries add `--amber-images <dir>`. The script runs these commands with the same steps as the other
scripts (pins, environment and GPU check, resume from `/kaggle/input`, `MAX_HOURS`, zip), one benchmark after
another, and loads the model once per benchmark. Its code copy goes to `/tmp/vlmhall_kaggle_bench`, and the data
cache (COCO images, AMBER json) to `/tmp/vlmhall_data_cache` (`VLMHALL_DATA_CACHE`).

### 7.1 Build the bench bundle (laptop)

```bash
.venv/Scripts/python scripts/make_kaggle_bundle.py --job bench
```

- This writes `dist/kaggle_llava_bench.zip`, plus `dist/kaggle_llava_bench.meta.json` and `.log`. The rq1, rq2 and
  rq4repro jobs are unchanged, and an `--out` named like one of their bundles is refused.
- It holds:
  - `vlmhall/` and `scripts/` (`.py` files only);
  - the six benchmark manifests (`manifests/<benchmark>.csv`), each with its `.meta.json`;
  - `kaggle/README.md`, `kaggle/requirements-kaggle.txt` and `kaggle/run_llava_bench.sh`.
- It holds no images. MME and HallusionBench come from their pinned Hugging Face parquet files, and the COCO images
  of CHAIR-500 and VQAv2-1000 are downloaded by URL on first use. Both need **Internet: On**.
- **Build from a clean commit**, as in section 6.1, and note the zip sha256 in docs/pipeline/RUNS.md.

### 7.2 Upload and run

1. Upload `dist/kaggle_llava_bench.zip` as a **New Dataset** (e.g. `vlmhall-kaggle-llava-bench`, **Private**).
   If the dataset shows the `.zip` itself, unzip it first, as in section 2.
2. **The AMBER images (HUMAN).** AMBER distributes its 1,004 images only as a Google Drive file (see
   `external/benchmarks.md`). Upload the extracted folder (`AMBER_1.jpg` … `AMBER_1004.jpg`) as a second private
   dataset. The script finds the folder that holds `AMBER_1.jpg` under `/kaggle/input`; set `AMBER_IMAGES=<dir>` if
   there are several. Without it, a run that lists `amber_disc` or `amber_gen` stops before anything runs (status 1).
3. Use the notebook settings from section 2: **GPU T4 x2**, **Internet: On**, and **Add Input** → both datasets.
4. **Check run first (`LIMIT=5`).** It writes only to `/kaggle/working/results_check/llava/bench_limit5/<benchmark>/`
   and `results_check.zip`:
   ```
   !LIMIT=5 bash "$(find /kaggle/input -path '*kaggle/run_llava_bench.sh' | head -1)"
   ```
   At the end the script prints one line per benchmark: rows `5 of 5`, the greedy check for the yes/no benchmarks
   (`5/5 (PASS)`; with 5 items, one disagreement already fails 9/10), `dtype float16`, `0 fallback(s)` and the
   seconds per sample and per forward. Report a failure before starting the full run.
5. **Full run.** `BENCHMARK=all` (the default) runs all six in the order of the table above:
   ```
   !bash "$(find /kaggle/input -path '*kaggle/run_llava_bench.sh' | head -1)"
   ```
   Entries can also be listed, e.g. `BENCHMARK=chair_500,vqav2_1000`. For an unattended run, use **Save & Run All
   (Commit)** with that cell.

**Expected time.** Not measured on Kaggle yet. Each log prints the seconds per item and an ETA every 25 items, and
`rows.meta.json` records the per-sample latency (`latency`). `amber_gen` descriptions can run up to 2,048 tokens,
so it is the slowest per item.

Notes:
- **Sequence and `MAX_HOURS`** work as in section 6.2: after status 0 or 2 the next benchmark starts, any other
  status stops the sequence, and no benchmark starts once the session's budget is used up.
- **fp32 fallback.** An item whose fp16 logits are NaN/inf is re-scored in fp32. llava-7b in fp32 does not fit on two
  T4s, so such an item stops the run with an error. Report it.

### 7.3 Resume

As in section 6.3, per benchmark, with `results/llava/bench/<benchmark>/rows.csv`: a rerun scores only the missing
keys, a complete benchmark loads no model, and a new session finds the earlier rows under `/kaggle/input` (or in
`RESUME_FROM=<dir>`, which holds `results/llava/bench/<benchmark>/` or `<benchmark>/`; with a single `BENCHMARK`
entry also the benchmark folder itself).

### 7.4 Copy the results back and score them (laptop)

1. Download `results.zip` into a scratch place, e.g. `dist/kaggle_out_bench/`. It holds
   `results/llava/bench/<benchmark>/{rows.csv,rows.meta.json,rows.log}` for every benchmark run so far.
2. Check each `rows.meta.json`: `counts.complete` is `true`, `greedy_check.passed` is `true` on the yes/no
   benchmarks, `dtype` is `"float16"`, `fallbacks` is empty and `device_map` is `"auto"`.
3. Import each benchmark with `scripts/import_kaggle_results.py` (`--dry-run` first):
   ```bash
   .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_bench/results.zip --model llava \
       --experiment bench --manifest chair_500 --source-note "<notebook> Version <n>"
   ```
   It writes `results/llava/bench/<benchmark>/` and its `import.json`, and never overwrites. It refuses the import
   unless every manifest item has its greedy row, the yes/no rows have finite `p_yes` / logits, the generative rows
   have `n_new_tokens` >= 1, `n_visual_tokens` is 576 (0 without an image), the manifest sha256 matches, the meta's
   `benchmark` is `--manifest` with method `greedy`, and (yes/no benchmarks) the greedy check passed. A `LIMIT=5`
   check run is imported with `--limit 5` (folder `bench_limit5/<benchmark>/`).
4. Score the imported rows (no model is loaded; this writes `scores.json` next to each benchmark's rows and leaves
   the imported files as they are):
   ```bash
   .venv/Scripts/python scripts/run_bench.py --model llava --benchmark all --score-only --out results/llava/bench
   ```
5. The lead records the bundle sha256, the Kaggle GPU and the time in docs/pipeline/RUNS.md.

### 7.5 Exit status of `run_llava_bench.sh`

| Status | Meaning |
|---|---|
| 0 | Every listed benchmark is done. |
| 1 | Error. Causes include a bad `BENCHMARK`, `LIMIT` or `MAX_HOURS`, missing AMBER images, the wrong bundle, too little free VRAM, no GPU, or rows of another model or setting in a benchmark's folder. See that benchmark's `rows.log`. |
| 2 | Every listed benchmark ran, but a yes/no benchmark's greedy check is below 9/10 (H5). Report it before using those rows. |
| 3 | Stopped by the memory guard between items. The rows are kept; rerun the same cell to resume. |
| 124 | Stopped at `MAX_HOURS`. Resume as in section 7.3. |
| other | A crash. See that benchmark's `rows.log`. |

## 8. Phase 4: llava greedy POPE, benchmarks with VCD and PAI, RQ3 features (run R20, task P4-3)

One bundle (`dist/kaggle_llava_phase4.zip`) and one script (`kaggle/run_llava_phase4.sh`) serve the four Phase 4
llava jobs. Each session runs one `JOB`:

| `JOB` | What it runs | Folder |
|---|---|---|
| `greedy9000` | `scripts/run_pope.py --method greedy --conditions original` on `pope_full_9000` (9,000 questions; the R4.5 greedy rows and the H9 recheck) | `results/llava/rq4/greedy/` |
| `bench_vcd` | `scripts/run_bench.py --method vcd --decode-cache on --no-score`, one run per `BENCHMARK` entry (default all six, in the order of section 7) | `results/llava/bench/<benchmark>_vcd/` |
| `bench_pai` | the same with `--method pai` | `results/llava/bench/<benchmark>_pai/` |
| `features` | `scripts/run_rq3_features.py` (one eager forward per question: per-layer image-attention mass and logit lens) on `pope_analysis_1500`, then `amber_disc` | `results/llava/rq3_features/<manifest>/` |

All four use fp16 (`--dtype float16`), no quantization (SPEC I6), `--device-map auto` over the two T4s and the
336×336 letterbox canvas (576 visual tokens; 0 for HallusionBench's text-only questions). PAI and the features read
or change attention under eager attention, so they never run in bf16. The VCD and PAI settings are the published
POPE settings (`external/README.md`, `vlmhall/decoding/`); the script passes none of its own. The benchmark runs use
P4-1's KV-cached generation (`--decode-cache on`, recorded in each meta's `decode_cache` and `method_settings`). The
run command for `JOB=bench_vcd` and `chair_500` is:

```bash
python scripts/run_bench.py --model llava --benchmark chair_500 --method vcd --decode-cache on --device cuda \
    --device-map auto --dtype float16 --no-score --out /kaggle/working/results/llava/bench --min-free-gb 9
```

The AMBER entries and `amber_disc` under `features` add `--amber-images <dir>`. The features runs pass
`--ref-rows none`: the bundle has no `results/`, so the eager vs sdpa p_yes comparison (P4-2) is done on the laptop
after the import. The script runs its commands with the same steps as the other scripts (pins, environment and GPU
check, resume from `/kaggle/input`, `MAX_HOURS`, zip). Its code copy goes to `/tmp/vlmhall_kaggle_phase4`, and the
data cache to `/tmp/vlmhall_data_cache` (`VLMHALL_DATA_CACHE`).

### 8.1 Build the phase4 bundle (laptop)

```bash
.venv/Scripts/python scripts/make_kaggle_bundle.py --job phase4
```

- This writes `dist/kaggle_llava_phase4.zip`, plus `dist/kaggle_llava_phase4.meta.json` and `.log`. The other jobs
  are unchanged, and an `--out` named like one of their bundles is refused.
- It holds:
  - `vlmhall/` and `scripts/` (`.py` files only). P4-1's decoding (`vlmhall/decoding/`, `vlmhall/bench.py`,
    `scripts/run_bench.py`) and P4-2's feature runner (`vlmhall/rq3_features.py`, `scripts/run_rq3_features.py`) are
    required files: the build fails without them;
  - `manifests/pope_full_9000.csv`, `manifests/pope_analysis_1500.csv` and the six benchmark manifests, each with
    its `.meta.json`;
  - `kaggle/README.md`, `kaggle/requirements-kaggle.txt` and `kaggle/run_llava_phase4.sh`.
- It holds no images (as in section 7.1). POPE, MME and HallusionBench come from Hugging Face and COCO by URL, so
  **Internet: On** is needed.
- **Build from a clean commit**, as in section 6.1: `git_dirty` must be `false` in the zip comment and the meta. Note
  the zip sha256 in docs/pipeline/RUNS.md (R20).

### 8.2 Upload and run

1. Upload `dist/kaggle_llava_phase4.zip` as a **New Dataset** (e.g. `vlmhall-kaggle-llava-phase4`, **Private**).
   If the dataset shows the `.zip` itself, unzip it first, as in section 2:
   `!unzip -oq /kaggle/input/<dataset>/kaggle_llava_phase4.zip -d /kaggle/working/bundle_p4`, then
   `!JOB=greedy9000 bash /kaggle/working/bundle_p4/kaggle/run_llava_phase4.sh`.
2. **The AMBER images (HUMAN)**, for `bench_vcd` / `bench_pai` with an AMBER entry and for `features`: attach the
   AMBER image dataset from section 7.2. The script finds the folder holding `AMBER_1.jpg` under `/kaggle/input`;
   set `AMBER_IMAGES=<dir>` if there are several. Without it, such a run stops before anything runs (status 1).
3. Use the notebook settings from section 2: **GPU T4 x2**, **Internet: On**, and **Add Input** → the phase4 dataset
   (and the AMBER images).
4. **Check run first (`LIMIT=5`), once per `JOB`.** A check run writes only below
   `/kaggle/working/results_check/` (`llava/rq4_limit5/greedy/`, `llava/bench_limit5/<benchmark>_<method>/`,
   `llava/rq3_features_limit5/<manifest>/`) and `results_check.zip`. It never writes into `/kaggle/working/results/`
   and never resumes from earlier rows; the script refuses to start if an output path would leave `results_check/`:
   ```
   !LIMIT=5 JOB=bench_vcd bash "$(find /kaggle/input -path '*kaggle/run_llava_phase4.sh' | head -1)"
   ```
   At the end the script prints one line per run: rows `5 of 5`, the greedy check where the runner has one
   (`5/5 (PASS)`; with 5 items, one disagreement already fails 9/10), `decode_cache` (`on` for the generative
   benchmarks), `dtype float16`, `0 fallback(s)` and the seconds per forward. Report a failure before starting the
   full runs. To check the files on the laptop, dry-run their import with `--limit 5` (section 8.4).
5. **Full runs: one `JOB` per session**, for example:
   ```
   !JOB=greedy9000 bash "$(find /kaggle/input -path '*kaggle/run_llava_phase4.sh' | head -1)"
   ```
   `BENCHMARK` lists the benchmarks for `bench_vcd` / `bench_pai` (comma- or space-separated, default `all`), e.g.
   `BENCHMARK=mme_perception,hallusionbench,chair_500,vqav2_1000` without AMBER (the quota fallback in RUNS.md R20).
   Kaggle runs two batch sessions at once, so two jobs can run side by side, each in its own notebook. For an
   unattended run, use **Save & Run All (Commit)** with that cell.
6. `DRY_RUN=1` in front of `bash` prints the planned commands and folders (`PLAN` / `CMD` lines) and exits before
   anything is copied, installed, run or written.

**Expected time.** docs/pipeline/RUNS.md (R20) estimates about 1.5 h for `greedy9000`, 4–5 h for `features`, 8–9 h
for `bench_pai` and 9–10 h for `bench_vcd`. These are planning estimates, not measurements. Each log prints the
seconds per item and an ETA, and each `rows.meta.json` records the measured times.

Notes:
- **Sequence and `MAX_HOURS`** work as in section 6.2: after status 0 or 2 the next run of the job starts, any other
  status stops the sequence, and no run starts once the session's budget is used up. A job longer than one session
  (`bench_vcd`, `bench_pai`) is resumed in the next session (section 8.3).
- **fp32 fallback.** An item whose fp16 logits are NaN/inf is re-scored in fp32. llava-7b in fp32 does not fit on two
  T4s, so such an item stops the run with an error. Report it.

### 8.3 Resume

As in section 6.3, per run folder: a rerun scores only the missing keys, a complete run loads no model, and a new
session finds the earlier rows of each folder (`results/llava/rq4/greedy/`,
`results/llava/bench/<benchmark>_<method>/`, `results/llava/rq3_features/<manifest>/`) under `/kaggle/input`.
`RESUME_FROM=<dir>` may hold `results/llava/<folder>/` or the last folder name (`greedy`, `<benchmark>_<method>`,
`<manifest>`); with a single run (`greedy9000`, or one `BENCHMARK` entry) also the folder itself. A `LIMIT` run
never resumes.

### 8.4 Copy the results back and import them (laptop)

1. Download `results.zip` into a scratch place, e.g. `dist/kaggle_out_p4/` (one folder per notebook and version).
2. Check each `rows.meta.json`: `counts.complete` is `true`, `greedy_check.passed` is `true` where there is one,
   `dtype` is `"float16"`, `fallbacks` is empty and `device_map` is `"auto"`.
3. Import each run folder with `scripts/import_kaggle_results.py`, `--dry-run` first, then without:
   ```bash
   .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_p4/results.zip --model llava \
       --experiment rq4 --method greedy --manifest pope_full_9000 --source-note "<notebook> Version <n>"
   .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_p4/results.zip --model llava \
       --experiment bench --method vcd --manifest chair_500 --source-note "<notebook> Version <n>"
   .venv/Scripts/python scripts/import_kaggle_results.py --zip dist/kaggle_out_p4/results.zip --model llava \
       --experiment rq3_features --manifest amber_disc --source-note "<notebook> Version <n>"
   ```
   Use `--method pai` for the `bench_pai` folders, one import per benchmark, and `--manifest pope_analysis_1500` for
   the other features folder. Each import writes its folder below `results/llava/` and an `import.json`, and never
   overwrites. It refuses the import (nothing written) unless:
   - every manifest item (the first `--limit` for a check run) has exactly its row, with the runner's header;
   - `p_yes` / logits are finite (VCD / PAI: -inf only where the method masked every yes / no variant), the
     generative rows have `n_new_tokens` >= 1, and the features rows have finite `attn_img_L<l>` / `lens_gap_L<l>`
     values, `attn_implementation` eager, the meta's `n_layers` and no bf16 dtype;
   - `n_visual_tokens` is 576 (0 without an image) and the `model` and `method` columns are right;
   - the manifest sha256 matches, the meta's benchmark is the manifest's, and the greedy check passed (POPE, the
     yes/no benchmarks, the features);
   - `greedy`: method `greedy`, conditions `[original]`, no method settings; `vcd` / `pai`: `method_settings`,
     `decode_cache` and `generation` are the published settings with `--decode-cache on`.

   A `LIMIT=5` check run is imported with `--limit 5` (folders `rq4_limit5/greedy/`,
   `bench_limit5/<benchmark>_<method>/`, `rq3_features_limit5/<manifest>/`); use `--dry-run` for it.
4. Score the imported benchmark rows (no model is loaded; this writes `scores.json` next to each benchmark's rows):
   ```bash
   .venv/Scripts/python scripts/run_bench.py --model llava --benchmark all --method vcd --score-only \
       --out results/llava/bench
   ```
   and the same with `--method pai` (list only the imported benchmarks if some are missing).
5. The lead records the bundle sha256, the Kaggle GPU, the notebook version and the time in docs/pipeline/RUNS.md
   (R20).

### 8.5 Exit status of `run_llava_phase4.sh`

| Status | Meaning |
|---|---|
| 0 | Every run of the job is done. |
| 1 | Error. Causes include a bad `JOB`, `BENCHMARK`, `LIMIT` or `MAX_HOURS`, missing AMBER images, the wrong bundle, too little free VRAM, no GPU, or rows of another model or setting in a folder. See that run's `rows.log`. |
| 2 | Every run ran, but a greedy check is below 9/10 (H5). Report it before using those rows. |
| 3 | Stopped by the memory guard between items. The rows are kept; rerun the same cell to resume. |
| 124 | Stopped at `MAX_HOURS`. Resume as in section 8.3. |
| other | A crash. See that run's `rows.log`. |

The last lines of the output list each run's status. Once the runs have started, `results.zip` is written in every
case (`results_check.zip` for a `LIMIT` run). An error in `JOB`, `BENCHMARK`, `LIMIT`, `MAX_HOURS`, the AMBER images
or the bundle stops the script before anything runs, so then nothing is zipped.
