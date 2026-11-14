# kaggle/: llava RQ1 (run R7), RQ2 (run R10) and the VCD / PAI reproduction (runs R15, R16) on Kaggle

Sections 1–4 and the exit-status table below are the RQ1 run. The RQ2 run (R10) has its own bundle and script; see
section 5. The VCD / PAI POPE runs (R15, R16) have their own bundle and script too; see section 6.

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
