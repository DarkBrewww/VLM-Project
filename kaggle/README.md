# kaggle/: llava RQ1 on Kaggle (run R7)

This bundle scores `llava-hf/llava-1.5-7b-hf` on `pope_analysis_1500` (1,500 questions) in all seven RQ1 conditions.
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
| `requirements-kaggle.txt` | The pinned libraries (`transformers==5.17.0`, `accelerate==1.15.0`, `datasets==5.0.1`, `huggingface-hub==1.33.0`, `hf-xet==1.6.0`, `tokenizers==0.23.2`, `safetensors==0.8.0`). Kaggle's own torch, numpy, pandas and Pillow are kept. |
| `README.md` | This file. |

The bundle `dist/kaggle_llava_rq1.zip` holds:
- `vlmhall/` and `scripts/` (`.py` files only)
- `manifests/pope_analysis_1500.csv` and `manifests/pope_full_9000.csv`, each with its `.meta.json` (`pope_full_9000` is the `random_image` pool)
- these three files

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
