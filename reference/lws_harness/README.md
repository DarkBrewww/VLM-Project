# Looking Without Seeing: evaluation harness (CSE 590)

This harness scores three small vision-language models on POPE ("Is there a <object> in the
image?") and measures how much each answer depends on the image. It covers:

- **POPE baselines** for Qwen2.5-VL-3B-Instruct, InternVL3-2B and LLaVA-1.5-7B
- **RQ1**: six image counterfactuals per question, plus reliance scores showing whether
  hallucinated answers depend on the image less than correct ones

It is built from the teammate's POPE smoke test (`reference/`) and reproduces that test's
numbers exactly. For what has been done so far, see **`PROGRESS_REPORT.docx`**.

## How it works

- **Scoring.** Each question is answered by reading the yes/no token logits at the first
  answer position, so there is no text parsing: p(yes) = softmax(yes-logits, no-logits),
  and the answer is yes if p(yes) > 0.5.
- **Seven conditions.** Each question is scored under:

  | Condition | What the model sees |
  |---|---|
  | `with_image` | The original image (reference) |
  | `gray` | A flat image in the model's normalization-mean colour |
  | `blur_mild` / `blur_strong` | Gaussian blur, σ = canvas/112 and canvas/28 |
  | `patch_shuffle` | The image cut into a 4×4 grid, tiles shuffled |
  | `random_image` | A different POPE image that does not contain the object |
  | `no_image` | The text prompt only |

- **Reliance.** For each question, *flip* (did the answer change from `with_image`?) and
  *KL* (how far p(yes) moved). RQ1 compares hallucinations (FP) with correct "yes"
  answers (TP).
- **Images.** Every image is letterboxed to a square canvas: 448 px for Qwen and InternVL
  (256 visual tokens) and 336 px for LLaVA (576 tokens).

## Files

| Path | Purpose |
|---|---|
| `run_pope.py` | Scores one model on POPE under chosen conditions; resumable, shardable |
| `analyze.py` | Builds tables, figures and `report.md` from the result CSVs |
| `check_benchmarks.py` | Loads each later benchmark once and prints a sample |
| `lws/models.py` | Shared loader and yes/no scoring for the three model families |
| `lws/conditions.py` | The seven image conditions |
| `lws/data.py` | POPE loader (the smoke test's sampling) |
| `lws/benchmarks.py` | Loaders for HallusionBench, MME, VQAv2, AMBER, COCO/CHAIR |
| `lws/stats.py` | Metrics, paired tests, reliance scores, bootstrap CIs |
| `lws/results.py` | Resumable CSV output |
| `tests/` | 19 offline tests using tiny random models; no downloads |
| `reference/` | The smoke test and its results, unchanged |
| `Run *.command` | Double-click launchers for the Mac (see below) |
| `run_all.sh` | Staged script behind `Run check` / `Run all` |
| `diagnose.py`, `Run diagnose.command` | One-off MPS crash diagnosis; not needed for normal runs |
| `requirements.txt` | Pinned Mac environment |
| `requirements-kaggle.txt` | Pins for Colab or Kaggle (keeps their torch) |

## Running on a Mac (Apple silicon)

The easiest way is to double-click a launcher in Finder. Each one opens Terminal, keeps the
Mac awake, and saves its output to a `*_log.txt` file. If macOS blocks a launcher, right-click
it, choose **Open**, then **Open** again.

| Launcher | Does | Time |
|---|---|---|
| `Run check.command` | Creates `.venv`, installs packages, runs the tests, then compares 50 questions against the smoke test | ~15 min + download |
| `Run all.command` | POPE baselines and RQ1 for Qwen and InternVL (500 questions × 3 splits) | ~3 h |
| `Run qwen fp32.command` | Re-scores Qwen in float32 so every Qwen row uses one precision | ~35 min |
| `Run qwen adversarial full.command` | Qwen on all 3,000 adversarial questions, all 7 conditions | ~10 h |

The same steps from Terminal:

```bash
cd lws_harness
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests                                   # expect "19 passed"

caffeinate -i python run_pope.py --model qwen2.5-vl-3b --conditions rq1 --dtype float32
caffeinate -i python run_pope.py --model internvl3-2b  --conditions rq1
python analyze.py                                 # -> results/analysis/
```

- **`--conditions`** takes `baseline` (with_image only), `smoke` (with_image + no_image),
  `rq1` (all seven), or a comma-separated list.
- **`--splits`** and **`--n`** select the questions: the defaults are all three splits and
  500 per split; `--n all` uses the full 3,000.
- **Stopping is safe.** Ctrl-C or a crash loses nothing: rerun the same command and finished
  questions are skipped.
- **Splitting across machines.** Add `--shard 1/3`, `2/3` or `3/3`, then copy every CSV into
  one folder before running `analyze.py`.

## Running LLaVA-1.5-7B on Colab or Kaggle

LLaVA (7B) needs an NVIDIA GPU. Zip this folder **without** `.venv` and `results`, then:

**Colab (GPU runtime, zip in My Drive):**
```bash
from google.colab import drive; drive.mount('/content/drive')
!cd /content && unzip -oq /content/drive/MyDrive/lws_harness_kaggle.zip && mv lws_harness lws
!cd /content/lws && pip install -q -r requirements-kaggle.txt
!cd /content/lws && python run_pope.py --model llava-1.5-7b --conditions rq1 --device cuda \
    --out-dir /content/drive/MyDrive/lws_results/pope
```

**Kaggle (GPU T4 x2, Internet on, zip uploaded as a dataset):**
```bash
!cp -r "$(dirname "$(find /kaggle/input -name run_pope.py | head -1)")" /kaggle/working/lws
!cd /kaggle/working/lws && pip install -q -r requirements-kaggle.txt
!cd /kaggle/working/lws && python run_pope.py --model llava-1.5-7b --conditions rq1 --device cuda \
    --device-map auto --out-dir /kaggle/working/results/pope
```

Copy the resulting `llava-1.5-7b.csv`, `.log` and `.meta.json` into `results/pope/`, then run
`python analyze.py`.

## Checking the other benchmarks

`check_benchmarks.py` loads HallusionBench, MME and VQAv2, which download automatically,
and prints one sample from each. AMBER and COCO/CHAIR have to be downloaded by hand first:

```bash
python check_benchmarks.py                                   # Hugging Face benchmarks
python check_benchmarks.py --amber ~/data/AMBER --coco ~/data/coco
```

- `--amber` takes a clone of the AMBER repo with its images unzipped inside.
- `--coco` takes a folder with `annotations/instances_val2014.json` and `val2014/`.

## Outputs

| Folder | Contents |
|---|---|
| `results/pope/` | One CSV per model, one row per (question, condition); plus `.log` and `.meta.json` |
| `results/analysis/` | `report.md`, baseline and condition tables, RQ1 contrasts, figures |
| `results/pope_adv_full/`, `results/analysis_adv_full/` | Qwen on the full adversarial split |
| `results/check/`, `results/check_analysis/` | The 50-question comparison with the smoke test |

Start with `results/analysis/report.md`. In it:

- **Section 1** gives baseline accuracy, precision, recall, F1 and yes-ratio per split.
- **Section 2** shows each condition against `with_image`.
- **Section 3a** is the main RQ1 contrast (FP vs TP).
- **Section 3b** keeps the FP-vs-TN contrast for reference.

## Notes

- **MPS loading.** On MPS the model loads on the CPU first and is then moved to the GPU.
  Loading straight onto MPS crashes on torch 2.14 / transformers 5.17.
- **Precision fallback.** If float16 gives NaN logits, the run switches to float32 for the
  remaining questions. Use `--dtype float32` from the start to keep one precision per model.
