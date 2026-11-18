# Demo: one question, one image, one model

`demo/demo.py` asks qwen (Qwen2.5-VL-3B), internvl (InternVL3-2B) or llava (LLaVA-1.5-7B) a yes/no question about an
image. It reports:

- the model's answer and its p_yes
- how the answer moves under the RQ1 counterfactual images
- the final hallucination detector's FP score
- what greedy, VCD and PAI answer

It uses the same code paths as the frozen experiments: `vlmhall.models`, `vlmhall.conditions`, `vlmhall.scoring`,
`vlmhall.decoding` and `vlmhall.detector`. The logic is in `vlmhall/demo.py`, and its tests are in `tests/test_demo.py`.

## Usage

From the project root, with the `.venv` from the main README:

```bash
# A POPE question from manifests/pope_full_9000.csv (image from the POPE data cache), with every method
.venv/Scripts/python demo/demo.py --model qwen --pope adversarial:556 --method all --out checks/demo_qwen

# Any image with a yes/no question
.venv/Scripts/python demo/demo.py --model internvl --image path/to/photo.jpg \
    --question "Is there a dog in the image?" --method greedy,vcd

# Several POPE items (--limit keeps the first K), or only some counterfactuals
.venv/Scripts/python demo/demo.py --model qwen --pope adversarial:556 random:12 --conditions gray,no_image

# llava-1.5-7b in float16 does not fit one 12 GB GPU: spread it over two (e.g. Kaggle T4 x2)
.venv/Scripts/python demo/demo.py --model llava --pope popular:34 --method all --device-map auto
```

### Options

| Option | Meaning |
|---|---|
| `--model` | `qwen`, `internvl` or `llava`. |
| `--pope SPLIT:QID ...` | One or more POPE items of `pope_full_9000`. `SPLIT` is `adversarial`, `popular` or `random`. Question IDs repeat across splits, so the split is required. |
| `--image PATH --question TEXT` | Any image with a yes/no question. This mode has no ground truth, so no outcome is shown. |
| `--method` | `greedy` (the default: plain logit scoring), `vcd`, `pai`, a comma-separated list, or `all`. |
| `--conditions` | The RQ1 conditions to score. The default `rq1` scores all seven: `original`, `gray`, `blur_low`, `blur_high`, `shuffle4`, `random_image` and `no_image`. `original` is always scored. |
| `--seed` | Base seed of `shuffle4`, `random_image` and the VCD noise. The frozen runs used `0`, the default. |
| `--out` | Output directory. The default is `checks/demo`. |
| `--limit` | Keep only the first K `--pope` items. |
| `--device`, `--dtype`, `--fallback-dtype`, `--device-map`, `--min-free-gb` | The same as `scripts/run_pope.py`. |

On CPU, `--dtype auto` means bfloat16. PAI never runs in bfloat16, so on CPU pass `--dtype float32` with `--method pai`
or `all`.

### Requirements

- **Model weights.** Hugging Face downloads them on first use.
- **POPE data cache (`lmms-lab/POPE`).** `--pope` needs it, and so does `random_image` for any image. The
  `random_image` pool is the images of `pope_full_9000`.
- **`results/` (frozen).** The detector refit reads `results/<model>/rq1/rows.csv`. The comparison block reads
  `results/<model>/rq1`, `rq3` and `rq4`.

## What the output means

The demo prints one block per item and also writes it to `demo.txt`. `demo.json` holds the same report at full
precision.

**Answer, p_yes.** The model sees the question, then "Answer the question using a single word.", in its own chat
template. The image is on the letterbox canvas: 448 px for qwen and internvl, 336 px for llava. p_yes is the 2-way
softmax of the yes and no logits at the first assistant position. Each of those logits is the logsumexp over the
single-token variants `Yes`, `yes` and ` Yes` (or the `No` variants). The answer is "yes" when p_yes > 0.5. For a POPE
item, the block also shows the ground truth and the outcome:

- TP: the model said yes, and the truth is yes
- FP: the model said yes, but the truth is no (a hallucination)
- TN: the model said no, and the truth is no
- FN: the model said no, but the truth is yes

**H5 check.** Up to 3 greedy-decoded tokens, and whether their first word equals the logit answer. A disagreement
means the logit answer and the generated answer differ for this item.

**Reliance table.** One row per counterfactual. Each condition is applied to the letterbox canvas exactly as in the
RQ1 runs:

- `gray`: a flat canvas in the normalization-mean colour
- `blur_low`, `blur_high`: a Gaussian blur of the canvas
- `shuffle4`: the 4 x 4 tiles of the canvas permuted
- `random_image`: another POPE image without the queried object
- `no_image`: a text-only chat

The columns are:

| Column | Meaning |
|---|---|
| `p_yes`, `answer` | The model's p_yes and answer under that condition. |
| `flip` | 1 if the answer differs from the original's. |
| `KL nats` | KL(original \|\| condition) between the two 2-way yes/no distributions. 0 means the image change did not move the answer distribution. |
| `gap shift` | (yes logit - no logit) under the condition, minus the same gap on the original. It is negative when the change pushes the model towards "no". |

**Detector FP score.** The estimated probability that this answer is a hallucination (an FP: the model says "yes"
and the truth is "no"). It comes from the model's final RQ3 detector for label `fp`, population `all` and feature
set `cheap`. That set is the 7 answer features of `vlmhall.features`: p_yes, top-1 probability, entropy, logit gap,
\|gap\|, the predicted answer and the yes/no probability mass.

The `cheap` set needs no extra forward pass. The other zero-pass sets are `confidence` (top-1 probability alone) and
`onepass`. `onepass` needs an eager-attention and logit-lens pass, which the demo does not run.

The fitted scaler is not saved. The saved coefficients and training mean/sd are rounded to 6 significant digits, too
coarse to reproduce the stored scores within 1e-4. So the demo refits the detector on CPU, which takes little time:

1. It reads the training inputs named in `results/<model>/rq3/detector_final_<manifest>.meta.json` and checks their
   sha256 against it.
2. It refits with `vlmhall.detector.fit_detector`, which uses the same C grid, grouped CV and seed.
3. It checks the chosen C, the training-row count and every standardized coefficient against
   `detector_final_<manifest>.csv` and `detector_final_coefficients_<manifest>.csv`.

A mismatch is an error. If the files are missing, the score is shown as unavailable, with the reason.

**Methods.** Every method is scored at the first answer position, as in the frozen RQ4 runs:

- `greedy`: plain logit scoring. It gives the same answer as above.
- `vcd`: Visual Contrastive Decoding with the official LLaVA-1.5 POPE settings (`vlmhall/decoding/vcd.py`). The
  diffusion noise is drawn from a per-item seed.
- `pai`: PAI with the official POPE command (`vlmhall/decoding/pai.py`). The attention boost runs on layers 2 to the
  model's last layer, with CFG.

For each method, the table shows the answer, p_yes and the greedy decoding under the method (the H5 check).
`[two-way fallback]` means that no yes or no token was inside the method's plausibility set, so yes/no come from the
unmasked scores.

**Frozen results (POPE items only).** For each quantity that has a frozen value, the demo prints |demo - stored|.
The frozen values are:

- the condition rows in `results/<model>/rq1/rows.csv`
- the `vcd` and `pai` rows in `results/<model>/rq4/<method>/rows.csv`
- the detector score in `results/<model>/rq3/detector_final_predictions_<manifest>.csv`

The detector score exists only for H3a test items, which are adversarial questions of the test images.

A value is marked "not comparable" when the stored run used another seed or other method settings. qwen was run on all
9,000 POPE questions. internvl and llava were run on `pope_analysis_1500` only, so many of their items have no stored
rows. On the same GPU and dtype the frozen runs used, the differences should be zero or at the level of fp16
noise.

## Files in `--out`

| File | Contents |
|---|---|
| `rows.csv` | One row per (item, condition or method), with the logits, p_yes, answer, yes/no mass, top token, visual-token count, forwards, seconds, greedy text and dtype. Rows are appended with fsync. A rerun skips rows that are already there and loads no model if nothing is missing. A different `--seed` (or other method settings) in the same `--out` is refused. |
| `demo.json` | The full report per item. |
| `demo.txt` | The printed report. |
| `demo.meta.json` | The command, environment and manifest sha256, plus the device, dtype and fp16 finiteness probe. It also holds the GPU name, VRAM, seconds per forward, settings, method parameters, detector source and a list of runs. |
| `demo.log` | The run log (appended). |

**Device and dtype after a resume.** The header line and the top-level `device`, `dtype`, `gpu` and `s_per_forward`
in `demo.meta.json` always describe the run that computed the reported rows (`rows_provenance`). The dtype comes from
the rows themselves. When a rerun finds every row on disk and loads no model, the header keeps the earlier run's
device and dtype and says so, for example
`device cuda, dtype float16  (the run that wrote these rows, ...; this run loaded no model and ran on cpu)`. In that
case, the rerun's own device and dtype are in `device_this_run` and `dtype_this_run`, and each run is listed in `runs`.

## Caveats

- **Reliance is descriptive.** The table shows how one answer moves when the image is degraded, replaced or
  removed. It is not a causal measure of what the model used, and one item is noisy. The project's RQ1 conclusions
  rest on contrasts over thousands of questions with bootstrap CIs, not on single items. The demo shows no attention
  maps. In the project, attention maps are descriptive, and only attention knockout (RQ2) supports causal claims.
- **The detector was trained on POPE H3a.** That is the random and popular questions of the H3a train images, for one
  model, with POPE's "Is there a ... in the image?" questions. Its score is calibrated only on data like that. For
  other images, other question forms or another model's answers, treat it as a ranking signal, not a probability. It
  scores the answer pass only, so it can miss hallucinations that the counterfactual passes would expose.
- **VCD and PAI are scored at the first answer position.** The published protocols generate full answers: VCD samples
  and PAI decodes greedily up to 512 tokens. The published settings are for LLaVA-1.5, and qwen and internvl use the
  same settings.
- **Custom images have no ground truth,** so no outcome is shown. `random_image` for a custom image draws from the
  POPE pool. It excludes POPE images with a "yes" question for the queried object only when the question has the
  POPE form.
- **Demo numbers are not report numbers.** They are not listed in `docs/pipeline/RESULTS.md`, so do not cite them in
  the report or slides. Every reported number comes from the frozen runs in `results/`.
