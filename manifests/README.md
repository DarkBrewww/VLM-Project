# manifests/: frozen POPE samples (SPEC H3, H3a; I3, I4)

These files are **frozen**. Every model and condition reads the same manifest (I3). Do not edit, re-sort or
regenerate them by hand. `scripts/build_manifests.py` rebuilds them byte-for-byte from the same dataset
revision. If a rebuilt manifest's sha256 differs, the script refuses to overwrite and writes nothing. Each
`<name>.csv` has a `<name>.meta.json` holding the seed, rule, counts, sha256, dataset id and revision
(`source.revision`), and the command.

Built by `.venv/Scripts/python scripts/build_manifests.py --out manifests` from `lmms-lab/POPE`, split `test`
(all 9,000 questions; the POPE split is the `category` column, the image ID is `image_source`).

## Files

| file | rows | seed | rule |
|---|---|---|---|
| `pope_full_9000.csv` | 9000 | none (no sampling) | All rows of the POPE test split. Splits are ordered adversarial, popular, random, with dataset order inside each split. |
| `pope_analysis_1500.csv` | 1500 | 0 | For each split (adversarial, popular, random), exactly `smoke_test.load_pope(split, 500, seed=0)`: take the split's rows in dataset order, create a fresh `numpy.random.default_rng(0)` per split, then `rng.choice` 250 yes positions and `rng.choice` 250 no positions (both without replacement), concatenate them and `rng.shuffle`. Rows stay in sampled order. Each split has 250 yes / 250 no. |
| `pope_tune_500.csv` | 500 | 0 | Drawn from `pope_full_9000` minus `pope_analysis_1500`, matched by (split, question_id). Stratified by split as 167/167/166 rows, with quotas adversarial 84 yes / 83 no, popular 83/84, random 83/83 (250 yes in total). One `default_rng(0)` makes all the draws: for each split, `rng.choice` over the yes candidates, then over the no candidates (in full-manifest order), then `rng.shuffle`. |
| `api_500.csv` | 500 | 0 | The adversarial rows of `pope_analysis_1500` in sampled order. This is the smoke-test sample: its question_id order equals the `with_image` order in `smoke_test/results/smoke_qwen25vl3b.csv`. |
| `pope_h3a_partition.csv` | one per POPE image | 0 | Every POPE `image_id` appears once, sorted. With `perm = default_rng(0).permutation(n_images)`, the ids at `perm[:n_images // 2]` are `train` and the rest are `test`. |

The exact rule text for each file is `vlmhall.manifests.RULES[name]`, which is also copied into its meta.json.
`pope_rq2_300` is not frozen yet (it needs model FPs; builder `vlmhall.manifests.build_rq2_manifest`).

Columns: `benchmark, split, question_id, image_id, question, answer, item_key, row_index`. The partition file
has `image_id, partition`.
- Key rows by **(split, question_id)**, which is unique in every manifest. Question IDs repeat across POPE splits.
- `item_key = image_id + "|" + lowercased, whitespace-collapsed question`. POPE asks each image's 3 "yes"
  questions in all three splits, so those rows share an item_key across splits.
- `row_index` is the row's index in the HF test split. `vlmhall.data.pope.iter_records` loads images by
  this index and checks that question_id, split and image_id match.

## Rules for using the manifests

- **I4 / RQ4:** RQ4 (PAI) tuning uses only `pope_tune_500`. The final RQ4 POPE score excludes **every
  `pope_full_9000` row whose item_key is in `pope_tune_500`**, not only rows with the same
  (split, question_id). A tuned yes question also appears in the other two splits, and those rows are
  excluded too. `pope_tune_500.meta.json` → `rq4_exclusion` records the excluded and remaining row counts
  (overall and by split). Compute the mask with `vlmhall.manifests.rq4_exclusion_mask(full, tune)`.
  `n_rows_sharing_item_key_with_analysis` in the same meta records how many tune rows share an item_key
  with `pope_analysis_1500`.
- **H3a / RQ3:** split train/test by image ID using `pope_h3a_partition` (train on the random and popular
  questions of the train images; test on the adversarial questions of the test images). Never split by
  question.
- **Analysis yes rows overlap across splits:** the smoke rule restarts `default_rng(0)` in each split, so
  the three splits draw largely the same yes questions. As a result, the yes rows of
  `pope_analysis_1500` are fewer distinct questions than rows. `pope_analysis_1500.meta.json` →
  `counts.n_item_keys_yes` gives the number of distinct item_keys among them. Pooled statistics across
  splits must account for this.

## Benchmark manifests (P3-1; SPEC H2, H3)

These files are frozen in the same way: an identical rebuild leaves them untouched, and a rebuild that differs
is refused. They were built by `.venv/Scripts/python scripts/build_bench_manifests.py --out manifests` from the
pinned sources in `external/benchmarks.md`. Each `<name>.meta.json` holds:
- the seed (`null` for the full lists)
- the exact rule (`rule`)
- the counts
- the sha256
- the source: HF revision or commit, file URLs and sha256s
- for chair_500 and vqav2_1000, the POPE exclusion (`exclusion`), including the pope_full_9000 sha256
- the command and the git state

| file | rows | seed | sha256 | rule (full text: `RULE` / `DISC_RULE` / `GEN_RULE` in `vlmhall/data/<benchmark>.py`, and in the meta) |
|---|---|---|---|---|
| `mme_perception.csv` | 2114 | none | `d1a9f69aadadd249f3f09e0db0dffadd4ccb61d2643715d1bfff3bd679ba21f4` | Every row of the 10 MME perception subtasks of `lmms-lab/MME` (cognition excluded). Ordered by subtask (existence, count, position, color, posters, celebrity, scene, landmark, artwork, OCR), then dataset order. `split` = subtask. |
| `hallusionbench.csv` | 1129 | none | `0ea6680c3f349102a27b8ca6cedca792c70975d3167c35bf05a9c97b2cd1f7cf` | Every row of `lmms-lab/HallusionBench`: the `image` split (951 rows), then `non_image` (178 rows, asked without a figure). `split` = HF split. |
| `amber_disc.csv` | 14216 | none | `f7fb72257c256ca2e21d0e839d649591670ceea599b279e06c55951bed67312d` | Every AMBER discriminative query (ids 1005-15220), sorted by id. `split` = the dimension file that lists the id: attribute 7628, existence 4924, relation 1664. `answer` = the annotation truth. |
| `amber_gen.csv` | 1004 | none | `9c5c7573b80eac156256315e16043ec8366a3c823ed3cd9c84ff560293f1bde7` | Every AMBER generative query (ids 1-1004, "Describe this image."). `split` = generative. `answer` is empty: the AMBER scorer reads `annotations.json`. |
| `chair_500.csv` | 500 | 0 | `da578682df495e999543aafae225f2a696547a22f9a97cb97adff94fbee27a13` | 500 COCO val2014 images. Population: the 40,504 images of `captions_val2014.json` minus the 500 POPE images (40,004), sorted by id. Drawn with `default_rng(0).choice(40004, 500, replace=False)`; rows stay in sampled order. One question per image: the PAI CHAIR prompt "Please help me describe the image in detail.". `answer` is empty: CHAIR is scored from the COCO annotations. |
| `vqav2_1000.csv` | 1000 | 0 | `a667013ffec14a7665e287f556bf5db8b6b90c231dff5d4a4819fe707a682090` | 1000 VQAv2 val questions, from the questions whose image is not a POPE image (211,633), sorted by question_id. Stratified by `answer_type` with largest-remainder quotas proportional to that pool: yes/no 376, number 131, other 493. One `default_rng(0)` draws each type in that order with `rng.choice`, then `rng.shuffle`; rows stay in sampled order. The 1000 questions use 982 images. |

**Columns.** Every benchmark manifest starts with `benchmark, split, question_id, image_id, question, answer`,
then adds benchmark-specific columns:
- `mme_perception`: `row_index`
- `hallusionbench`: `category, subcategory, set_id, figure_id, hb_question_id, visual_input, row_index`
- `amber_disc`, `amber_gen`: `amber_type, image_file`
- `chair_500`: `coco_id, file_name`
- `vqav2_1000`: `answer_type, question_type, answers, coco_id, file_name`

**Keys and ids.** `question_id` is unique within each manifest. Results rows are keyed by (benchmark, split,
question_id, condition/method), as for POPE.
- **MME:** `image_id` is the dataset's `question_id`, which is the image path; its two questions (one yes, one
  no) share it. `question_id` = `<image path>#<first 8 hex of sha256(question)>`. An ordinal would give away
  the answer, because the "Yes" row always comes first.
- **HallusionBench:** `question_id` = `category_subcategory_set_id_figure_id_question_id`. Rows without a figure
  have `image_id` = "" and their records have `image` = None.
- **AMBER:** `question_id` = the AMBER id. `image_id` = `AMBER_<n>`.
- **CHAIR-500 and VQAv2-1000:** `image_id` = `COCO_val2014_<12-digit id>`, the same format as the POPE
  manifests. `coco_id` is the numeric id. chair_500 `question_id` = `coco_id`; vqav2_1000 `question_id` = the
  VQA question_id.

**Answers.** `answer` is lowercase `yes`/`no` for MME, HallusionBench (gt_answer 1/0) and amber_disc. For
vqav2_1000 it is `multiple_choice_answer`, and `answers` holds the 10 annotator answers as a JSON list (in
answer_id order) for the VQA accuracy.

**Loading.** Each benchmark's loader yields the H2 record `{benchmark, split, question_id, image_id, image,
question, answer, meta}` in manifest order:
- `vlmhall.data.mme.iter_records("mme_perception")`
- `hallusionbench.iter_records("hallusionbench")`
- `amber.iter_records("amber_disc" | "amber_gen")`
- `coco.iter_records("chair_500")`
- `vqav2.iter_records("vqav2_1000")`

Images load lazily, from the caches named in `external/benchmarks.md`:
- **MME and HallusionBench:** read by `row_index` from the sha256-checked parquet files. The loader checks that
  the row is the one the manifest names.
- **COCO:** fetched by URL into the data cache on first use (pass `download=False` to forbid this).
- **AMBER:** read from `<data cache>/amber/image/`. These images need a manual download; a missing image
  raises an error that names the link.

`with_images=False` yields the records with `image` = None and no downloads.

**Dry runs.** `--limit K` keeps the first K rows of each split of every manifest. It must write outside
`manifests/`, e.g. `--out checks/bench_manifests`.
