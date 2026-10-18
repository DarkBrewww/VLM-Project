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
