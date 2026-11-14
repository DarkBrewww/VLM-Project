# external/benchmarks.md: benchmark data sources (SPEC H2, H3)

Sources of the benchmark manifests `mme_perception`, `hallusionbench`, `amber_disc`, `amber_gen`, `chair_500` and
`vqav2_1000` (see `manifests/README.md`), and of the images their loaders (`vlmhall/data/*.py`) read. Every
source is pinned in code: an HF commit revision, a git commit, or a sha256 per file. The loaders check the
sha256 when they download a file and when they find it in the cache, and refuse a mismatch.

- **Retrieved:** 2026-11-13, about 23:30 to 23:56 UTC, by `scripts/build_bench_manifests.py` (P3-1). Licence
  facts were read from the pages named below on the same day.
- **Caches:**
  - HF parquet files go to the Hugging Face hub cache (`~/.cache/huggingface/hub`), as for POPE.
  - Everything else goes to the **data cache**. That is `--cache` if given, else `$VLMHALL_DATA_CACHE`, else
    `checks/data_cache/` (git-ignored scratch, so clearing `checks/` means downloading again).
- **sha256 of HF files** are the LFS oids that the HF API reports at the pinned revision. The build checked
  every downloaded file against them.

## Sources

### MME (perception): `vlmhall/data/mme.py`
- **Dataset:** `lmms-lab/MME`, which now redirects to `lmms-lab-encoder/MME`.
- **Revision:** `d6c9023f017b564f7b3ccccf5348166bce8fdbcd` (last modified 2023-12-23). Split `test`, 2,374 rows,
  14 subtasks (`category`).
- **Files** (sha256, bytes):
  - `data/test-00000-of-00004-a25dbe3b44c4fda6.parquet`: `1563fd59c8049dbbabe211a049c38b2e20a6d58da94a75c90cfc937d1f6c52e3`, 34,854,593
  - `data/test-00001-of-00004-7d22c7f1aba6fca4.parquet`: `3623728c0c98807cc7eef9cbd10dfa18c21654321c4b02b7b19bc8e6fc86d830`, 109,541,429
  - `data/test-00002-of-00004-594798fd3f5b029c.parquet`: `c169d85bdf84e21b005170698217e96380bef172e8bd7432fc75ddce51dcaabe`, 694,888,210
  - `data/test-00003-of-00004-53ae1794f93b1e35.parquet`: `aec84886b2bb6dd7bffc94eb3bbca9319e0671f3ee989a08e0758bc2de6c67f6`, 24,734,047
- **Licence:**
  - The `lmms-lab/MME` card states none.
  - The MME page (github.com/BradyFU/Awesome-Multimodal-Large-Language-Models, branch `Evaluation`) links its
    download to the HF dataset `darkyarding/MME`, whose card is tagged `apache-2.0`.
- **Used:** the 10 perception subtasks only. The cognition subtasks are excluded: commonsense_reasoning,
  numerical_calculation, text_translation and code_reasoning.

### HallusionBench: `vlmhall/data/hallusionbench.py`
- **Dataset:** `lmms-lab/HallusionBench`, which now redirects to `lmms-lab-encoder/HallusionBench`.
- **Revision:** `cd417161857aefb23d878d42cf1bb53aa9dd646f` (last modified 2024-03-08).
- **Splits:**
  - `image`: 951 rows
  - `non_image`: 178 rows, asked without a figure
- **Files** (sha256, bytes):
  - `data/image-00000-of-00001.parquet`: `fd46946fa6b3f15ab8c8e2e0dacf54bc801db7915f17a47cec5ca872f30de2a9`, 146,530,754
  - `data/non_image-00000-of-00001.parquet`: `a5e4a0030188432ae0766ae75161e06d74cbe05476db9b98124107e64659d114`, 22,861
- **Licence:**
  - The HF card states none.
  - The original repo, github.com/tianyi-lab/HallusionBench, has `LICENSE.md` = BSD-3-Clause (according to the
    GitHub API).

### AMBER: `vlmhall/data/amber.py`
- **Repo:** github.com/junyangwang0410/AMBER, commit `534babf6bbfcce2e735c26289dedfb21cef3c939` (branch `master`).
  The files are fetched from `https://raw.githubusercontent.com/junyangwang0410/AMBER/<commit>/<path>`.
- **Files** (sha256):
  - `data/annotations.json`: `db22a436c4836fbb295e60b4e80d519573077579fb7032f01b193c1bd022b797` (ground truth for ids 1-15220)
  - `data/query/query_generative.json`: `b7e4c36596126ee36d2c3922638b7fa98743c26efda78fea2315f4425258d087` (ids 1-1004)
  - `data/query/query_discriminative-existence.json`: `657cce3b3ccd02303998d7d27d1ce06bd210a7a55aa6c888b1b86d5a9dfd9849`
  - `data/query/query_discriminative-attribute.json`: `35c0fe71290789c5eb198e9a3f5732533bcb35f1d963b57539aab5d1b41dd827`
  - `data/query/query_discriminative-relation.json`: `36e08860653a1562acb657c250604c3d4e26f8a5f99a376fd53c67f9242be20f`
- **Licence:** the repo's licence is Apache-2.0 (GitHub API).
- **Images: manual download needed.** The repo README ("Image Download") distributes the 1,004 images
  (`AMBER_1.jpg` to `AMBER_1004.jpg`) only as a Google Drive file:
  https://drive.google.com/file/d/1MaCHgtupcZUjf007anNl4_MV0o4DjXvl/view?usp=sharing.
  - We do not automate this download.
  - A person must download the file and extract it so that `<data cache>/amber/image/AMBER_1.jpg` exists.
  - `--prefetch` reports how many images are present.
  - The manifests themselves need no images.

### COCO 2014 annotations: `vlmhall/data/coco.py`
- **URL:** http://images.cocodataset.org/annotations/annotations_trainval2014.zip
- **File:** sha256 `031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009`, 252,872,794 bytes
  (S3 Last-Modified 2018-07-10).
- **Used:**
  - `annotations/captions_val2014.json`: the list of the 40,504 val2014 images (the chair_500 population).
  - `annotations/instances_val2014.json`, in the same zip: the CHAIR ground truth, for the CHAIR scorer.
- **Licence:** COCO Terms of Use (`dataset/termsofuse.htm` in github.com/cocodataset/cocodataset.github.io):
  - The annotations belong to the COCO Consortium and are licensed CC BY 4.0.
  - The COCO Consortium does not own the image copyright. Use of the images must abide by the Flickr Terms of
    Use.

### COCO val2014 images: `vlmhall/data/coco.py`
- **URL:** `http://images.cocodataset.org/val2014/<file_name>`, fetched into `<data cache>/coco/val2014/` on first use.
- COCO publishes no per-image hash, so no hash is pinned.
- The same terms as above apply.

### VQAv2 (val): `vlmhall/data/vqav2.py`
- **Questions:** https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip
  - sha256 `e71f6c5c3e97a51d050f28243e262b28cd0c48d11a6b4632d769d30d3f93222a`, 3,494,929 bytes
  - member `v2_OpenEnded_mscoco_val2014_questions.json`
- **Annotations:** https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip
  - sha256 `0caae7c8d1dafd852727f5ac046bc1efca9b72026bd6ffa34fc489f3a7b3291e`, 10,518,930 bytes
  - member `v2_mscoco_val2014_annotations.json`
- **Size:** 214,354 questions on the 40,504 val2014 images, 10 answers each.
- **Licence:**
  - The annotations belong to the VQA Consortium and are licensed CC BY 4.0 (visualqa.org/terms.html, and the
    files' own `license` field).
  - The images are COCO images (see above).

### Other inputs to the manifests
- **CHAIR prompt:** `"Please help me describe the image in detail."` This is the PAI code, github.com/LALBJ/PAI
  `chair_eval.py` line 94 at commit `9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58`.
  - PAI itself takes the first 500 images in its loader order.
  - Our `chair_500` is a seeded random sample instead, as the task requires.
- **POPE images to exclude:** the 500 `image_id`s of `manifests/pope_full_9000.csv` (sha256
  `da531e602b296824d270d304c92bb750cbd1dd09c5e21869501c1e04ddc39c47`). All 500 are val2014 images.

## Downloads needed for the full runs (R11)

`.venv/Scripts/python scripts/build_bench_manifests.py --prefetch --out manifests` downloads everything except
the AMBER images. It leaves the frozen manifests unchanged and exits 3 while AMBER images are missing.

| what | size | where | how |
|---|---|---|---|
| MME parquet (4 files) | 864,018,279 bytes | HF hub cache | automatic (already cached on the laptop by P3-1) |
| HallusionBench parquet (2 files) | 146,553,615 bytes | HF hub cache | automatic (cached by P3-1) |
| AMBER json (5 files) | about 3.7 MB | data cache `amber/<commit>/` | automatic (cached by P3-1) |
| AMBER images (1,004) | unknown until downloaded | data cache `amber/image/` | **manual (Google Drive), needed before any AMBER run** |
| COCO annotations zip | 252,872,794 bytes | data cache `coco/` | automatic (cached by P3-1) |
| VQAv2 question + annotation zips | 14,013,859 bytes | data cache `vqav2/` | automatic (cached by P3-1) |
| COCO val2014 images for chair_500 + vqav2_1000 | 1,468 distinct images (500 + 982, 14 shared); about 160 KB each | data cache `coco/val2014/` | `--prefetch` (10 cached by the P3-1 quick check) |

The scorers' own inputs (CHAIR synonym list, AMBER scorer files, nltk and spaCy data) are listed under
"Scorers" below.

A Kaggle run (llava) needs the same files on Kaggle: the data cache directory plus the two HF datasets.

## Scorers (P3-2): `vlmhall/bench_metrics.py`

- **Retrieved:** 2026-11-13 from `raw.githubusercontent.com` at the commits below (the branch heads that day,
  according to the GitHub API). Each scorer's section in `vlmhall/bench_metrics.py` cites the functions it
  follows. `SCORER_SOURCES` lists the same sources for run metadata.
- **Checked by:** `tests/test_bench_metrics.py`. Each test uses a hand-built fixture in
  `tests/fixtures/bench_metrics/` whose answer was worked out by hand from the official code. The `notes` in
  each fixture show the arithmetic.
  - The official scripts were read, not run: this session was not allowed to execute downloaded code.

### Official code followed (sha256 of the copy that was read)
- **MME:** github.com/BradyFU/Awesome-Multimodal-Large-Language-Models, branch `Evaluation`, commit
  `dd2950902889cd614d4edf606827240166d29381`.
  - `tools/eval_tool.zip` (sha256 `b8125e2a7c3418e5761c12b3cfe4f1624b3c53ba44009e75b7d3f797d3d8acee`),
    member `eval_tool/calculation.py` (`66f154c0d3568cdd0c95b7d3e6b5a4b10cd393c71463328352c8c417c20a0607`).
  - The GitHub API reports no licence for this repo.
- **HallusionBench:** github.com/tianyi-lab/HallusionBench, commit `744007c232c292942c7f80eb61edb2465482da31`.
  - `utils.py` (`535734ad70c8ea14253131ea59e4d2df6af4fae5341f044d226a8e78eaeb9c30`)
  - `gpt4v_benchmark.py` (`9b8841b9df08f702aaeba9bfc6d85c6fb332d60e1816159f3e5de3e52ec37c42`)
  - Licence: BSD-3-Clause (see the dataset entry above).
- **AMBER:** the dataset commit `534babf6bbfcce2e735c26289dedfb21cef3c939`.
  - `inference.py` (`011de2a7d9a9c35b3f6854d3e746c46bd44521bd1e165266bd719ecd132e9e71`)
  - Licence: Apache-2.0.
- **CHAIR:** github.com/LALBJ/PAI, commit `9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58`.
  - `chair.py` (`d845d0cecefb4e8c2be65bb8e96d5e712be72a0bf35df834f74b5f16100959a0`). It is a Python 3 port of
    the Rohrbach et al. original, github.com/LisaAnne/Hallucination commit
    `6e4d33c4bedf6dfcd24c61bf527f40714717be47` `utils/chair.py`
    (`b05f701ce6ec0125dd700ffb80ed58bfcf2686df8c9bd62f70169cb928de4627`).
  - Licence: PAI is MIT (GitHub API). The GitHub API reports no licence for LisaAnne/Hallucination.
- **VQAv2:** github.com/GT-Vision-Lab/VQA, commit `a013f0043c1e2cdc995922dfe257f7149aa9af06`.
  - `PythonEvaluationTools/vqaEvaluation/vqaEval.py` (`f08edfcad5be0112500993e245c706b6cb928eadebe203f89f838e5e0d04bec8`)
  - Licence: the GitHub API reports `NOASSERTION`.

### Files the scorers read
- **`external/chair_synonyms.txt`:** the CHAIR synonym list.
  - Source: github.com/LisaAnne/Hallucination commit `6e4d33c4bedf6dfcd24c61bf527f40714717be47`,
    `data/synonyms.txt`, copied byte for byte.
  - sha256 `b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2`, 3,577 bytes, 80 lines (one per
    COCO category). The scorer checks this sha256 (`CHAIR_SYNONYMS_SHA256`).
  - It is identical to the `synonyms_txt` string in PAI `chair.py` (and in github.com/shikiw/OPERA `chair.py`
    at commit `e1bb7632508bdfaa5cdaf5b69b64419688107da8`), apart from that string's leading newline.
  - Licence: none stated (see above).
- **AMBER scorer files**, at the AMBER commit, fetched into `<data cache>/amber/<commit>/data/` on first use by
  `load_amber_scorer_data` (not committed). sha256 pinned in `AMBER_SCORER_FILES`:
  - `data/relation.json`: `c4c1491e9bbc3209abc1888c12a1bf8413bdbab8a0d8be04b990a2e7680cf23e`, 12,699 bytes
  - `data/safe_words.txt`: `f92cf1123f4578a2630832fac3e6ac4de36212ea55859d3bed4fd233723f4043`, 57 bytes
  - The AMBER ground truth is `data/annotations.json`, the file the loader already pins.
- **CHAIR ground truth:** `instances_val2014.json` and `captions_val2014.json` from the pinned COCO 2014 zip
  (see "COCO 2014 annotations" above).
  - PAI's `chair.py` reads `instances_{train,val}2017.json` and `captions_{train,val}2014.json`. Every
    `chair_500` image is a val2014 image, and image ids do not repeat between train and val, so the train
    files add nothing for these images.
  - COCO 2017 re-splits the 2014 images. Nobody has checked whether the instance annotations of these images
    are identical in the 2014 and 2017 files.

### NLP tools (pinned in `requirements.txt`)
- **nltk 3.10.4**, for AMBER noun extraction and CHAIR lemmatization.
  - Its data lives in `.venv/nltk_data`, which nltk finds through `sys.prefix`: 33,222,938 bytes.
  - Resources: `punkt_tab`, `averaged_perceptron_tagger_eng` and `wordnet`. These are the names that nltk 3.9
    and later use for the `punkt` and `averaged_perceptron_tagger` data that the official scripts' calls
    (`word_tokenize`, `pos_tag`, `WordNetLemmatizer`) load.
  - The data is not pip-installable. Install it with:
    `.venv/Scripts/python -c "import nltk; [nltk.download(r, download_dir='.venv/nltk_data') for r in ('punkt_tab', 'averaged_perceptron_tagger_eng', 'wordnet')]"`
- **spaCy 3.8.18 + `en_core_web_lg` 3.8.0**, for the AMBER word similarity.
  - Installed by `.venv/Scripts/python -m spacy download en_core_web_lg` (wheel sha256
    `293e9547a655b25499198ab15a525b05b9407a75f10255e405e8c3854329ab63`).
  - 445,143,554 bytes installed.
  - The AMBER similarity values depend on this model version.

### Differences from the official scripts
With the defaults and yes/no labels as input, these differences leave the MME, HallusionBench, CHAIR and
VQAv2 scores unchanged. For AMBER:
- The unrounded F1 can differ from the printed one by about 0.1 point, because the official F1 is computed
  from rounded P and R.
- The 0.001 start values change a ratio by about 0.001 / count.

The differences in detail:
- **AMBER:**
  - The official script starts every count at 0.001 (`data/metrics.txt`). Here undefined ratios are NaN and
    F1 is 0 when P = R = 0.
  - The official F1 uses P and R already rounded to 0.1 points, plus 1e-4 in the denominator (1e-3 for
    existence). Here F1 is unrounded.
  - The official script compares the response with "Yes" and "No" exactly. Here `pred` is a yes/no label in
    any case.
  - spaCy similarities are cached per word pair. `nlp(word)` is deterministic, so the results are the same.
- **HallusionBench:** the official correctness comes from a GPT judge (1 right, 0 wrong, 2 uncertain).
  - Here correct = (pred == answer). A yes/no answer is never "uncertain", so `assign_correctness`'s special
    case (uncertain counts as right on VS questions without a figure) never applies.
- **CHAIR:** follows PAI's WordNet lemmatization, not the original's `pattern.en` singularize (as do PAI and
  OPERA). An image missing from the ground truth raises instead of counting as having no objects.
- **VQAv2:** follows `vqaEval.py`, which normalizes the answers only when the 10 human answers differ.
  - With unanimous human answers, a prediction is only stripped, so "Yes" scores 0 against ten "yes".
  - `normalize_unanimous=True` normalizes in that case too. That is the processing visualqa.org/evaluation.html
    describes for every answer.
  - The scorer's default is the official behaviour. The run script decides which to use.
- **MME:** no differences.
