# external/: published POPE reference numbers

`published_pope.csv` lists published POPE (COCO) numbers for the three project checkpoints. It is the reference set for requirement **H9**: "POPE accuracy and F1 for each model within 3 points of published or lmms-eval numbers under a matched protocol, or the gap explained" (docs/SPEC.md).

## Status of these numbers

- These are **external values copied from papers, model cards, GitHub docs and leaderboards**. They are not results of this project, so integrity rule **I1** ("numbers in reports come only from files in `results/`") does not cover them as "our numbers".
- Every value still needs its citation. Each `found` row has the source URL and the exact location (table, row, column). If a report quotes one of these values, cite that row's source. Do not quote it as a project result.
- Values are copied exactly as printed (for example `85.9`, `85.90` and `85.87` are kept as they appear). Nothing was computed, rounded or derived. All values are percentages (`scale = percent`).
- Do not edit the values by hand. If a source changes, add a new row with a new `retrieved_utc`.

## How the file was collected

- **When:** 2026-10-18, 01:14 to 01:22 UTC (2026-10-17 evening, local time). Each row has its own `retrieved_utc`.
- **How:** sources were downloaded with `curl` (arXiv HTML and PDF, raw GitHub files, Hugging Face model cards and API, the OpenCompass leaderboard JSON, and the lmms-eval Google Sheet as CSV export), and the tables were parsed. A throwaway script (kept in the session scratchpad, not in the repo) then re-read every `found` value from the downloaded copy and checked it against the CSV: 23 of 23 matched. The one image-only source, the InternVL3-2B model-card table (`comprehensive.png`), was checked by eye.
- **Protocol details** in `protocol_notes` come from the source text and from the evaluation code the source names: the LLaVA repo eval scripts, the lmms-eval POPE task at its 2024 commits, and VLMEvalKit `main` as of the retrieval date. The VLMEvalKit code version behind each leaderboard entry is not published, so treat those code details as indicative.
- **Columns:** `model, checkpoint, split, metric, value, scale, source_type, source_title, url, location, protocol_notes, eval_tool, retrieved_utc, status`. `checkpoint` is the checkpoint the *source* evaluated. For `not found` rows it is our checkpoint. `split = average` covers any number that combines the three splits; `protocol_notes` says which kind of combination.
- **Rows:** 43 in total. 23 are `found` (qwen 4, internvl 7, llava 12) and 20 are `not found` (qwen 10, internvl 7, llava 3).

## Per-model summary

### qwen: Qwen/Qwen2.5-VL-3B-Instruct
- **Found:** only the OpenCompass Open VLM Leaderboard (VLMEvalKit) entry. It gives one value pooled over all three splits:
  - Overall F1 85.9
  - acc 87.2
  - precision 95.5
  - recall 78.0
- **Not found:**
  - No POPE number in the Qwen2.5-VL tech report, the HF model card, the Qwen2.5-VL blog or the QwenLM GitHub README.
  - The InternVL3 and InternVL3.5 reports list Qwen2.5-VL-3B as a baseline but print "–" for POPE.
  - No lmms-eval number.
  - **No per-split value anywhere.**
  - Raw VLMEvalKit predictions exist on Hugging Face (`VLMEval/OpenVLMRecords`, `mmeval/Qwen2.5-VL-3B-Instruct/Qwen2.5-VL-3B-Instruct_POPE.xlsx`). Scoring them per split would be our own computation, not a published number.

### internvl: OpenGVLab/InternVL3-2B (HF-native: InternVL3-2B-hf)
- **Found:**
  - "POPE (avg)" **89.6** appears in three places:
    - InternVL3 report, Table 5
    - InternVL3-2B model card (the same table as an image; also on the InternVL3 blog)
    - InternVL3.5 report, Table 6, which re-cites the InternVL3 report
  - The InternVL2.5 report defines this column as "the average F1 score across three categories: random, popular, and adversarial".
  - OpenCompass leaderboard (VLMEvalKit), pooled over all three splits:
    - Overall F1 90.1
    - acc 90.3
    - precision 91.9
    - recall 88.3
  - **The two sources differ:** 89.6 (report) vs 90.1 (leaderboard). Both are kept as separate rows.
- **Not found:**
  - No per-split values in any source.
  - No lmms-eval number.
  - The InternVL docs give per-split POPE only for InternVL2 models.
  - The InternVL3-2B-hf card has no POPE number.
  - InternVL3 is not in the VLMEvalKit prediction dump.

### llava: LLaVA-1.5-7B (sources evaluated liuhaotian/llava-v1.5-7b; we run llava-hf/llava-1.5-7b-hf)
- **Found:**
  - **Per-split F1** from the LLaVA-1.5 paper (arXiv v2, Table 4):
    - random 87.3
    - popular 86.1 (the paper calls this split "common")
    - adversarial 84.2
  - A single combined value **85.9**, stated without definition, in the LLaVA-1.5 paper v1 (Table 2) and in LLaVA `docs/MODEL_ZOO.md`.
  - lmms-eval, F1 on all 9,000 test questions:
    - 85.9 in the lmms-eval Google Sheet, column "1.5-7B (lmms-eval)". The same sheet restates the reported value as 85.90.
    - 85.87 in the LMMs-Eval paper, Table 27.
  - OpenCompass leaderboard (VLMEvalKit), pooled:
    - Overall F1 86.1
    - acc 87.0
    - precision 92.1
    - recall 80.9
- **Not found:**
  - Per-split accuracy, precision, recall and yes-ratio. The paper gives per-split F1 only.
  - The POPE paper (arXiv 2305.10355) predates LLaVA-1.5. It evaluates the original LLaVA, so it has no number for our checkpoint.
  - Third-party hallucination papers (VCD, OPERA, ...) do report LLaVA-1.5 per-split numbers, but under their own decoding setups. They were deliberately not recorded.

## Protocol differences that matter for H9

Our protocol, for reference:
- zero-shot
- prompt `"<question>\nAnswer the question using a single word."`
- answer taken from the yes/no logits at the first answer position (logsumexp over Yes/yes/␣Yes vs No/no/␣No)
- letterboxed square canvas: 448×448 for qwen and internvl, 336×336 for llava
- 500 balanced questions per split, seed 0

1. **Only LLaVA has published per-split numbers, and only for F1.** For qwen and internvl, every published value combines the three splits. Matching them needs the same combination computed by our own pipeline from our results:
   - **InternVL3 "POPE (avg)"** is the mean of the per-split F1 scores (per the InternVL2.5 definition).
   - **lmms-eval** pools all 9,000 questions into one confusion matrix.
   - **VLMEvalKit / OpenCompass "Overall"**: the leaderboard text says "average F1 across the three types", but the current `POPE_rating` code pools about 9k questions into one F1. Accuracy, precision and recall are pooled too. Pooled F1 and mean-of-split F1 are close but not identical.
   - **LLaVA's 85.9** is undefined in its sources. It sits next to the per-split F1, so it is presumably a three-split average, but no source says so.
2. **Answer extraction.** We read logits, so every question gets a yes/no decision. The published numbers parse generated text instead, and each tool parses differently:
   - **LLaVA `eval_pope.py`:** looks at the first sentence. Anything without "No", "not" or "no" counts as **yes**.
   - **lmms-eval:** exact match on the lower-cased, stripped output. Outputs such as "Yes." count as wrong.
   - **VLMEvalKit:** yes/no word matching, plus an optional LLM judge for unclear outputs.
   - Comparing our logit decision with a greedy first-token decision is close but not identical. Expect small shifts. Yes-ratio and recall are the most sensitive.
3. **Prompt.**
   - LLaVA official and lmms-eval use `"\nAnswer the question using a single word or phrase."`; ours drops "or phrase".
   - VLMEvalKit sends the **raw question with no format suffix** to all three models. For Qwen2.5-VL-3B its config sets `use_custom_prompt=False`, and InternVL3 gets no suffix for POPE. LLaVA also gets its system prompt.
4. **Image preprocessing. This is the largest mismatch for qwen and internvl.**
   - **InternVL3 (VLMEvalKit):** dynamic tiling with up to 6 tiles of 448×448 plus a thumbnail. We use one 448×448 letterboxed canvas, so far fewer visual tokens.
   - **Qwen2.5-VL (VLMEvalKit):** native dynamic resolution with `min_pixels=1280*28*28` and `max_pixels=16384*28*28`. That pixel floor is far above our fixed 448×448 canvas, so COCO-sized images get many more visual tokens there than in our setup.
   - **LLaVA-1.5 (official and VLMEvalKit):** pads to a square (`image_aspect_ratio: "pad"`, padded with the CLIP mean colour) at 336. That is close to our 336 letterbox; check that our letterbox fill colour matches. The llava-hf processor would instead resize the shortest edge to 336 and centre-crop, but our letterbox bypasses that.
   - **Conclusion:** a gap for qwen or internvl larger than 3 points could come from resolution alone. Note it in the results registry as a protocol difference rather than a bug.
5. **Question set and sample size.**
   - The official LLaVA eval uses the POPE GitHub files at commit `e3e39262`: random 2,910, popular 3,000, adversarial 3,000 lines. The InternVL2 docs also print 2,910 random samples.
   - VLMEvalKit says it uses "approximately 8910 cases".
   - lmms-eval and our data source (`lmms-lab/POPE`, which now redirects to `lmms-lab-encoder/POPE`) have 9,000 questions, 3,000 per split.
   - We use a balanced 500-question sample per split. Its sampling error is not negligible relative to a 3-point tolerance, so report our confidence intervals alongside any gap.
6. **Checkpoint and code path.**
   - All LLaVA numbers are for `liuhaotian/llava-v1.5-7b` in the original LLaVA codebase (conv-mode `vicuna_v1`). We run the HF conversion `llava-hf/llava-1.5-7b-hf`.
   - InternVL3-2B and InternVL3-2B-hf share weights, but the code paths differ.
7. **Decoding.** All sources use greedy or near-greedy decoding:
   - LLaVA: temperature 0
   - lmms-eval: temperature 0, no sampling, 1 beam
   - VLMEvalKit for Qwen: `do_sample=True` with `top_k=1`, which is effectively greedy
   - This is compatible with our deterministic logit rule.
8. **lmms-eval "yes_ratio" caveat.** In lmms-eval, `pope_aggregate_yes_ratio` counts *ground-truth* "yes" labels, not predictions (its published value for another LLaVA model is 0.5). Do not compare it with our predicted yes-ratio. LLaVA's `eval_pope.py` yes-ratio does count predictions.

## Best comparison targets for H9 (suggestion)

- **llava:** compare our per-split F1 with the paper's 87.3 / 86.1 / 84.2 (official protocol, closest match). Compare our pooled F1 with lmms-eval 85.9 / 85.87. Accuracy can only be checked against the pooled OpenCompass value of 87.0.
- **internvl:** compare our mean-of-split F1 with 89.6, and our pooled F1 and accuracy with OpenCompass 90.1 / 90.3. Mention the tiling difference.
- **qwen:** only OpenCompass is available (pooled F1 85.9, accuracy 87.2). Mention the resolution and prompt differences. Note that no official per-split numbers exist.

# external/pope_coco_ground_truth_segmentation.json: full COCO object lists for the POPE images

- **What:** one JSON object per line (`image_id`, `image`, `objects`), giving every COCO object category present in each POPE image. Used only by `scripts/check_random_image_swaps.py` to flag random_image swaps whose image contains the queried object.
- **Source:** the POPE authors' repo, github.com/RUCAIBox/POPE, file `segmentation/coco_ground_truth_segmentation.json`, copied unchanged.
- **sha256:** `724dfb21a68e29c2c753a66b29f972950f4283aedcc10bbc1d93221df9f2ed34`
- **Check:** for every own image in our three RQ1 runs, this list agrees with the POPE yes/no label (agreement 1.0, recorded in each `rq1_random_image_clean_<m>.meta.json`).

# VCD and PAI: published POPE settings (task P3-4; SPEC R4.1, R4.2)

These are the settings `vlmhall/decoding/vcd.py` and `vlmhall/decoding/pai.py` use as defaults for `scripts/run_pope.py --method vcd | pai`. They were read from the official code. The values are not results. The same citations are in each module's `SOURCES` dict and in every run's `rows.meta.json` (`method_params`).

- **When / how:** 2026-11-13. The raw files were downloaded at the pinned commits (the `master` HEAD of each repo on that date) and read by hand. Line numbers refer to those commits.
- **VCD:** https://github.com/DAMO-NLP-SG/VCD, commit `d6568ff81b8fd306a49e630df44f2db5c2300191`.
- **PAI:** https://github.com/LALBJ/PAI, commit `9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58`.

## VCD (LLaVA-1.5 POPE script)

| setting | value | source (file:line) |
|---|---|---|
| alpha (`cd_alpha`) | 1 | `experiments/cd_scripts/llava1.5_pope.bash:5`, passed at :20 |
| beta (`cd_beta`) | 0.2 | `experiments/cd_scripts/llava1.5_pope.bash:6`, passed at :21. The eval script's own argparse default is 0.1 (`experiments/eval/object_hallucination_vqa_llava.py:118`). We use the bash value. |
| noise step | 500 (of 1000) | `experiments/cd_scripts/llava1.5_pope.bash:7`, passed at :22 |
| VCD on | `--use_cd` | `experiments/cd_scripts/llava1.5_pope.bash:19` |
| decoding | sampling: `do_sample=True`, temperature 1.0, top_p 1, top_k None, `max_new_tokens=1024` | `experiments/eval/object_hallucination_vqa_llava.py:75-79`; defaults at :111-113 (the bash script passes none of them) |
| seed | 55, one global `set_seed` | `llava1.5_pope.bash:1`; `object_hallucination_vqa_llava.py:121` |
| noise schedule | betas = sigmoid(linspace(-6, 6, 1000)) * (0.5e-2 - 1e-5) + 1e-5; x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps | `vcd_utils/vcd_add_noise.py:4-22` |
| noise input | the processor's normalized `pixel_values` | `object_hallucination_vqa_llava.py:57-60` |
| plausibility cutoff | log(beta) + max logit of the image stream ("version 2") | `vcd_utils/vcd_sample.py:150` |
| contrast | (1 + alpha) * logits - alpha * logits_cd, then -inf below the cutoff | `vcd_utils/vcd_sample.py:152-153` |
| token choice | logits processors / warpers, then softmax + multinomial | `vcd_utils/vcd_sample.py:156-161` |
| prompt | question + " Please answer this question with one word.", conv `llava_v1` | `object_hallucination_vqa_llava.py:50, 108` |
| image | `image_processor.preprocess`: CLIP shortest-edge resize + centre crop (no pad) | `object_hallucination_vqa_llava.py:57` |
| answer parser | gt yes: "yes" substring -> TP, else FN; gt no: "no" substring -> TN, else FP | `experiments/eval/eval_pope.py:31-53` |

With these settings the processor and warper lists are empty: temperature 1, top_p 1 and top_k None add no warper. The LLaVA-1.5 checkpoint's `generation_config.json` (`liuhaotian/llava-v1.5-7b`, HF revision `4481d270cc22fd5c4d1bb5df129622006ccd9234`) sets only bos/eos/pad/max_length.

## PAI (POPE command in the README)

| setting | value | source (file:line) |
|---|---|---|
| command | `pope_eval.py --pope-type random --use-attn --alpha 0.2 --use-cfg --gamma 1.1 --start-layer 2 --end-layer 32` | `README.md:65` |
| alpha | 0.2 | `README.md:65`; argparse default 0.2 at `pope_eval.py:50` |
| gamma (CFG) | 1.1 | `README.md:65`; the argparse default is 2 (`pope_eval.py:53`) |
| layers | `range(2, 32)`, 0-based (LLaVA-1.5 has 32) | `README.md:65`; defaults at `pope_eval.py:54-55`; loop at `attention.py:122` |
| decoding | greedy (`--sample` off, beam 1), `max_new_tokens` 512 | `pope_eval.py:47-48, 56, 134-143` |
| boost | on the newest query row, image-key scores after the mask: w -> \|w\| * alpha + w, all heads, then a float32 softmax | `attention.py:57-75, 90-94, 97-99` |
| CFG | c = log_softmax(cond), u = log_softmax(text-only), gamma * (c - u) + u, -inf where c < log(0.1) + max c (0.1 is hard-coded) | `CFG.py:29, 51, 53-57` |
| text-only stream | bos + the prompt without the image, own KV cache, never boosted | `model_loader.py:253-294`; `CFG.py:32-49` |
| prompt | SYSTEM_MESSAGE + "USER: \<image\> \<question\> ASSISTANT:" (no answer-format instruction) | `constants.py:14, 27`; `pope_eval.py:94-96` |
| questions | `pope_coco/chat` files, 6 questions per image, each asked single-round | `pope_eval.py:65-70, 104-112`; `eval_data_loader.py:70-108` |
| image | CLIP image processor: shortest-edge resize + centre crop | `pope_eval.py:69`; `model_loader.py:88` |
| answer parser | drop "." and ","; split on spaces; No / not / no / NO or a word ending in "n't" -> no, else yes | `pope_ans.py:11-24` |
| seed | 927 (irrelevant for greedy decoding) | `pope_eval.py:18-27` |

**The first answer token is not boosted in the official code when CFG is on.**

- `pope_eval.py:113-122` calls `llama_modify(..., use_cfg=True, ...)`, which stores `use_cfg=True` on the boosted layers (`attention.py:125`).
- The boost runs only if `use_attn and not use_cfg` (`attention.py:90`).
- `CFGLogits` sets `use_cfg=False` only after its first text-only forward (`CFG.py:48-49`). HF `generate` calls the logits processor after each step's conditional forward.
- So with the published flags, the first generated token comes from CFG over **unboosted** conditional logits. The boost starts at the second token.
- `--pai-first-token official` (default) reproduces this. `--pai-first-token always` boosts every step.

## What differs from the published protocols, and what is not published

- **Prompt.** We keep ours: "\<question\>\nAnswer the question using a single word." in each model's own chat template.
- **Image.** We keep the letterbox canvas (llava: 336 px with LLaVA's pad fill). Both official POPE scripts centre-crop instead.
- **Checkpoint.** We run `llava-hf/llava-1.5-7b-hf` in transformers 5.x, not `liuhaotian/llava-v1.5-7b` in the LLaVA code.
- **Decoding.** Ours is cache-free: each step re-runs the prompt plus the tokens so far. The official code keeps a KV cache per stream. For PAI, every position from the first boosted step on is boosted, which equals the cached computation (`tests/test_decoding.py::test_cache_free_rows_match_cached_decoding`).
- **VCD noise.** Drawn per question from a seeded `torch.Generator`, not from the global RNG after `set_seed(55)`. For Qwen2.5-VL's flattened patches, one noise draw per pixel is shared by both temporal copies.
- **Scoring.** Both methods are also read from yes/no at the first answer position. VCD adds the sampled answer with VCD's parser (`vcd_sample` rows). PAI decodes greedily, so its first token is its answer token.
- **Not published for qwen (Qwen2.5-VL-3B).**
  - VCD: the LLaVA-1.5 POPE values are used. The repo's Qwen-VL script is for Qwen-VL v1 (defaults alpha 1, beta 0.1, noise 500, `max_new_tokens=20`).
  - PAI: `--pai-end-layer` defaults to the model's layer count, so layers 2..35 of 36. For llava this is 32, the published value.
