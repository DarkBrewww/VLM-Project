# H9: our POPE accuracy and F1 vs published numbers

Written by `scripts/baseline_table.py` at 2026-10-19T17:54:42+00:00 (UTC). Command: `scripts/baseline_table.py --out results/baselines/`.
Published values: `external/published_pope.csv` (sha256 af94f539ec36). They are external numbers copied from their sources, not project results; cite the source row (S<n> below) when quoting one.
Protocol differences: `external/README.md`.

**Formatting.** Our values are percent (analyze_rq1 fraction x 100). In this file they are formatted to 1 decimal (round half to even) for display only. `pope_vs_published.csv` holds the unrounded values, and the gap and both flags are computed from those. Published values are shown as printed in their sources. Gap = ours - published, in percentage points.

**Definitions** (the CSV states the full definition on every row):
- `per_split`: our value for the split vs the published value for the same split
- `mean_of_splits`: mean of our 3 per-split values (adversarial, popular, random), computed by this script
- `pooled`: analyze_rq1 'pooled' row: one confusion matrix over all questions of the 3 splits
- `unmatched`: published row not classified by this script; not compared

**Status:**
- `ok`: compared on complete analyze_rq1 output
- `partial`: compared, but the analyze_rq1 output is partial or was made with --limit (not reportable)
- `pending`: no analyze_rq1 output yet
- `incomplete`: analyze_rq1 output lacks the split or value this definition needs
- `unmatched`: no matched definition for the published row

**Counts.** 19 rows; 19 compared (19 ok, 0 partial); |gap| <= 3: 10; |gap| > 3: 9; pending: 0; incomplete: 0; unmatched: 0.

## qwen (ours: Qwen/Qwen2.5-VL-3B-Instruct)

### pope_analysis_1500: ok

| # | metric | split | definition | ours, % [95% CI] | n | published [source] | gap, pts | abs gap <= 3 | published in our CI | protocol |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | f1 | average | pooled | 82.8 [78.7, 86.3] | 1500 | 85.9 [S1] | -3.1 | False | True | P1 |
| 2 | accuracy | average | pooled | 84.9 [81.9, 87.6] | 1500 | 87.2 [S2] | -2.3 | True | True | P1 |

Gaps over 3 points (explain each in the results registry, docs/pipeline/RESULTS.md):
- row 1 (f1, average, pooled): gap -3.1 pts; protocol differences P1 apply.

Protocol differences:
- P1 (VLMEvalKit / OpenCompass): image (largest mismatch): theirs native dynamic resolution, min_pixels=1280*28*28, max_pixels=16384*28*28 (many more visual tokens); ours one 448x448 letterbox canvas; prompt: theirs is the raw question with no format suffix; ours appends '\nAnswer the question using a single word.'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = yes/no word matching on the generated text, optional LLM judge; questions: theirs about 8,910; ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: same id (Qwen/Qwen2.5-VL-3B-Instruct) (external/README.md, 'Protocol differences that matter for H9', items 2-6)

Sources (external/published_pope.csv data row):
- S1: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "Qwen2.5-VL-3B", column "Overall" (JSON: results["Qwen2.5-VL-3B"]["POPE"]["Overall"]); http://opencompass.openxlab.space/assets/OpenVLM.json
- S2: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "Qwen2.5-VL-3B", column "acc" (JSON: results["Qwen2.5-VL-3B"]["POPE"]["acc"]); http://opencompass.openxlab.space/assets/OpenVLM.json

### pope_full_9000: ok

| # | metric | split | definition | ours, % [95% CI] | n | published [source] | gap, pts | abs gap <= 3 | published in our CI | protocol |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | f1 | average | pooled | 86.0 [84.8, 87.3] | 9000 | 85.9 [S1] | +0.1 | True | True | P1 |
| 2 | accuracy | average | pooled | 87.2 [86.2, 88.3] | 9000 | 87.2 [S2] | 0.0 | True | True | P1 |

Protocol differences:
- P1 (VLMEvalKit / OpenCompass): image (largest mismatch): theirs native dynamic resolution, min_pixels=1280*28*28, max_pixels=16384*28*28 (many more visual tokens); ours one 448x448 letterbox canvas; prompt: theirs is the raw question with no format suffix; ours appends '\nAnswer the question using a single word.'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = yes/no word matching on the generated text, optional LLM judge; questions: theirs about 8,910; ours pope_full_9000: adversarial 3000, popular 3000, random 3000, pooled 9000; checkpoint: same id (Qwen/Qwen2.5-VL-3B-Instruct) (external/README.md, 'Protocol differences that matter for H9', items 2-6)

Sources (external/published_pope.csv data row):
- S1: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "Qwen2.5-VL-3B", column "Overall" (JSON: results["Qwen2.5-VL-3B"]["POPE"]["Overall"]); http://opencompass.openxlab.space/assets/OpenVLM.json
- S2: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "Qwen2.5-VL-3B", column "acc" (JSON: results["Qwen2.5-VL-3B"]["POPE"]["acc"]); http://opencompass.openxlab.space/assets/OpenVLM.json

## internvl (ours: OpenGVLab/InternVL3-2B-hf)

### pope_analysis_1500: ok

| # | metric | split | definition | ours, % [95% CI] | n | published [source] | gap, pts | abs gap <= 3 | published in our CI | protocol |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | f1 | average | mean_of_splits | 87.1 [84.0, 90.0] | 1500 | 89.6 [S15] | -2.5 | True | True | P1 |
| 2 | f1 | average | mean_of_splits | 87.1 [84.0, 90.0] | 1500 | 89.6 [S16] | -2.5 | True | True | P1 |
| 3 | f1 | average | mean_of_splits | 87.1 [84.0, 90.0] | 1500 | 89.6 [S17] | -2.5 | True | True | P1 |
| 4 | f1 | average | pooled | 87.1 [84.0, 90.0] | 1500 | 90.1 [S18] | -3.0 | True | False | P2 |
| 5 | accuracy | average | pooled | 87.9 [85.3, 90.2] | 1500 | 90.3 [S19] | -2.4 | True | False | P2 |

Protocol differences:
- P1 (InternVL3 report): image (largest mismatch): theirs (VLMEvalKit setup) dynamic tiling, up to 6 448x448 tiles plus a thumbnail; ours one 448x448 letterbox canvas (far fewer visual tokens); prompt: not stated in the report (VLMEvalKit gives InternVL3 no POPE suffix); ours appends '\nAnswer the question using a single word.'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = generated text (the report names VLMEvalKit for most benchmarks, not for POPE specifically); questions: theirs not stated (the InternVL2 docs print 2,910 random samples); ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: theirs OpenGVLab/InternVL3-2B, ours OpenGVLab/InternVL3-2B-hf (same weights, different code path) (external/README.md, 'Protocol differences that matter for H9', items 2-6)
- P2 (VLMEvalKit / OpenCompass): image (largest mismatch): theirs dynamic tiling, up to 6 448x448 tiles plus a thumbnail; ours one 448x448 letterbox canvas (far fewer visual tokens); prompt: theirs is the raw question with no format suffix; ours appends '\nAnswer the question using a single word.'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = yes/no word matching on the generated text, optional LLM judge; questions: theirs about 8,910; ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: theirs OpenGVLab/InternVL3-2B, ours OpenGVLab/InternVL3-2B-hf (same weights, different code path) (external/README.md, 'Protocol differences that matter for H9', items 2-6)

Sources (external/published_pope.csv data row):
- S15: InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models (Zhu et al., arXiv 2504.10479v3); Table 5 ("Comparison of comprehensive multimodal understanding and hallucination performance"), Sec. 3.7, row "InternVL3-2B", column "POPE (avg)"; https://arxiv.org/html/2504.10479v3
- S16: OpenGVLab/InternVL3-2B Hugging Face model card; Section "Comprehensive Multimodal & Hallucination Evaluation", table image https://huggingface.co/datasets/Weiyun1025/InternVL-Performance/resolve/main/internvl3/comprehensive.png, row "InternVL3-2B", column "POPE (avg)"; https://huggingface.co/OpenGVLab/InternVL3-2B
- S17: InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency (arXiv 2508.18265v2); Table 6 (comprehensive multimodal understanding and hallucination), row "InternVL3-2B [187]", column "POPE (avg)"; https://arxiv.org/html/2508.18265v2
- S18: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "InternVL3-2B", column "Overall" (JSON: results["InternVL3-2B"]["POPE"]["Overall"]); http://opencompass.openxlab.space/assets/OpenVLM.json
- S19: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "InternVL3-2B", column "acc" (JSON: results["InternVL3-2B"]["POPE"]["acc"]); http://opencompass.openxlab.space/assets/OpenVLM.json

## llava (ours: llava-hf/llava-1.5-7b-hf)

### pope_analysis_1500: ok

| # | metric | split | definition | ours, % [95% CI] | n | published [source] | gap, pts | abs gap <= 3 | published in our CI | protocol |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | f1 | random | per_split | 83.4 [79.6, 86.9] | 500 | 87.3 [S29] | -3.9 | False | False | P1 |
| 2 | f1 | popular | per_split | 82.9 [78.8, 86.5] | 500 | 86.1 [S30] | -3.2 | False | True | P1 |
| 3 | f1 | adversarial | per_split | 81.4 [77.3, 85.3] | 500 | 84.2 [S31] | -2.8 | True | True | P1 |
| 4 | f1 | average | mean_of_splits | 82.6 [78.9, 85.9] | 1500 | 85.9 [S32] | -3.3 | False | True | P1 |
| 5 | f1 | average | mean_of_splits | 82.6 [78.9, 85.9] | 1500 | 85.9 [S33] | -3.3 | False | True | P1 |
| 6 | f1 | average | pooled | 82.5 [78.8, 85.9] | 1500 | 85.9 [S34] | -3.4 | False | True | P2 |
| 7 | f1 | average | mean_of_splits | 82.6 [78.9, 85.9] | 1500 | 85.90 [S35] | -3.3 | False | True | P1 |
| 8 | f1 | average | pooled | 82.5 [78.8, 85.9] | 1500 | 85.87 [S36] | -3.3 | False | True | P2 |
| 9 | f1 | average | pooled | 82.5 [78.8, 85.9] | 1500 | 86.1 [S37] | -3.6 | False | False | P3 |
| 10 | accuracy | average | pooled | 84.3 [81.4, 87.1] | 1500 | 87.0 [S38] | -2.7 | True | True | P3 |

Gaps over 3 points (explain each in the results registry, docs/pipeline/RESULTS.md):
- row 1 (f1, random, per_split): gap -3.9 pts; protocol differences P1 apply.
- row 2 (f1, popular, per_split): gap -3.2 pts; protocol differences P1 apply.
- row 4 (f1, average, mean_of_splits): gap -3.3 pts; protocol differences P1 apply.
- row 5 (f1, average, mean_of_splits): gap -3.3 pts; protocol differences P1 apply.
- row 6 (f1, average, pooled): gap -3.4 pts; protocol differences P2 apply.
- row 7 (f1, average, mean_of_splits): gap -3.3 pts; protocol differences P1 apply.
- row 8 (f1, average, pooled): gap -3.3 pts; protocol differences P2 apply.
- row 9 (f1, average, pooled): gap -3.6 pts; protocol differences P3 apply.

Protocol differences:
- P1 (LLaVA official eval): image: theirs pad to a 336 square with the CLIP mean colour; ours a 336x336 letterbox (close; check the fill colour); prompt: theirs ends '\nAnswer the question using a single word or phrase.'; ours drops 'or phrase'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = LLaVA eval_pope.py on the generated text (first sentence; no 'No'/'not'/'no' counts as yes); questions: theirs the POPE GitHub files at e3e39262 (random 2,910, popular 3,000, adversarial 3,000); ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: theirs liuhaotian/llava-v1.5-7b, ours llava-hf/llava-1.5-7b-hf (theirs in the original LLaVA code, conv-mode vicuna_v1; ours the HF conversion) (external/README.md, 'Protocol differences that matter for H9', items 2-6)
- P2 (lmms-eval): image: lmms-eval preprocessing not documented in external/README.md; ours a 336x336 letterbox; prompt: theirs ends '\nAnswer the question using a single word or phrase.'; ours drops 'or phrase'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = exact match on the lower-cased, stripped generated text ('Yes.' counts as wrong); questions: theirs 9,000 (3,000 per split, lmms-lab/POPE); ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: theirs liuhaotian/llava-v1.5-7b, ours llava-hf/llava-1.5-7b-hf (theirs in the original LLaVA code, conv-mode vicuna_v1; ours the HF conversion) (external/README.md, 'Protocol differences that matter for H9', items 2-6)
- P3 (VLMEvalKit / OpenCompass): image: theirs pad to a 336 square with the CLIP mean colour; ours a 336x336 letterbox (close; check the fill colour); prompt: theirs is the raw question with no format suffix plus the LLaVA system prompt; ours appends '\nAnswer the question using a single word.'; answer: ours = yes/no logits at the first answer position (logsumexp over Yes/yes/ Yes vs No/no/ No); theirs = yes/no word matching on the generated text, optional LLM judge; questions: theirs about 8,910; ours pope_analysis_1500: adversarial 500, popular 500, random 500, pooled 1500; checkpoint: theirs liuhaotian/llava-v1.5-7b, ours llava-hf/llava-1.5-7b-hf (theirs in the original LLaVA code, conv-mode vicuna_v1; ours the HF conversion) (external/README.md, 'Protocol differences that matter for H9', items 2-6)

Sources (external/published_pope.csv data row):
- S29: Improved Baselines with Visual Instruction Tuning (Liu et al., LLaVA-1.5; arXiv 2310.03744v2, CVPR 2024); Table 4 ("Comparison with SoTA methods on benchmarks for instruction-following LMMs"), row "LLaVA-1.5-7B", column "POPE [34]" sub-column "rand"; https://arxiv.org/html/2310.03744v2
- S30: Improved Baselines with Visual Instruction Tuning (Liu et al., LLaVA-1.5; arXiv 2310.03744v2, CVPR 2024); Table 4 ("Comparison with SoTA methods on benchmarks for instruction-following LMMs"), row "LLaVA-1.5-7B", column "POPE [34]" sub-column "pop"; https://arxiv.org/html/2310.03744v2
- S31: Improved Baselines with Visual Instruction Tuning (Liu et al., LLaVA-1.5; arXiv 2310.03744v2, CVPR 2024); Table 4 ("Comparison with SoTA methods on benchmarks for instruction-following LMMs"), row "LLaVA-1.5-7B", column "POPE [34]" sub-column "adv"; https://arxiv.org/html/2310.03744v2
- S32: Improved Baselines with Visual Instruction Tuning (Liu et al., LLaVA-1.5; arXiv 2310.03744v1, Oct 2023); Table 2 ("Comparison with SoTA methods on 12 benchmarks"), page 3, row "LLaVA-1.5 Vicuna-7B", column "POPE"; https://arxiv.org/pdf/2310.03744v1
- S33: haotian-liu/LLaVA GitHub, docs/MODEL_ZOO.md; Section "LLaVA-v1.5", row "LLaVA-1.5 \| 7B \| full_ft-1e \| liuhaotian/llava-v1.5-7b", column "POPE"; https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md
- S34: lmms-eval "Comprehensive Evaluation Results of LLaVA Family Models" Google Sheet (linked from EvolvingLMMs-Lab/lmms-eval README; sheet header "Update: Mar. 8th, 2024"); Row "POPE", column "1.5-7B (lmms-eval)" (model liuhaotian/llava-v1.5-7b); https://docs.google.com/spreadsheets/d/1a5ImfdKATDI8T7Cwh6eH-bEsnQFzanFraFUgcS9KHWc/edit?usp=sharing
- S35: lmms-eval "Comprehensive Evaluation Results of LLaVA Family Models" Google Sheet (linked from EvolvingLMMs-Lab/lmms-eval README; sheet header "Update: Mar. 8th, 2024"); Row "POPE", column "1.5-7B (report)" (model liuhaotian/llava-v1.5-7b); https://docs.google.com/spreadsheets/d/1a5ImfdKATDI8T7Cwh6eH-bEsnQFzanFraFUgcS9KHWc/edit?usp=sharing
- S36: LMMs-Eval: Reality Check on the Evaluation of Large Multimodal Models (Zhang et al., arXiv 2407.12772v2); Appendix, Table 27 ("More results using LMMs-Eval"), row "POPE \| test \| F1 Score \| 9,000", column "LLaVA-1.5-7B"; https://arxiv.org/html/2407.12772v2
- S37: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "LLaVA-v1.5-7B", column "Overall" (JSON: results["LLaVA-v1.5-7B"]["POPE"]["Overall"]); http://opencompass.openxlab.space/assets/OpenVLM.json
- S38: OpenCompass Open VLM Leaderboard (VLMEvalKit evaluation results), POPE tab; data file OpenVLM.json (snapshot field time=20250917132916), rendered at https://huggingface.co/spaces/opencompass/open_vlm_leaderboard; POPE tab, row "LLaVA-v1.5-7B", column "acc" (JSON: results["LLaVA-v1.5-7B"]["POPE"]["acc"]); http://opencompass.openxlab.space/assets/OpenVLM.json

## Published values not found (external/published_pope.csv)

- S5: qwen, average, f1: Qwen2.5-VL Technical Report (Bai et al., arXiv 2502.13923v1)
- S6: qwen, average, f1: Qwen/Qwen2.5-VL-3B-Instruct Hugging Face model card
- S7: qwen, average, f1: InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models (Zhu et al., arXiv 2504.10479v3)
- S8: qwen, average, f1: lmms-eval (EvolvingLMMs-Lab) README, LLaVA results sheet, docs/releases notes, LMMs-Eval paper
- S9: qwen, random, accuracy: (no source found)
- S10: qwen, random, f1: (no source found)
- S11: qwen, popular, accuracy: (no source found)
- S12: qwen, popular, f1: (no source found)
- S13: qwen, adversarial, accuracy: (no source found)
- S14: qwen, adversarial, f1: (no source found)
- S22: internvl, average, f1: lmms-eval (EvolvingLMMs-Lab) README, LLaVA results sheet, docs/releases notes, LMMs-Eval paper
- S23: internvl, random, accuracy: (no source found)
- S24: internvl, random, f1: (no source found)
- S25: internvl, popular, accuracy: (no source found)
- S26: internvl, popular, f1: (no source found)
- S27: internvl, adversarial, accuracy: (no source found)
- S28: internvl, adversarial, f1: (no source found)
- S41: llava, random, accuracy: (no source found)
- S42: llava, popular, accuracy: (no source found)
- S43: llava, adversarial, accuracy: (no source found)

Published rows with a value for metrics other than accuracy / F1 (not compared; H9 covers accuracy and F1): 6.
