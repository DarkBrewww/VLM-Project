# POPE baseline and RQ1 report

## 1. POPE baseline (with_image)

| model | split | n | accuracy [95% CI] | precision | recall | F1 | yes-ratio |
|---|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | adversarial | 50 | 0.900 [0.820, 0.980] | 1.000 | 0.762 | 0.865 | 0.320 |
| qwen2.5-vl-3b | all | 50 | 0.900 [0.820, 0.980] | 1.000 | 0.762 | 0.865 | 0.320 |

## 2. All conditions (all splits pooled)

| model | condition | accuracy | F1 | yes-ratio | flip rate vs with_image | mean KL | McNemar p |
|---|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | with_image | 0.900 | 0.865 | 0.320 | n/a | n/a |  |
| qwen2.5-vl-3b | no_image | 0.400 | 0.500 | 0.780 | 0.660 | 0.684 | 1.1e-05 |

## 4. Checks

- **qwen2.5-vl-3b**: greedy check 20/20 agree; 0.42 s per image pass, 0.09 s per text-only pass; 0.01 h of forward passes; dtypes {'no_image/float16': 50, 'with_image/float16': 50}; devices {'mps': 100}

## 5. Harness vs smoke test

Harness vs smoke test on 100 shared (question, condition) rows (mps vs the smoke test's machine):

| condition | n | answer agreement | max abs diff p_yes | corr p_yes | acc harness | acc smoke |
|---|---|---|---|---|---|---|
| no_image | 50 | 1.000 | 0.0038 | 1.000 | 0.400 | 0.400 |
| with_image | 50 | 1.000 | 0.0045 | 1.000 | 0.900 | 0.900 |

