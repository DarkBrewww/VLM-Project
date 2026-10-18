# POPE baseline and RQ1 report

## 1. POPE baseline (with_image)

| model | split | n | accuracy [95% CI] | precision | recall | F1 | yes-ratio |
|---|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | adversarial | 3000 | 0.856 [0.844, 0.868] | 0.913 | 0.787 | 0.845 | 0.431 |
| qwen2.5-vl-3b | all | 3000 | 0.856 [0.844, 0.868] | 0.913 | 0.787 | 0.845 | 0.431 |

## 2. All conditions (all splits pooled)

| model | condition | accuracy | F1 | yes-ratio | flip rate vs with_image | mean KL | McNemar p |
|---|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | with_image | 0.856 | 0.845 | 0.431 | n/a | n/a |  |
| qwen2.5-vl-3b | gray | 0.457 | 0.216 | 0.193 | 0.486 | 0.638 | 2.2e-250 |
| qwen2.5-vl-3b | blur_mild | 0.757 | 0.754 | 0.487 | 0.226 | 0.272 | 1e-30 |
| qwen2.5-vl-3b | blur_strong | 0.555 | 0.481 | 0.358 | 0.421 | 0.504 | 1.2e-157 |
| qwen2.5-vl-3b | patch_shuffle | 0.839 | 0.828 | 0.435 | 0.081 | 0.077 | 0.0011 |
| qwen2.5-vl-3b | random_image | 0.485 | 0.082 | 0.061 | 0.451 | 1.774 | 7.6e-233 |
| qwen2.5-vl-3b | no_image | 0.424 | 0.555 | 0.795 | 0.617 | 0.626 | 2.7e-219 |

## 3. RQ1: do hallucinated answers depend on the image less? (all splits pooled)

Reliance = answer flips (flip) or KL shift (kl) against with_image, per counterfactual or averaged (all6 = all six counterfactuals; visual5 = without no_image). FP = hallucination (said yes, object absent); TP = said yes, object present.

### 3a. Primary contrast: FP vs TP (same 'yes' answer, object absent vs present)

Negative FP - TP = hallucinations move less when the image changes (the RQ1 hypothesis). The last column compares FP with TP of similar confidence (quintiles of the 'yes' answers).

| model | metric | n FP / TP | FP | TP | FP - TP [95% CI] | FP - TP within confidence quintiles [95% CI] |
|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | reliance_flip_visual5 | 112 / 1180 | 0.545 | 0.529 | 0.015 [-0.033, 0.063] | -0.049 [-0.100, 0.001] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 112 / 1180 | 0.619 | 1.207 | -0.589 [-0.656, -0.510] | -0.203 [-0.263, -0.134] |
| qwen2.5-vl-3b | flip_gray | 112 / 1180 | 0.536 | 0.869 | -0.333 [-0.428, -0.235] | -0.265 [-0.359, -0.161] |
| qwen2.5-vl-3b | flip_blur_mild | 112 / 1180 | 0.411 | 0.177 | 0.234 [0.146, 0.324] | 0.049 [-0.050, 0.149] |
| qwen2.5-vl-3b | flip_blur_strong | 112 / 1180 | 0.571 | 0.574 | -0.002 [-0.098, 0.093] | -0.042 [-0.141, 0.056] |
| qwen2.5-vl-3b | flip_patch_shuffle | 112 / 1180 | 0.295 | 0.069 | 0.225 [0.141, 0.309] | 0.044 [-0.055, 0.147] |
| qwen2.5-vl-3b | flip_random_image | 112 / 1180 | 0.911 | 0.957 | -0.046 [-0.103, 0.004] | -0.029 [-0.086, 0.026] |
| qwen2.5-vl-3b | flip_no_image | 112 / 1180 | 0.080 | 0.314 | -0.233 [-0.289, -0.173] | -0.076 [-0.136, -0.010] |
| qwen2.5-vl-3b | kl_gray | 112 / 1180 | 0.289 | 1.156 | -0.867 [-0.931, -0.794] | -0.242 [-0.306, -0.177] |
| qwen2.5-vl-3b | kl_blur_mild | 112 / 1180 | 0.284 | 0.258 | 0.025 [-0.059, 0.116] | -0.026 [-0.117, 0.057] |
| qwen2.5-vl-3b | kl_blur_strong | 112 / 1180 | 0.267 | 0.693 | -0.426 [-0.481, -0.365] | -0.132 [-0.190, -0.077] |
| qwen2.5-vl-3b | kl_patch_shuffle | 112 / 1180 | 0.194 | 0.070 | 0.125 [0.068, 0.186] | 0.040 [-0.023, 0.109] |
| qwen2.5-vl-3b | kl_random_image | 112 / 1180 | 2.059 | 3.861 | -1.801 [-2.068, -1.540] | -0.655 [-0.908, -0.408] |
| qwen2.5-vl-3b | kl_no_image | 112 / 1180 | 0.088 | 0.409 | -0.322 [-0.346, -0.295] | -0.047 [-0.062, -0.028] |

### 3b. FP vs TN and FP vs correct (answer direction differs; read with care)

FP answered 'yes' and TN 'no'. Gray and random images push both models towards 'no', so 'yes' answers flip under them whatever the image contributed; this contrast mostly measures answer direction, not reliance.

| model | metric | n FP / TN / correct | FP | TN | correct | FP - TN [95% CI] | FP lower than TN by [95% CI] | FP lower than correct by [95% CI] |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-vl-3b | reliance_flip_all6 | 112 / 1388 / 2568 | 0.467 | 0.284 | 0.380 | 0.184 [0.141, 0.226] | -65% [-80, -50] | -23% [-35, -13] |
| qwen2.5-vl-3b | reliance_kl_all6 | 112 / 1388 / 2568 | 0.530 | 0.373 | 0.695 | 0.157 [0.098, 0.216] | -42% [-58, -26] | 24% [16, 32] |
| qwen2.5-vl-3b | reliance_flip_visual5 | 112 / 1388 / 2568 | 0.545 | 0.167 | 0.333 | 0.378 [0.332, 0.424] | -227% [-260, -194] | -63% [-77, -50] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 112 / 1388 / 2568 | 0.619 | 0.274 | 0.703 | 0.345 [0.276, 0.416] | -126% [-154, -99] | 12% [2, 23] |

Robustness (visual5 metrics; FP - TN within strata, weighted by FP count):

| model | metric | within prior-agreement strata [95% CI] | within confidence quintiles [95% CI] |
|---|---|---|---|
| qwen2.5-vl-3b | reliance_flip_visual5 | 0.472 [0.430, 0.516] | 0.266 [0.214, 0.315] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 0.447 [0.378, 0.521] | 0.341 [0.282, 0.401] |

Prior agreement rate (with_image answer == no_image answer) by group:

- qwen2.5-vl-3b: correct 0.39, hallucinated (FP) 0.92, TN 0.13, TP 0.69, FN 0.16

## 4. Checks

- **qwen2.5-vl-3b**: greedy check 70/70 agree; 1.07 s per image pass, 0.14 s per text-only pass; 5.46 h of forward passes; dtypes {'blur_mild/float32': 3000, 'blur_strong/float32': 3000, 'gray/float32': 3000, 'no_image/float32': 3000, 'patch_shuffle/float32': 3000, 'random_image/float32': 3000, 'with_image/float32': 3000}; devices {'mps': 21000}
