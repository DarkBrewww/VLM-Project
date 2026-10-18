# POPE baseline and RQ1 report

## 1. POPE baseline (with_image)

| model | split | n | accuracy [95% CI] | precision | recall | F1 | yes-ratio |
|---|---|---|---|---|---|---|---|
| internvl3-2b | adversarial | 500 | 0.864 [0.832, 0.892] | 0.899 | 0.820 | 0.858 | 0.456 |
| internvl3-2b | popular | 500 | 0.876 [0.844, 0.902] | 0.923 | 0.820 | 0.869 | 0.444 |
| internvl3-2b | random | 500 | 0.892 [0.866, 0.918] | 0.958 | 0.820 | 0.884 | 0.428 |
| internvl3-2b | all | 1500 | 0.877 [0.859, 0.895] | 0.926 | 0.820 | 0.870 | 0.443 |
| llava-1.5-7b | adversarial | 500 | 0.822 [0.786, 0.856] | 0.893 | 0.732 | 0.804 | 0.410 |
| llava-1.5-7b | popular | 500 | 0.842 [0.808, 0.872] | 0.938 | 0.732 | 0.822 | 0.390 |
| llava-1.5-7b | random | 500 | 0.846 [0.814, 0.876] | 0.948 | 0.732 | 0.826 | 0.386 |
| llava-1.5-7b | all | 1500 | 0.837 [0.818, 0.855] | 0.926 | 0.732 | 0.818 | 0.395 |
| qwen2.5-vl-3b | adversarial | 500 | 0.832 [0.798, 0.864] | 0.919 | 0.728 | 0.812 | 0.396 |
| qwen2.5-vl-3b | popular | 500 | 0.852 [0.822, 0.882] | 0.968 | 0.728 | 0.831 | 0.376 |
| qwen2.5-vl-3b | random | 500 | 0.862 [0.832, 0.892] | 0.995 | 0.728 | 0.841 | 0.366 |
| qwen2.5-vl-3b | all | 1500 | 0.849 [0.830, 0.865] | 0.960 | 0.728 | 0.828 | 0.379 |

## 2. All conditions (all splits pooled)

| model | condition | accuracy | F1 | yes-ratio | flip rate vs with_image | mean KL | McNemar p |
|---|---|---|---|---|---|---|---|
| internvl3-2b | with_image | 0.877 | 0.870 | 0.443 | n/a | n/a |  |
| internvl3-2b | gray | 0.500 | n/a | 0.000 | 0.443 | 2.332 | 1.5e-125 |
| internvl3-2b | blur_mild | 0.795 | 0.763 | 0.365 | 0.151 | 0.408 | 9.3e-17 |
| internvl3-2b | blur_strong | 0.606 | 0.488 | 0.270 | 0.393 | 0.738 | 7e-69 |
| internvl3-2b | patch_shuffle | 0.873 | 0.869 | 0.474 | 0.085 | 0.162 | 0.59 |
| internvl3-2b | random_image | 0.485 | 0.085 | 0.063 | 0.463 | 3.234 | 3.2e-129 |
| internvl3-2b | no_image | 0.500 | 0.655 | 0.951 | 0.556 | 0.870 | 3.6e-93 |
| llava-1.5-7b | with_image | 0.837 | 0.818 | 0.395 | n/a | n/a |  |
| llava-1.5-7b | gray | 0.500 | n/a | 0.000 | 0.395 | 1.523 | 5.1e-112 |
| llava-1.5-7b | blur_mild | 0.762 | 0.706 | 0.310 | 0.129 | 0.153 | 2.1e-16 |
| llava-1.5-7b | blur_strong | 0.576 | 0.316 | 0.120 | 0.359 | 0.788 | 2.9e-70 |
| llava-1.5-7b | patch_shuffle | 0.843 | 0.828 | 0.413 | 0.089 | 0.078 | 0.44 |
| llava-1.5-7b | random_image | 0.493 | 0.093 | 0.059 | 0.409 | 1.208 | 3.1e-112 |
| llava-1.5-7b | no_image | 0.532 | 0.513 | 0.461 | 0.489 | 0.446 | 2.1e-68 |
| qwen2.5-vl-3b | with_image | 0.849 | 0.828 | 0.379 | n/a | n/a |  |
| qwen2.5-vl-3b | gray | 0.483 | 0.227 | 0.169 | 0.449 | 0.633 | 1.2e-113 |
| qwen2.5-vl-3b | blur_mild | 0.786 | 0.771 | 0.434 | 0.184 | 0.257 | 1.6e-08 |
| qwen2.5-vl-3b | blur_strong | 0.581 | 0.503 | 0.343 | 0.391 | 0.497 | 5.8e-67 |
| qwen2.5-vl-3b | patch_shuffle | 0.847 | 0.829 | 0.393 | 0.067 | 0.068 | 0.92 |
| qwen2.5-vl-3b | random_image | 0.489 | 0.066 | 0.047 | 0.394 | 1.583 | 4.2e-133 |
| qwen2.5-vl-3b | no_image | 0.425 | 0.555 | 0.791 | 0.665 | 0.677 | 8.3e-97 |

## 3. RQ1: do hallucinated answers depend on the image less? (all splits pooled)

Reliance = answer flips (flip) or KL shift (kl) against with_image, per counterfactual or averaged (all6 = all six counterfactuals; visual5 = without no_image). FP = hallucination (said yes, object absent); TP = said yes, object present.

### 3a. Primary contrast: FP vs TP (same 'yes' answer, object absent vs present)

Negative FP - TP = hallucinations move less when the image changes (the RQ1 hypothesis). The last column compares FP with TP of similar confidence (quintiles of the 'yes' answers).

| model | metric | n FP / TP | FP | TP | FP - TP [95% CI] | FP - TP within confidence quintiles [95% CI] |
|---|---|---|---|---|---|---|
| internvl3-2b | reliance_flip_visual5 | 49 / 615 | 0.714 | 0.571 | 0.143 [0.085, 0.197] | 0.070 [0.002, 0.132] |
| internvl3-2b | reliance_kl_visual5 | 49 / 615 | 2.352 | 2.814 | -0.462 [-0.725, -0.132] | 0.077 [-0.210, 0.378] |
| internvl3-2b | flip_gray | 49 / 615 | 1.000 | 1.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| internvl3-2b | flip_blur_mild | 49 / 615 | 0.571 | 0.234 | 0.337 [0.194, 0.474] | 0.103 [-0.052, 0.255] |
| internvl3-2b | flip_blur_strong | 49 / 615 | 0.755 | 0.629 | 0.126 [-0.010, 0.246] | 0.120 [-0.032, 0.252] |
| internvl3-2b | flip_patch_shuffle | 49 / 615 | 0.306 | 0.041 | 0.265 [0.135, 0.401] | 0.141 [-0.014, 0.280] |
| internvl3-2b | flip_random_image | 49 / 615 | 0.939 | 0.953 | -0.014 [-0.090, 0.049] | -0.012 [-0.098, 0.054] |
| internvl3-2b | flip_no_image | 49 / 615 | 0.061 | 0.054 | 0.008 [-0.055, 0.086] | 0.014 [-0.054, 0.094] |
| internvl3-2b | kl_gray | 49 / 615 | 3.759 | 5.238 | -1.479 [-1.890, -1.137] | -0.067 [-0.414, 0.323] |
| internvl3-2b | kl_blur_mild | 49 / 615 | 1.620 | 0.641 | 0.979 [0.437, 1.539] | 0.651 [0.104, 1.249] |
| internvl3-2b | kl_blur_strong | 49 / 615 | 0.906 | 1.212 | -0.306 [-0.577, -0.025] | 0.093 [-0.171, 0.384] |
| internvl3-2b | kl_patch_shuffle | 49 / 615 | 0.621 | 0.065 | 0.556 [0.257, 0.941] | 0.411 [0.110, 0.750] |
| internvl3-2b | kl_random_image | 49 / 615 | 4.853 | 6.911 | -2.058 [-2.836, -1.227] | -0.701 [-1.573, 0.225] |
| internvl3-2b | kl_no_image | 49 / 615 | 0.089 | 0.253 | -0.164 [-0.192, -0.133] | -0.033 [-0.057, -0.008] |
| llava-1.5-7b | reliance_flip_visual5 | 44 / 549 | 0.755 | 0.611 | 0.144 [0.095, 0.192] | 0.033 [-0.026, 0.087] |
| llava-1.5-7b | reliance_kl_visual5 | 44 / 549 | 1.139 | 1.727 | -0.588 [-0.735, -0.442] | -0.072 [-0.207, 0.069] |
| llava-1.5-7b | flip_gray | 44 / 549 | 1.000 | 1.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| llava-1.5-7b | flip_blur_mild | 44 / 549 | 0.591 | 0.246 | 0.345 [0.190, 0.485] | 0.058 [-0.116, 0.227] |
| llava-1.5-7b | flip_blur_strong | 44 / 549 | 0.932 | 0.792 | 0.139 [0.053, 0.214] | 0.022 [-0.077, 0.111] |
| llava-1.5-7b | flip_patch_shuffle | 44 / 549 | 0.364 | 0.069 | 0.294 [0.158, 0.443] | 0.121 [-0.034, 0.281] |
| llava-1.5-7b | flip_random_image | 44 / 549 | 0.886 | 0.947 | -0.061 [-0.164, 0.026] | -0.037 [-0.138, 0.052] |
| llava-1.5-7b | flip_no_image | 44 / 549 | 0.500 | 0.537 | -0.037 [-0.196, 0.115] | 0.162 [-0.001, 0.329] |
| llava-1.5-7b | kl_gray | 44 / 549 | 2.194 | 3.672 | -1.479 [-1.670, -1.273] | -0.172 [-0.309, -0.033] |
| llava-1.5-7b | kl_blur_mild | 44 / 549 | 0.491 | 0.286 | 0.205 [0.012, 0.422] | 0.090 [-0.116, 0.331] |
| llava-1.5-7b | kl_blur_strong | 44 / 549 | 1.157 | 1.810 | -0.653 [-0.907, -0.406] | -0.235 [-0.500, 0.026] |
| llava-1.5-7b | kl_patch_shuffle | 44 / 549 | 0.295 | 0.074 | 0.221 [0.093, 0.360] | 0.160 [0.029, 0.309] |
| llava-1.5-7b | kl_random_image | 44 / 549 | 1.561 | 2.796 | -1.235 [-1.591, -0.862] | -0.204 [-0.535, 0.105] |
| llava-1.5-7b | kl_no_image | 44 / 549 | 0.093 | 0.526 | -0.434 [-0.478, -0.385] | -0.051 [-0.081, -0.024] |
| qwen2.5-vl-3b | reliance_flip_visual5 | 23 / 546 | 0.557 | 0.525 | 0.031 [-0.074, 0.139] | 0.007 [-0.095, 0.117] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 23 / 546 | 0.533 | 1.211 | -0.678 [-0.813, -0.536] | -0.324 [-0.461, -0.184] |
| qwen2.5-vl-3b | flip_gray | 23 / 546 | 0.522 | 0.885 | -0.363 [-0.578, -0.160] | -0.210 [-0.424, 0.003] |
| qwen2.5-vl-3b | flip_blur_mild | 23 / 546 | 0.435 | 0.159 | 0.275 [0.080, 0.489] | 0.185 [-0.034, 0.394] |
| qwen2.5-vl-3b | flip_blur_strong | 23 / 546 | 0.652 | 0.560 | 0.092 [-0.095, 0.289] | 0.067 [-0.140, 0.262] |
| qwen2.5-vl-3b | flip_patch_shuffle | 23 / 546 | 0.261 | 0.062 | 0.199 [0.026, 0.385] | 0.041 [-0.132, 0.234] |
| qwen2.5-vl-3b | flip_random_image | 23 / 546 | 0.913 | 0.960 | -0.047 [-0.181, 0.046] | -0.049 [-0.188, 0.058] |
| qwen2.5-vl-3b | flip_no_image | 23 / 546 | 0.043 | 0.346 | -0.303 [-0.374, -0.194] | -0.147 [-0.240, -0.029] |
| qwen2.5-vl-3b | kl_gray | 23 / 546 | 0.171 | 1.182 | -1.011 [-1.099, -0.922] | -0.368 [-0.456, -0.278] |
| qwen2.5-vl-3b | kl_blur_mild | 23 / 546 | 0.361 | 0.275 | 0.086 [-0.103, 0.325] | 0.080 [-0.139, 0.320] |
| qwen2.5-vl-3b | kl_blur_strong | 23 / 546 | 0.236 | 0.688 | -0.452 [-0.561, -0.335] | -0.183 [-0.303, -0.073] |
| qwen2.5-vl-3b | kl_patch_shuffle | 23 / 546 | 0.157 | 0.070 | 0.088 [0.019, 0.173] | -0.039 [-0.154, 0.066] |
| qwen2.5-vl-3b | kl_random_image | 23 / 546 | 1.739 | 3.842 | -2.103 [-2.621, -1.551] | -1.111 [-1.616, -0.637] |
| qwen2.5-vl-3b | kl_no_image | 23 / 546 | 0.057 | 0.415 | -0.358 [-0.389, -0.326] | -0.079 [-0.099, -0.059] |

### 3b. FP vs TN and FP vs correct (answer direction differs; read with care)

FP answered 'yes' and TN 'no'. Gray and random images push both models towards 'no', so 'yes' answers flip under them whatever the image contributed; this contrast mostly measures answer direction, not reliance.

| model | metric | n FP / TN / correct | FP | TN | correct | FP - TN [95% CI] | FP lower than TN by [95% CI] | FP lower than correct by [95% CI] |
|---|---|---|---|---|---|---|---|---|
| internvl3-2b | reliance_flip_all6 | 49 / 701 / 1316 | 0.605 | 0.215 | 0.341 | 0.390 [0.343, 0.438] | -181% [-205, -158] | -77% [-92, -63] |
| internvl3-2b | reliance_kl_all6 | 49 / 701 / 1316 | 1.975 | 0.410 | 1.334 | 1.565 [1.345, 1.803] | -382% [-442, -324] | -48% [-67, -31] |
| internvl3-2b | reliance_flip_visual5 | 49 / 701 / 1316 | 0.714 | 0.068 | 0.303 | 0.646 [0.592, 0.704] | -948% [-1114, -810] | -135% [-157, -114] |
| internvl3-2b | reliance_kl_visual5 | 49 / 701 / 1316 | 2.352 | 0.206 | 1.424 | 2.146 [1.883, 2.449] | -1043% [-1249, -879] | -65% [-87, -46] |
| llava-1.5-7b | reliance_flip_all6 | 44 / 706 / 1255 | 0.712 | 0.098 | 0.317 | 0.614 [0.558, 0.665] | -623% [-708, -549] | -124% [-145, -107] |
| llava-1.5-7b | reliance_kl_all6 | 44 / 706 / 1255 | 0.965 | 0.163 | 0.760 | 0.802 [0.689, 0.929] | -492% [-583, -415] | -27% [-45, -11] |
| llava-1.5-7b | reliance_flip_visual5 | 44 / 706 / 1255 | 0.755 | 0.033 | 0.286 | 0.721 [0.669, 0.769] | -2177% [-2730, -1811] | -164% [-191, -142] |
| llava-1.5-7b | reliance_kl_visual5 | 44 / 706 / 1255 | 1.139 | 0.103 | 0.814 | 1.037 [0.902, 1.186] | -1008% [-1210, -843] | -40% [-59, -22] |
| qwen2.5-vl-3b | reliance_flip_all6 | 23 / 727 / 1273 | 0.471 | 0.252 | 0.356 | 0.219 [0.128, 0.316] | -87% [-125, -50] | -32% [-58, -7] |
| qwen2.5-vl-3b | reliance_kl_all6 | 23 / 727 / 1273 | 0.454 | 0.365 | 0.671 | 0.089 [-0.022, 0.206] | -24% [-56, 6] | 32% [13, 50] |
| qwen2.5-vl-3b | reliance_flip_visual5 | 23 / 727 / 1273 | 0.557 | 0.130 | 0.299 | 0.427 [0.322, 0.536] | -329% [-432, -242] | -86% [-124, -49] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 23 / 727 / 1273 | 0.533 | 0.253 | 0.664 | 0.280 [0.145, 0.407] | -111% [-162, -57] | 20% [-1, 40] |

Robustness (visual5 metrics; FP - TN within strata, weighted by FP count):

| model | metric | within prior-agreement strata [95% CI] | within confidence quintiles [95% CI] |
|---|---|---|---|
| internvl3-2b | reliance_flip_visual5 | 0.688 [0.622, 0.741] | 0.582 [0.519, 0.636] |
| internvl3-2b | reliance_kl_visual5 | 2.279 [2.004, 2.558] | 1.858 [1.567, 2.192] |
| llava-1.5-7b | reliance_flip_visual5 | 0.722 [0.676, 0.768] | 0.670 [0.613, 0.720] |
| llava-1.5-7b | reliance_kl_visual5 | 1.035 [0.911, 1.171] | 0.773 [0.662, 0.903] |
| qwen2.5-vl-3b | reliance_flip_visual5 | 0.513 [0.395, 0.619] | 0.324 [0.216, 0.427] |
| qwen2.5-vl-3b | reliance_kl_visual5 | 0.377 [0.241, 0.528] | 0.248 [0.133, 0.376] |

Prior agreement rate (with_image answer == no_image answer) by group:

- internvl3-2b: correct 0.47, hallucinated (FP) 0.94, TN 0.05, TP 0.95, FN 0.03
- llava-1.5-7b: correct 0.53, hallucinated (FP) 0.50, TN 0.58, TP 0.46, FN 0.42
- qwen2.5-vl-3b: correct 0.36, hallucinated (FP) 0.96, TN 0.14, TP 0.65, FN 0.12

## 4. Checks

- **internvl3-2b**: greedy check 210/210 agree; 0.20 s per image pass, 0.04 s per text-only pass; 0.52 h of forward passes; dtypes {'blur_mild/float16': 1500, 'blur_strong/float16': 1500, 'gray/float16': 1500, 'no_image/float16': 1500, 'patch_shuffle/float16': 1500, 'random_image/float16': 1500, 'with_image/float16': 1500}; devices {'mps': 10500}
- **llava-1.5-7b**: greedy check 210/210 agree; 0.06 s per image pass, 0.03 s per text-only pass; 0.17 h of forward passes; dtypes {'blur_mild/float16': 1500, 'blur_strong/float16': 1500, 'gray/float16': 1500, 'no_image/float16': 1500, 'patch_shuffle/float16': 1500, 'random_image/float16': 1500, 'with_image/float16': 1500}; devices {'cuda': 10500}
- **qwen2.5-vl-3b**: greedy check 208/210 agree; 1.07 s per image pass, 0.14 s per text-only pass; 2.72 h of forward passes; dtypes {'blur_mild/float32': 1500, 'blur_strong/float32': 1500, 'gray/float32': 1500, 'no_image/float32': 1500, 'patch_shuffle/float32': 1500, 'random_image/float32': 1500, 'with_image/float32': 1500}; devices {'mps': 10500}
  - WARNING: greedy check: 2/210 generations disagree with the logit answer
