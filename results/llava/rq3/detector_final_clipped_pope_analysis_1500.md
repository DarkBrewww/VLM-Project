# RQ3 final detector, clipped variant: llava-hf/llava-1.5-7b-hf on pope_analysis_1500

Written by scripts/train_detector.py; do not edit. 95% CIs from a cluster bootstrap by image_id; differences are paired (same resamples).

- model llava-hf/llava-1.5-7b-hf; manifest pope_analysis_1500
- training: POPE H3a train only (random + popular questions of the train images); C by grouped CV on it
- n_boot 1000, seed 0; small n = fewer than 20 test positives
- AMBER: 14216 items of amber_disc (all splits); sets confidence, cheap, onepass; POPE rules: fp/all = gt 'no' and answered 'yes'; fp/pred_yes = gt 'no' among the 'yes' answers; error/all = any wrong answer
- robustness variant (P4-6), not the registered protocol (detector_final_pope_analysis_1500): every test feature clipped to the [min, max] of the task's training rows before standardization; training rows, C, CV and fits unchanged; shift diagnostics in detector_final_shift_pope_analysis_1500.csv

## POPE H3a test (adversarial questions of the test images; all sets)

| label | train population | test population | feature set | extra passes | n test (pos) | AUROC [95% CI] | P@90R [95% CI] | ECE [95% CI] | dAUROC vs confidence | dAUROC vs cheap | C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp | all | all | confidence | 0 | 248 (10, small n) | 0.810 [0.704, 0.905] | 0.091 [0.046, 0.200] | 0.018 [0.009, 0.047] | +0.000 [+0.000, +0.000] | -0.124 [-0.195, -0.060] | 1 |
| fp | all | all | cheap | 0 | 248 (10, small n) | 0.934 [0.890, 0.973] | 0.225 [0.109, 0.463] | 0.022 [0.013, 0.050] | +0.124 [+0.060, +0.195] | +0.000 [+0.000, +0.000] | 1 |
| fp | all | all | cheap_text | 1 | 248 (10, small n) | 0.937 [0.887, 0.980] | 0.243 [0.087, 0.464] | 0.019 [0.010, 0.044] | +0.127 [+0.064, +0.198] | +0.003 [-0.014, +0.022] | 1 |
| fp | all | all | full | 6 | 248 (10, small n) | 0.935 [0.895, 0.972] | 0.257 [0.118, 0.405] | 0.031 [0.015, 0.058] | +0.125 [+0.032, +0.227] | +0.001 [-0.044, +0.042] | 1 |
| fp | all | all | onepass | 0 | 248 (10, small n) | 0.919 [0.846, 0.975] | 0.196 [0.074, 0.346] | 0.018 [0.011, 0.045] | +0.109 [+0.050, +0.176] | -0.015 [-0.068, +0.019] | 0.1 |
| fp | all | all | full_v2 | 6 | 248 (10, small n) | 0.947 [0.907, 0.978] | 0.273 [0.133, 0.448] | 0.029 [0.015, 0.052] | +0.137 [+0.057, +0.227] | +0.013 [-0.017, +0.048] | 0.1 |
| error | all | all | confidence | 0 | 248 (44) | 0.772 [0.707, 0.836] | 0.253 [0.191, 0.372] | 0.057 [0.039, 0.104] | +0.000 [+0.000, +0.000] | -0.035 [-0.077, +0.012] | 0.1 |
| error | all | all | cheap | 0 | 248 (44) | 0.807 [0.744, 0.862] | 0.308 [0.220, 0.422] | 0.046 [0.041, 0.108] | +0.035 [-0.012, +0.077] | +0.000 [+0.000, +0.000] | 0.1 |
| error | all | all | cheap_text | 1 | 248 (44) | 0.812 [0.755, 0.864] | 0.302 [0.235, 0.416] | 0.044 [0.035, 0.094] | +0.040 [+0.005, +0.071] | +0.005 [-0.010, +0.025] | 0.01 |
| error | all | all | full | 6 | 248 (44) | 0.830 [0.766, 0.885] | 0.297 [0.218, 0.450] | 0.041 [0.043, 0.101] | +0.058 [-0.007, +0.112] | +0.023 [-0.014, +0.057] | 0.0316 |
| error | all | all | onepass | 0 | 248 (44) | 0.788 [0.721, 0.845] | 0.258 [0.189, 0.378] | 0.053 [0.039, 0.104] | +0.015 [-0.036, +0.061] | -0.019 [-0.051, +0.012] | 0.01 |
| error | all | all | full_v2 | 6 | 248 (44) | 0.813 [0.748, 0.874] | 0.265 [0.193, 0.387] | 0.053 [0.051, 0.111] | +0.040 [-0.023, +0.097] | +0.006 [-0.038, +0.048] | 0.0316 |
| fp | pred_yes | pred_yes | confidence | 0 | 102 (10, small n) | 0.825 [0.714, 0.923] | 0.214 [0.100, 0.448] | 0.045 [0.023, 0.105] | +0.000 [+0.000, +0.000] | -0.009 [-0.024, +0.004] | 0.316 |
| fp | pred_yes | pred_yes | cheap | 0 | 102 (10, small n) | 0.834 [0.725, 0.926] | 0.225 [0.105, 0.462] | 0.042 [0.025, 0.108] | +0.009 [-0.004, +0.024] | +0.000 [+0.000, +0.000] | 1 |
| fp | pred_yes | pred_yes | cheap_text | 1 | 102 (10, small n) | 0.845 [0.718, 0.953] | 0.257 [0.090, 0.467] | 0.052 [0.023, 0.110] | +0.020 [-0.031, +0.067] | +0.011 [-0.041, +0.057] | 1 |
| fp | pred_yes | pred_yes | full | 6 | 102 (10, small n) | 0.855 [0.755, 0.946] | 0.220 [0.118, 0.462] | 0.069 [0.024, 0.125] | +0.030 [-0.006, +0.068] | +0.022 [-0.014, +0.059] | 0.00316 |
| fp | pred_yes | pred_yes | onepass | 0 | 102 (10, small n) | 0.854 [0.750, 0.942] | 0.220 [0.119, 0.455] | 0.044 [0.021, 0.103] | +0.029 [-0.009, +0.078] | +0.021 [-0.018, +0.065] | 0.01 |
| fp | pred_yes | pred_yes | full_v2 | 6 | 102 (10, small n) | 0.865 [0.768, 0.949] | 0.227 [0.128, 0.476] | 0.047 [0.022, 0.105] | +0.040 [-0.003, +0.089] | +0.032 [-0.010, +0.079] | 0.00316 |

## AMBER discriminative (sets with no counterfactual pass)

| label | train population | test population | feature set | extra passes | n test (pos) | AUROC [95% CI] | P@90R [95% CI] | ECE [95% CI] | dAUROC vs confidence | dAUROC vs cheap | C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp | all | all | confidence | 0 | 14216 (1155) | 0.724 [0.710, 0.737] | 0.113 [0.106, 0.121] | 0.034 [0.031, 0.039] | +0.000 [+0.000, +0.000] | -0.179 [-0.189, -0.170] | 1 |
| fp | all | all | cheap | 0 | 14216 (1155) | 0.903 [0.897, 0.909] | 0.254 [0.231, 0.273] | 0.044 [0.040, 0.048] | +0.179 [+0.170, +0.189] | +0.000 [+0.000, +0.000] | 1 |
| fp | all | all | onepass | 0 | 14216 (1155) | 0.844 [0.835, 0.853] | 0.174 [0.161, 0.184] | 0.031 [0.027, 0.036] | +0.121 [+0.114, +0.128] | -0.059 [-0.064, -0.054] | 0.1 |
| error | all | all | confidence | 0 | 14216 (2715) | 0.794 [0.784, 0.802] | 0.296 [0.282, 0.310] | 0.040 [0.036, 0.048] | +0.000 [+0.000, +0.000] | +0.080 [+0.074, +0.085] | 0.1 |
| error | all | all | cheap | 0 | 14216 (2715) | 0.714 [0.703, 0.724] | 0.222 [0.212, 0.234] | 0.065 [0.059, 0.071] | -0.080 [-0.085, -0.074] | +0.000 [+0.000, +0.000] | 0.1 |
| error | all | all | onepass | 0 | 14216 (2715) | 0.737 [0.726, 0.747] | 0.227 [0.216, 0.238] | 0.067 [0.061, 0.074] | -0.057 [-0.062, -0.052] | +0.023 [+0.017, +0.028] | 0.01 |
| fp | pred_yes | pred_yes | confidence | 0 | 4384 (1155) | 0.644 [0.628, 0.663] | 0.289 [0.274, 0.305] | 0.126 [0.115, 0.138] | +0.000 [+0.000, +0.000] | -0.005 [-0.009, -0.001] | 0.316 |
| fp | pred_yes | pred_yes | cheap | 0 | 4384 (1155) | 0.650 [0.633, 0.668] | 0.292 [0.276, 0.309] | 0.143 [0.132, 0.155] | +0.005 [+0.001, +0.009] | +0.000 [+0.000, +0.000] | 1 |
| fp | pred_yes | pred_yes | onepass | 0 | 4384 (1155) | 0.626 [0.610, 0.643] | 0.298 [0.283, 0.313] | 0.143 [0.131, 0.155] | -0.018 [-0.023, -0.013] | -0.023 [-0.030, -0.017] | 0.01 |
