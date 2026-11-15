# RQ3 final detector, clipped variant: OpenGVLab/InternVL3-2B-hf on pope_analysis_1500

Written by scripts/train_detector.py; do not edit. 95% CIs from a cluster bootstrap by image_id; differences are paired (same resamples).

- model OpenGVLab/InternVL3-2B-hf; manifest pope_analysis_1500
- training: POPE H3a train only (random + popular questions of the train images); C by grouped CV on it
- n_boot 1000, seed 0; small n = fewer than 20 test positives
- AMBER: 14216 items of amber_disc (all splits); sets confidence, cheap, onepass; POPE rules: fp/all = gt 'no' and answered 'yes'; fp/pred_yes = gt 'no' among the 'yes' answers; error/all = any wrong answer
- robustness variant (P4-6), not the registered protocol (detector_final_pope_analysis_1500): every test feature clipped to the [min, max] of the task's training rows before standardization; training rows, C, CV and fits unchanged; shift diagnostics in detector_final_shift_pope_analysis_1500.csv

## POPE H3a test (adversarial questions of the test images; all sets)

| label | train population | test population | feature set | extra passes | n test (pos) | AUROC [95% CI] | P@90R [95% CI] | ECE [95% CI] | dAUROC vs confidence | dAUROC vs cheap | C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp | all | all | confidence | 0 | 248 (8, small n) | 0.771 [0.630, 0.898] | 0.056 [0.027, 0.145] | 0.015 [0.010, 0.042] | +0.000 [+0.000, +0.000] | -0.117 [-0.211, -0.026] | 0.1 |
| fp | all | all | cheap | 0 | 248 (8, small n) | 0.889 [0.822, 0.950] | 0.118 [0.058, 0.286] | 0.034 [0.019, 0.060] | +0.117 [+0.026, +0.211] | +0.000 [+0.000, +0.000] | 1 |
| fp | all | all | cheap_text | 1 | 248 (8, small n) | 0.886 [0.819, 0.947] | 0.121 [0.058, 0.259] | 0.019 [0.013, 0.045] | +0.115 [+0.041, +0.205] | -0.002 [-0.033, +0.024] | 0.1 |
| fp | all | all | full | 6 | 248 (8, small n) | 0.890 [0.815, 0.955] | 0.125 [0.057, 0.257] | 0.049 [0.029, 0.075] | +0.118 [+0.038, +0.211] | +0.001 [-0.041, +0.039] | 1 |
| fp | all | all | onepass | 0 | 248 (8, small n) | 0.891 [0.803, 0.967] | 0.104 [0.050, 0.292] | 0.029 [0.019, 0.058] | +0.119 [+0.035, +0.231] | +0.002 [-0.077, +0.068] | 1 |
| fp | all | all | full_v2 | 6 | 248 (8, small n) | 0.914 [0.851, 0.967] | 0.133 [0.067, 0.333] | 0.048 [0.028, 0.076] | +0.142 [+0.045, +0.261] | +0.025 [-0.027, +0.078] | 1 |
| error | all | all | confidence | 0 | 248 (32) | 0.792 [0.723, 0.851] | 0.266 [0.159, 0.356] | 0.104 [0.079, 0.151] | +0.000 [+0.000, +0.000] | +0.003 [-0.037, +0.047] | 1 |
| error | all | all | cheap | 0 | 248 (32) | 0.789 [0.711, 0.854] | 0.221 [0.139, 0.363] | 0.074 [0.062, 0.122] | -0.003 [-0.047, +0.037] | +0.000 [+0.000, +0.000] | 1 |
| error | all | all | cheap_text | 1 | 248 (32) | 0.794 [0.714, 0.861] | 0.228 [0.137, 0.375] | 0.056 [0.049, 0.107] | +0.002 [-0.044, +0.044] | +0.005 [-0.006, +0.015] | 0.1 |
| error | all | all | full | 6 | 248 (32) | 0.815 [0.737, 0.876] | 0.290 [0.133, 0.393] | 0.036 [0.036, 0.092] | +0.022 [-0.034, +0.079] | +0.025 [-0.004, +0.056] | 0.01 |
| error | all | all | onepass | 0 | 248 (32) | 0.807 [0.731, 0.868] | 0.208 [0.150, 0.403] | 0.082 [0.060, 0.123] | +0.015 [-0.023, +0.052] | +0.018 [-0.010, +0.043] | 0.01 |
| error | all | all | full_v2 | 6 | 248 (32) | 0.829 [0.756, 0.884] | 0.290 [0.142, 0.442] | 0.070 [0.054, 0.115] | +0.036 [-0.012, +0.087] | +0.039 [+0.010, +0.070] | 0.00316 |
| fp | pred_yes | pred_yes | confidence | 0 | 110 (8, small n) | 0.805 [0.663, 0.923] | 0.140 [0.069, 0.346] | 0.038 [0.027, 0.094] | +0.000 [+0.000, +0.000] | +0.037 [-0.033, +0.119] | 0.1 |
| fp | pred_yes | pred_yes | cheap | 0 | 110 (8, small n) | 0.768 [0.641, 0.882] | 0.140 [0.070, 0.310] | 0.085 [0.053, 0.140] | -0.037 [-0.119, +0.033] | +0.000 [+0.000, +0.000] | 1 |
| fp | pred_yes | pred_yes | cheap_text | 1 | 110 (8, small n) | 0.806 [0.690, 0.901] | 0.154 [0.078, 0.400] | 0.064 [0.042, 0.126] | +0.001 [-0.063, +0.069] | +0.038 [-0.002, +0.087] | 0.316 |
| fp | pred_yes | pred_yes | full | 6 | 110 (8, small n) | 0.799 [0.676, 0.911] | 0.174 [0.081, 0.324] | 0.117 [0.069, 0.167] | -0.006 [-0.057, +0.057] | +0.031 [-0.036, +0.103] | 1 |
| fp | pred_yes | pred_yes | onepass | 0 | 110 (8, small n) | 0.828 [0.715, 0.926] | 0.195 [0.088, 0.391] | 0.022 [0.021, 0.083] | +0.023 [-0.022, +0.092] | +0.060 [-0.021, +0.160] | 0.01 |
| fp | pred_yes | pred_yes | full_v2 | 6 | 110 (8, small n) | 0.841 [0.735, 0.930] | 0.200 [0.100, 0.375] | 0.092 [0.057, 0.153] | +0.036 [-0.023, +0.118] | +0.072 [-0.006, +0.166] | 0.316 |

## AMBER discriminative (sets with no counterfactual pass)

| label | train population | test population | feature set | extra passes | n test (pos) | AUROC [95% CI] | P@90R [95% CI] | ECE [95% CI] | dAUROC vs confidence | dAUROC vs cheap | C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp | all | all | confidence | 0 | 14216 (1228) | 0.792 [0.782, 0.802] | 0.161 [0.153, 0.172] | 0.041 [0.037, 0.046] | +0.000 [+0.000, +0.000] | -0.080 [-0.090, -0.070] | 0.1 |
| fp | all | all | cheap | 0 | 14216 (1228) | 0.872 [0.866, 0.879] | 0.235 [0.221, 0.249] | 0.074 [0.070, 0.078] | +0.080 [+0.070, +0.090] | +0.000 [+0.000, +0.000] | 1 |
| fp | all | all | onepass | 0 | 14216 (1228) | 0.849 [0.841, 0.857] | 0.195 [0.183, 0.210] | 0.078 [0.074, 0.082] | +0.057 [+0.046, +0.068] | -0.023 [-0.029, -0.018] | 1 |
| error | all | all | confidence | 0 | 14216 (2001) | 0.815 [0.806, 0.825] | 0.258 [0.245, 0.271] | 0.083 [0.078, 0.089] | +0.000 [+0.000, +0.000] | +0.111 [+0.105, +0.118] | 1 |
| error | all | all | cheap | 0 | 14216 (2001) | 0.704 [0.693, 0.716] | 0.173 [0.164, 0.184] | 0.060 [0.055, 0.065] | -0.111 [-0.118, -0.105] | +0.000 [+0.000, +0.000] | 1 |
| error | all | all | onepass | 0 | 14216 (2001) | 0.768 [0.756, 0.779] | 0.193 [0.181, 0.209] | 0.038 [0.034, 0.044] | -0.048 [-0.053, -0.042] | +0.064 [+0.058, +0.070] | 0.01 |
| fp | pred_yes | pred_yes | confidence | 0 | 5244 (1228) | 0.749 [0.736, 0.763] | 0.336 [0.321, 0.353] | 0.112 [0.103, 0.122] | +0.000 [+0.000, +0.000] | +0.113 [+0.097, +0.130] | 0.1 |
| fp | pred_yes | pred_yes | cheap | 0 | 5244 (1228) | 0.636 [0.619, 0.653] | 0.268 [0.254, 0.283] | 0.203 [0.194, 0.212] | -0.113 [-0.130, -0.097] | +0.000 [+0.000, +0.000] | 1 |
| fp | pred_yes | pred_yes | onepass | 0 | 5244 (1228) | 0.765 [0.752, 0.779] | 0.346 [0.325, 0.366] | 0.142 [0.132, 0.150] | +0.016 [+0.012, +0.020] | +0.129 [+0.114, +0.145] | 0.01 |
