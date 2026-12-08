# UAV-GAP — parameter-aware severity, interactions, and empirical Gap: factual evidence

**Design.** Original UVL features and constraints remain unchanged. The formal measurement base is 200 P × 20 D on all 1,610 VisDrone2019-DET Test-dev images per pair. Historical D04 records with identical recipes, weights and image-bootstrap identities supplement the matched contrasts only. 30 of 30 new D04 cells were accepted; GPU supervised wall time 0.888 h. No new detector training. Existing 60-cell and 40-cell frozen validation were not rerun or used for model selection.

**Parameter evidence.** A level is compared only with its exact absent/Normal background. The 25-leaf severity dictionary retains actual numeric parameters, distinct exposure branches, and binary or two-level factors. Contexts, rather than detector rows, count as P support. The summary below shows available D04 matched levels with at least five backgrounds; image-bootstrap CIs are conditional on tested contexts.
| leaf | P_contexts | mean | CI_low | CI_high | coverage |
| --- | --- | --- | --- | --- | --- |
| Defocus_r3 | 19 | -5.564 | -6.495 | -4.880 | PREFERRED |
| Motion_k7 | 10 | -5.070 | -5.908 | -4.490 | PREFERRED |
| Gauss_s15 | 16 | -2.067 | -2.473 | -1.666 | PREFERRED |
| Shot_low | 5 | -1.775 | -2.215 | -1.358 | EXPLORATORY |
| JPEG_q25 | 5 | -1.572 | -1.885 | -1.245 | EXPLORATORY |
| Downscale_x2 | 7 | -1.519 | -1.915 | -1.201 | EXPLORATORY |
| JPEG_q50 | 7 | -1.203 | -1.446 | -0.910 | EXPLORATORY |
| Haze_light | 10 | -1.118 | -1.378 | -0.868 | PREFERRED |

**Four-corner interactions.** A preselected set of eight level pairs was assessed. Additional legal configurations were chosen by completion of missing corners, never by AP; only D04 was added. No missing corner was fabricated.
| pair | initial | final | coverage | interaction_pp | image_CI_low | image_CI_high | dominance_mean_pp | floor_blocks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gauss_s15 × JPEG_q75 | 1 | 5 | EXPLORATORY | -0.226 | -0.440 | 0.012 | -0.427 | 0 |
| Gauss_s15 × JPEG_q25 | 1 | 2 | INSUFFICIENT | 0.868 | 0.447 | 1.288 | -0.676 | 0 |
| Motion_k7 × Gauss_s5 | 1 | 5 | EXPLORATORY | -0.029 | -0.258 | 0.137 | -0.186 | 0 |
| Motion_k21 × Haze_dense | 0 | 1 | INSUFFICIENT | 2.793 | 2.451 | 3.359 | -0.087 | 1 |
| Defocus_r3 × Overexposed_mild | 4 | 6 | EXPLORATORY | 0.101 | -0.150 | 0.364 | -0.555 | 0 |
| Downscale_x1_5 × Underexposed_mild | 2 | 5 | EXPLORATORY | -0.043 | -0.269 | 0.170 | -0.125 | 0 |
| Haze_light × JPEG_q75 | 1 | 5 | EXPLORATORY | -0.251 | -0.477 | -0.089 | -0.453 | 0 |
| Shot_low × Underexposed_strong | 1 | 2 | INSUFFICIENT | 0.846 | 0.436 | 1.366 | -1.270 | 0 |

**Prediction.** M0=UVL leaf indicators; M1=parameter/severity representation; M2=fixed P×P and P×D terms. Five P-grouped outer folds with inner group calibration; models did not see the original frozen validation outcomes. 90% prediction intervals were calibrated using maxima of per-P residuals across 20 D.
| model | estimator | MAE_pp | RMSE_pp | interval_coverage | group_simultaneous_coverage | interval_width_pp |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | Ridge | 0.809 | 1.274 | 0.960 | 0.885 | 4.174 |
| M0 | RF | 0.802 | 1.553 | 0.950 | 0.880 | 5.035 |
| M1 | Ridge | 0.809 | 1.274 | 0.960 | 0.885 | 4.182 |
| M1 | RF | 0.533 | 1.084 | 0.934 | 0.885 | 3.442 |
| M2 | Ridge | 0.742 | 1.192 | 0.960 | 0.890 | 4.371 |
| M2 | RF | 0.518 | 1.075 | 0.947 | 0.890 | 3.327 |

**Gap.** Primary threshold 10%; 3/5/7% sensitivity. AP-only and device-specific joint results are separated. A P-level classification refers only to the measured 20D portfolio.
| threshold | oracle | COVERED | GAP | UNCERTAIN |
| --- | --- | --- | --- | --- |
| 3 | AP | 38 | 155 | 7 |
| 3 | JOINT | 37 | 155 | 8 |
| 5 | AP | 28 | 168 | 4 |
| 5 | JOINT | 26 | 169 | 5 |
| 7 | AP | 14 | 175 | 11 |
| 7 | JOINT | 13 | 177 | 10 |
| 10 | AP | 3 | 189 | 8 |
| 10 | JOINT | 3 | 190 | 7 |

**Augmentation.** Retained matched one-epoch training (17 arms, 189 trained-weight evaluations). Observed NoiseAug/HazeAug gains on two configuration holdouts do not establish confirmed 10% P-level Gap closure. UAVDT class/ignore and metadata mismatch prevented comparable detection evaluation.

**Limits.** Controlled synthetic exposures are not calibrated natural conditions; representation features encode existing leaves, not new physical information. Repeated images across P and multiple D are not independent P observations. Multi-seed formal 100-epoch training and full paired post-training evaluation remain incomplete. No additional GPU work is required for this closeout. The author should verify the factual evidence and write the paper's interpretation.
