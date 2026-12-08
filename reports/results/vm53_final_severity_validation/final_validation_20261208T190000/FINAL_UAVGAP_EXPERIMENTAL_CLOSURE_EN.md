# UAV-GAP Final experimental closure — VM53
Prospective configuration experiment: A 100/100, B 100/100, 322,000 image evaluations. Actual machine RTX 4060 Laptop, supervised 8.075 hours; no new YOLO training.
| RQ | status | evidence | limitation |
| --- | --- | --- | --- |
| RQ1 | PASS | Original FM_P/FM_D SHA, 46,368 / 635,904 logical; 200 selected P independently SAT checked; tested scope | Not empirical evaluation of all logical D; author assumptions not physically calibrated |
| RQ2 | PARTIAL | Original 4000 and VM51 40 D04 plus 200 new D04 P; matched singles/pairs/triples | Observed contexts only; no full space causal inference |
| RQ3 | PARTIAL | Grouped original prediction; A 100/100 calibration and B 100/100 frozen confirmation, UAVDT 20 complete sequences | Same Test-dev images, purposeful strata, no validated numerical UAVDT FM_P mapping; external Oracle ABSTAIN |
| RQ4 | PARTIAL | 17 one-epoch arms and 189 post-training cells, matched augmentation effects and Gap transitions | Formal 100 epochs and full original 200P post-retraining reevaluation not complete; no confirmed original 10% portfolio closure |

Mild/moderate/severe are parameter levels within each branch, not AP-derived scores. Complete matched four/eight-corner blocks preserve shared image identities and 200 draws. 
| leaf | severity_label | contexts | baseline_mean | degraded_mean | mean_delta_pp | CI_low | CI_high | new_context_pairs | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Motion_k15 | moderate | 12 | 8.439 | 0.310 | -8.129 | -9.399 | -7.387 | 8 | PREFERRED |
| Motion_k7 | mild | 24 | 7.008 | 1.939 | -5.069 | -5.851 | -4.491 | 14 | PREFERRED |
| Defocus_r3 | lower | 41 | 6.553 | 2.074 | -4.479 | -5.248 | -3.994 | 20 | PREFERRED |
| Motion_k21 | severe | 20 | 4.493 | 0.102 | -4.391 | -4.993 | -4.050 | 12 | PREFERRED |
| Defocus_r6 | higher | 20 | 4.297 | 0.192 | -4.105 | -4.681 | -3.738 | 19 | PREFERRED |
| Gauss_s30 | severe | 14 | 4.816 | 1.340 | -3.476 | -4.023 | -3.082 | 12 | PREFERRED |
| Shot_high | higher | 2 | 4.116 | 1.297 | -2.819 | -3.425 | -2.356 | 1 | INSUFFICIENT |
| Haze_dense | higher | 21 | 3.323 | 1.183 | -2.140 | -2.423 | -1.944 | 13 | PREFERRED |
| Gauss_s15 | moderate | 31 | 6.306 | 4.215 | -2.092 | -2.518 | -1.734 | 14 | PREFERRED |
| LowLight | low_light | 1 | 7.287 | 5.565 | -1.721 | -2.282 | -1.194 | 0 | INSUFFICIENT |
| Overexposed_strong | strong_over | 25 | 5.503 | 3.801 | -1.702 | -2.058 | -1.455 | 24 | PREFERRED |
| Shot_low | lower | 26 | 3.880 | 2.193 | -1.687 | -1.954 | -1.498 | 17 | PREFERRED |
| Downscale_x2 | higher | 19 | 6.532 | 5.029 | -1.503 | -1.945 | -1.168 | 12 | PREFERRED |
| JPEG_q25 | severe | 25 | 3.489 | 2.335 | -1.154 | -1.373 | -0.945 | 18 | PREFERRED |
| Haze_light | lower | 26 | 5.747 | 4.718 | -1.029 | -1.195 | -0.808 | 16 | PREFERRED |
| JPEG_q50 | moderate | 25 | 4.805 | 3.972 | -0.833 | -1.004 | -0.675 | 18 | PREFERRED |
| Underexposed_strong | strong_under | 20 | 4.477 | 3.657 | -0.819 | -1.070 | -0.667 | 11 | PREFERRED |
| Overexposed_mild | mild_over | 15 | 6.088 | 5.587 | -0.501 | -0.612 | -0.356 | 1 | PREFERRED |
| Underexposed_mild | mild_under | 17 | 6.522 | 6.195 | -0.327 | -0.423 | -0.223 | 4 | PREFERRED |
| JPEG_q75 | mild | 38 | 5.330 | 5.046 | -0.284 | -0.357 | -0.216 | 15 | PREFERRED |
| Downscale_x1_5 | lower | 29 | 5.092 | 4.846 | -0.247 | -0.448 | -0.050 | 14 | PREFERRED |
| Gauss_s5 | mild | 30 | 4.846 | 4.622 | -0.224 | -0.319 | -0.127 | 20 | PREFERRED |
| Rain | present_only | 15 | 2.842 | 2.771 | -0.071 | -0.112 | -0.013 | 11 | PREFERRED |
| RollingShutter | present_only | 12 | 0.895 | 1.153 | 0.258 | 0.136 | 0.402 | 11 | PREFERRED |

## Frozen prediction and A-only calibration
| round | version | model | n | MAE_pp | RMSE_pp | coverage90 | mean_width_pp | MAE_low | MAE_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | ORIGINAL | M0 | 100 | 1.675 | 2.492 | 1.000 | 9.555 | 1.298 | 2.049 |
| A | ORIGINAL | M1 | 100 | 1.082 | 1.652 | 0.810 | 3.153 | 0.840 | 1.320 |
| A | ORIGINAL | M2 | 100 | 1.329 | 1.868 | 0.740 | 3.331 | 1.059 | 1.588 |
| B | A_CALIBRATED | M0 | 100 | 2.279 | 3.274 | 0.830 | 6.144 | 1.835 | 2.760 |
| B | A_CALIBRATED | M1 | 100 | 1.020 | 1.567 | 0.890 | 3.910 | 0.788 | 1.257 |
| B | A_CALIBRATED | M2 | 100 | 1.381 | 1.862 | 0.900 | 4.987 | 1.129 | 1.623 |
| B | ORIGINAL | M0 | 100 | 2.279 | 3.274 | 0.940 | 9.098 | 1.835 | 2.760 |
| B | ORIGINAL | M1 | 100 | 1.020 | 1.567 | 0.820 | 3.198 | 0.788 | 1.257 |
| B | ORIGINAL | M2 | 100 | 1.381 | 1.862 | 0.650 | 3.377 | 1.129 | 1.623 |
| round | version | model | threshold | n | accuracy | balanced_accuracy | macro_F1 | PASS_precision | PASS_recall | FAIL_recall | false_PASS | unsafe_PASS | actual_PASS | actual_FAIL | actual_UNCERTAIN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | ORIGINAL | M2 | 3 | 100 | 0.870 | 0.763 | 0.751 | 0.789 | 0.882 | 0.907 | 3 | 4 | 17 | 75 | 8 |
| A | ORIGINAL | M2 | 5 | 100 | 0.930 | 0.655 | 0.574 | 0.588 | 1.000 | 0.965 | 3 | 7 | 10 | 86 | 4 |
| A | ORIGINAL | M2 | 7 | 100 | 0.880 | 0.690 | 0.455 | 0.143 | 1.000 | 0.945 | 1 | 6 | 1 | 91 | 8 |
| A | ORIGINAL | M2 | 10 | 100 | 0.970 | 0.985 | 0.692 | NA | NA | 0.970 | 0 | 0 | 0 | 99 | 1 |
| A | BASELINE | Always_FAIL | 3 | 100 | 0.750 | 0.333 | 0.286 | NA | 0.000 | 1.000 | 0 | 0 | 17 | 75 | 8 |
| A | BASELINE | Always_FAIL | 5 | 100 | 0.860 | 0.333 | 0.308 | NA | 0.000 | 1.000 | 0 | 0 | 10 | 86 | 4 |
| A | BASELINE | Always_FAIL | 7 | 100 | 0.910 | 0.333 | 0.318 | NA | 0.000 | 1.000 | 0 | 0 | 1 | 91 | 8 |
| A | BASELINE | Always_FAIL | 10 | 100 | 0.990 | 0.500 | 0.497 | NA | NA | 1.000 | 0 | 0 | 0 | 99 | 1 |
| B | A_CALIBRATED | M2 | 3 | 100 | 0.950 | 0.862 | 0.815 | 1.000 | 0.962 | 0.958 | 0 | 0 | 26 | 71 | 3 |
| B | A_CALIBRATED | M2 | 5 | 100 | 0.900 | 0.595 | 0.576 | 0.737 | 0.824 | 0.962 | 3 | 5 | 17 | 79 | 4 |
| B | A_CALIBRATED | M2 | 7 | 100 | 0.880 | 0.500 | 0.494 | NA | 0.000 | 0.953 | 0 | 0 | 3 | 86 | 11 |
| B | A_CALIBRATED | M2 | 10 | 100 | 0.980 | 0.500 | 0.495 | NA | NA | 1.000 | 0 | 0 | 0 | 98 | 2 |
| B | ORIGINAL | M2 | 3 | 100 | 0.900 | 0.953 | 0.766 | 1.000 | 1.000 | 0.859 | 0 | 0 | 26 | 71 | 3 |
| B | ORIGINAL | M2 | 5 | 100 | 0.890 | 0.591 | 0.568 | 0.667 | 0.824 | 0.949 | 3 | 7 | 17 | 79 | 4 |
| B | ORIGINAL | M2 | 7 | 100 | 0.830 | 0.563 | 0.443 | 0.143 | 0.667 | 0.930 | 5 | 12 | 3 | 86 | 11 |
| B | ORIGINAL | M2 | 10 | 100 | 0.930 | 0.719 | 0.593 | NA | NA | 0.939 | 0 | 0 | 0 | 98 | 2 |
| B | BASELINE | Always_FAIL | 3 | 100 | 0.710 | 0.333 | 0.277 | NA | 0.000 | 1.000 | 0 | 0 | 26 | 71 | 3 |
| B | BASELINE | Always_FAIL | 5 | 100 | 0.790 | 0.333 | 0.294 | NA | 0.000 | 1.000 | 0 | 0 | 17 | 79 | 4 |
| B | BASELINE | Always_FAIL | 7 | 100 | 0.860 | 0.333 | 0.308 | NA | 0.000 | 1.000 | 0 | 0 | 3 | 86 | 11 |
| B | BASELINE | Always_FAIL | 10 | 100 | 0.980 | 0.500 | 0.495 | NA | NA | 1.000 | 0 | 0 | 0 | 98 | 2 |

## Real-world evaluation
| group | condition | sequence_count | images | GT | AP70_pct | AP70_CI_low | AP70_CI_high | recall70_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | ALL | 20 | 16592 | 375884 | 33.446 | 15.454 | 52.957 | 49.338 |
| weather | daylight | 12 | 9376 | 220115 | 45.043 | 32.842 | 58.414 | 60.394 |
| weather | fog | 3 | 2181 | 109488 | 4.309 | 1.779 | 54.114 | 17.174 |
| weather | night | 5 | 5035 | 46281 | 53.756 | 38.709 | 78.952 | 72.846 |
| altitude | high alt | 2 | 1680 | 104466 | 1.741 | 1.558 | 3.300 | 8.914 |
| altitude | low alt | 8 | 6987 | 99867 | 61.403 | 54.323 | 73.764 | 76.290 |
| altitude | medium alt | 10 | 7925 | 171551 | 40.166 | 23.855 | 57.824 | 58.264 |
| group | condition | area | sequences | images | GT | AP50_pct | AP50_95_pct | AP50_95_low | AP50_95_high | AR50_95_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | ALL | all | 20 | 16592 | 375884 | 67.054 | 29.744 | 18.509 | 40.938 | 41.723 |
| overall | ALL | Q1_tiny_proxy | 20 | 16592 | 53989 | 29.377 | 6.402 | 2.186 | 11.843 | 26.184 |
| overall | ALL | Q2_small_proxy | 20 | 16592 | 158157 | 56.729 | 16.569 | 9.709 | 30.126 | 27.505 |
| overall | ALL | Q3_medium_proxy | 20 | 16592 | 106850 | 87.378 | 44.537 | 35.818 | 51.844 | 56.433 |
| overall | ALL | Q4_large_proxy | 20 | 16592 | 56888 | 85.572 | 57.630 | 52.375 | 61.488 | 68.374 |
| weather | daylight | all | 12 | 9376 | 220115 | 77.324 | 37.111 | 28.121 | 44.977 | 48.689 |
| weather | fog | all | 3 | 2181 | 109488 | 49.073 | 12.557 | 9.762 | 43.806 | 21.377 |
| weather | night | all | 5 | 5035 | 46281 | 73.178 | 40.712 | 33.823 | 55.948 | 56.729 |
| altitude | high alt | all | 2 | 1680 | 104466 | 39.348 | 9.186 | 6.931 | 9.762 | 16.967 |
| altitude | low alt | all | 8 | 6987 | 99867 | 80.847 | 45.335 | 41.342 | 52.917 | 57.993 |
| altitude | medium alt | all | 10 | 7925 | 171551 | 76.236 | 34.818 | 27.290 | 43.802 | 47.327 |

The real-world vehicle class, IoU metric, and normalized object-size strata are not native VisDrone Tiny. No valid numerical FM_P cross-domain mapping: external rule decisions abstain.
## Targeted augmentation and Gap portfolio
| threshold | portfolio | P | COVERED | GAP | UNCERTAIN | confirmed_closures | guided_incremental_closures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | original_20D | 11 | 10 | 1 | 0 | NA | NA |
| 3 | original_plus_available_control | 11 | 10 | 1 | 0 | NA | NA |
| 3 | expanded_20_plus_available_arms | 11 | 10 | 1 | 0 | 0.000 | 0.000 |
| 5 | original_20D | 11 | 9 | 2 | 0 | NA | NA |
| 5 | original_plus_available_control | 11 | 9 | 2 | 0 | NA | NA |
| 5 | expanded_20_plus_available_arms | 11 | 9 | 1 | 1 | 0.000 | 0.000 |
| 7 | original_20D | 11 | 6 | 3 | 2 | NA | NA |
| 7 | original_plus_available_control | 11 | 6 | 2 | 3 | NA | NA |
| 7 | expanded_20_plus_available_arms | 11 | 8 | 2 | 1 | 0.000 | 0.000 |
| 10 | original_20D | 11 | 2 | 7 | 2 | NA | NA |
| 10 | original_plus_available_control | 11 | 2 | 6 | 3 | NA | NA |
| 10 | expanded_20_plus_available_arms | 11 | 2 | 5 | 4 | 0.000 | 0.000 |

Retained one-epoch matched training evidence is exploratory relative to formal100 training; AP benefit is not closure. 10% is original primary, 3/5/7% are sensitivities. No final B labels are used to update models.
