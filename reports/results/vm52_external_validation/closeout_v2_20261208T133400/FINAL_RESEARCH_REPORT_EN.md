# UAV-GAP — final factual evidence
Original 200 P × 20 D Test-dev campaign retained, cumulative 40 P D04-only matched-corner supplements. No new synthetic or YOLO training work.
**Severity:** actual UVL values and exact matched backgrounds, 95% paired-image CIs:
| leaf | P_contexts | mean | CI_low | CI_high | coverage |
| --- | --- | --- | --- | --- | --- |
| Defocus_r3 | 21 | -5.445 | -6.356 | -4.781 | PREFERRED |
| Motion_k7 | 10 | -5.070 | -5.908 | -4.490 | PREFERRED |
| Motion_k21 | 8 | -4.302 | -4.876 | -3.909 | PREFERRED |
| Haze_dense | 8 | -2.721 | -3.075 | -2.439 | PREFERRED |
| Shot_low | 9 | -2.463 | -2.902 | -2.159 | PREFERRED |
| Gauss_s15 | 17 | -2.042 | -2.427 | -1.658 | PREFERRED |
| Downscale_x2 | 7 | -1.519 | -1.915 | -1.201 | EXPLORATORY |
| JPEG_q25 | 7 | -1.276 | -1.521 | -1.020 | EXPLORATORY |
**Interactions:** complete four-corner DID in pp; 5/8 priority pairs have ≥5 contexts. Three D04 Motion k21 × Haze dense backgrounds produced zero combined Tiny AP, a performance floor, not compensation.
| pair | after_contexts | mean | CI_low | CI_high | coverage |
| --- | --- | --- | --- | --- | --- |
| Overexposed_mild × Defocus_r3 | 6 | 0.101 | -0.150 | 0.364 | EXPLORATORY |
| Underexposed_mild × Downscale_x1_5 | 5 | -0.043 | -0.269 | 0.170 | EXPLORATORY |
| Underexposed_strong × Shot_low | 4 | 0.263 | 0.037 | 0.564 | INSUFFICIENT |
| Motion_k7 × Gauss_s5 | 5 | -0.029 | -0.258 | 0.137 | EXPLORATORY |
| Motion_k21 × Haze_dense | 3 | 5.278 | 4.842 | 5.987 | INSUFFICIENT |
| Gauss_s15 × JPEG_q75 | 5 | -0.226 | -0.440 | 0.012 | EXPLORATORY |
| Gauss_s15 × JPEG_q25 | 3 | 0.906 | 0.588 | 1.270 | INSUFFICIENT |
| JPEG_q75 × Haze_light | 5 | -0.251 | -0.477 | -0.089 | EXPLORATORY |
**Prediction:** point error and interval calibration separate. Neither FIRST30 nor FOLLOWUP10 outcomes calibrate the frozen models.
| cohort | model | MAE_pp | RMSE_pp | interval_coverage | interval_width_pp |
| --- | --- | --- | --- | --- | --- |
| PRIMARY_4000_GROUP_CV | M0 | 0.802 | 1.553 | 0.950 | 5.035 |
| PRIMARY_4000_GROUP_CV | M1 | 0.533 | 1.084 | 0.934 | 3.442 |
| PRIMARY_4000_GROUP_CV | M2 | 0.518 | 1.075 | 0.947 | 3.327 |
| FIRST_30 | M0 | 1.335 | 1.906 | 1.000 | 11.589 |
| FIRST_30 | M1 | 1.113 | 1.534 | 0.833 | 3.752 |
| FIRST_30 | M2 | 1.028 | 1.335 | 0.800 | 3.664 |
| FOLLOWUP_10 | M0 | 3.503 | 5.119 | 0.700 | 10.578 |
| FOLLOWUP_10 | M1 | 2.388 | 3.082 | 0.400 | 3.890 |
| FOLLOWUP_10 | M2 | 2.194 | 2.963 | 0.700 | 3.663 |
| CUMULATIVE_40 | M0 | 1.877 | 3.045 | 0.925 | 11.336 |
| CUMULATIVE_40 | M1 | 1.432 | 2.035 | 0.725 | 3.787 |
| CUMULATIVE_40 | M2 | 1.319 | 1.879 | 0.775 | 3.664 |
**External:** full official UAVDT DET, 20 sequences / 16,592 frames, shared car/truck/bus vehicle, original D04 FP32 I1280. Original GT and ignore; toolkit VOC AP@.70 Python equivalent reproduced archived FRCNN PR exactly. Sequence-cluster intervals, few sequences and confounding limit generalization.
| group | condition | sequence_count | images | GT | AP70_pct | AP70_CI_low | AP70_CI_high | recall70_pct | FP_per_image | evidence_strength |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | ALL | 20 | 16592 | 375884 | 33.446 | 15.454 | 52.957 | 49.338 | 275.533 | SEQUENCE_CLUSTER_ESTIMATE |
| weather | daylight | 12 | 9376 | 220115 | 45.043 | 32.842 | 58.414 | 60.394 | 321.604 | SEQUENCE_CLUSTER_ESTIMATE |
| weather | fog | 3 | 2181 | 109488 | 4.309 | 1.779 | 54.114 | 17.174 | 189.994 | FEW_SEQUENCES_LIMITED |
| weather | night | 5 | 5035 | 46281 | 53.756 | 38.709 | 78.952 | 72.846 | 226.794 | SEQUENCE_CLUSTER_ESTIMATE |
| altitude | high alt | 2 | 1680 | 104466 | 1.741 | 1.558 | 3.300 | 8.914 | 397.494 | FEW_SEQUENCES_LIMITED |
| altitude | low alt | 8 | 6987 | 99867 | 61.403 | 54.323 | 73.764 | 76.290 | 222.212 | SEQUENCE_CLUSTER_ESTIMATE |
| altitude | medium alt | 10 | 7925 | 171551 | 40.166 | 23.855 | 57.824 | 58.264 | 296.689 | SEQUENCE_CLUSTER_ESTIMATE |
| real_condition | reference | AP70_difference_pp | CI_low | CI_high | direction |
| --- | --- | --- | --- | --- | --- |
| fog | daylight | -40.734 | -52.420 | 14.473 | LOWER |
| night | daylight | 8.714 | -8.956 | 36.202 | HIGHER |
| high alt | low alt | -59.662 | -72.115 | -51.804 | LOWER |
Qualitative cross-domain consistency only; no validated numerical FM_P mapping or external M2 prediction. RQ4 retained matched one-epoch continuation, not formal 100-epoch completion or confirmed 10% P-level Gap closure. The primary threshold remains 10%, 3/5/7 sensitivities. The contribution is parameter-aware severity, interaction-based empirical Gap reasoning and evidence-guided detector reconfiguration with external detection evidence and explicit limitations.
