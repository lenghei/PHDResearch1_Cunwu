# Final VM51 matched-corner followup

Accepted 10/10 new D04 cells; 16,100 Test-dev image evaluations; 24.24 minutes supervised GPU; peak 79 C. Cumulative 40 new P, no new training, no original matrix reruns.

| pair | before_contexts | after_contexts | mean | CI_low | CI_high |
| --- | --- | --- | --- | --- | --- |
| Gauss_s15 × JPEG_q25 | 2 | 3 | 0.906 | 0.588 | 1.270 |
| Motion_k21 × Haze_dense | 1 | 3 | 5.278 | 4.842 | 5.987 |
| Underexposed_strong × Shot_low | 2 | 4 | 0.263 | 0.037 | 0.564 |
| Gauss_s15 × JPEG_q75 | 5 | 5 | -0.226 | -0.440 | 0.012 |
| JPEG_q75 × Haze_light | 5 | 5 | -0.251 | -0.477 | -0.089 |
| Motion_k7 × Gauss_s5 | 5 | 5 | -0.029 | -0.258 | 0.137 |
| Underexposed_mild × Downscale_x1_5 | 5 | 5 | -0.043 | -0.269 | 0.170 |
| Overexposed_mild × Defocus_r3 | 6 | 6 | 0.101 | -0.150 | 0.364 |

| cohort | model | P | MAE_pp | RMSE_pp | interval_coverage |
| --- | --- | --- | --- | --- | --- |
| FIRST_30 | M0 | 30 | 1.335 | 1.906 | 1.000 |
| FIRST_30 | M1 | 30 | 1.113 | 1.534 | 0.833 |
| FIRST_30 | M2 | 30 | 1.028 | 1.335 | 0.800 |
| FOLLOWUP_10 | M0 | 10 | 3.503 | 5.119 | 0.700 |
| FOLLOWUP_10 | M1 | 10 | 2.388 | 3.082 | 0.400 |
| FOLLOWUP_10 | M2 | 10 | 2.194 | 2.963 | 0.700 |
| CUMULATIVE_40 | M0 | 40 | 1.877 | 3.045 | 0.925 |
| CUMULATIVE_40 | M1 | 40 | 1.432 | 2.035 | 0.725 |
| CUMULATIVE_40 | M2 | 40 | 1.319 | 1.879 | 0.775 |

Only D04 supplements; no full20D gap claim. Frozen models were not fitted on followup outcomes. Operational context targets remain unmet for some pairs.
