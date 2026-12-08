# UAVDT real-world external evaluation

Full official labeled DET test: 16,592 frames, 20 sequences, 375,884 vehicle GT boxes. Retained original toolkit GT/ignore; exclude 50 SOT sequences. All target identities/categories matched local export; original GT resolves five coordinate differences. D04 YOLO26s checkpoint 1b3861902e01416f199f2242cb43618f7680848cabf5f5df9546f2b404f0c488, FP32 I1280, native10 NMS, collapsed car/truck/bus only; no target-domain training or tuning.

Official-equivalent VOC AP@IoU .70 and strict ignore containment; Python port reproduced archived official FRCNN full PR exactly. Sequence-level cluster bootstrap 200 draws where supported; limited sequence groups.
| group | condition | sequence_count | images | GT | AP70_pct | AP70_CI_low | AP70_CI_high | recall70_pct | FP_per_image | evidence_strength |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overall | ALL | 20 | 16592 | 375884 | 33.446 | 15.454 | 52.957 | 49.338 | 275.533 | SEQUENCE_CLUSTER_ESTIMATE |
| weather | daylight | 12 | 9376 | 220115 | 45.043 | 32.842 | 58.414 | 60.394 | 321.604 | SEQUENCE_CLUSTER_ESTIMATE |
| weather | fog | 3 | 2181 | 109488 | 4.309 | 1.779 | 54.114 | 17.174 | 189.994 | FEW_SEQUENCES_LIMITED |
| weather | night | 5 | 5035 | 46281 | 53.756 | 38.709 | 78.952 | 72.846 | 226.794 | SEQUENCE_CLUSTER_ESTIMATE |
| altitude | high alt | 2 | 1680 | 104466 | 1.741 | 1.558 | 3.300 | 8.914 | 397.494 | FEW_SEQUENCES_LIMITED |
| altitude | low alt | 8 | 6987 | 99867 | 61.403 | 54.323 | 73.764 | 76.290 | 222.212 | SEQUENCE_CLUSTER_ESTIMATE |
| altitude | medium alt | 10 | 7925 | 171551 | 40.166 | 23.855 | 57.824 | 58.264 | 296.689 | SEQUENCE_CLUSTER_ESTIMATE |

Normalized quartiles are frozen from VisDrone Val vehicle size, not native Tiny bins. Supplementary object strata use explicit non-target neutral scoring; COCO AP is not claimed.
| real_condition | reference | related_VD_factor | AP70_difference_pp | CI_low | CI_high | N_seq_condition | N_seq_reference | direction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fog | daylight | Haze | -40.734 | -52.420 | 14.473 | 3.000 | 12.000 | LOWER |
| night | daylight | Underexposure/LowLight | 8.714 | -8.956 | 36.202 | 5.000 | 12.000 | HIGHER |
| high alt | low alt | Small object scale | -59.662 | -72.115 | -51.804 | 2.000 | 8.000 | LOWER |

The crosswalk is qualitative; no numeric FM_P or M2 transfer. Weather, altitude, view and size co-vary. Actual hardware NVIDIA GeForce RTX 4060 Laptop GPU, 9.47 supervised minutes, peak 88 C.
Sources: [UAVDT official](https://sites.google.com/view/grli-uavdt/), [ECCV paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf).
