# UAV-GAP — final factual meeting brief

- Two UVL models: 46,368 legal P and 635,904 legal D, counted with FlamaPy. This is logical space, not exhaustive executable coverage.
- 200 sampled P × 20 measured D = 4,000 Test-dev pairs (1,610 images per pair). Fixed primary Tiny AP threshold 10%; 3%, 5%, 7% sensitivity.
- Empirical Gap is conditional on the measured D portfolio and the recorded device latency. It is not the prevalence of the full FM_D space.

| threshold | COVERED | GAP | UNCERTAIN |
| --- | --- | --- | --- |
| 3 | 37 | 155 | 8 |
| 5 | 26 | 169 | 5 |
| 7 | 13 | 177 | 10 |
| 10 | 3 | 190 | 7 |

- Frozen configuration holdouts: 40 primary dual-D cells, MAE 1.635 percentage points; below-1% identification 38/40; 7% joint state accuracy 31/40 with six false PASS predictions among actual FAIL. Prediction intervals covered 30/40. Same Test-dev images, so this is not independent image validation.
- Seventeen one-epoch continuation arms (two models, three seeds, control/all-five and five YOLOv8s ablations); 189 trained-weight evaluations. Targeted gains were measured; no confirmed 10% P-level closure was observed.
- UAVDT inspection was blocked by class/annotation mismatch. The 100-epoch matched study and full post-training P coverage remain incomplete.
- Closeout used only retained results: zero new GPU evaluations or training. The factual evidence is suitable for author review and short-paper writing, with these limitations explicit.
