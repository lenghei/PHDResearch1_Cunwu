# Severity-aware prediction refinement

This CPU-only study uses the accepted 200 P × 20 D matrix (1,610 Test-dev
images per cell), the original P-group folds and the archived frozen RF
predictions. It preserves the original 10% analysis and adds an author-focused
7% decision analysis (latency limit 100 ms).

The new feature representation separates degradation dimensions and their
numeric strengths, and includes detector features and interactions. Five
candidate regression methods are compared using nested full-P group folds.
One selection objective minimizes AP MAE; a second penalizes false high-AP
screening predictions four times as much as missed high-AP predictions.
The 7% screen is an AP point-estimate screening tool, not the measured
joint oracle.

## Reproduce

From the project root, using the existing environments and accepted local
archives:

```powershell
.venv_flamapy/Scripts/python.exe -B main/experiments/uav_08_failure_prediction/prediction_refinement/refine.py
.venv_rq4/Scripts/python.exe -B main/experiments/uav_08_failure_prediction/prediction_refinement/analysis_figures.py
```

The first script needs NumPy and scikit-learn 1.9.1; the second needs NumPy,
Pandas and Matplotlib. Neither imports Torch or executes inference.

Results: `main/reports/results/uav_08_failure_prediction/prediction_refinement_20261207/`.
The source manifest records the original measured matrix, folds, predictions
and validation receipts by SHA256. Figure scripts also verify the public inputs.
Figures include the ranked 200-P parameter map, performance grades, measured
threshold sensitivity, parameter reference, matched D effects and prediction
diagnostics. Three-state measured coverage is distinct from point-based
AP prediction. Parameter intensity levels are ordinal within a degradation
family, not physical calibration or evidence of causal effects.

U01–U08 were examined previously, so the new comparison is post-hoc; no
independent confirmation of the refined model or deployment PASS is claimed.
The test-dev image population is not new. No new detector evaluation or training
is performed. The frozen original predictions and original results remain unchanged.
