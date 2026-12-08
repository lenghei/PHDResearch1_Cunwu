# VM51 — parameter severity and interaction closeout

This extension of the original RQ1–RQ4 analyses exact matched single-factor and four-corner comparisons, measured detector configuration effects, and new **CPU-only** M0/M1/M2 learning comparisons. The primary 200P × 20D matrix and frozen UAV-08/UAV-10 validation remain unchanged. A bounded D04-only matched-corner supplement is held separately and never included in primary model fitting.

## Reproduce from retained measurements (no GPU)
From the project root:
```powershell
.\.venv\Scripts\python.exe -B main\experiments\vm51_parameter_severity\reproduce_cpu.py --source datasets\local_runs\vm51_parameter_severity\final_severity_20261208 --out datasets\local_runs\vm51_parameter_severity\reproduced_unique --hours 48
```
The primary environment supplies pandas, NumPy, Matplotlib; `.venv_flamapy` supplies scikit-learn, FlamaPy and PySAT. Existing archival raw receipts are required. Figure generation is in `figures.py`; never overwrite a sealed RunID. The supplemental executor `execute_supplement.py` was derived from the prior accepted supervised runner; it is archival and must not be restarted or its authorization reused.

All AP deltas are percentage points. Intervals are paired-image conditional intervals; P context counts are separate. Severity ordinals are branch-specific, not one physical scale. The original 10% primary threshold and 3/5/7% sensitivities remain. D04-only supplements cannot establish a 20D P-level Gap. UAVDT class/annotation mismatch remains blocked. No new YOLO training.
