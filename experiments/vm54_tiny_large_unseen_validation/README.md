# VM54 — Tiny and Large AP validation on 500 previously unseen P

## Design
- D04 YOLO26s T1280/I1280, FP32 batch 1, native10, 1,610 original VisDrone Test-dev images.
- 500 unseen valid canonical P (706 known historical P excluded, 5,722 available configuration receipts checked including original 300 prospective P).
- 250 uniform, 125 lower-complexity, 75 predicted Tiny boundary, 50 predicted Large quintiles; report strata separately.
- Original Tiny M0/M1/M2 point predictors and A-only calibration frozen. Large regressors use the same fixed features/hyperparameters and original 160-fit/40-calibration P groups; additional A-only 100-P interval calibration. No B, C or VM54 labels used for fitting/calibration or selection.
- AP is AP50:95 in percent; 90% model-prediction intervals are distinct from 95% image-bootstrap CI. Original Tiny thresholds 3/5/7/10%, 100 ms joint oracle unchanged. No arbitrary Large pass threshold or full FM_D Gap claim.
- New dedicated 48 h GPU authorization, original VM53 ledger preserved, no retry, no new YOLO training. GPU is RTX 4060 Laptop; same historical supervised execution, 90 C immediate and 87 C sustained thermal protection.

## Frozen commands
Executed from project root using existing environments; the sealed run must not be overwritten or its expired authorization reused.

```powershell
$code = "main/experiments/vm54_tiny_large_unseen_validation"
$out = "datasets/local_runs/vm54_tiny_large_unseen_validation/unseen_500p_20261209T205000"
.venv/Scripts/python.exe -B "$code/design_500.py" --out $out
.venv_flamapy/Scripts/python.exe -B "$code/validate_sat_500.py" --out $out
.venv/Scripts/python.exe -B "$code/run_500.py" --out $out --prepare
.venv/Scripts/python.exe -B "$code/run_500.py" --out $out --execute
.venv/Scripts/python.exe -B "$code/analyze_500.py" --out $out --wait
```

The actual frozen model, selection manifests, prediction SHA, raw prediction receipts, GT and timing logs remain in the private local run. Public summary tables and figures are generated from these records. No Git push.
