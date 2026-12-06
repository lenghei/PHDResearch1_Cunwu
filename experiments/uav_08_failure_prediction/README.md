# Variability-based failure prediction

Grouped prediction uses the sealed 200 P × 20 D Test-dev measurements. Historical interventions are analyzed separately. The full-space results are predictions for the sampled 20 D, not measured gap prevalence.

## Reproduce

From the local project root, choose a new output directory (outside Git):

```powershell
$out = "datasets/local_runs/uav_08_failure_prediction/reproduce_001"
New-Item -ItemType Directory -Path $out
$p = "main/experiments/uav_08_failure_prediction"
.venv_flamapy/Scripts/python.exe -B main/experiments/uav_04_sampling/bdd_catalog.py main/experiments/uav_02_fmp/fm_p.uvl "$out/FMP_BDD_CATALOG.json" --seed 20261206 --size 100
.venv_flamapy/Scripts/python.exe -B "$p/predict.py" --out $out
.venv_flamapy/Scripts/python.exe -B "$p/history.py" --out $out
.venv_flamapy/Scripts/python.exe -B "$p/guide.py" --out $out
.venv_rq4/Scripts/python.exe -B "$p/figures.py" --out $out
$env:CUDA_VISIBLE_DEVICES = "-1"
.venv_rq4/Scripts/python.exe -B "$p/validate20.py" --check --frozen $out
.venv_flamapy/Scripts/python.exe -B "$p/test_cpu.py" --out $out
```

Use the accepted local BASE_4000 and UAV-07 archives, including the model library. The raw datasets, predictions and weights are not bundled. Scikit-learn 1.9.1 is used for the CPU models. New local YOLO work uses Ultralytics 8.4.210 in `.venv_rq4`; past runs retain their recorded versions.

## Frozen validation

Eight previously unmeasured configurations in the indexed corpus give 16 D04/D19 cells and four paired augmentation cells. A separate authorization bound to the frozen prediction SHA, a deadline, thermal clearance and a resource check are required. The worker preserves the 90°C immediate and 87°C sustained stops. No training or retries.

Only run `validate20.py --frozen ... --out ... --authorization ...` after admission. Use `summarize_validation.py --frozen ... --execution ...` to analyze sealed cells. Joint latency is device-specific; historical Test-dev images were previously exposed.
