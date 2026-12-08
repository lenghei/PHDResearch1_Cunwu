# VM52 — Severity, interactions and UAVDT external validation

This final experiment reconciles the accepted VM51 corrected 40-P D04 supplements and 200P x 20D primary VisDrone Test-dev results. Only new external UAVDT DET inference was performed. It used the complete 20-sequence 16,592-frame official annotated test set, original GT/ignore and frozen D04 YOLO26s T1280/I1280 FP32.
The shared car/truck/bus vehicle AP at IoU .70 is official-equivalent VOC AP, not VisDrone native10 AP50:95. Sequence cluster bootstrap is separate from VisDrone image bootstrap.

## Code

- `uavdt_data.py`: admission, official dataset and box-size thresholds.
- `official_metric.py`: official DET Python evaluator and archived FRCNN PR parity.
- `uavdt_execute.py`: exact previously authorized GPU entry point, now closed; do not rerun automatically.
- `uavdt_score.py`: CPU evaluation from original prediction NPZ/receipts; sequence bootstrap.
- `reconcile.py`: source-SHA reconciliation of VisDrone evidence; no refitting.
- `figures.py`: PNG 300 dpi, PDF, SVG and data CSV.
- `reports.py`: bilingual factual summaries.
- `reproduce_cpu.py`: fresh output CPU-only reproduction that checks archived numerical results.
- `seal.py`: final archive and public aggregate export (one-time use; no network).

## Reproduce without a GPU

From the project root in PowerShell, with the local project virtual environment (Python 3.11, NumPy 2.4.6, pandas, SciPy, Matplotlib, Pillow):

```powershell
$src = "datasets/local_runs/vm52_external_validation/closeout_v2_20261208T133400"
$code = "main/experiments/vm52_external_validation"
.venv/Scripts/python.exe -B "$code/reproduce_cpu.py" --source $src --out "datasets/local_runs/vm52_external_validation/reproduction_new"
```

Use a fresh output directory each time. Archive must remain accessible; it contains the original prediction receipts and GT manifests. The script does not change the archived run and does not retrain or infer. For only regenerating the ten figures in an existing *reproduction* directory:

```powershell
.venv/Scripts/python.exe -B "$code/figures.py" --out "datasets/local_runs/vm52_external_validation/reproduction_new"
```

All source paths and SHA256 values are retained in the private archive. Public aggregates in `reports/results/vm52_external_validation/closeout_v2_20261208T133400` include figure source CSVs but not raw images, predictions, weights, or annotated per-object records. Public figure sources alone support the plots, while a full numerical replay requires the local archive. No new GPU authorization is granted by this README.

Original primary oracle Tiny AP50:95 10% and 100 ms; 3/5/7% sensitivity; unknown-P prediction does not imply independent images. Formal 100-epoch retraining, full-population coverage, and external numerical AP prediction remain unestablished.
