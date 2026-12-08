# VM53 — Final prospective severity and calibration validation
## Scientific design
200 previously unseen known legal P configurations: rounds A and B each 100, D04 YOLO26s T1280/I1280, FP32 batch 1, native10, original Test-dev 1,610 images, 200 paired image bootstrap. Both P cohorts selected and SAT checked before A, with all original model predictions saved. Historical singleton P were exhausted, so the extension uses exact matched backgrounds, dual/multiple degradations, 16 planned three-factor cubes and predicted boundary conditions. No AP-based replacement of either cohort. Original M0/M1/M2 regressors reused; historical-only Tree/RF classifiers trained by canonical 160/40 P split. A-only probability calibration and 90% split-conformal radius fixed before B; B is never used for training.
10% Tiny AP primary, 3/5/7% sensitivities. AP-based and joint 100 ms Oracle separate, including UNCERTAIN. New configuration holdout is not independent images or population inference. VM52 UAVDT raw predictions reused, no additional UAVDT GPU work; supplemental 101-point vehicle AP under original ignore, normalized Val-derived area bins (not VisDrone native sizes). RQ4 uses prior matched one-epoch arms, not a claim of full RQ4.

## Entries
- `audit.py`: historical receipt/source verification.
- `design.py`: fixed sampling and historical model predictions.
- `validate_sat.py`: FlamaPy/PySAT audit.
- `execute_round.py`: existing GPU supervisor adaptation; one D04 only, exact image protocol and hard thermal/clock protection.
- `rounds.py`: freeze, verified collection and A-only calibration.
- `continue_pipeline.py`: one-time accepted preflight continuation; original 48h / 24h limits, no retry.
- `analysis.py`: CPU matched comparisons, paired intervals and calibration assessment.
- `uavdt_replay.py`: CPU supplemental COCO-style replay, no inference.
- `final_figures.py`: 10 paper figures from actual CSV.
- `finish.py`: bounded finalizer, bilingual report, evidence and SHA.
The historical run is immutable once sealed. Do not rerun the GPU entrypoints or reuse the frozen authorization. No remote operations.

## CPU reproduction
The project root is the directory containing `main`, `datasets` and `.venv`. Copy the small frozen/accepted tables to a **new** working directory, leaving raw receipts at the preserved paths. Run:
```powershell
.venv/Scripts/python.exe -B main/experiments/vm53_final_severity_validation/analysis.py --out <new-working-dir>
.venv/Scripts/python.exe -B main/experiments/vm53_final_severity_validation/uavdt_replay.py --out <new-working-dir>
.venv/Scripts/python.exe -B main/experiments/vm53_final_severity_validation/final_figures.py --out <new-working-dir>
```
Inputs: parameter_severity_mapping.csv, MATCHED_TRIPLE_PLAN.csv, round_A/B_results.csv and round_A/B_predictions.csv from the sealed archive; historical VM50/51/52 receipts. The GPU environment is Ultralytics 8.4.61 with PyTorch 2.6.0+cu124; ML imports scikit-learn/joblib from .venv_flamapy; independent SAT uses .venv_flamapy. No GPU initialization in analysis.
