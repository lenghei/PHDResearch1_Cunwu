# Final research closeout (VM50)

CPU-only evidence consolidation. No training, inference, rule refit, threshold change or new experiment. It preserves the original UVLs, archived 4,000-pair matrix, the frozen UAV-08/UAV-10 protocol, and the one-epoch RQ4 studies.

## Reproduction

From the project root (the repository is the `main/` subdirectory):
```powershell
.\.venv\Scripts\python.exe -B main\experiments\vm50_final_research_closeout\run.py --out datasets\local_runs\vm50_final_research_closeout\reproduction_unique --hours 24
```

Use the original archived runs and three existing environments:
- `.venv`: pandas, NumPy, Matplotlib, PyYAML; raw SHA, figures, audits.
- `.venv_flamapy`: FlamaPy UVL / BDD / PySAT, joblib, NumPy and the frozen estimator dependencies.
- `.venv_rq4`: pypdf and the citation-identifier check.

The audit expects the original project/dataset paths and historical source receipts, including the second-computer handoff. Do not replace a missing source with an unrelated evaluation. The source evidence and outputs are indexed by SHA256. The public result folder contains compact, non-sensitive result summaries, not models or raw detections. The detailed local report resides under `datasets/local_runs/vm50_final_research_closeout/final_closeout_20261207/` and the author-facing reports under `datasets/reportcn/`.

The 10% threshold remains primary; 3/5/7% are sensitivity analyses. P-level Gap is restricted to a measured portfolio. Configuration holdout reuses the same Test-dev images; it is not independent-image validation. UAVDT is blocked by class/annotation semantics. RQ4 is a matched one-epoch continuation pilot, not the formal 100-epoch study.
