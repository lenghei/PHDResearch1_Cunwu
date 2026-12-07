# Paper figures

Run `run.py` with Python, pandas, NumPy and Matplotlib. It reads only the compact public CSV tables and generates the figures and hashes.

From the Git root:

```powershell
python -B experiments/uav_08_failure_prediction/paper_figures/run.py
```

Results: [publication bundle](../../../reports/results/uav_08_failure_prediction/final_paper_figures_20261206/).

- Figures 01–02: complete 200 P × 20 D matrix and top 20 Tiny AP cells.
- Figures 03–06, 09–10: measured Gap boundaries, degradation associations and matched setting/dose contrasts.
- Figure 07: frozen predictions versus measured new configurations.
- Figure 08: paired augmentation gains.

The full CSV includes 4,000 measurements. The dashboard registers smaller verified tables. 10% is the primary Tiny threshold; 3%, 5% and 7% are sensitivity analyses.

For local source export, run `export_data.py`, then `additional_figures.py --export-local-source`, then `run.py`. The export checks the sealed source hashes. `local_image_examples.py` requires the local Test-dev archive and sealed predictions; it produces local-only detection illustrations, without inference. No datasets, weights or raw predictions are published here.
