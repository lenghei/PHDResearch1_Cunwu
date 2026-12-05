# Week 6 · Empirical Gap

From the outer project root, set `$plan` to the original research plan PDF:

```powershell
& ./.venv/Scripts/python.exe -B main/code/tools/uav_week01_06.py --week 6 --plan $plan
```

The CPU audit reports the formal status and threshold sensitivity on the measured development subset.

```powershell
& ./.venv/Scripts/python.exe -B main/experiments/uav_06_gap_analysis/validate_static_gap.py
```

The second command checks 84 historical VM36 measurements, compares the static rules against confirmed performance on 21 development conditions, and verifies the earlier LEAF-N resolution comparison. [Results and scope](../../reports/results/uav_06_gap_analysis/).

After the two-checkpoint pilot finishes, pass its execution directory to the CPU summary:

```powershell
& ./.venv/Scripts/python.exe -B main/experiments/uav_06_gap_analysis/summarize_pilot1280.py $execution
```

The summary requires all ten sealed cells and matching image order, shared per-condition GT and pixel receipts, and common bootstrap draws. It reports overall and size-bin metrics, paired losses from Normal, and Gap status for the two evaluated detectors.

## Multi-machine campaign analysis

From the outer project root, run the merger with the original sealed results and the copied second-computer data:

```powershell
& ./.venv/Scripts/python.exe -B main/experiments/uav_06_gap_analysis/merge_4000.py --root . --new-root <second-project> --out <new-analysis-directory>
```

The merger checks both frozen plans, receipts, transferred raw SHA256 and per-P pixel identity. It retains missing and quarantined cells explicitly. Figures and the verified CSVs exclude quarantined cells; latency remains hardware- and cache-specific. The script performs no inference.

## Held-out rule diagnostic

Use the FlamaPy environment with scikit-learn. The classifiers use only selected P and D leaves, keep P groups disjoint, and report unsafe PASS predictions.

```powershell
& ./.venv_flamapy/Scripts/python.exe -B main/experiments/uav_06_gap_analysis/learn_gap_constraints.py --matrix $matrix --out $newOutput --scope full20
```

Use `common19` only for an explicitly incomplete preview. The candidate-region counter accepts the frozen UVL and P results, and writes a separate counting model; it does not assert unsampled empirical Gap.

```powershell
& ./.venv_flamapy/Scripts/python.exe -B main/experiments/uav_06_gap_analysis/count_candidate_gap_regions.py --uvl main/experiments/uav_02_fmp/fm_p.uvl --p-results $pResults --out $newOutput
```
