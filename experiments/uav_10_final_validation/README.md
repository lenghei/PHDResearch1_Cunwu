# UAV-10 final configuration-holdout validation

No training. A maximum of 60 new Test-dev cells, 1,610 images per cell, and
200 image-bootstrap draws per cell. The original UAV-08 frozen random forest
and decision tree are used verbatim; the later severity-aware models are not used.

The 12 selected configurations are drawn from the sealed FlamaPy BDD catalog
after excluding all indexed historical and UAV-08 configuration identities.
Six uniformly sampled P are followed by two low-score, two 7–10% boundary,
and two predicted PASS/UNCERTAIN candidates. V05 and V11 are frozen full-20D
cases. This is configuration holdout, not independent-image validation.

## Existing preparation

The immutable local freeze is at:
`datasets/local_runs/uav_10_final_validation/frozen_20261207_v3`.

- 24 primary D04/D19 cells, 36 additional full-scope cells.
- Original threshold 10%; sensitivity 3%, 5%, 7%. The author's 7% focus is documented.
- All 20 detector checkpoint identities verified; 7 distinct models and 36 pixel/GT checks passed.
- The original eight U configurations and the historic exposure inventory are excluded.
- Full historical raw-receipt checks, original grouped OOF comparisons, and paired training-draw recomputations are retained.

## Execution

Use the existing `.venv` (Ultralytics 8.4.61) and the exact previously accepted
TensorRT engine, LEAF, SAHI, TTA and preprocessing adapters. The launcher enforces
a new frozen-SHA-bound authorization, six-hour maximum, complete budget, physical
cooling confirmation, power, free RAM >=10 GiB, GPU/device admission, disk reserve,
and the unchanged immediate 90 C / sustained 87 C thermal stops. No automatic retries,
no substitutions, no additional P or training. An operational host admission may
block the first launch.

From the project root, **only after host admission and an unexpired authorization**:

```powershell
$base = "datasets/local_runs/uav_10_final_validation"
$f = "$base/frozen_20261207_v3"
$e = "$base/execution_20261207_60cell"
.venv/Scripts/python.exe -B main/experiments/uav_10_final_validation/execute.py --frozen $f --out $e --authorization "$f/AUTHORIZATION.json"
```

## CPU analysis

```powershell
.venv_flamapy/Scripts/python.exe -B main/experiments/uav_10_final_validation/postprocess.py --frozen $f --execution $e --out "$base/final_analysis"
.venv_flamapy/Scripts/python.exe -B main/experiments/uav_10_final_validation/augmentation.py --out "$base/final_analysis"
.venv_rq4/Scripts/python.exe -B main/experiments/uav_10_final_validation/figures.py --frozen $f --results "$base/final_analysis" --out "$base/final_analysis/paper_figures"
```

The analysis admits only real sealed COMPLETE receipts, does not generate
synthetic metrics, and omits final 60-cell / combined 40-cell files unless their
required measured count is reached. Full-20D comparison is limited to complete
same-device shared-pixel cases. Prepared and measured files are distinguished.

Do not publish local execution paths, weights, raw predictions or private logs.
