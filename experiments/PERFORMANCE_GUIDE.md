# Experiment performance guide

## Evaluation

Use one GPU inference producer and separate CPU scoring processes. A cell consists of one frozen P–D pair over the full image manifest.

    Build shared P cache -> GPU inference -> sealed predictions -> COCO -> bootstrap -> sealed cell
                                   |                GPU proceeds to the next cell             |

- Generate each P once. Store lossless PNG provenance and pixel-verified raw BGR. Preload one subsequent P when RAM and disk permit.
- Preserve the predictor, checkpoint, input resolution, precision, NMS, class mapping, GT, image order and warmup settings.
- Keep prediction extraction and writing ordered. Use lossless gzip level 1; qualify vectorized extraction against the frozen writer before enabling it.
- Start with one inference process. Overlap COCO and bootstrap from previous cells with subsequent inference. COCO must finish before bootstrap for the same cell.
- Use one CPU scorer by default. Admit a second when available RAM is at least 8 GiB and CPU utilization is at most 75%. Pause new work below 3 GiB. These thresholds are the tested Stage 4 laptop policy.
- Use exact sparse image bootstrap with up to 8 threads per scorer. Bound temporary memory from the actual detection population. Reduce threads when memory is limited.
- Use compact, blockwise COCO matching for high-detection workloads. Compare against the normal matcher on identical saved predictions before changing implementations. Select the faster verified end-to-end pipeline.
- Retain completed cells and sealed inference-only receipts after interruption. Re-score saved predictions when possible. Never repeat accepted inference.

The next cell may enter inference while earlier cells are in COCO or bootstrap. Steady-state throughput depends on the slowest stage and contention. Measure sealed cells per hour, not the sum of isolated processing times.

## Training

- Reuse the accepted optimized input pipeline in [VM37 post-cost implementation](experiments_test/vm37_yolo26_rq4/post_cost/).
- Parallelize independent Mosaic auxiliary-image transforms after fixing their IDs and RNG occurrences. Preserve sample order and RNG state.
- Process Gaussian and shot noise in 128-row blocks. Reuse temporary arrays for haze and exposure. Keep float32 arithmetic and exact pixel/RNG semantics.
- Retain workers=0 for the frozen one-epoch study. Historical workers=1/2 tests did not preserve the random sampling and pixel traces. Requalify multiprocessing before use.
- Keep batch size, precision, optimizer, accumulation, resolution, epoch schedule, initialization and augmentation parameters frozen. Use train/validation manifests and fixed EMA checkpoint selection.
- Use one GPU training worker per device. Split independent matched training arms across machines and retain device identity.
- Use the [temperature-aware pacing implementation](uav_07_static_gap_targeted_retraining/thermal_pacing.py) on the laptop when needed. The tested policy adds bounded host waits, triggers cooldown at 82°C and releases at 78°C. Hard stops remain 90°C immediately and 87°C sustained for 30 seconds. Monitor at intervals of at most 2 seconds.
- Estimate training and evaluation cost from completed arms/cells. Admit complete matched groups within the active allocation and available storage.

## Reuse and verification

1. Validate frozen manifests and checkpoint SHA256; reuse exact accepted weights and results.
2. Check device, software environment, available RAM, storage, temperature and active authorization.
3. Run a small CPU parity fixture for any new acceleration. Check pixels, labels, RNG, predictions, COCO metrics and bootstrap draw indices/values.
4. Measure a representative full-cell or full-epoch benchmark. Compare throughput, memory and thermal headroom.
5. Run with sealed outputs, progress logs, resource monitoring and a fixed allocation. Resume from verified receipts.
6. Keep inference and evaluation code unchanged during an active run. Apply implementation changes between sealed cells in a separately recorded continuation.

## Measured reference

| Host / study | Observation |
| --- | --- |
| RTX 4060 laptop, VM37 input benchmark | 74.886 s to 54.389 s; 27.37% reduction in sampled CPU input time; exact sampled traces and numerical regression passed |
| RTX 4060 laptop, local Stage 5 ablations | 50 cells in 7,814.45 s, including setup and scoring (156.29 s/cell) |
| RTX 4060 laptop, Stage 4 handoff, 2026-12-06 | First 9 inference cells averaged 86.15 s; first 7 accepted cells had a mean completion interval of 97.55 s |

The Stage 4 values are an interim measurement. Complex prediction populations and cache generation affect throughput. The VM37 input benchmark is not a full-epoch speedup measurement.

## Entry points and sources

- [Evaluation supervisor](uav_05_evaluation/testdev_supervisor.py), [adaptive scoring](uav_05_evaluation/adaptive_cpu_scoring.py).
- [Staged serial evaluation](uav_07_static_gap_targeted_retraining/eval_worker_serial.py), [split evaluation](uav_07_static_gap_targeted_retraining/eval_worker_split.py), [single-scorer bootstrap](uav_07_static_gap_targeted_retraining/score_single_optimized.py).
- [Training worker](uav_07_static_gap_targeted_retraining/train_worker.py), [paced training worker](uav_07_static_gap_targeted_retraining/train_worker_paced.py).
- The Stage 4 portable handoff includes the faster two-scorer profile, compact COCO matcher, raw cache and bounded parallel bootstrap. Use its verified source tree and assignment; the laptop-specific settings require requalification on other hardware.
- Run the handoff's `continue_on_4060.py --verify-only` before `--execute --gpu 4060`. Use a short Windows execution path. Record the applicable deadline and remaining allocation; do not reset an expired allocation.

Full predictions, weights, data, private logs and hardware-specific execution receipts stay in the local run store.
