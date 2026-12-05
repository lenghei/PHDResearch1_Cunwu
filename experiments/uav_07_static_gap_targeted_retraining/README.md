# Static-gap targeted retraining

This one-epoch diagnostic study uses the existing YOLOv8s and YOLO26s T1280 weights as shared initializations.

- 17 planned arms, seeds 42–44; CONTROL, ALL_FIVE and five YOLOv8s ablations.
- 10 main P configurations and six diagnostic P configurations.
- Full VisDrone Test-dev, 1,610 images per evaluation, native10, I1280 FP32, 200 paired image-bootstrap draws.
- 189 planned trained-weight cells; missing original baseline cells are counted separately.
- The original formal 100-epoch package and accepted 4,000-cell campaign remain unchanged.

## Reproduce the CPU preparation

From the local project root, run the three commands in the run's `COMMANDS.ps1`. The scripts verify the historical results, regenerate the frozen matrix, check the training inputs and augmentation fixtures, and produce the diagnostic tables and figures.

The training environment is Ultralytics 8.4.210; historical evaluation uses 8.4.61. No GPU work starts during preparation. Training requires new protocol-specific allocation and thermal admission. The Test-dev scope is a retrospective limited benchmark, not independent confirmation.
