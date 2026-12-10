# VM54 observed performance and future optimization
Measured: 500 complete cells, same 1,610 images, D04 FP32, fixed 200 image bootstrap. GPU supervised wall clock 18.721 h; mean end-to-end 134.8 s/cell.
- GPU inference stage mean 72.0 s.
- Degraded pixel cache preparation mean 106.8 s.
- CPU COCO replay mean 29.1 s; bootstrap mean 25.4 s; scoring total mean 54.6 s.
Stage means overlap; they must not be added as independent durations. Pure inference is not complete evaluation wall time.
The admitted worker uses one GPU producer, two scoring consumers, 8 bootstrap threads max, 8 cache workers, bounded lookahead when >=12 GiB RAM is available. The bottleneck changes with degradation and number of predictions. For future approved work: benchmark bounded disk-backed raw-BGR prefetch below the existing lookahead threshold with a measured RAM reserve, use CPU queue depth 1–2, independently select render/scoring thread counts; retain exact pixels, model, original-coordinate GT, ignore handling, 200 resamples and timing definitions. Ideal throughput approaches max(stage service times), not inference alone. Any claimed speed gain requires measured full-cell throughput and metric/pixel parity. No scientific protocol change or new benchmark was authorized or run here.
