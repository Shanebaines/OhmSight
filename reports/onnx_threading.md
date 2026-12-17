# ONNX Runtime threading: CPU latency

Written by `make benchmark-onnx` (scripts/benchmark_onnx.py) on 2026-12-17T06:20:03+00:00 at commit 11db0f6 with uncommitted changes; do not edit, run it again.

Machine: 12th Gen Intel(R) Core(TM) i5-12450H, 12 logical cores, 15.7 GB RAM; Windows-11-10.0.26300-SP0; Python 3.12.10, onnxruntime 1.32.0 (AzureExecutionProvider, CPUExecutionProvider); GPU: NVIDIA GeForce RTX 2050.

Each setting opens the three models (detector, bands, color) with ONNX Runtime on the CPU, then times the whole pipeline on 20 val photos with a resistor, held in memory: 5 warm-up runs, then 40 timed runs, in each of 3 rounds. The settings take turns within each round, so a change in the machine's load hits them all alike. The app uses the setting marked (used); why: [decision 0022](../docs/decisions/0022-onnx-threading.md).

## Full pipeline

Median and 95th percentile over all rounds' runs, then each round's.

| Setting | Median (ms) | p95 (ms) | Median per round (ms) | p95 per round (ms) |
| --- | --: | --: | --- | --- |
| ONNX Runtime's thread count, spinning on | 2096.78 | 2755.75 | 2033.04, 2147.51, 1975.67 | 2999.86, 2656.71, 2569.34 |
| ONNX Runtime's thread count, spinning off (used) | 253.09 | 334.7 | 268.63, 261.49, 228.6 | 328.5, 337.01, 324.01 |
| 4 threads, spinning on | 893.73 | 1192.16 | 980.5, 925.84, 637.92 | 1254.5, 1139.46, 1166.09 |
| 4 threads, spinning off | 246.74 | 376.14 | 276.39, 256.44, 93.95 | 426.32, 376.14, 118.88 |

## Median per stage (ms)

Over the runs each stage ran in: a run that stops early (no resistor found, too few bands, ...) skips the later stages.

| Setting | prepare (EXIF, RGB, shrink) | detect resistor | crop and level | find bands | classify colors | decode | full pipeline |
| --- | --: | --: | --: | --: | --: | --: | --: |
| ONNX Runtime's thread count, spinning on | 96.68 | 1426.29 | 149.71 | 337.14 | 38.53 | 10.77 | 2096.78 |
| ONNX Runtime's thread count, spinning off (used) | 11.62 | 164.91 | 24.9 | 36.97 | 5.14 | 1.18 | 253.09 |
| 4 threads, spinning on | 41.02 | 620.92 | 64.15 | 138.61 | 14.46 | 3.79 | 893.73 |
| 4 threads, spinning off | 10.45 | 164.93 | 20.18 | 32.83 | 3.97 | 0.73 | 246.74 |
