# 0022: ONNX Runtime threads sleep instead of spinning

- Date: 2026-12-17
- Status: accepted

## What

`open_session` (`ohmsight/runtime/onnx_models.py`) opens every model with
the session setting `session.intra_op.allow_spinning = 0`. When an operator
is done, ONNX Runtime's intra-op threads now sleep instead of spin-waiting
for the next one. The thread count stays ONNX Runtime's own choice
(`intra_op_num_threads = 0`). The setting is `THREADING` in that module. `make
benchmark-onnx` (`scripts/benchmark_onnx.py`) measures it against the
alternatives and writes `reports/onnx_threading.md`.

## Why

- The pipeline opens three sessions: detector, bands and color. Each has
  its own pool of intra-op threads. By default, ONNX Runtime keeps those
  threads spinning after each run, so that the next run starts sooner. The
  pipeline runs the three models one after another, with Python work in
  between (prepare, crop, decode). So the spinning threads of the sessions
  that are not running compete for the cores with the session that is
  running, and with the Python thread. On this hybrid CPU (performance and
  efficiency cores), `make eval`'s full-pipeline median changed several-fold
  from one run to the next.
- [`reports/onnx_threading.md`](../../reports/onnx_threading.md): the whole
  pipeline on 20 val photos (never the test split), 40 timed runs per
  setting in each of 3 rounds, on the i5-12450H:

  | Setting | Median (ms) | p95 (ms) | Median per round (ms) |
  | --- | --: | --: | --- |
  | ONNX Runtime's default: its thread count, spinning on | 2096.78 | 2755.75 | 2033.04, 2147.51, 1975.67 |
  | Its thread count, spinning off (**chosen**) | 253.09 | 334.7 | 268.63, 261.49, 228.6 |
  | 4 threads, spinning on | 893.73 | 1192.16 | 980.5, 925.84, 637.92 |
  | 4 threads, spinning off | 246.74 | 376.14 | 276.39, 256.44, 93.95 |

- The stage that runs no ONNX code shows the cause. Preparing the photo
  (EXIF, RGB, shrink) took a median of 96.68 ms with ONNX Runtime's default,
  and 11.62 ms with spinning off. The spinning threads take the CPU from the
  Python thread.
- The machine was in normal use during the run, so the absolute times depend
  on its load. The settings took turns within each round, in the same order
  each time, so a change in load hit them all alike. That is why the
  comparison is trusted, and the absolute times are not.

## Alternatives rejected

- **Keep ONNX Runtime's defaults**: the median was 8 times slower here
  (2096.78 against 253.09 ms), and the reported latency would depend on
  how busy the machine is.
- **A fixed count of 4 threads (the i5-12450H's performance cores),
  spinning off**: about the same median (246.74 ms), but a higher p95
  (376.14 against 334.7 ms), and round medians from 93.95 to 276.39 ms. The
  right count depends on the CPU. A count that suits this laptop can leave
  cores idle, or overload them, on another machine.
- **A fixed count, spinning on**: the threads still spin. The median was
  893.73 ms.
- **One thread pool shared by the three sessions**
  (`onnxruntime.set_global_thread_pool_sizes` and
  `use_per_session_threads = False`): not measured. It changes the whole
  process and must be set before the first session opens, so it depends on
  the order in which things are imported. A per-session option was enough.

## Consequences

- Every model the app opens gets this setting through `open_session`: the
  pipeline, `make eval`, and later the FastAPI service. Nothing else
  changes. The models and their outputs are the same.
- A sleeping thread takes a little longer to wake than a spinning one. In
  this run, no setting with spinning on was faster.
- `reports/evaluation.md` says which setting its latency was measured with.
  With this setting, `make eval` measured a full-pipeline median of 232.52
  ms and a p95 of 274.06 ms (200 runs).
- On a new machine, such as the server of the serving step, run `make
  benchmark-onnx` before trusting its latency. If a fixed thread count is
  clearly better there, a new note supersedes this one.
