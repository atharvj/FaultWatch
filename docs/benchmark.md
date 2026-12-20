# Local performance

## Native regression check

With Python 3.11 and CMake 3.25+ on a [supported machine](technical-guide.md),
run from the repository root. Skip preparation if the data and ONNX model already exist.

```sh
make train
uv run --locked --group experiments faultwatch export-onnx --output artifacts/fd001-v1/model.onnx
.venv/bin/python scripts/compare_native.py HEAD~1 HEAD
```

Use two trusted commits with compatible engine and worker APIs. The script builds
their native sources and headers in temporary directories with the current
Release configuration, benchmark and ONNX Runtime. Each fresh process uses
one thread and the same model. It warms up with 1,000 calls, then scores
the last 20-cycle window of each of 100 FD001 test engines 500 times.

The table shows medians over six alternating trials per revision. CPU time
covers the timed loop. Latency is wall time per prediction averaged over
that loop, including feature extraction. Peak RSS covers the whole process,
including model loading. This can hide small allocations. Neither queueing
nor HTTP is included. A checksum catches large output changes. Use the
separate parity tests for correctness.

Native CI compares the previous push or PR base with the checked-out build.
Increases above 15% are marked **Review**. Adjust with `--cpu-pct`,
`--rss-pct`, `--latency-pct` and `--trials`. Shared runners vary with load,
so results are advisory. Repeat flagged comparisons on an idle machine.

To check detection, run
`FAULTWATCH_PERF_TEST=1 .venv/bin/python -m pytest -qs tests/test_native_performance.py`.
A temporary repository triples inference work and retains 32 MiB in the
candidate. The test expects all three metrics to be flagged.

## API load test

Run `make observe`, `make replay`, then `make benchmark` on a trained checkout.
The benchmark uses eight concurrent HTTP clients for 30 seconds. The request
mix is 60% prediction, 20% recent history and 20% engine listing, cycling
through FD001 test engines 1–3. It measures client-side latency for successful
requests and treats an unscored prediction as an error.

Measured November 24, 2026 on an Apple M2 Pro with 16 GB RAM, using native
ARM64 Docker Desktop, one Uvicorn process, the local PostgreSQL volume and
Prometheus scraping every five seconds. The database already held 206 readings.
The run used a warm database and no concurrent ingest.

| Route | Requests | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|
| Prediction | 5,494 | 28.71 | 43.70 |
| Recent history | 1,831 | 20.27 | 33.63 |
| Engine listing | 1,831 | 19.18 | 31.85 |
| All requests | 9,156 | 25.26 | 41.44 |

The run completed in 30.027 seconds at 304.93 requests/s with zero failures.
See the [benchmark JSON](../reports/api-benchmark.json).

## Model runtime

`uv run --locked --group experiments faultwatch export-onnx` exports the
MLP and scaler as a 40,742-byte ONNX graph. It takes a dynamic batch of 64
ordered features per row and emits remaining cycles. Feature names and the
model version are embedded in the graph.

ONNX Runtime and PyTorch agreed within 0.000031 cycles across all 100
official test endpoints. Timings start from precomputed features and include
scaling and graph execution. Both runtimes used two CPU threads on the same
M2 Pro. Each batch size and runtime used 30 warmup calls and 300 timed calls.

| Batch | PyTorch p50 / p95 (µs) | ONNX Runtime p50 / p95 (µs) |
|---|---:|---:|
| 1 | 20.83 / 21.21 | 5.63 / 5.92 |
| 100 | 34.17 / 38.67 | 25.77 / 49.43 |

See the [ONNX benchmark JSON](../reports/onnx-benchmark.json) for versions,
tolerances, and the graph checksum.

## Redis cache

`make cache` enables the optional Redis service and the cache panel in Grafana.
PostgreSQL supplies the current 20-cycle window on every prediction request.
Redis keys include the model artifact checksum and the exact ordered readings.
New telemetry gets a different key and older entries expire after two minutes.
A hit skips feature extraction and inference. Redis errors fall back to direct
scoring. Incomplete windows return insufficient history.

The same 30-second workload ran four times on the M2 Pro in off/on/on/off
order. Both settings used the same Compose image, 206 readings, eight
clients and three warm prediction windows. The Redis container was running
for every trial. Preflight filled entries before the timed cached runs.

| Trial | Redis | All requests/s | Prediction p95 (ms) | Failures |
|---|---|---:|---:|---:|
| 1 | Off | 286.31 | 48.78 | 0 |
| 2 | On | 535.66 | 26.09 | 0 |
| 3 | On | 556.93 | 24.63 | 0 |
| 4 | Off | 289.43 | 46.58 | 0 |

The mean of the two trial p95s fell 46.8%, from 47.68 to 25.36 ms. This
workload repeatedly reads the same three engines. Cache tests cover expiry,
invalid entries, a new cycle, gap backfill and a stopped Redis container.
[Full trial results](../reports/redis-benchmark.json)

## Terraform S3 lab

Terraform 1.17.2 with the AWS provider 5.100.0 provisioned three resources
against Moto 5.2.6. All four public-access blocks and AES256 configuration
were verified through the AWS SDK. Two artifacts were restored with
matching checksums and the bucket count returned to zero after destroy.
[Lab result](../reports/s3-lab.json)

## Live AWS S3 round trip

Terraform created one private bucket in `us-west-1` and set all four
public-access blocks and AES256 default encryption. The AWS SDK uploaded
and restored two artifacts totaling 28,228 bytes, verified both checksums,
and loaded the restored model. The test used a 15-minute session scoped to
that bucket and those two keys. Terraform destroyed all three resources.
AWS confirmed the bucket and temporary identity were gone and the account
was on the Free plan before and after the test. [Live result](../reports/aws-s3-live.json)

## Kafka replay correctness

The KRaft broker accepted 80 real FD001 messages. A consumer stopped after
25 commits, and a new consumer in the same group resumed for the remaining
55. A second publication returned 80 duplicates and zero inserts. PostgreSQL
retained 31 and 49 cycles in order for engines 1 and 2. This lab measures
ordering and repeated delivery on a single broker.
[Replay results](../reports/kafka-replay.json)

The batched worker passed the same restart check. A forced failure on the
second PostgreSQL insert rolled back the first row, and an interruption
before checkpointing redelivered four already committed rows. The restarted
worker counted those four as duplicates and wrote the remaining 27.

On the M2 Pro, four trials replayed 1,388 prepublished events per trial into
empty tables over loopback. Batch sizes ran in 1, 16, 16, 1 order. Mean
throughput including consumer startup was **263 vs 800 events/s**, and the
number of transactions fell from 1,388 to 87 per trial. A partially filled
batch waits up to 25 ms for more messages. These results cover one broker,
one database and a single consumer.

```sh
uv run --locked --group kafka python scripts/kafka_lab.py
uv run --locked --group kafka python scripts/kafka_lab.py --benchmark
```

## Spark and Parquet

Spark 4.3.0 running with two local workers generated and verified 64 causal
features for 18,731 train and 11,196 test rows in 10.33 seconds. Four Parquet
files across two split partitions took 3,934,010 bytes. The largest feature
error against pandas was 5.46e-12. Only the training partition contains the
true remaining-life label. [Round-trip results](../reports/spark-parquet.json)

## Documentation retrieval and Q&A

On a small fixed check of five questions with answers in the public
documentation, pgvector retrieved the expected source in the top three
for all five. FLAN-T5 returned five correct answers with citations and
abstained on both unrelated questions. This checks the local workflow
on seven examples. [Questions and results](../reports/rag-evaluation.json)

## Helm lifecycle

On the local kind cluster, Helm 4.3.2 installed the API chart and upgraded its
CPU request to 300m. Both revisions returned HTTP 200 from the readiness
probe. The test released its resources and both original workloads stayed
ready. [Release verification](../reports/helm-lab.json)

## XGBoost

XGBoost 3.2.0 trained a two-thread CPU histogram regressor on the original
FD001 splits and 64 causal features. Across 300 validation cutoffs,
MAE/RMSE were 25.24/34.52 cycles. Across 100 official test endpoints,
MAE/RMSE were 18.58/25.55. The MLP remains the serving model based on its
23.28-cycle validation MAE. Reloading the XGBoost UBJSON model reproduced
every test prediction exactly. [Scores and parameters](../reports/xgboost-fd001.json)

## ONNX Runtime over HTTP

The same Linux arm64 Compose image ran four 30-second trials on an M2 Pro
with eight clients, 206 PostgreSQL readings and no concurrent ingest.
The client sent 60% prediction requests and split the rest between history
and engine listings. Redis was disabled for every trial. Only the configured
prediction backend changed.

| Trial | Runtime | All requests/s | Prediction p95 (ms) | Failures |
|---|---|---:|---:|---:|
| 1 | PyTorch | 201.68 | 69.56 | 0 |
| 2 | ONNX Runtime | 222.10 | 61.71 | 0 |
| 3 | ONNX Runtime | 228.76 | 59.43 | 0 |
| 4 | PyTorch | 207.09 | 68.21 | 0 |

Mean trial prediction p95 fell 12.1%, from 68.89 to 60.57 ms. Mean throughput
rose 10.3%, from 204.39 to 225.43 requests/s. Predictions for the three
engines agreed within 1.53e-05 cycles over HTTP. The requests include
database reads and feature extraction. These results describe one local
workload. [All trials](../reports/onnx-serving.json)

To repeat after exporting the serving graph and replaying engines 1–3,
run this sequence once for each backend in the table.

```sh
FAULTWATCH_BACKEND=onnx FAULTWATCH_REDIS_URL= docker compose up --wait api
make benchmark
```

## Native FD001 parity

The C++20 engine and Python ONNX Runtime 1.32.0 returned identical scores
for all 11,196 complete windows in the held-out FD001 trajectories on the
M2 Pro. The largest feature difference was 3.64e-12. On the 100 official
endpoints, native predictions differed from PyTorch by at most 0.000031
cycles and produced 19.35 cycles MAE. The standalone executable and pybind11
binding agreed at every endpoint. [Parity results](../reports/native-parity.json)

The verifier now also exercises all 100 native replay API responses.
It checks the warm-up period and NASA reference values at every cycle.
On the M2 Pro, the 11,196 estimates in those responses matched Python ONNX
exactly.

## M2 Pro feature and precision experiments

The native microbenchmark measures complete 20-cycle windows, including
validation. On the second `-O3` run, single-window median time was 162 ns
for the scalar path and 107 ns for NEON. For batches of 1,024 windows it
was 164 and 106 ns per window. The first run showed the same ordering.
`-O2` slowed the scalar path but left NEON close to `-O3`. A 64-byte
aligned base provided no consistent advantage over an 8-byte offset, so
the serving path keeps NumPy's existing layout.

Instruments Time Profiler found feature extraction in 1,661 of 1,686
samples in this feature-only workload. The scalar reduction, NEON
reduction, and surrounding extraction loop were the leading symbols.
[Feature timings and profile counts](../reports/native-features-m2.json)

The precision experiment used identical held-out features and separate
ONNX Runtime CPU processes. Peak RSS includes the Python process.

| Graph | Artifact bytes | Test MAE (cycles) | Batch 1 p50 (µs) | Batch 100 p50 (µs) |
|---|---:|---:|---:|---:|
| Serving mix | 40,834 | 19.352 | 5.71 | 25.29 |
| FP64 | 63,919 | 19.352 | 6.04 | 45.38 |
| FP32 | 38,180 | 19.355 | 5.54 | 21.85 |
| Dynamic INT8 weights | 18,600 | 19.308 | 7.25 | 25.71 |

INT8 used quantized matrix multiplication and cut the artifact size by
54.4%. It took longer at batch one and produced up to 3.61 cycles of
prediction drift. Peak RSS stayed close to 53 MiB across variants. The
preprocessing and model precision used in serving were selected before
this held-out comparison. [Precision trials](../reports/native-precision-m2.json)

```sh
.local/native/faultwatch-native-bench 30
cmake -S native -B .local/native-o2 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DFAULTWATCH_BUILD_PYTHON=OFF \
  -DBUILD_TESTING=OFF -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME="$PWD/.local/native/_deps/onnxruntime-src"
cmake --build .local/native-o2 --parallel
.local/native-o2/faultwatch-native-bench 30
uv run --locked --group experiments python scripts/benchmark_precision.py
```

## Bounded inference queue

Each simulated device repeatedly submitted one official FD001 endpoint to
the native scorer. The benchmark used one shared ONNX session with a
single intra-op thread. It checked every scenario's score checksum against
serial scoring. Producers block when the pending queue reaches capacity.

Across three trials, 16 devices with a capacity of 16 ran at a median of
165,831 windows/s with one worker and 191,946 windows/s with four.
The median trial submit p95 stayed near 285 µs. With four workers and a
capacity of 64, median throughput was 195,993 windows/s and submit p95 was
289 µs. Submit timing includes time blocked for a queue slot.
[Full worker trials](../reports/native-workers-m2.json)

Ten C++ checks passed under AddressSanitizer and UndefinedBehaviorSanitizer.
ThreadSanitizer ran each of the five queue and worker checks 20 times. The
real ONNX workload passed both instrumented runs. Apple's `leaks` reported
zero leaked bytes in that workload. The prebuilt ONNX library was outside
the sanitizer build. This Apple toolchain rejected LeakSanitizer, so leak
measurement used `leaks`.

```sh
.local/native/faultwatch-worker-bench artifacts/fd001-v1/model.onnx data/fd001/test_FD001.txt
```

## Native Linux runners

Linux ARM64 (Neoverse-N2) and x86-64 (Xeon 6975P-C) both ran all ten
GoogleTests, 11,196 held-out cases and the worker workload. Both matched
Python ONNX Runtime exactly. In these separate CI environments, batch-one
feature p50 was 355 ns scalar and 199 ns NEON on the ARM runner, and
296 ns scalar on the x86-64 runner. Treat these as runner-specific
measurements. The pinned native package is configured for macOS ARM64,
Linux ARM64 and Linux x86-64. [Runner measurements](../reports/native-linux-ci.json)

## Reliability checks

Concurrent authenticated ingestion and scoring ran against PostgreSQL.
The Compose tests exercised PostgreSQL loss and recovery, API restart,
and Redis fallback. A loopback OTLP receiver observed HTTP, PostgreSQL,
Redis and inference spans. Auth and rate limiting are opt-in.

The Python audit went from 16 advisory records to zero after updating
the affected packages. The Linux ARM64 image scan found zero secrets
and zero high or critical findings with an available fix. It also
reported 101 high or critical findings without a fix.
[Verification summary](../reports/reliability-checks.json)

## Native HTTP serving

On the M2 Pro, both FastAPI backends used the same checked ONNX graph,
ONNX Runtime 1.32.0 with two intra-op threads, and a local PostgreSQL
instance with FD001 engines 1–3 loaded. Eight clients sent 60% prediction,
20% history and 20% engine-list requests. The four 20-second trials ran
Python ONNX, C++, C++, then Python ONNX. Redis, auth, rate limiting and
trace export were disabled for all four trials.

| Backend | Mean trial prediction p95 | Mean throughput | Mean post-trial API RSS |
|---|---:|---:|---:|
| Python ONNX | 29.34 ms | 434 requests/s | 306 MiB |
| C++ ONNX | 17.67 ms | 783 requests/s | 302 MiB |

All 48,718 requests succeeded. The three preflight predictions matched
exactly in every trial. Prediction p95 fell 39.8% and throughput rose 80.5%
in this workload. The comparison includes Python feature preparation,
the native binding, and database and HTTP work. The feature microbenchmark
above isolates the NEON change. Process RSS overlapped across trials.
[Raw trials](../reports/native-http-m2.json)

Build the native module, export the model, start the local dashboard and
run `make replay` to populate PostgreSQL. Use the command below to repeat
the comparison.

```sh
PYTHONPATH=.local/native/python .venv/bin/python scripts/benchmark_native_http.py
```

After adding browser replay, the same four-trial M2 Pro serving benchmark
completed 49,498 requests with zero errors. Mean prediction p95 was 33.28 ms
for Python ONNX and 16.23 ms for C++, at 398 and 839 requests/s respectively.
The preflight estimates matched exactly. This workload exercises the
PostgreSQL-backed API. Browser playback uses a separate batched request.
