# FaultWatch technical guide

Start with the [dashboard quickstart](../README.md#run-it-locally).
That workflow plays the held-out recordings in the browser. FastAPI loads
the checked files and scores each selected engine's windows once per request
with the configured backend. Ground truth is attached after scoring.
Playback, scrubbing, and restarting happen in the browser without writing
to PostgreSQL.

## Architecture

```mermaid
flowchart TD
    Data["NASA C-MAPSS FD001"] --> Replay["Telemetry replay"]
    Data --> Train["Train and export the model"]
    Train --> Bundle["Versioned model bundle"]
    Bundle --> Inference["Python or C++ scoring"]
    Replay -->|Read-only replay| API["FastAPI with optional JWT"]
    Replay -.->|CLI ingest| API
    Replay -.-> Kafka["Kafka"]
    Kafka --> Consumer["Replay consumer"]
    Consumer -->|Store readings| DB[("PostgreSQL")]
    API <-->|Store and query readings| DB
    Dashboard["Browser dashboard"] <-->|History and predictions| API
    API -->|20 consecutive cycles| Inference
    API -.-> Cache[("Redis")]
    API -->|"/metrics"| Prometheus
    Prometheus --> Grafana
    API -.-> OTLP["OpenTelemetry"]
```

## Command-line predictions

```sh
uv sync --locked
uv run --locked faultwatch fetch
uv run --locked faultwatch train
uv run --locked faultwatch predict data/fd001/test_FD001.txt --engine 1
```

The prediction command reports estimated remaining cycles at engine 1's last
recorded cycle. Run `uv run --locked faultwatch evaluate` to score the saved
models or `uv run --locked pytest -q` to run the tests.

## API behavior and tests

Use Docker Compose to process and store readings sent by the CLI or another
client. Choose **Stored telemetry** in the dashboard to watch that path.
This view shows estimates it observes while open. The NASA comparison is
available in **NASA replay**.

```sh
make train
make demo
make replay
curl -fsS http://127.0.0.1:8000/v1/engines/1/prediction
```

Run `make stop` to stop Compose and keep its database volume. The standalone
demo does not start those containers. The Compose API mounts FD001 read-only
for optional browser replay.

Replay accepts `--engine` and `--rate` through `faultwatch replay`.
`POST /v1/telemetry` returns `201` for new readings, `200` for identical retries
and `409` if the same engine and cycle already has different readings.
Compose runs migrations before starting the API. Predictions require 20 consecutive cycles.

Run `make test` for lint and pytest. With Compose running, set the local
database URL to include PostgreSQL tests.

```sh
FAULTWATCH_TEST_DATABASE_URL=postgresql+psycopg://faultwatch:faultwatch-local@127.0.0.1:55433/faultwatch make test
```

GitHub Actions also checks Kafka consumer restart and replay, Spark Parquet
parity, the Terraform loopback guard, and Helm install and upgrade on kind.

## Monitoring

`make observe` adds Prometheus and a provisioned [Grafana dashboard](http://127.0.0.1:3000/d/faultwatch/faultwatch-operations).
Replay the test engines, then run `make benchmark` to exercise the metrics.
`Inference p95 latency` shows separate series for one stored prediction
and a batch of replay windows. The replay window counter gives the batch
workload size over time.
`make cache` enables Redis for repeated predictions.
An earlier demo records CLI ingestion and the operations dashboard.
[Monitoring recording](https://github.com/atharvj/FaultWatch/blob/276fea1/docs/demo.mp4)
· [Local measurements](benchmark.md)

Set `FAULTWATCH_OTLP_ENDPOINT` to a collector's HTTP `/v1/traces` URL or
`FAULTWATCH_TRACE_CONSOLE=1` to see request, PostgreSQL, Redis and inference
spans. Replay traces also report how many windows the model scored.

## API access

Set `FAULTWATCH_JWT_SECRET` to a signing key of at least 32 bytes before
starting the API to enable bearer access on `/v1`. Issue short-lived tokens
with `faultwatch token --subject dashboard --role read`. The dashboard
accepts a read token when prompted. Replay uses an `ingest` token from
`FAULTWATCH_REPLAY_TOKEN`. The `admin` role can do both.

`FAULTWATCH_RATE_PER_SECOND` and `FAULTWATCH_RATE_BURST` enable per-process
token buckets for reads and writes. Auth and rate limiting are optional for
the localhost demo. GitHub Actions checks the lockfile, Python source, and
the runtime image.

## Kubernetes

For a local Kubernetes run, install [kind](https://kind.sigs.k8s.io/docs/user/quick-start/)
and kubectl. With the model trained and Docker running, use:

```sh
make kind-up
make kind-forward
```

In another terminal, run `make replay FAULTWATCH_PORT=18000` and open the
[dashboard](http://127.0.0.1:18000). The single-node cluster uses a project-local
kubeconfig, a read-only model mount and a PostgreSQL volume that survives pod
replacement. `make kind-down` deletes the cluster and its local database.

## Model tools

```sh
uv run --locked --group experiments faultwatch track
uv run --locked --group experiments faultwatch runs
uv run --locked --group experiments faultwatch export-onnx
```

MLflow keeps the fitted candidates, parameters and scores in a local store.
ONNX export checks the graph against PyTorch on the official test endpoints.

Serve the exported graph with ONNX Runtime in Compose:

```sh
uv run --locked --group experiments faultwatch export-onnx --output artifacts/fd001-v1/model.onnx
FAULTWATCH_BACKEND=onnx docker compose up --build --wait api
curl -fsS http://127.0.0.1:8000/metrics | grep faultwatch_model_info
```

The graph and its checksum live alongside the model manifest. Compose defaults
to PyTorch. [Live HTTP comparison](../reports/onnx-serving.json)

## C++ inference

Build with a C++20 compiler, CMake 3.25+, and the project's Python environment.
CMake downloads pinned ONNX Runtime CPU, pybind11, and GoogleTest packages.

```sh
cmake -S native -B .local/native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build .local/native --parallel
ctest --test-dir .local/native --output-on-failure
.local/native/faultwatch-native artifacts/fd001-v1/model.onnx data/fd001/test_FD001.txt
PYTHONPATH=.local/native/python .venv/bin/python scripts/verify_native.py
```

With the exported graph in the model bundle, run the browser replay with
the C++ backend from the host.

```sh
PYTHONPATH=.local/native/python FAULTWATCH_BACKEND=native \
  .venv/bin/uvicorn faultwatch.api:create_app --factory --port 8001
```

Set `FAULTWATCH_DATABASE_URL` to the Compose database URL above to enable
stored telemetry in that process.

[Held-out parity results](../reports/native-parity.json) ·
[Native tests on Linux ARM64 and x86-64](../reports/native-linux-ci.json) ·
[HTTP benchmark](benchmark.md#native-http-serving)

## Artifact storage

The [Terraform lab](../infra/terraform/s3) provisions an S3-compatible bucket on
loopback, transfers the fitted model and manifest, verifies their checksums,
and removes the bucket.

```sh
uv run --locked --group aws python scripts/s3_lab.py
```

Use Terraform 1.17 and a trained bundle. The lab uses Moto, fixed local
credentials, and a loopback-only endpoint. See the [apply and teardown results](../reports/s3-lab.json).
The [AWS S3 module](../infra/terraform/aws-s3) was also applied against a live
Free-plan account. It restored the two artifacts with matching checksums,
then removed the bucket and temporary access. [Live test results](../reports/aws-s3-live.json)

## Kafka replay

Start the optional single-node broker with `docker compose --profile kafka up --wait kafka`.
With the Compose database running and the [FD001 data](dataset.md) fetched:

```sh
export FAULTWATCH_DATABASE_URL=postgresql+psycopg://faultwatch:faultwatch-local@127.0.0.1:55433/faultwatch
uv run --locked --group kafka python -m faultwatch.kafka_replay publish
uv run --locked --group kafka python -m faultwatch.kafka_replay consume
```

Engine IDs are partition keys. The worker writes up to 16 readings in one
PostgreSQL transaction and checkpoints the next offset per partition after
commit. Replayed rows are deduplicated by engine and cycle. Invalid or
conflicting rows stop the batch for investigation. Use `--batch-size 1`
for per-record commits. Run the local Kafka lab for restart and failure
checks. [Kafka tests and timings](benchmark.md#kafka-replay-correctness)

## Spark feature export

With Java 21 and the FD001 files available, run
`uv run --locked --group spark python scripts/spark_features.py` to write
train and test Parquet partitions to `artifacts/fd001-parquet`. The job
reads them back and checks every feature against the pandas pipeline.
[Verification results](../reports/spark-parquet.json)

## Documentation Q&A experiment

This separate experiment searches the project guide and model documentation.
It uses MiniLM and pgvector for retrieval. FLAN-T5 answers with a quote and
citation or abstains. It has no role in forecasting or interpreting engine
conditions.

```sh
docker compose --profile rag up --wait rag-db
HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 uv run --locked --group rag python scripts/rag.py fetch
uv run --locked --group rag python scripts/rag.py index
uv run --locked --group rag python scripts/rag.py ask 'How many consecutive readings does inference require?'
uv run --locked --group rag python scripts/rag.py evaluate
```

The one-time fetch downloads public model weights. Indexing and questions
run locally. [Evaluation results](../reports/rag-evaluation.json)

## Helm deployment

After `make kind-up`, run `sh scripts/helm_lab.sh` with Helm and kubectl
installed. The chart deploys a separate API release using the demo's existing
PostgreSQL service and model mount. The check installs, upgrades, verifies
readiness and removes its temporary release. [Release results](../reports/helm-lab.json)

## XGBoost comparison

Run `uv run --locked --group xgboost python scripts/xgb_compare.py` to
fit a CPU histogram model on the same grouped validation folds and test
endpoints as the original candidates. XGBoost requires OpenMP on macOS
(`brew install libomp`). The experiment saves a UBJSON model and verifies
that reload preserves every test prediction. [Full results](../reports/xgboost-fd001.json)

## Results

One prediction per engine on 100 held-out NASA test trajectories. Errors are
in cycles.

| Model | MAE | RMSE |
|---|---:|---:|
| Median baseline | 36.32 | 45.08 |
| Boosted trees | **18.28** | **24.77** |
| PyTorch MLP (default) | 19.35 | 25.76 |
| XGBoost | 18.58 | 25.55 |

The MLP had the lowest MAE across three validation folds split by engine. The
boosted trees had the lowest test error. See the [evaluation protocol](model_card.md)
and [dataset source and checksums](dataset.md).
