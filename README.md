# FaultWatch

**Engine Health Monitor**

Replay NASA's simulated jet engine readings and see how many operating
cycles the model estimates are left before failure. Pick any of 100 test
engines, play or scrub through its recording, and compare the estimate
with NASA's reference value.

[Watch the demo](docs/demo.mp4) · [Run it locally](#run-it-locally)

![FaultWatch showing estimated versus actual life for engine 003 and a compressor sensor trend](docs/dashboard.png)

## Run it locally

With Python 3.11 and uv installed, run this from the checkout. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
make watch
```

Open [FaultWatch](http://127.0.0.1:8000), pick an engine, and press **Play**.
The first run downloads and verifies the NASA files and trains a local model.
Later runs reuse those files. Press **Ctrl+C** to stop.

## How it works

The model uses each sensor's last value, average, and change over 20
consecutive cycles. Estimates appear at cycle 20. The dashed **Actual**
line uses NASA's reference label at the end of the recording, counting
back one cycle at a time. The test recordings end before simulated failure.

```mermaid
flowchart LR
    Data["Held-out NASA recording"] --> Windows["20-cycle sensor windows"]
    Windows --> Model["Estimate cycles left"]
    Model --> Dashboard["Replay dashboard"]
    Data --> Actual["NASA reference labels"]
    Actual --> Dashboard
```

The default model was off by 19.35 cycles on average across 100 held-out
test endpoints. A constant baseline was off by 36.32 cycles. These are
simulation results for one operating condition and degradation mode. Each
prediction is a single estimate without a confidence interval. [Evaluation](docs/model_card.md)

The browser replay needs only the local model and NASA data. For the
PostgreSQL ingestion service, native C++ inference, and optional
infrastructure, see the [technical guide](docs/technical-guide.md) and
[serving benchmarks](docs/benchmark.md). Native CI also
[compares prediction speed and memory across revisions](docs/benchmark.md#native-regression-check).
