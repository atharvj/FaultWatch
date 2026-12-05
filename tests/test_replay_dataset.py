from hashlib import sha256

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from faultwatch.api import create_app
from faultwatch.data import ENGINE, FD001_HASHES
from faultwatch.features import WINDOW_SIZE
from faultwatch.inference import load_predictor


@pytest.fixture
def replay_data(tmp_path, monkeypatch):
    test_file = tmp_path / "test_FD001.txt"
    labels = tmp_path / "RUL_FD001.txt"
    test_file.write_text(
        "".join(
            f"{engine} {cycle} 0 0 100" + f" {cycle / 100}" * 21 + "\n"
            for engine in range(1, 101)
            for cycle in range(1, 24)
        )
    )
    labels.write_text("".join(f"{engine + 5}\n" for engine in range(1, 101)))
    for path in (test_file, labels):
        monkeypatch.setitem(FD001_HASHES, path.name, sha256(path.read_bytes()).hexdigest())
    return tmp_path


def test_replay_scores_causal_windows_and_uses_endpoint_truth(replay_data, model_bundle):
    bundle, _ = model_bundle
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(model_dir=bundle, replay_dir=replay_data, trace_provider=provider)
    with TestClient(app) as client:
        readiness = client.get("/readyz")
        assert readiness.status_code == 200
        assert readiness.json() == {"status": "ready", "database": False, "model": True}
        catalog = client.get("/v1/replay").json()
        assert len(catalog["engines"]) == 100
        assert catalog["required_cycles"] == WINDOW_SIZE
        assert {"engine_id": 100, "cycles": 23} == catalog["engines"][-1]
        assert client.get("/v1/replay/101").status_code == 404
        assert client.get("/v1/replay/0").status_code == 422

        run = client.get("/v1/replay/2").json()
        assert run["engine_id"] == 2
        rows = run["readings"]
        assert [row["cycle"] for row in rows] == list(range(1, 24))
        assert [row["actual_rul_cycles"] for row in rows] == list(range(29, 6, -1))
        assert rows[0]["sensors"] == [0.01] * 21
        assert all(row["predicted_rul_cycles"] is None for row in rows[: WINDOW_SIZE - 1])
        predictor = load_predictor(bundle)
        trajectory = client.app.state.replay.trajectories[2]
        assert set(trajectory[ENGINE]) == {2}
        for stop in range(WINDOW_SIZE, len(rows) + 1):
            prefix_score = predictor.predict_latest(trajectory.iloc[:stop]).iloc[0]
            assert rows[stop - 1]["predicted_rul_cycles"] == pytest.approx(prefix_score, abs=1e-4)
        metrics = client.get("/metrics").text
        assert "faultwatch_replay_windows_scored_total 4.0" in metrics
        assert "faultwatch_replay_inference_duration_seconds_count 1.0" in metrics
        assert "faultwatch_inference_duration_seconds_count 0.0" in metrics
        traces = [span for span in exporter.get_finished_spans() if span.name == "inference.replay"]
        assert len(traces) == 1
        assert traces[0].attributes["faultwatch.replay.windows"] == 4


def test_replay_without_labels_or_model_still_serves_sensors(replay_data, tmp_path):
    (replay_data / "RUL_FD001.txt").unlink()
    with TestClient(create_app(model_dir=tmp_path / "missing", replay_dir=replay_data)) as client:
        assert len(client.get("/v1/replay").json()["engines"]) == 100
        run = client.get("/v1/replay/1").json()
        assert run["model_version"] is None
        assert all(row["actual_rul_cycles"] is None for row in run["readings"])
        assert all(row["predicted_rul_cycles"] is None for row in run["readings"])


def test_replay_does_not_serve_an_unverified_dataset(replay_data, tmp_path):
    (replay_data / "test_FD001.txt").write_text("changed")
    with TestClient(create_app(model_dir=tmp_path / "missing", replay_dir=replay_data)) as client:
        assert client.get("/v1/replay").json()["engines"] == []
        assert client.get("/v1/replay/1").status_code == 404
