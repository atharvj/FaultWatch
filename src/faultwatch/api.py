"""Local telemetry API and RUL prediction service."""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as PathParameter
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import SQLAlchemyError

from faultwatch.cache import CACHE_ENV, PredictionCache, prediction_key
from faultwatch.data import CYCLE, OPERATING_SETTINGS, SENSORS
from faultwatch.db import DATABASE_ENV, connect_database, recent_readings, store_reading, telemetry
from faultwatch.features import WINDOW_SIZE
from faultwatch.inference import MODEL_VERSION, load_predictor
from faultwatch.metrics import Metrics, RequestMetrics
from faultwatch.replay_dataset import REPLAY_DATA_ENV, ReplayDataset
from faultwatch.security import AccessPolicy, TelemetryBodyLimit
from faultwatch.tracing import configure_tracing, span

logger = logging.getLogger(__name__)
MAX_KEY = 2_147_483_647
MODEL_ENV = "FAULTWATCH_MODEL_DIR"
BACKEND_ENV = "FAULTWATCH_BACKEND"
DEFAULT_MODEL_DIR = Path("artifacts") / MODEL_VERSION
DASHBOARD_DIR = Path(__file__).with_name("dashboard")

PositiveKey = Annotated[int, Field(strict=True, ge=1, le=MAX_KEY)]
Reading = Annotated[float, Field(strict=True, allow_inf_nan=False)]
EnginePath = Annotated[int, PathParameter(ge=1, le=MAX_KEY)]


class TelemetryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine_id: PositiveKey
    cycle: PositiveKey
    settings: Annotated[
        list[Reading], Field(min_length=len(OPERATING_SETTINGS), max_length=len(OPERATING_SETTINGS))
    ]
    sensors: Annotated[list[Reading], Field(min_length=len(SENSORS), max_length=len(SENSORS))]


class StoredReading(TelemetryEvent):
    received_at: datetime


class IngestResult(BaseModel):
    engine_id: int
    cycle: int
    status: Literal["created", "duplicate"]


class EngineSummary(BaseModel):
    engine_id: int
    latest_cycle: int


class Prediction(BaseModel):
    engine_id: int
    cycle: int
    status: Literal["ready", "insufficient_history"]
    available_cycles: int
    required_cycles: int = WINDOW_SIZE
    predicted_rul_cycles: float | None = None
    model_version: str


class ReplayEngine(BaseModel):
    engine_id: int
    cycles: int


class ReplayCatalog(BaseModel):
    engines: list[ReplayEngine]
    stored_telemetry: bool
    required_cycles: int = WINDOW_SIZE


class ReplayReading(BaseModel):
    cycle: int
    sensors: list[float]
    predicted_rul_cycles: float | None
    actual_rul_cycles: int | None


class ReplayTrajectory(BaseModel):
    engine_id: int
    backend: str | None
    model_version: str | None
    readings: list[ReplayReading]


def _database(request: Request) -> Engine:
    engine = request.app.state.database
    if engine is None:
        raise HTTPException(503, "Database is not configured")
    return engine


def create_app(
    database: str | URL | None = None,
    model_dir: Path | None = None,
    cache_url: str | None = None,
    trace_provider: TracerProvider | None = None,
    replay_dir: Path | None = None,
) -> FastAPI:
    backend = os.getenv(BACKEND_ENV, "torch")
    database = database or os.getenv(DATABASE_ENV)
    cache_url = cache_url or os.getenv(CACHE_ENV)
    model_dir = (
        model_dir if model_dir is not None else Path(os.getenv(MODEL_ENV, DEFAULT_MODEL_DIR))
    )
    replay_dir = (
        replay_dir if replay_dir is not None else Path(os.getenv(REPLAY_DATA_ENV, "data/fd001"))
    )
    access = AccessPolicy()
    provider = trace_provider or configure_tracing()
    tracer = provider.get_tracer("faultwatch") if provider is not None else None

    def db_span(operation: str):
        return span(
            tracer, operation, kind=SpanKind.CLIENT, attributes={"db.system.name": "postgresql"}
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.database = connect_database(database) if database else None
        app.state.replay = None
        if (replay_dir / "test_FD001.txt").exists():
            try:
                app.state.replay = ReplayDataset.load(replay_dir)
            except (OSError, ValueError) as error:
                logger.warning("NASA replay unavailable: %s", error)
        try:
            if backend == "onnx":
                from faultwatch.onnx_inference import load_onnx_predictor

                app.state.predictor = load_onnx_predictor(model_dir)
            elif backend == "native":
                from faultwatch.native_inference import load_native_predictor

                app.state.predictor = load_native_predictor(model_dir)
            elif backend == "torch":
                app.state.predictor = load_predictor(model_dir)
            else:
                raise ValueError(f"Unsupported inference backend: {backend}")
            metrics.model.info({"backend": backend, "version": app.state.predictor.model_version})
        except (OSError, ValueError) as error:
            logger.warning("Model bundle unavailable: %s", error)
            app.state.predictor = None
        app.state.cache = None
        if cache_url:
            try:
                app.state.cache = PredictionCache(cache_url, metrics.cache, tracer)
            except ValueError:
                logger.warning(
                    "Redis cache URL is invalid. Predictions will use the model directly."
                )
        try:
            yield
        finally:
            if app.state.database is not None:
                app.state.database.dispose()
            if app.state.cache is not None:
                app.state.cache.close()
            if provider is not None:
                provider.shutdown()

    app = FastAPI(title="FaultWatch", version="1", lifespan=lifespan)
    routes = APIRouter(prefix="/v1", dependencies=[Depends(access.check)])
    metrics = Metrics()
    app.add_middleware(TelemetryBodyLimit)
    app.add_middleware(RequestMetrics, metrics=metrics, tracer=tracer)
    app.mount("/dashboard-assets", StaticFiles(directory=DASHBOARD_DIR))

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError):
        details = [{key: item[key] for key in ("loc", "type", "msg")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request: Request, error: SQLAlchemyError):
        logger.warning("Database operation failed", exc_info=error)
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD_DIR / "index.html", media_type="text/html")

    @app.get("/healthz")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readiness(request: Request, response: Response) -> dict:
        db_ready = False
        if request.app.state.database is not None:
            try:
                with _database(request).connect() as connection:
                    connection.execute(select(telemetry.c.engine_id).limit(1))
                db_ready = True
            except SQLAlchemyError:
                pass
        model_ready = request.app.state.predictor is not None
        replay_ready = request.app.state.database is None and request.app.state.replay is not None
        ready = model_ready and (db_ready or replay_ready)
        response.status_code = 200 if ready else 503
        return {
            "status": "ready" if ready else "unavailable",
            "database": db_ready,
            "model": model_ready,
        }

    @routes.post("/telemetry", status_code=201, responses={200: {"model": IngestResult}})
    def ingest(event: TelemetryEvent, request: Request, response: Response) -> IngestResult:
        with db_span("postgres.telemetry.insert"), _database(request).begin() as connection:
            outcome = store_reading(connection, **event.model_dump())
        metrics.telemetry.labels(outcome=outcome).inc()
        if outcome == "conflict":
            raise HTTPException(409, "This engine and cycle already have different readings")
        if outcome == "duplicate":
            response.status_code = 200
        return IngestResult(engine_id=event.engine_id, cycle=event.cycle, status=outcome)

    @routes.get("/engines")
    def engines(request: Request) -> list[EngineSummary]:
        statement = (
            select(telemetry.c.engine_id, func.max(telemetry.c.cycle).label("latest_cycle"))
            .group_by(telemetry.c.engine_id)
            .order_by(telemetry.c.engine_id)
        )
        with db_span("postgres.engines.list"), _database(request).connect() as connection:
            return [
                EngineSummary.model_validate(row)
                for row in connection.execute(statement).mappings()
            ]

    @routes.get("/engines/{engine_id}/history")
    def history(
        engine_id: EnginePath, request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 100
    ) -> list[StoredReading]:
        with db_span("postgres.telemetry.history"), _database(request).connect() as connection:
            rows = recent_readings(connection, engine_id, limit)
        if not rows:
            raise HTTPException(404, "Engine has no telemetry")
        return [StoredReading.model_validate(row) for row in rows]

    @routes.get("/replay")
    def replay_catalog(request: Request) -> ReplayCatalog:
        dataset = request.app.state.replay
        return ReplayCatalog(
            engines=[
                ReplayEngine(engine_id=engine, cycles=len(rows))
                for engine, rows in dataset.trajectories.items()
            ]
            if dataset is not None
            else [],
            stored_telemetry=request.app.state.database is not None,
        )

    @routes.get("/replay/{engine_id}")
    def replay_trajectory(engine_id: EnginePath, request: Request) -> ReplayTrajectory:
        dataset = request.app.state.replay
        if dataset is None or engine_id not in dataset.trajectories:
            raise HTTPException(404, "NASA replay is unavailable for this engine")
        trajectory = dataset.trajectories[engine_id]
        failure_cycle = dataset.failure_cycles.get(engine_id)
        predictor = request.app.state.predictor
        estimates: list[float | None] = [None] * len(trajectory)
        if predictor is not None:
            with (
                metrics.replay_duration.time(),
                span(
                    tracer, "inference.replay", attributes={"faultwatch.backend": backend}
                ) as trace,
            ):
                scores = predictor.predict_trajectory(trajectory)
                if trace is not None:
                    trace.set_attribute("faultwatch.replay.windows", len(scores))
            metrics.replay_windows.inc(len(scores))
            estimates[WINDOW_SIZE - 1 :] = scores.tolist()
        return ReplayTrajectory(
            engine_id=engine_id,
            backend=backend if predictor is not None else None,
            model_version=predictor.model_version if predictor is not None else None,
            readings=[
                ReplayReading(
                    cycle=cycle,
                    sensors=sensors,
                    predicted_rul_cycles=estimate,
                    actual_rul_cycles=None if failure_cycle is None else failure_cycle - cycle,
                )
                for (cycle, *sensors), estimate in zip(
                    trajectory.loc[:, [CYCLE, *SENSORS]].itertuples(index=False, name=None),
                    estimates,
                    strict=True,
                )
            ],
        )

    @routes.get("/engines/{engine_id}/prediction")
    def prediction(engine_id: EnginePath, request: Request) -> Prediction:
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, "Model unavailable")
        with db_span("postgres.telemetry.window"), _database(request).connect() as connection:
            rows = recent_readings(connection, engine_id, WINDOW_SIZE)
        if not rows:
            raise HTTPException(404, "Engine has no telemetry")

        last_cycle = rows[-1]["cycle"]
        consecutive = 0
        for offset, row in enumerate(reversed(rows)):
            if row["cycle"] != last_cycle - offset:
                break
            consecutive += 1
        result = Prediction(
            engine_id=engine_id,
            cycle=last_cycle,
            status="insufficient_history",
            available_cycles=consecutive,
            model_version=predictor.model_version,
        )
        if consecutive < WINDOW_SIZE:
            return result

        def score() -> float:
            with (
                metrics.inference_duration.time(),
                span(tracer, "inference.predict", attributes={"faultwatch.backend": backend}),
            ):
                return predictor.predict_window(engine_id, rows)

        cache = request.app.state.cache
        try:
            if cache is None:
                result.predicted_rul_cycles = score()
            else:
                key = prediction_key(predictor.model_version, predictor.artifact_sha256, rows)
                result.predicted_rul_cycles = cache.get_or_score(key, score)
        except ValueError as error:
            raise HTTPException(422, "Stored telemetry cannot be scored by this model") from error
        result.status = "ready"
        return result

    app.include_router(routes)
    return app
