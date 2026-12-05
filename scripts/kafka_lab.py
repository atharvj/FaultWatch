"""Exercise checkpoint recovery or compare batch sizes on local Kafka and PostgreSQL."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from alembic import command
from alembic.config import Config
from confluent_kafka.admin import AdminClient
from sqlalchemy import delete, func, make_url, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateSchema, DropSchema

from faultwatch.db import connect_database, database_url, store_reading, telemetry
from faultwatch.kafka_replay import consume, publish

BROKER = "127.0.0.1:29092"
DATA = Path("data/fd001")


def stored_count(database):
    with database.connect() as connection:
        return connection.scalar(select(func.count()).select_from(telemetry))


def clear_telemetry(database):
    with database.begin() as connection:
        connection.execute(delete(telemetry))


def verify_recovery(database, topic, group):
    clear_telemetry(database)
    published = publish(BROKER, DATA, [1], topic)
    attempts = 0

    def fail_second_insert(connection, **event):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            event["cycle"] = 0  # PostgreSQL rejects this row after the first row was inserted.
        return store_reading(connection, **event)

    with patch("faultwatch.kafka_replay.store_reading", side_effect=fail_second_insert):
        try:
            consume(BROKER, database.url, topic, group, 4, batch_size=4)
        except IntegrityError:
            assert attempts == 2
        else:
            raise AssertionError("Expected the PostgreSQL transaction to fail")
    assert stored_count(database) == 0

    class LostCheckpoint(RuntimeError):
        pass

    with patch("faultwatch.kafka_replay._checkpoint", side_effect=LostCheckpoint):
        try:
            consume(BROKER, database.url, topic, group, 4, batch_size=4)
        except LostCheckpoint:
            assert stored_count(database) == 4
        else:
            raise AssertionError("Expected the worker to stop before checkpointing")

    retries = consume(BROKER, database.url, topic, group, 4, batch_size=4)
    assert retries["counts"] == {"created": 0, "duplicate": 4}
    tail = consume(BROKER, database.url, topic, group, published - 4)
    assert tail["counts"] == {"created": published - 4, "duplicate": 0}
    assert stored_count(database) == published
    return {
        "rolled_back_rows_left": 0,
        "redelivered_duplicates": 4,
        "stored_after_restart": published,
    }


def verify_delivery(database, topic, group):
    total = publish(BROKER, DATA, [1, 2], topic)
    delivered = {1: [], 2: []}

    def observe_delivery(connection, **event):
        delivered[event["engine_id"]].append(event["cycle"])
        return store_reading(connection, **event)

    with patch("faultwatch.kafka_replay.store_reading", side_effect=observe_delivery):
        first = consume(BROKER, database.url, topic, group, 25)
        second = consume(BROKER, database.url, topic, group, total - 25)
    assert first["counts"] == {"created": 25, "duplicate": 0}
    assert second["counts"] == {"created": total - 25, "duplicate": 0}
    assert {key: len(cycles) for key, cycles in delivered.items()} == {1: 31, 2: 49}
    assert all(cycles == list(range(1, len(cycles) + 1)) for cycles in delivered.values())
    for engine_id in first["engine_partitions"].keys() & second["engine_partitions"].keys():
        assert first["engine_partitions"][engine_id] == second["engine_partitions"][engine_id]

    publish(BROKER, DATA, [1, 2], topic)
    replay = consume(BROKER, database.url, topic, group, total)
    assert replay["counts"] == {"created": 0, "duplicate": total}
    assert stored_count(database) == total
    return {
        "published": total,
        "first_consumer": first,
        "restarted_consumer": second,
        "second_publication": replay["counts"],
        "stored_cycles_by_engine": {key: len(cycles) for key, cycles in delivered.items()},
        "engine_order_verified": True,
    }


def benchmark(database, topic, namespace):
    total = publish(BROKER, DATA, list(range(1, 13)), topic)
    trials = []
    for trial, size in enumerate((1, 16, 16, 1)):
        clear_telemetry(database)
        start = perf_counter()
        result = consume(
            BROKER, database.url, topic, f"{namespace}-{trial}", total, batch_size=size
        )
        seconds = perf_counter() - start
        assert result["counts"] == {"created": total, "duplicate": 0}
        assert stored_count(database) == total
        trials.append(
            {
                "batch_size": size,
                "batches": result["batches"],
                "elapsed_seconds": round(seconds, 4),
                "events_per_second": round(total / seconds, 2),
            }
        )
    return {"events_per_trial": total, "trials": trials}


def main(benchmark_only):
    namespace = f"faultwatch_test_{uuid4().hex}"
    topic = f"{namespace}.v1"
    recovery_topic = f"{namespace}.recovery"
    url = make_url(database_url())
    engine = connect_database(url)
    isolated = url.update_query_dict({"options": f"-csearch_path={namespace}"})
    config = Config("alembic.ini")
    config.attributes["database_url"] = isolated
    with engine.begin() as connection:
        connection.execute(CreateSchema(namespace))
    database = connect_database(isolated)
    try:
        command.upgrade(config, "head")
        if benchmark_only:
            result = benchmark(database, topic, namespace)
        else:
            result = verify_delivery(database, topic, namespace)
            result["checkpoint_recovery"] = verify_recovery(
                database, recovery_topic, f"{namespace}-recovery"
            )
        print(json.dumps(result, indent=2))
    finally:
        database.dispose()
        with engine.begin() as connection:
            connection.execute(DropSchema(namespace, cascade=True))
        engine.dispose()
        admin = AdminClient({"bootstrap.servers": BROKER})
        existing = admin.list_topics(timeout=5).topics
        topics = [name for name in (topic, recovery_topic) if name in existing]
        if topics:
            for request in admin.delete_topics(topics).values():
                request.result(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    main(parser.parse_args().benchmark)
