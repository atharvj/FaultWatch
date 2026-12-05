"""Replay FD001 through Kafka and commit offsets after PostgreSQL stores the row."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from faultwatch.api import TelemetryEvent
from faultwatch.db import connect_database, database_url, store_reading
from faultwatch.replay import replay_events

TOPIC = "faultwatch.telemetry.v1"
DEFAULT_BATCH_SIZE = 16
MAX_BATCH_SIZE = 64
BATCH_WAIT_SECONDS = 0.025


def publish(broker: str, data: Path, engines: list[int] | None, topic: str) -> int:
    events = list(replay_events(data, engines))
    config = {"bootstrap.servers": broker}
    admin = AdminClient(config)
    try:
        admin.create_topics([NewTopic(topic, num_partitions=3, replication_factor=1)])[
            topic
        ].result(15)
    except KafkaException as error:
        if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise
    producer = Producer({**config, "enable.idempotence": True, "message.timeout.ms": 10000})
    failures = []

    def delivery(error, _message):
        if error:
            failures.append(error)

    for event in events:
        producer.produce(
            topic, key=str(event["engine_id"]), value=json.dumps(event), on_delivery=delivery
        )
    if producer.flush(15) or failures:
        raise RuntimeError("Kafka did not acknowledge every telemetry event")
    return len(events)


def _checkpoint(consumer, offsets) -> None:
    for partition in consumer.commit(offsets=list(offsets), asynchronous=False):
        if partition.error:
            raise KafkaException(partition.error)


def consume(
    broker: str,
    database,
    topic: str,
    group: str,
    limit: int,
    idle_timeout: float = 15,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    if limit < 1 or not math.isfinite(idle_timeout) or idle_timeout <= 0:
        raise ValueError("The message limit and idle timeout must be positive")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"Batch size must be between 1 and {MAX_BATCH_SIZE}")
    engine = connect_database(database)
    consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "enable.auto.offset.store": False,
        }
    )
    counts = {"created": 0, "duplicate": 0}
    engine_partitions = {}
    batches = processed = 0
    deadline = monotonic() + idle_timeout
    try:
        consumer.subscribe([topic])
        while processed < limit:
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            first = consumer.poll(min(0.5, remaining))
            if first is None:
                continue
            messages = [first]
            slots = min(batch_size, limit - processed) - 1
            if slots:
                messages.extend(consumer.consume(num_messages=slots, timeout=BATCH_WAIT_SECONDS))
            offsets = {}
            with engine.begin() as connection:
                for message in messages:
                    if message.error():
                        raise KafkaException(message.error())
                    event = TelemetryEvent.model_validate_json(message.value())
                    if message.key() != str(event.engine_id).encode():
                        raise ValueError("Kafka key does not match telemetry engine_id")
                    status = store_reading(connection, **event.model_dump())
                    if status == "conflict":
                        raise ValueError(
                            f"Conflicting telemetry at engine {event.engine_id}, cycle {event.cycle}"
                        )
                    partition = message.partition()
                    offsets[partition] = TopicPartition(topic, partition, message.offset() + 1)
                    counts[status] += 1
                    engine_partitions[event.engine_id] = partition
            # A failed checkpoint can redeliver a committed batch. PostgreSQL deduplicates it.
            _checkpoint(consumer, offsets.values())
            processed += len(messages)
            batches += 1
            deadline = monotonic() + idle_timeout
        return {"counts": counts, "engine_partitions": engine_partitions, "batches": batches}
    finally:
        consumer.close()
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="127.0.0.1:29092")
    parser.add_argument("--topic", default=TOPIC)
    commands = parser.add_subparsers(dest="command", required=True)
    publisher = commands.add_parser("publish")
    publisher.add_argument("--data", type=Path, default=Path("data/fd001"))
    publisher.add_argument("--engine", type=int, action="append")
    worker = commands.add_parser("consume")
    worker.add_argument("--group", default="faultwatch-postgres-v1")
    worker.add_argument("--limit", type=int, default=206)
    worker.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    if args.command == "publish":
        result = {"published": publish(args.broker, args.data, args.engine, args.topic)}
    else:
        result = consume(
            args.broker,
            database_url(),
            args.topic,
            args.group,
            args.limit,
            batch_size=args.batch_size,
        )
    print(json.dumps(result, indent=2))
