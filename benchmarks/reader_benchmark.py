"""Time the public MCAP reader on a local recording with a warm filesystem cache."""

import argparse
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from hflow.episode import Episode
from hflow.reader import open_reader, verify_canonical_integrity


def measure(label: str, read: Callable[[], int]) -> None:
    expected = read()
    cpu_times = []
    wall_times = []
    for _ in range(5):
        start_wall = perf_counter_ns()
        start_cpu = process_time_ns()
        count = read()
        cpu_times.append((process_time_ns() - start_cpu) / 1e6)
        wall_times.append((perf_counter_ns() - start_wall) / 1e6)
        if count != expected:
            raise ValueError(f"{label} returned {count} messages after warming up with {expected}")
    print(
        f"{label:<48} {expected:>9} {median(cpu_times):>10.2f} {median(wall_times):>10.2f}",
        flush=True,
    )


def benchmark(path: Path, topics: list[str]) -> None:
    with closing(open_reader(path)) as reader:
        channels = reader.channels()
        total = sum(info.message_count for info in channels.values())
        bounds = reader.time_bounds()
        if not total or bounds is None:
            raise ValueError("Supply a recording with message and time statistics")
        midpoint = (bounds.start_ns + bounds.end_ns) // 2

    def verify() -> int:
        valid, reason = verify_canonical_integrity(path)
        if not valid:
            raise ValueError(reason)
        return total

    def stream(topic: str | None = None, *, window: bool = False) -> int:
        selected = [topic] if topic is not None else None
        with closing(open_reader(path)) as reader:
            batches = reader.iter_batches(
                topics=selected,
                start_ns=midpoint if window else None,
                end_ns=midpoint + 1_000_000_000 if window else None,
            )
            count = sum(map(len, batches))
        expected = sum(
            info.message_count for info in channels.values() if topic is None or info.topic == topic
        )
        if not count or (not window and count != expected):
            raise ValueError(f"Empty or incomplete selection for {topic!r} ({count} messages)")
        return count

    print(f"{'Operation':<48} {'Messages':>9} {'CPU ms':>10} {'Wall ms':>10}")
    measure("Verify indexed chunks", verify)
    measure("Read all channels", stream)
    for topic in topics:
        measure(topic, lambda topic=topic: stream(topic))
        measure(f"{topic} (1 s)", lambda topic=topic: stream(topic, window=True))


def benchmark_field(path: Path, topic: str, field: str) -> None:
    def project(*, materialize: bool) -> np.ndarray:
        with Episode(path) as episode:
            channel = episode.channel(topic)
            if materialize:
                # Exercise the same field selection on decoded Python objects.
                _ = channel.messages
            return channel.to_numpy(field)

    np.testing.assert_array_equal(project(materialize=True), project(materialize=False))
    measure(f"{field} via messages", lambda: len(project(materialize=True)))
    measure(f"{field} directly", lambda: len(project(materialize=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--topic", action="append", default=[])
    parser.add_argument("--field", help="Also time a numeric field on the selected topic")
    arguments = parser.parse_args()
    if arguments.field and len(arguments.topic) != 1:
        parser.error("--field requires one --topic")
    benchmark(arguments.input, arguments.topic)
    if arguments.field:
        benchmark_field(arguments.input, arguments.topic[0], arguments.field)
