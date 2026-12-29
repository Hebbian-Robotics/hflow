"""Time the public MCAP reader on a local recording with a warm filesystem cache."""

import argparse
import asyncio
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from hflow.checks import content_digest, episode_duration
from hflow.episode import ChannelData, Episode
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


def benchmark(path: Path, topics: list[str], *, include_digest: bool = False) -> None:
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

    def stream(
        topic: str | None = None, *, window: bool = False, validate_crcs: bool = False
    ) -> int:
        selected = [topic] if topic is not None else None
        with closing(open_reader(path, validate_crcs=validate_crcs)) as reader:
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

    def timestamps(topic: str) -> int:
        with Episode(path) as episode:
            return sum(
                len(episode.timestamps(info.channel_id))
                for info in episode.channels.values()
                if info.topic == topic
            )

    def duration() -> int:
        with Episode(path) as episode:
            result = asyncio.run(episode_duration(episode))
        if result.measurements != {
            "duration_s": bounds.duration_s,
            "message_count_total": total,
            "topic_count": sum(info.message_count > 0 for info in channels.values()),
        }:
            raise ValueError(
                f"Duration measurements disagree with the summary: {result.measurements}"
            )
        return total

    print(f"{'Operation':<48} {'Messages':>9} {'CPU ms':>10} {'Wall ms':>10}")
    measure("Verify indexed chunks", verify)
    measure("Read all channels", stream)
    measure("Read all channels with CRCs", lambda: stream(validate_crcs=True))
    # The duration check addresses channels by unique topic.
    if len({info.topic for info in channels.values()}) == len(channels):
        measure("Check episode duration", duration)
    if include_digest:
        hashes: set[str] = set()

        def hash_channels() -> int:
            with Episode(path) as episode:
                result = asyncio.run(content_digest(episode))
                hashes.add(str(result.measurements["content_digest"]))
            if len(hashes) != 1:
                raise ValueError("Content digest changed between reads")
            return total

        measure("Compute content digest", hash_channels)
        print(f"content_digest = {hashes.pop()}")
    for topic in topics:
        with Episode(path) as episode, closing(open_reader(path)) as reader:
            for info in episode.channels.values():
                if info.topic != topic:
                    continue
                indexed = episode.timestamps(info.channel_id)
                offset = 0
                for batch in reader.iter_batches(channel_ids=[info.channel_id]):
                    np.testing.assert_array_equal(
                        indexed[offset : offset + len(batch)], batch.log_times
                    )
                    offset += len(batch)
                if offset != len(indexed):
                    raise ValueError(f"Extra indexed timestamps for channel {info.channel_id}")
        measure(f"{topic} (timestamps)", lambda topic=topic: timestamps(topic))
        measure(topic, lambda topic=topic: stream(topic))
        measure(f"{topic} (1 s)", lambda topic=topic: stream(topic, window=True))


def benchmark_projection(path: Path, topic: str, field: str | None, *, arrow: bool) -> None:
    def read_channel(*, materialize: bool) -> ChannelData:
        with Episode(path) as episode:
            channel = episode.channel(topic)
            if materialize:
                _ = channel.messages
            return channel

    if field:
        np.testing.assert_array_equal(
            read_channel(materialize=True).to_numpy(field),
            read_channel(materialize=False).to_numpy(field),
        )
        measure(
            f"{field} via messages", lambda: len(read_channel(materialize=True).to_numpy(field))
        )
        measure(f"{field} directly", lambda: len(read_channel(materialize=False).to_numpy(field)))
    if arrow:
        decoded = read_channel(materialize=True).to_arrow()
        direct = read_channel(materialize=False).to_arrow()
        if not decoded.equals(direct, check_metadata=True):
            raise ValueError(f"Decoded and direct Arrow tables disagree for {topic!r}")
        measure("Arrow via messages", lambda: len(read_channel(materialize=True).to_arrow()))
        measure("Arrow directly", lambda: len(read_channel(materialize=False).to_arrow()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--topic", action="append", default=[])
    parser.add_argument("--content-digest", action="store_true", help="Also hash all channels")
    parser.add_argument("--field", help="Also time a numeric field on the selected topic")
    parser.add_argument(
        "--arrow", action="store_true", help="Also time the selected topic as Arrow"
    )
    arguments = parser.parse_args()
    if (arguments.field or arguments.arrow) and len(arguments.topic) != 1:
        parser.error("--field and --arrow require one --topic")
    benchmark(arguments.input, arguments.topic, include_digest=arguments.content_digest)
    if arguments.field or arguments.arrow:
        benchmark_projection(
            arguments.input, arguments.topic[0], arguments.field, arrow=arguments.arrow
        )
