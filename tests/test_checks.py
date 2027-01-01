"""Direct unit tests for the built-in checks (paths e2e only grazes)."""

import asyncio
import base64
import hashlib
import inspect
import json
import os
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from episode_test_helpers import synthesize_canonical_episode
from mcap.data_stream import RecordBuilder
from mcap.records import Statistics
from mcap.writer import CompressionType, IndexType
from mcap.writer import Writer as StockWriter
from mcap_test_helpers import (
    write_blackout_after_camera_gap_mcap,
    write_compressed_video_mcap,
)

import hflow
import hflow.checks as checks_module
from hflow.app import _raise_if_measurement_keys_claim_artifact_namespace
from hflow.catalog import _normalized_measurements
from hflow.checks import (
    action_integrity,
    action_rate,
    camera_fps_conformance,
    camera_frame_stats,
    camera_signal_quality,
    camera_stability,
    content_digest,
    episode_duration,
    idle_fraction,
    joint_discontinuity,
    keyframe_interval,
    media_digest,
    required_topics,
    timestamp_regularity,
    trajectory_metrics,
    trajectory_segments,
)
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

# A 0.2 s single-joint stream with no cameras or faults: enough for checks
# whose contract does not depend on footage.
TINY_STATE_ONLY_SPEC = SyntheticEpisodeSpec(
    duration_s=0.2,
    cameras=(),
    joint_hz=10.0,
    joint_count=1,
    black_segment=None,
    joint_jump_at_s=None,
    timestamp_offset_segment=None,
)


_PUBLIC_BUILTIN_CHECKS: dict[str, Callable[..., Any]] = {
    name: fn
    for name, fn in inspect.getmembers(checks_module, inspect.isfunction)
    if not name.startswith("_") and fn.__module__ == checks_module.__name__
}

# Built-in checks whose required keyword arguments must be supplied for contract runs.
_REQUIRED_CHECK_KWARGS: dict[str, dict[str, Any]] = {
    "action_rate": {"topics": ["/joint_states"]},
    "required_topics": {"topics": ["/rig/required"]},
}

# Checks that use metadata, indexes or bounded batches and must never populate
# Episode._channel_data_by_id with full materialized payloads.
_STREAMING_BUILTIN_CHECKS = frozenset(
    {
        "action_rate",
        "camera_fps_conformance",
        "camera_frame_stats",
        "camera_signal_quality",
        "camera_stability",
        "episode_duration",
        "content_digest",
        "media_digest",
        "keyframe_interval",
        "required_topics",
        "timestamp_regularity",
    }
)


@pytest.fixture(scope="module")
def canonical_contract_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synthesize_canonical_episode(
        tmp_path_factory.mktemp("check_contracts"),
        SyntheticEpisodeSpec(duration_s=3.0, cameras=("wrist_cam",), joint_jump_at_s=1.5),
    )


def test_no_two_builtin_checks_claim_the_same_measurement_key(
    canonical_contract_episode: Path,
) -> None:
    """The catalog ranks measurement rows per (episode_id, key) and every step of
    one run shares that run's fingerprint and timestamp, so two checks emitting
    one key on one episode is a tie one of them silently loses. Registering the
    built-ins together is the documented path (examples/stress/synthetic.py), so
    their key namespaces must not overlap.
    """
    with hflow.Episode(canonical_contract_episode) as episode:
        results_by_check = {
            check_name: asyncio.run(check_fn(episode, **_REQUIRED_CHECK_KWARGS.get(check_name, {})))
            for check_name, check_fn in _PUBLIC_BUILTIN_CHECKS.items()
        }

    producers_by_key: dict[str, list[str]] = {}
    for check_name, result in results_by_check.items():
        for key in result.measurements:
            producers_by_key.setdefault(key, []).append(check_name)
    collisions = {key: names for key, names in producers_by_key.items() if len(names) > 1}
    assert collisions == {}


@pytest.mark.parametrize("check_name", sorted(_PUBLIC_BUILTIN_CHECKS))
def test_builtin_check_contract(
    check_name: str,
    canonical_contract_episode: Path,
) -> None:
    """Every public check in hflow.checks obeys the async, evidence-only,
    key-hygiene, and (where applicable) streaming contracts."""
    check_fn = _PUBLIC_BUILTIN_CHECKS[check_name]
    assert inspect.iscoroutinefunction(check_fn), f"{check_name} must be async def"

    kwargs = _REQUIRED_CHECK_KWARGS.get(check_name, {})
    with hflow.Episode(canonical_contract_episode) as episode:
        result = asyncio.run(check_fn(episode, **kwargs))
        assert isinstance(result, hflow.CheckResult)
        assert result.verdict is None, f"{check_name} must emit evidence only (verdict=None)"
        assert result.measurements, f"{check_name} returned no measurements"
        normalized = _normalized_measurements(check_name, result.measurements)
        _raise_if_measurement_keys_claim_artifact_namespace((check_name, key) for key in normalized)
        if check_name in _STREAMING_BUILTIN_CHECKS:
            assert episode._channel_data_by_id == {}, (
                f"{check_name} materialized channels into _channel_data_by_id"
            )


def test_every_builtin_check_registers_bare_and_runs(tmp_path: Path) -> None:
    """A built-in registers without HFlow inspecting its implementation.

    The pipeline owns the version, and the check name scopes it, so several
    checks may intentionally use the same simple revision string.
    """
    app = hflow.App("bare-registration", data_root=tmp_path / "data")
    for builtin in (
        timestamp_regularity,
        joint_discontinuity,
        idle_fraction,
        episode_duration,
        content_digest,
        media_digest,
        keyframe_interval,
        camera_fps_conformance,
        action_integrity,
        trajectory_metrics,
        trajectory_segments,
        camera_frame_stats,
        camera_signal_quality,
        camera_stability,
    ):
        app.check(version="1")(builtin)

    source = synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",)),
    )
    report = asyncio.run(app.test(source, verbose=False))
    assert not report.has_errors, [run.error for run in report.checks if run.error]
    assert {run.check.version for run in report.checks} == {"1"}
    # Every built-in is evidence-only. Asserted across the whole set, so a
    # built-in that starts returning a verdict is caught even where no
    # per-check test pins it.
    assert all(run.result is not None and run.result.verdict is None for run in report.checks)


@pytest.fixture(scope="module")
def jittery_episode(tmp_path_factory: pytest.TempPathFactory) -> hflow.Episode:
    """State-only episode with the +3ms timestamp-offset segment enabled...

    on the camera -- so use a camera-bearing spec but a short one; the offset
    segment lives on camera 0 per the fixture contract.
    """
    path = synthesize_episode(
        tmp_path_factory.mktemp("checks") / "episode.mcap",
        SyntheticEpisodeSpec(
            duration_s=4.0,
            timestamp_offset_segment=(2.0, 3.0),
            joint_jump_at_s=1.5,
        ),
    )
    return hflow.Episode(path)


def test_declared_rate_beats_median_inference(jittery_episode: hflow.Episode) -> None:
    # With a deliberately wrong declared rate, every delta violates.
    result = asyncio.run(
        timestamp_regularity(
            jittery_episode,
            topics=["/joint_states"],
            expected_hz={"/joint_states": 50.0},  # actual: 100 Hz
            tolerance_s=0.001,
        )
    )
    violation_pct = result.measurements["/joint_states/period_violation_pct"]
    assert isinstance(violation_pct, float)
    assert violation_pct == 100.0


def test_offset_segment_is_flagged_at_tight_tolerance(jittery_episode: hflow.Episode) -> None:
    camera_topic = "/wrist_cam/compressed"
    result = asyncio.run(
        timestamp_regularity(jittery_episode, topics=[camera_topic], tolerance_s=0.001)
    )
    violation_pct = result.measurements[f"{camera_topic}/period_violation_pct"]
    assert isinstance(violation_pct, float)
    # The +3ms offset produces exactly two anomalous deltas (entry and exit).
    assert violation_pct > 0.0


def test_gap_intervals_are_labeled(tmp_path: Path) -> None:
    # A source with a genuine gap: build via the writer-level fixture trick --
    # simplest is a synthetic episode read back and re-checked with a small
    # gap_factor so the offset deltas register as gaps.
    path = synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, timestamp_offset_segment=(1.0, 1.5)),
    )
    with hflow.Episode(path) as episode:
        result = asyncio.run(
            timestamp_regularity(episode, topics=["/wrist_cam/compressed"], gap_factor=1.02)
        )
    assert result.intervals, "offset entry delta must exceed 1.02x the period"
    assert all(interval.label == "gap:/wrist_cam/compressed" for interval in result.intervals)


def test_cross_stream_sync_measurements_exist(jittery_episode: hflow.Episode) -> None:
    result = asyncio.run(timestamp_regularity(jittery_episode))
    sync_keys = [key for key in result.measurements if key.startswith("sync/")]
    # Two cameras, each measured against the densest state topic, two bounds.
    assert len(sync_keys) == 4
    for key in sync_keys:
        assert "~/joint_states/" in key


def test_timestamp_regularity_ignores_empty_camera_for_sync_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
    from mcap_protobuf.schema import build_file_descriptor_set

    path = tmp_path / "empty_camera.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo",
            encoding="protobuf",
            data=build_file_descriptor_set(CompressedVideo).SerializeToString(),
        )
        camera = writer.register_channel(
            topic="/cam1", schema_id=schema_id, message_encoding="protobuf"
        )
        empty_camera = writer.register_channel(
            topic="/empty_cam", schema_id=schema_id, message_encoding="protobuf"
        )
        joints = writer.register_channel(
            topic="/joint_states", schema_id=0, message_encoding="json"
        )

        # MCAP summary counts can be missing or stale. The camera has real
        # records even though the summary below reports no messages for it.
        original_write = Statistics.write

        def write_statistics(statistics: Statistics, builder: RecordBuilder) -> None:
            original_write(
                replace(
                    statistics,
                    channel_message_counts={empty_camera: 0, joints: 2},
                ),
                builder,
            )

        monkeypatch.setattr(Statistics, "write", write_statistics)
        for timestamp_ns in (1_000_000_000, 2_000_000_000):
            message = CompressedVideo()
            message.timestamp.FromNanoseconds(timestamp_ns)
            message.data = b"x"
            message.format = "h264"
            writer.add_message(camera, timestamp_ns, message.SerializeToString(), timestamp_ns)
            writer.add_message(joints, timestamp_ns, b'{"q": 0}', timestamp_ns)
        writer.finish()

    with hflow.Episode(path) as episode:
        assert episode.topics["/cam1"].message_count == 0
        assert episode.channel("/cam1").timestamps.size == 2
        result = asyncio.run(
            timestamp_regularity(episode, topics=["/cam1", "/empty_cam", "/joint_states"])
        )

    assert result.measurements["/empty_cam/period_sample_count"] == 0
    assert result.measurements["sync//cam1~/joint_states/start_offset_s"] == 0.0
    assert result.measurements["sync//cam1~/joint_states/end_offset_s"] == 0.0
    assert not any("empty_cam" in key for key in result.measurements if key.startswith("sync/"))


def test_timestamp_regularity_measures_the_period_between_bursts(tmp_path: Path) -> None:
    """Samples delivered in bursts share a log time. The period is the time between
    bursts, so only the missing burst is a gap."""
    path = tmp_path / "bursts.mcap"
    burst_times_ns = [1_000_000_000 + 10_000_000 * i for i in range(50) if i not in range(20, 25)]
    with path.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        imu = writer.register_channel(topic="/imu", schema_id=0, message_encoding="json")
        for burst_ns in burst_times_ns:
            for _ in range(4):
                writer.add_message(
                    channel_id=imu, log_time=burst_ns, publish_time=burst_ns, data=b"{}"
                )
        writer.finish()

    with hflow.Episode(path) as episode:
        result = asyncio.run(timestamp_regularity(episode))

    assert [
        (interval.label, interval.start_ns, interval.end_ns) for interval in result.intervals
    ] == [("gap:/imu", 1_190_000_000, 1_250_000_000)]
    assert result.measurements["/imu/max_gap_s"] == pytest.approx(0.06)


def test_timestamp_regularity_ignores_empty_reference_for_sync_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
    from mcap_protobuf.schema import build_file_descriptor_set

    path = tmp_path / "empty_reference.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo",
            encoding="protobuf",
            data=build_file_descriptor_set(CompressedVideo).SerializeToString(),
        )
        camera = writer.register_channel(
            topic="/cam1", schema_id=schema_id, message_encoding="protobuf"
        )
        empty_joints = writer.register_channel(
            topic="/joint_states", schema_id=0, message_encoding="json"
        )
        populated_wrench = writer.register_channel(
            topic="/wrench", schema_id=0, message_encoding="json"
        )

        # MCAP summary statistics report message_count >= 2 for the empty state
        # stream, but 0 actual records were written to disk.
        original_write = Statistics.write

        def write_statistics(statistics: Statistics, builder: RecordBuilder) -> None:
            original_write(
                replace(
                    statistics,
                    channel_message_counts={camera: 2, empty_joints: 10, populated_wrench: 2},
                ),
                builder,
            )

        monkeypatch.setattr(Statistics, "write", write_statistics)
        for timestamp_ns in (1_000_000_000, 2_000_000_000):
            message = CompressedVideo()
            message.timestamp.FromNanoseconds(timestamp_ns)
            message.data = b"x"
            message.format = "h264"
            writer.add_message(camera, timestamp_ns, message.SerializeToString(), timestamp_ns)
            writer.add_message(populated_wrench, timestamp_ns, b'{"fx": 0}', timestamp_ns)
        writer.finish()

    # Case 1: An empty reference state stream is skipped in favor of a populated one
    with hflow.Episode(path) as episode:
        assert episode.topics["/joint_states"].message_count == 10
        assert episode.channel("/joint_states").timestamps.size == 0
        result = asyncio.run(
            timestamp_regularity(episode, topics=["/cam1", "/joint_states", "/wrench"])
        )

    assert result.measurements["/joint_states/period_sample_count"] == 0
    assert result.measurements["sync//cam1~/wrench/start_offset_s"] == 0.0
    assert result.measurements["sync//cam1~/wrench/end_offset_s"] == 0.0
    assert not any("joint_states" in key for key in result.measurements if key.startswith("sync/"))

    # Case 2: When all state streams are empty, no sync offset keys are produced
    with hflow.Episode(path) as episode:
        result_no_state = asyncio.run(
            timestamp_regularity(episode, topics=["/cam1", "/joint_states"])
        )

    assert result_no_state.measurements["/joint_states/period_sample_count"] == 0
    assert not any(key.startswith("sync/") for key in result_no_state.measurements)


def test_joint_discontinuity_finds_the_injected_jump(jittery_episode: hflow.Episode) -> None:
    result = asyncio.run(joint_discontinuity(jittery_episode, velocity_limit=3.0))
    violation_count = result.measurements["/joint_states/violation_count"]
    assert isinstance(violation_count, int)
    assert violation_count >= 1
    assert result.intervals
    assert result.verdict is None  # evidence, not verdicts


def test_joint_discontinuity_high_limit_is_quiet(jittery_episode: hflow.Episode) -> None:
    result = asyncio.run(joint_discontinuity(jittery_episode, velocity_limit=1e6))
    assert result.measurements["/joint_states/violation_count"] == 0
    assert result.intervals == []


def test_idle_fraction_is_time_weighted_and_bounded(jittery_episode: hflow.Episode) -> None:
    # The synthetic joints move continuously: a tiny epsilon finds almost no
    # idle time, a huge one classifies the whole span as idle.
    moving = asyncio.run(idle_fraction(jittery_episode, velocity_epsilon=1e-9))
    idle = asyncio.run(idle_fraction(jittery_episode, velocity_epsilon=1e9, min_interval_s=0.5))
    moving_fraction = moving.measurements["/joint_states/idle_fraction"]
    idle_fraction_value = idle.measurements["/joint_states/idle_fraction"]
    assert isinstance(moving_fraction, float)
    assert isinstance(idle_fraction_value, float)
    assert moving_fraction < 0.05
    assert idle_fraction_value == pytest.approx(1.0)
    assert idle.intervals
    assert all(interval.label == "idle:/joint_states" for interval in idle.intervals)
    assert moving.verdict is None  # evidence, not verdicts


def test_episode_duration_matches_the_synthesized_span(jittery_episode: hflow.Episode) -> None:
    result = asyncio.run(episode_duration(jittery_episode))
    duration_s = result.measurements["duration_s"]
    assert isinstance(duration_s, float)
    # The 4 s spec spans ~4 s of log time (one sample period short per stream).
    assert duration_s == pytest.approx(4.0, abs=0.1)
    message_count_total = result.measurements["message_count_total"]
    assert isinstance(message_count_total, int)
    assert message_count_total > 0


@pytest.fixture
def duration_source(tmp_path: Path) -> Path:
    path = tmp_path / "duration.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        state = writer.register_channel(topic="/joint_states", message_encoding="json", schema_id=0)
        camera = writer.register_channel(topic="/camera", message_encoding="json", schema_id=0)
        writer.register_channel(topic="/empty", message_encoding="json", schema_id=0)
        for index, second in enumerate((1, 3), start=1):
            writer.add_message(
                state, second * 10**9, f'{{"state": {index}}}'.encode(), second * 10**9
            )
        for second in range(2, 10):
            writer.add_message(camera, second * 10**9, b"x" * 100_000, second * 10**9)
        writer.finish()
    return path


def test_episode_duration_streams_all_unindexed_topics_together(tmp_path: Path) -> None:
    path = tmp_path / "no-message-index.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream, index_types=IndexType.CHUNK)
        writer.start()
        state = writer.register_channel("/state", "raw", 0)
        camera = writer.register_channel("/camera", "raw", 0)
        writer.add_message(state, 0, b"state", 0)
        # The final camera message crosses the 1,024-message batch boundary.
        for second in range(1, 1026):
            writer.add_message(camera, second * 10**9, b"image", second * 10**9)
        writer.finish()

    with hflow.Episode(path) as episode:
        assert asyncio.run(episode_duration(episode)).measurements == {
            "duration_s": 1025.0,
            "message_count_total": 1026,
            "topic_count": 2,
        }
        explicit = asyncio.run(episode_duration(episode, topics=["/camera", "/state", "/state"]))
        assert explicit.measurements == {
            "duration_s": 1025.0,
            "message_count_total": 1027,
            "topic_count": 3,
        }
        assert episode._channel_data_by_id == {}


def test_episode_duration_paths_agree_on_the_same_selection(duration_source: Path) -> None:
    """Naming all populated topics gives the same measurements as a full scan."""
    with hflow.Episode(duration_source) as episode:
        streamed = asyncio.run(episode_duration(episode)).measurements
        selected = sorted(topic for topic, info in episode.topics.items() if info.message_count)

    with hflow.Episode(duration_source) as fresh_episode:
        indexed = asyncio.run(episode_duration(fresh_episode, topics=selected)).measurements
        assert fresh_episode._channel_data_by_id == {}

    assert streamed == indexed
    assert streamed["topic_count"] == len(selected)


def test_duration_uses_recorded_times_by_default_and_edits_for_named_channels(
    duration_source: Path,
) -> None:
    with hflow.Episode(duration_source) as episode:
        recorded = episode.timestamps("/joint_states")
        episode.channel("/joint_states").timestamps[:] = [2 * 10**9, 20 * 10**9]
        assert recorded.tolist() == [10**9, 3 * 10**9]
        assert episode.timestamps("/joint_states").tolist() == [2 * 10**9, 20 * 10**9]
        selected = ["/camera", "/joint_states", "/joint_states"]
        assert asyncio.run(episode_duration(episode, topics=selected)).measurements == {
            "duration_s": 18.0,
            "message_count_total": 12,
            "topic_count": 3,
        }
        assert asyncio.run(episode_duration(episode)).measurements["duration_s"] == 8.0


@pytest.mark.parametrize(
    ("topics", "duration_s", "message_count", "topic_count"),
    [
        (None, 8.0, 10, 2),
        ([], 0.0, 0, 0),
        (["/joint_states"], 2.0, 2, 1),
        (["/joint_states", "/camera"], 8.0, 10, 2),
        (["/joint_states", "/joint_states"], 2.0, 4, 2),
        (["/empty"], 0.0, 0, 1),
    ],
)
def test_episode_duration_selection(
    duration_source: Path,
    topics: list[str] | None,
    duration_s: float,
    message_count: int,
    topic_count: int,
) -> None:
    with hflow.Episode(duration_source) as episode:
        result = asyncio.run(episode_duration(episode, topics=topics))
    assert result.measurements == {
        "duration_s": duration_s,
        "message_count_total": message_count,
        "topic_count": topic_count,
    }


@pytest.mark.parametrize("declared_channel", [False, True])
def test_episode_duration_empty_episode(tmp_path: Path, declared_channel: bool) -> None:
    path = tmp_path / "empty.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start()
        if declared_channel:
            writer.register_channel(topic="/empty", message_encoding="json", schema_id=0)
        writer.finish()
    with hflow.Episode(path) as episode:
        assert episode.time_bounds is None
        assert asyncio.run(episode_duration(episode)).measurements == {
            "duration_s": 0.0,
            "message_count_total": 0,
            "topic_count": 0,
        }


@pytest.mark.parametrize("summary_present", [False, True])
def test_episode_duration_without_statistics(tmp_path: Path, summary_present: bool) -> None:
    path = tmp_path / "no-statistics.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(
            stream,
            use_statistics=False,
            repeat_channels=summary_present,
            repeat_schemas=False,
            use_summary_offsets=False,
            index_types=IndexType.NONE,
        )
        writer.start()
        channel = writer.register_channel(topic="/state", message_encoding="json", schema_id=0)
        for second in (1, 3):
            writer.add_message(channel, second * 10**9, b"{}", second * 10**9)
        writer.finish()
    with hflow.Episode(path) as episode:
        assert episode.time_bounds is None
        if not summary_present:
            with pytest.raises(ValueError, match="has no MCAP summary section"):
                asyncio.run(episode_duration(episode))
            return
        assert episode.topics["/state"].message_count == 0
        assert asyncio.run(episode_duration(episode)).measurements == {
            "duration_s": 0.0,
            "message_count_total": 0,
            "topic_count": 0,
        }
        assert asyncio.run(episode_duration(episode, topics=["/state"])).measurements == {
            "duration_s": 2.0,
            "message_count_total": 2,
            "topic_count": 1,
        }


@pytest.mark.parametrize("message_counts", [(2, 2), (2, 0), (0, 0)])
@pytest.mark.parametrize("topics", [None, [], ["/status"]])
def test_episode_duration_rejects_duplicate_topics(
    tmp_path: Path, message_counts: tuple[int, int], topics: list[str] | None
) -> None:
    path = tmp_path / "duplicates.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start()
        for count in message_counts:
            channel = writer.register_channel(topic="/status", message_encoding="json", schema_id=0)
            for stamp in range(count):
                writer.add_message(channel, stamp, b"{}", stamp)
        writer.finish()
    with hflow.Episode(path) as episode:
        assert len(episode.channels) == 2
        with pytest.raises(ValueError, match="multiple channels for topic '/status'"):
            asyncio.run(episode_duration(episode, topics=topics))


@pytest.mark.parametrize("reported_count", [0, 1, 9])
def test_episode_duration_statistics_select_topics_but_do_not_supply_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported_count: int
) -> None:
    original_write = Statistics.write

    def write_statistics(statistics: Statistics, builder: RecordBuilder) -> None:
        original_write(
            replace(
                statistics,
                channel_message_counts={1: reported_count} if reported_count else {},
                message_start_time=0,
                message_end_time=100 * 10**9,
            ),
            builder,
        )

    monkeypatch.setattr(Statistics, "write", write_statistics)
    path = tmp_path / "inconsistent-statistics.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start()
        channel = writer.register_channel(topic="/state", message_encoding="json", schema_id=0)
        for second in (1, 3):
            writer.add_message(channel, second * 10**9, b"{}", second * 10**9)
        writer.finish()
    with hflow.Episode(path) as episode:
        assert episode.topics["/state"].message_count == reported_count
        assert episode.time_bounds == hflow.EpisodeTimeBounds(0, 100 * 10**9)
        assert asyncio.run(episode_duration(episode)).measurements == {
            "duration_s": 2.0 if reported_count else 0.0,
            "message_count_total": 2 if reported_count else 0,
            "topic_count": 1 if reported_count else 0,
        }


def test_required_topics_records_present_topic_inventory(
    jittery_episode: hflow.Episode,
) -> None:
    requested = ["/joint_states", "/wrist_cam/compressed"]
    expected_counts = {
        topic: sum(
            info.message_count for info in jittery_episode.channels.values() if info.topic == topic
        )
        for topic in requested
    }

    result = asyncio.run(required_topics(jittery_episode, topics=requested))

    assert result.measurements == {
        "/joint_states/present": True,
        "/joint_states/message_count": expected_counts["/joint_states"],
        "/wrist_cam/compressed/present": True,
        "/wrist_cam/compressed/message_count": expected_counts["/wrist_cam/compressed"],
        "missing_topic_count": 0,
    }
    assert result.verdict is None


def test_required_topics_counts_one_missing_topic(jittery_episode: hflow.Episode) -> None:
    result = asyncio.run(required_topics(jittery_episode, topics=["/joint_states", "/imu"]))

    assert result.measurements["/joint_states/present"] is True
    assert result.measurements["/imu/present"] is False
    assert result.measurements["/imu/message_count"] == 0
    assert result.measurements["missing_topic_count"] == 1


def test_required_topics_records_a_topic_absent_from_the_file(
    jittery_episode: hflow.Episode,
) -> None:
    result = asyncio.run(required_topics(jittery_episode, topics=["/not-recorded"]))

    assert result.measurements == {
        "/not-recorded/present": False,
        "/not-recorded/message_count": 0,
        "missing_topic_count": 1,
    }


def test_required_topics_aggregates_multiple_channels_for_one_topic(tmp_path: Path) -> None:
    source = tmp_path / "multi-channel.mcap"
    with source.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        first_channel = writer.register_channel(
            topic="/status", message_encoding="json", schema_id=0
        )
        second_channel = writer.register_channel(
            topic="/status", message_encoding="json", schema_id=0
        )
        for index in range(2):
            writer.add_message(
                first_channel,
                log_time=index,
                publish_time=index,
                data=b"{}",
            )
        for index in range(3):
            writer.add_message(
                second_channel,
                log_time=10 + index,
                publish_time=10 + index,
                data=b"{}",
            )
        writer.finish()

    with hflow.Episode(source) as episode:
        result = asyncio.run(required_topics(episode, topics=["/status"]))

    assert result.measurements == {
        "/status/present": True,
        "/status/message_count": 5,
        "missing_topic_count": 0,
    }


def test_action_rate_reports_each_topic_at_its_own_rate(
    jittery_episode: hflow.Episode,
) -> None:
    """Pooling several topics into one figure reported their sum as if it were
    a rate any single stream ran at. Each topic now answers for itself, and the
    pooled throughput is named as the different quantity it is.
    """
    camera_topic = "/wrist_cam/compressed"
    result = asyncio.run(action_rate(jittery_episode, topics=["/joint_states", camera_topic]))

    joint_rate_hz = result.measurements["/joint_states/message_rate_hz"]
    camera_rate_hz = result.measurements[f"{camera_topic}/message_rate_hz"]
    pooled_rate_hz = result.measurements["pooled_message_rate_hz"]
    assert isinstance(joint_rate_hz, float)
    assert isinstance(camera_rate_hz, float)
    assert isinstance(pooled_rate_hz, float)

    # Adding a 15 Hz camera must not inflate what the 100 Hz joint stream reports.
    assert joint_rate_hz == pytest.approx(100.0, abs=0.5)
    assert camera_rate_hz == pytest.approx(15.0, abs=0.5)
    assert pooled_rate_hz > joint_rate_hz


def test_action_rate_reports_zero_for_registered_empty_topic(empty_channel_episode: Path) -> None:
    with hflow.Episode(empty_channel_episode) as episode:
        result = asyncio.run(action_rate(episode, topics=["/joint_states"]))

    assert result.measurements == {
        "/joint_states/message_rate_hz": 0.0,
        "pooled_message_rate_hz": 0.0,
    }


def test_action_rate_empty_topic_does_not_change_populated_or_pooled_rate(tmp_path: Path) -> None:
    source = tmp_path / "populated-and-empty.mcap"
    with source.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        populated_channel = writer.register_channel(
            topic="/joint_states", message_encoding="json", schema_id=0
        )
        writer.register_channel(topic="/wrench", message_encoding="json", schema_id=0)
        for index in range(10):
            timestamp_ns = index * 10_000_000
            writer.add_message(
                populated_channel,
                log_time=timestamp_ns,
                publish_time=timestamp_ns,
                data=b"{}",
            )
        writer.finish()

    with hflow.Episode(source) as episode:
        result = asyncio.run(action_rate(episode, topics=["/joint_states", "/wrench"]))

    assert result.measurements["/joint_states/message_rate_hz"] == pytest.approx(100.0)
    assert result.measurements["/wrench/message_rate_hz"] == 0.0
    assert result.measurements["pooled_message_rate_hz"] == pytest.approx(100.0)


def test_content_digest_identifies_duplicate_content(tmp_path: Path) -> None:
    # Digest behavior is independent of camera encoding. A tiny state stream
    # keeps this contract focused on message content instead of fixture cost.
    first = synthesize_episode(tmp_path / "a.mcap", TINY_STATE_ONLY_SPEC)
    duplicate = synthesize_episode(tmp_path / "b.mcap", TINY_STATE_ONLY_SPEC)
    different = synthesize_episode(tmp_path / "c.mcap", replace(TINY_STATE_ONLY_SPEC, seed=1))
    with (
        hflow.Episode(first) as ep_a,
        hflow.Episode(duplicate) as ep_b,
        hflow.Episode(different) as ep_c,
    ):
        digest_a = asyncio.run(content_digest(ep_a)).measurements["content_digest"]
        digest_b = asyncio.run(content_digest(ep_b)).measurements["content_digest"]
        digest_c = asyncio.run(content_digest(ep_c)).measurements["content_digest"]
    assert digest_a == digest_b
    assert digest_a != digest_c


def test_content_digest_keeps_shared_topics_separate_across_spill_and_edits(tmp_path: Path) -> None:
    path = tmp_path / "shared.mcap"
    large = b"a" * (1024 * 1024 + 1)
    with path.open("wb") as stream:
        writer = StockWriter(stream, use_statistics=False)
        writer.start()
        later_topic = writer.register_channel("/z", "raw", 0)
        first = writer.register_channel("/a", "raw", 0)
        second = writer.register_channel("/a", "raw", 0)
        writer.add_message(second, 1, b"other", 1)
        writer.add_message(later_topic, 2, b"last", 2)
        writer.add_message(first, 3, large, 3)
        writer.add_message(first, 1, b"start", 1)
        writer.finish()

    def expected(last_time: int, last_payload: bytes) -> str:
        digest = hashlib.sha256()
        for topic, rows in [
            (b"/a", [(1, b"start"), (3, large)]),
            (b"/a", [(1, b"other")]),
            (b"/z", [(last_time, last_payload)]),
        ]:
            digest.update(topic)
            digest.update(len(rows).to_bytes(8, "big"))
            for timestamp, payload in rows:
                digest.update(timestamp.to_bytes(8, "big", signed=True))
                digest.update(len(payload).to_bytes(8, "big"))
                digest.update(payload)
        return digest.hexdigest()

    # The digest must also work when the scratch directory cannot be created.
    with hflow.Episode(path, workdir=path / "scratch") as episode:
        unstaged = asyncio.run(content_digest(episode))
        assert unstaged.measurements["content_digest"] == expected(2, b"last")

    with hflow.Episode(path) as episode:
        original = asyncio.run(content_digest(episode))
        assert original.measurements["content_digest"] == expected(2, b"last")
        channel = episode.channel(later_topic)
        channel.timestamps[0] = -4
        channel.raw[0] = b"edited"
        edited = asyncio.run(content_digest(episode))
        assert edited.measurements["content_digest"] == expected(-4, b"edited")


def test_camera_frame_stats_sees_the_injected_black_segment(tmp_path: Path) -> None:
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(duration_s=4.0, cameras=("wrist_cam",), black_segment=(1.0, 2.0)),
    )
    with hflow.Episode(canonical) as episode:
        camera_topic = episode.cameras[0]
        result = asyncio.run(camera_frame_stats(episode))
    black_frame_pct = result.measurements[f"{camera_topic}/black_frame_pct"]
    assert isinstance(black_frame_pct, float)
    # 1 s of 4 s is black; decode boundaries make the exact count fuzzy.
    assert 10.0 < black_frame_pct < 50.0
    # Non-bright fixture: overexposed_frame_pct should be 0.0 at default threshold.
    overexposed_frame_pct = result.measurements[f"{camera_topic}/overexposed_frame_pct"]
    assert isinstance(overexposed_frame_pct, float)
    assert overexposed_frame_pct == 0.0
    message_count = result.measurements[f"{camera_topic}/message_count"]
    decoded_frame_count = result.measurements[f"{camera_topic}/decoded_frame_count"]
    assert message_count == decoded_frame_count
    assert result.measurements[f"{camera_topic}/decode_deficit_pct"] == pytest.approx(0.0)
    # No dropped frames were injected: the stored count matches the rate.
    assert result.measurements[f"{camera_topic}/frame_deficit_pct"] == pytest.approx(0.0)
    assert result.measurements[f"{camera_topic}/expected_frame_count"] == message_count
    # Which binary measured this: a pinned-build bump moves readings without
    # moving the check's version, so the instrument names itself in the row.
    instrument = result.measurements["camera_instrument"]
    assert isinstance(instrument, str)
    assert "ffmpeg version" in instrument


def test_camera_frame_stats_intervals_stay_on_the_log_clock_after_a_camera_gap(
    tmp_path: Path,
) -> None:
    topic = "/wrist_cam"
    recording = tmp_path / "gap.mcap"
    black_start_ns, black_end_ns = write_blackout_after_camera_gap_mcap(recording, topic)
    with hflow.Episode(recording) as episode:
        result = asyncio.run(camera_frame_stats(episode))
    # The blackout is also long enough to count as a freeze.
    assert result.intervals == [
        hflow.Interval(start_ns=black_start_ns, end_ns=black_end_ns, label=f"{kind}:{topic}")
        for kind in ("black", "freeze")
    ]


def test_camera_frame_stats_handles_duplicate_and_stationary_timestamps_without_zero_division(
    tmp_path: Path,
) -> None:
    canonical = synthesize_canonical_episode(
        tmp_path, SyntheticEpisodeSpec(duration_s=1.0, image_hz=6.0, cameras=("wrist_cam",))
    )
    with hflow.Episode(canonical) as episode:
        (topic,) = episode.cameras
        # Remux on the recorded clock. A stationary clock alone cannot supply
        # a video frame rate. The check must still handle it on cached video.
        episode.video(topic)
        timestamps = episode.channel(topic).timestamps
        timestamps[:] = [10**9] * 3 + [2 * 10**9] * 3
        result = asyncio.run(camera_frame_stats(episode))
        assert result.measurements[f"{topic}/message_count"] == 6
        assert result.measurements[f"{topic}/expected_frame_count"] == 2
        assert result.measurements[f"{topic}/frame_deficit_pct"] == pytest.approx(-200.0)

        timestamps[:] = 10**9
        stationary = asyncio.run(camera_frame_stats(episode))
        assert stationary.measurements[f"{topic}/message_count"] == 6
        assert f"{topic}/expected_frame_count" not in stationary.measurements
        assert f"{topic}/frame_deficit_pct" not in stationary.measurements


def test_media_digest_matches_the_same_footage_under_different_telemetry(
    tmp_path: Path,
) -> None:
    """The case content_digest cannot see: identical footage, everything else
    different. Camera frames depend only on the camera's own spec fields, so
    varying the seed changes the joint stream and leaves the footage alone.
    """
    first = synthesize_episode(
        tmp_path / "first.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), seed=0),
    )
    second = synthesize_episode(
        tmp_path / "second.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), seed=7),
    )
    with hflow.Episode(first) as episode:
        camera_topic = episode.cameras[0]
        first_media = asyncio.run(media_digest(episode)).measurements[
            f"{camera_topic}/media_digest"
        ]
        first_content = asyncio.run(content_digest(episode)).measurements["content_digest"]
        media_bytes = asyncio.run(media_digest(episode)).measurements[f"{camera_topic}/media_bytes"]
    with hflow.Episode(second) as episode:
        second_media = asyncio.run(media_digest(episode)).measurements[
            f"{camera_topic}/media_digest"
        ]
        second_content = asyncio.run(content_digest(episode)).measurements["content_digest"]

    assert first_media == second_media, "same footage must digest the same"
    assert first_content != second_content, "differing telemetry must change content_digest"
    assert isinstance(media_bytes, int)
    assert media_bytes > 0


def test_media_digest_separates_different_footage(tmp_path: Path) -> None:
    plain = synthesize_episode(
        tmp_path / "plain.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), black_segment=None),
    )
    blacked_out = synthesize_episode(
        tmp_path / "blacked.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), black_segment=(0.5, 1.5)),
    )
    digests = []
    for source in (plain, blacked_out):
        with hflow.Episode(source) as episode:
            camera_topic = episode.cameras[0]
            digests.append(
                asyncio.run(media_digest(episode)).measurements[f"{camera_topic}/media_digest"]
            )
    assert digests[0] != digests[1]


def _only_camera_digest(source: Path) -> object:
    with hflow.Episode(source) as episode:
        (camera_topic,) = episode.cameras
        return asyncio.run(media_digest(episode)).measurements[f"{camera_topic}/media_digest"]


@pytest.mark.parametrize("canonical", [False, True], ids=["ros2-jpeg", "canonical-h264"])
def test_media_digest_matches_the_same_footage_recorded_at_another_time(
    canonical: bool, tmp_path: Path
) -> None:
    """The camera messages carry their own timestamps next to the frame bytes."""
    spec = SyntheticEpisodeSpec(
        duration_s=1.0,
        cameras=("wrist_cam",),
        black_segment=None,
        timestamp_offset_segment=None,
        joint_jump_at_s=None,
    )
    one_hour_later = replace(spec, start_time_ns=spec.start_time_ns + 3_600 * 10**9)
    digests = []
    for name, episode_spec in (("first", spec), ("later", one_hour_later)):
        directory = tmp_path / name
        directory.mkdir()
        digests.append(
            _only_camera_digest(
                synthesize_canonical_episode(directory, episode_spec)
                if canonical
                else synthesize_episode(directory / "source.mcap", episode_spec)
            )
        )
    assert digests[0] == digests[1]


def test_media_digest_follows_frame_bytes_and_order_only(tmp_path: Path) -> None:
    def digest(name: str, *frames: bytes, start_ns: int = 10**9, frame_id: str = "cam") -> object:
        source = tmp_path / f"{name}.mcap"
        write_compressed_video_mcap(
            source,
            [("/cam", start_ns + index, frame) for index, frame in enumerate(frames)],
            frame_id_by_topic={"/cam": frame_id},
        )
        return _only_camera_digest(source)

    original = digest("original", b"first", b"second")
    assert digest("restamped", b"first", b"second", start_ns=5 * 10**9) == original
    assert digest("renamed", b"first", b"second", frame_id="other") == original
    assert digest("changed", b"first", b"Second") != original
    assert digest("reordered", b"second", b"first") != original
    assert digest("resplit", b"firsts", b"econd") != original


def _json_camera_digest(source: Path, *frames: str) -> object:
    with source.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start()
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo", encoding="jsonschema", data=b"{}"
        )
        channel_id = writer.register_channel(
            topic="/cam", message_encoding="json", schema_id=schema_id
        )
        for index, frame in enumerate(frames):
            message = {
                "timestamp": {"sec": 1, "nsec": index},
                "frame_id": "cam",
                "data": frame,
                "format": "h264",
            }
            writer.add_message(
                channel_id, log_time=index, publish_time=index, data=json.dumps(message).encode()
            )
        writer.finish()
    return _only_camera_digest(source)


def test_media_digest_matches_the_same_frames_in_json_and_protobuf(tmp_path: Path) -> None:
    # The second frame's base64 needs padding and differs between the standard
    # and URL-safe alphabets.
    frames = (b"abc", b"\xfb\xff\xfe\x00")
    protobuf_source = tmp_path / "protobuf.mcap"
    write_compressed_video_mcap(
        protobuf_source, [("/cam", 10**9 + index, frame) for index, frame in enumerate(frames)]
    )
    expected = _only_camera_digest(protobuf_source)

    standard = [base64.b64encode(frame).decode() for frame in frames]
    url_safe = [base64.urlsafe_b64encode(frame).decode().rstrip("=") for frame in frames]
    assert standard[1] != url_safe[1]
    for name, texts in (("standard", standard), ("url_safe", url_safe)):
        assert _json_camera_digest(tmp_path / f"{name}.mcap", *texts) == expected


def test_media_digest_keeps_invalid_json_frames_apart(tmp_path: Path) -> None:
    """Invalid base64 is not repaired into the digest of a frame it does not hold."""
    texts = ("YWJj", "YW!Jj", "YW?Jj", "YWJjY")
    digests = {
        _json_camera_digest(tmp_path / f"{index}.mcap", text) for index, text in enumerate(texts)
    }
    assert len(digests) == len(texts)


def test_media_digest_still_identifies_damaged_camera_messages(tmp_path: Path) -> None:
    source = tmp_path / "damaged.mcap"
    write_compressed_video_mcap(source, [("/cam", 10**9, b"first"), ("/cam", 2 * 10**9, b"second")])
    digests = []
    with hflow.Episode(source) as episode:
        raw = episode.channel("/cam").raw
        for damaged in (b"\xff", b"\xff\xff"):
            raw[0] = damaged
            digests.append(asyncio.run(media_digest(episode)).measurements["/cam/media_digest"])
    assert digests[0] != digests[1]


def test_keyframe_interval_reports_the_encoders_gop(tmp_path: Path) -> None:
    """The canonical encoder writes a keyframe every gop_seconds, so the
    measured cadence is the writer's own contract read back off the stream.
    """
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(duration_s=4.0, cameras=("wrist_cam",), black_segment=None),
    )
    with hflow.Episode(canonical) as episode:
        camera_topic = episode.cameras[0]
        result = asyncio.run(keyframe_interval(episode))

    keyframe_count = result.measurements[f"{camera_topic}/keyframe_count"]
    assert isinstance(keyframe_count, int)
    assert keyframe_count >= 2
    assert result.measurements[f"{camera_topic}/first_frame_is_keyframe"] == 1
    max_gap_s = result.measurements[f"{camera_topic}/max_keyframe_gap_s"]
    assert isinstance(max_gap_s, float)
    # The VLA preset targets 1 s GOPs; allow the fps-estimate rounding the
    # encoder applies when converting seconds to a frame count.
    assert 0.5 < max_gap_s < 1.6
    assert result.verdict is None


@pytest.mark.parametrize(
    "cameras",
    [
        pytest.param(None, id="all-cameras"),
        pytest.param([], id="no-cameras"),
        pytest.param(["/empty/compressed"], id="empty-camera"),
        pytest.param(["/multiple/compressed"], id="one-camera"),
        pytest.param(["/single/compressed", "/empty/compressed"], id="nonempty-and-empty"),
        pytest.param(["/multiple/compressed", "/multiple/compressed"], id="repeated-selection"),
    ],
)
def test_keyframe_interval_preserves_measurements_across_selections(
    cameras: list[str] | None, tmp_path: Path
) -> None:
    """Cover irregular timestamps, a keyframe at the tail and an empty channel."""
    source = tmp_path / "keyframes.mcap"
    aud = b"\x00\x00\x00\x01\x09\xf0"
    keyframe = aud + b"\x00\x00\x00\x01\x65\xb0"
    non_keyframe = aud + b"\x00\x00\x00\x01\x41\xc0"
    keyframe_indexes_by_camera = {"none": (), "single": (4,), "multiple": (0, 2, 3)}
    write_compressed_video_mcap(
        source,
        [
            (
                f"/{camera}/compressed",
                timestamp_s * 1_000_000_000,
                keyframe if index in keyframe_indexes else non_keyframe,
            )
            for camera, keyframe_indexes in keyframe_indexes_by_camera.items()
            for index, timestamp_s in enumerate((1, 2, 4, 7, 8))
        ],
        # An Annex B delimiter in message metadata must not split a picture.
        frame_id_by_topic={
            f"/{camera}/compressed": f"\x00\x00\x01\x09{camera}"
            for camera in keyframe_indexes_by_camera
        },
        empty_topics=["/empty/compressed"],
    )

    expected = {
        "/empty/compressed/scanned_frame_count": 0,
        "/none/compressed/scanned_frame_count": 5,
        "/none/compressed/keyframe_count": 0,
        "/none/compressed/first_frame_is_keyframe": 0,
        "/single/compressed/scanned_frame_count": 5,
        "/single/compressed/keyframe_count": 1,
        "/single/compressed/first_frame_is_keyframe": 0,
        "/single/compressed/max_keyframe_gap_s": 0.0,
        "/multiple/compressed/scanned_frame_count": 5,
        "/multiple/compressed/keyframe_count": 3,
        "/multiple/compressed/first_frame_is_keyframe": 1,
        "/multiple/compressed/max_keyframe_gap_s": 3.0,
        "/multiple/compressed/median_keyframe_interval_s": 3.0,
    }
    if cameras is not None:
        expected = {
            key: value for key, value in expected.items() if key.rsplit("/", 1)[0] in cameras
        }

    with hflow.Episode(source) as episode:
        result = asyncio.run(keyframe_interval(episode, cameras=cameras))
        assert result.measurements == expected
        assert result.verdict is None
        assert hflow.checks._keyframe_interval_keys(episode, cameras=cameras) == set(expected)


def test_payload_checks_preserve_batch_boundaries_and_loaded_edits(tmp_path: Path) -> None:
    source = tmp_path / "camera.mcap"
    topic = "/camera"
    delimiter = b"\x00\x00\x00\x01\x09\xf0"
    keyframe = delimiter + b"\x00\x00\x00\x01\x65\xb0"
    predicted = delimiter + b"\x00\x00\x00\x01\x41\xc0"
    write_compressed_video_mcap(
        source,
        [
            (topic, index * 10**9, keyframe if index in {0, 1024} else predicted)
            for index in range(1026)
        ],
    )
    with hflow.Episode(source) as episode:
        original = asyncio.run(content_digest(episode))
        media = asyncio.run(media_digest(episode))
        cadence = asyncio.run(keyframe_interval(episode))
        assert cadence.measurements[f"{topic}/max_keyframe_gap_s"] == 1024.0
        channel = episode.channel(topic)
        assert asyncio.run(content_digest(episode)) == original
        channel.timestamps[0] = -(10**9)
        assert asyncio.run(content_digest(episode)) != original
        assert asyncio.run(media_digest(episode)) == media
        channel.raw[0] = channel.raw[1]
        assert asyncio.run(media_digest(episode)) != media
        edited = asyncio.run(keyframe_interval(episode))
        assert edited.measurements[f"{topic}/first_frame_is_keyframe"] == 0
        assert edited.measurements[f"{topic}/keyframe_count"] == 1


_PREFIX_TOPIC_PAIRS = [
    pytest.param(("/cam", "/cam/depth"), id="bare-parent"),
    pytest.param(("/cam/compressed", "/cam/compressed/depth"), id="compressed-parent"),
]


@pytest.mark.parametrize("topics", _PREFIX_TOPIC_PAIRS)
def test_media_digest_keeps_camera_topics_that_share_a_path_prefix_apart(
    topics: tuple[str, str], tmp_path: Path
) -> None:
    """A camera topic that is a path prefix of another (``/cam`` and
    ``/cam/depth``) must not claim the other's keys as its own.
    """
    parent, child = topics
    aud = b"\x00\x00\x00\x01\x09\xf0"
    keyframe = aud + b"\x00\x00\x00\x01\x65\xb0"
    non_keyframe = aud + b"\x00\x00\x00\x01\x41\xc0"
    source = tmp_path / "prefix.mcap"
    payloads = write_compressed_video_mcap(
        source,
        [
            (parent, 1_000_000_000, keyframe),
            (parent, 2_000_000_000, non_keyframe),
            (child, 1_000_000_000, keyframe),
            (child, 2_000_000_000, non_keyframe),
            (child, 3_000_000_000, non_keyframe),
        ],
    )

    frames = {parent: [keyframe, non_keyframe], child: [keyframe, non_keyframe, non_keyframe]}

    def expected_digest(topic: str) -> str:
        digest = hashlib.sha256()
        for frame in frames[topic]:
            digest.update(len(frame).to_bytes(8, "big"))
            digest.update(frame)
        return digest.hexdigest()

    with hflow.Episode(source) as episode:
        assert set(episode.cameras) == {parent, child}
        result = asyncio.run(media_digest(episode))

    assert result.measurements == {
        f"{parent}/media_digest": expected_digest(parent),
        f"{parent}/media_bytes": sum(len(payload) for payload in payloads[parent]),
        f"{child}/media_digest": expected_digest(child),
        f"{child}/media_bytes": sum(len(payload) for payload in payloads[child]),
    }
    assert (
        result.measurements[f"{parent}/media_digest"]
        != result.measurements[f"{child}/media_digest"]
    )


@pytest.mark.parametrize("topics", _PREFIX_TOPIC_PAIRS)
def test_keyframe_interval_keeps_camera_topics_that_share_a_path_prefix_apart(
    topics: tuple[str, str], tmp_path: Path
) -> None:
    """Each camera reports its own keyframe cadence when one topic is a path
    prefix of the other; the parent's keys never absorb the child's.
    """
    parent, child = topics
    aud = b"\x00\x00\x00\x01\x09\xf0"
    keyframe = aud + b"\x00\x00\x00\x01\x65\xb0"
    non_keyframe = aud + b"\x00\x00\x00\x01\x41\xc0"
    source = tmp_path / "prefix_keyframes.mcap"
    # parent: keyframes at 1 s and 4 s (gap 3 s); child: only the first of four.
    write_compressed_video_mcap(
        source,
        [
            (parent, 1_000_000_000, keyframe),
            (parent, 2_000_000_000, non_keyframe),
            (parent, 4_000_000_000, keyframe),
            (child, 1_000_000_000, keyframe),
            (child, 2_000_000_000, non_keyframe),
            (child, 3_000_000_000, non_keyframe),
            (child, 5_000_000_000, non_keyframe),
        ],
    )

    with hflow.Episode(source) as episode:
        assert set(episode.cameras) == {parent, child}
        result = asyncio.run(keyframe_interval(episode))
        assert hflow.checks._keyframe_interval_keys(episode) == set(result.measurements)

    assert result.measurements == {
        f"{parent}/scanned_frame_count": 3,
        f"{parent}/keyframe_count": 2,
        f"{parent}/first_frame_is_keyframe": 1,
        f"{parent}/max_keyframe_gap_s": 3.0,
        f"{parent}/median_keyframe_interval_s": 3.0,
        f"{child}/scanned_frame_count": 4,
        f"{child}/keyframe_count": 1,
        f"{child}/first_frame_is_keyframe": 1,
        f"{child}/max_keyframe_gap_s": 4.0,
    }


def test_fps_conformance_classifies_matching_and_half_rate_streams(tmp_path: Path) -> None:
    source = synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), image_hz=10.0),
    )
    with hflow.Episode(source) as episode:
        camera_topic = episode.cameras[0]
        matching = asyncio.run(camera_fps_conformance(episode, nominal_fps={camera_topic: 10}))
        # The corpus says 5 Hz; this stream ran at twice that.
        doubled = asyncio.run(camera_fps_conformance(episode, nominal_fps={camera_topic: 5}))
        implausible = asyncio.run(camera_fps_conformance(episode, nominal_fps={camera_topic: 300}))
        undeclared = asyncio.run(camera_fps_conformance(episode))

    assert matching.measurements[f"{camera_topic}/derived_fps"] == 10
    assert matching.measurements[f"{camera_topic}/fps_resolution"] == "matches-nominal"
    assert matching.measurements[f"{camera_topic}/fps_ratio"] == pytest.approx(1.0)
    assert doubled.measurements[f"{camera_topic}/fps_resolution"] == "downsample-2x"
    assert doubled.measurements[f"{camera_topic}/fps_ratio"] == pytest.approx(2.0)
    assert implausible.measurements[f"{camera_topic}/fps_resolution"] == "unrecoverable"
    assert undeclared.measurements[f"{camera_topic}/fps_resolution"] == "no-nominal-declared"


def test_fps_conformance_rejects_invalid_thresholds(camera_less_episode: Path) -> None:
    refused_thresholds: list[tuple[str, Any, str]] = [
        ("max_plausible_fps", True, r"^max_plausible_fps must be "),
        *(
            ("max_plausible_fps", value, r"^max_plausible_fps must be ")
            for value in (float("nan"), float("inf"), 0)
        ),
        ("downsample_tolerance_fps", True, r"^downsample_tolerance_fps must be "),
        *(
            (
                "downsample_tolerance_fps",
                value,
                r"^downsample_tolerance_fps must be ",
            )
            for value in (float("nan"), float("inf"), -1)
        ),
    ]

    with hflow.Episode(camera_less_episode) as episode:
        for parameter_name, refused_value, message_pattern in refused_thresholds:
            with pytest.raises(ValueError, match=message_pattern):
                asyncio.run(camera_fps_conformance(episode, **{parameter_name: refused_value}))

        # Zero tolerance is a meaningful setting, not a missing one: it asks
        # for an exact rate match. The two parameters therefore take different
        # bars, > 0 for the plausibility ceiling and >= 0 here. Tightening
        # this one to > 0 went unnoticed by every other case, so it is pinned.
        asyncio.run(camera_fps_conformance(episode, downsample_tolerance_fps=0))

        # Fractional thresholds are why these widened from int to float:
        # 29.97 and 23.976 are real camera rates.
        asyncio.run(
            camera_fps_conformance(episode, max_plausible_fps=29.97, downsample_tolerance_fps=0.5)
        )


@pytest.fixture(scope="module")
def held_joints_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every joint held for 1 s of a 4 s camera-less stream, read-only."""
    return synthesize_episode(
        tmp_path_factory.mktemp("held") / "held.mcap",
        SyntheticEpisodeSpec(
            duration_s=4.0,
            cameras=(),
            joint_jump_at_s=None,
            joint_freeze_segment=(1.0, 2.0),
        ),
    )


@pytest.fixture(scope="module")
def moving_joints_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 3 s camera-less stream that never holds or jumps, read-only."""
    return synthesize_episode(
        tmp_path_factory.mktemp("moving") / "moving.mcap",
        SyntheticEpisodeSpec(duration_s=3.0, cameras=(), joint_jump_at_s=None),
    )


def test_action_integrity_finds_the_injected_frozen_run(held_joints_episode: Path) -> None:
    """A stalled publisher repeats samples bit-for-bit; a still robot does not.
    The fixture holds every joint for 1 s of a 4 s stream.
    """
    with hflow.Episode(held_joints_episode) as episode:
        result = asyncio.run(action_integrity(episode))

    assert result.measurements["/joint_states/nan_count"] == 0
    assert result.measurements["/joint_states/inf_count"] == 0
    assert result.measurements["/joint_states/frozen_run_count"] == 1
    longest_run_fraction = result.measurements["/joint_states/frozen_longest_run_fraction"]
    assert isinstance(longest_run_fraction, float)
    # 1 s held out of 4 s recorded.
    assert longest_run_fraction == pytest.approx(0.25, abs=0.02)

    frozen_intervals = [i for i in result.intervals if i.label == "frozen:/joint_states"]
    assert len(frozen_intervals) == 1
    held_duration_s = (frozen_intervals[0].end_ns - frozen_intervals[0].start_ns) / 1e9
    assert held_duration_s == pytest.approx(1.0, abs=0.05)
    assert result.verdict is None


def test_action_integrity_reports_a_clean_stream_as_clean(moving_joints_episode: Path) -> None:
    with hflow.Episode(moving_joints_episode) as episode:
        result = asyncio.run(action_integrity(episode))

    assert result.measurements["/joint_states/nan_count"] == 0
    assert result.measurements["/joint_states/frozen_run_count"] == 0
    assert result.measurements["/joint_states/frozen_step_pct"] == 0.0
    assert result.measurements["/joint_states/unchanged_dimension_count"] == 0
    assert result.intervals == []


def test_action_integrity_handles_non_monotonic_timestamps_with_frozen_run() -> None:
    """Non-monotonic or backward timestamps during a frozen run must not cause
    interval count and run length count mismatch in zip(..., strict=True).
    """
    from unittest.mock import MagicMock

    mock_channel = MagicMock()
    # Backward timestamps across frozen steps: t[1] < t[0]
    mock_channel.timestamps = np.array([2_000_000_000, 1_000_000_000, 3_000_000_000, 4_000_000_000])
    mock_channel.to_numpy.return_value = np.array([[1.0], [1.0], [2.0], [2.0]])

    mock_episode = MagicMock(spec=hflow.Episode)
    mock_episode.channel.return_value = mock_channel

    result = hflow.checks._measure_action_integrity(mock_episode, topic="/joint_states")
    assert result.measurements["/joint_states/frozen_run_count"] == 2
    assert len(result.intervals) == 2
    for interval in result.intervals:
        assert interval.start_ns <= interval.end_ns
        assert interval.label == "frozen:/joint_states"


def test_camera_signal_quality_measures_range_exposure_and_stillness(tmp_path: Path) -> None:
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(duration_s=3.0, cameras=("wrist_cam",), black_segment=None),
    )
    with hflow.Episode(canonical) as episode:
        camera_topic = episode.cameras[0]
        result = asyncio.run(camera_signal_quality(episode))

    # The coding range is a measured fact, recorded with the evidence behind it.
    full_range = result.measurements[f"{camera_topic}/full_range_detected"]
    luma_min = result.measurements[f"{camera_topic}/luma_min"]
    luma_max = result.measurements[f"{camera_topic}/luma_max"]
    assert full_range in (0, 1)
    assert isinstance(luma_min, float)
    assert isinstance(luma_max, float)
    assert 0.0 <= luma_min <= luma_max <= 255.0
    # The verdict must be consistent with its own evidence.
    assert bool(full_range) == (luma_min < 16.0 or luma_max > 235.0)

    # The test pattern moves, so stillness is well above zero.
    frame_difference_mean = result.measurements[f"{camera_topic}/frame_difference_mean"]
    assert isinstance(frame_difference_mean, float)
    assert frame_difference_mean > 0.0

    # A clean synthetic encode carries no impulse noise.
    assert result.measurements[f"{camera_topic}/temporal_outlier_max"] == pytest.approx(
        0.0, abs=1e-3
    )
    assert result.verdict is None


def test_camera_signal_quality_counts_frames_without_summary_statistics(tmp_path: Path) -> None:
    canonical = synthesize_canonical_episode(
        tmp_path, SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist",), image_hz=5.0)
    )
    path = tmp_path / "no-statistics.mcap"
    with hflow.Episode(canonical) as source, path.open("wb") as stream:
        (topic,) = source.cameras
        camera = source.channel(topic)
        info = camera.info
        writer = StockWriter(stream, use_statistics=False)
        writer.start()
        schema = writer.register_schema(info.schema_name, info.schema_encoding, info.schema_data)
        channel = writer.register_channel(topic, info.message_encoding, schema)
        for timestamp, payload in zip(camera.timestamps.tolist(), camera.raw, strict=True):
            writer.add_message(channel, timestamp, payload, timestamp)
        writer.finish()

    with hflow.Episode(path) as episode:
        assert episode.topics[topic].message_count == 0
        result = asyncio.run(camera_signal_quality(episode))
        assert result.measurements[f"{topic}/signal_frame_count"] == 5


def test_camera_signal_quality_sees_a_blacked_out_segment(tmp_path: Path) -> None:
    """Assertions here are deliberately build-robust.

    The suite runs against whatever ffmpeg is on PATH (see tests/conftest.py),
    and builds genuinely disagree about absolute luma: on this same fixture,
    ffmpeg 6.1 range-scales the black frames to a floor of 8 while the pinned
    8.1 preserves 0. That moves every exposure percentile and so the
    range-gated shares with it. The gate arithmetic is pinned exactly on
    synthetic instrument text in tests/test_ffmpeg.py; what must hold on any
    build is the threshold-based evidence and the ordering between signals.
    """
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(duration_s=4.0, cameras=("wrist_cam",), black_segment=(1.0, 3.0)),
    )
    with hflow.Episode(canonical) as episode:
        camera_topic = episode.cameras[0]
        result = asyncio.run(camera_signal_quality(episode))

    # Black pixels are counted against a fixed threshold of 17, which both
    # builds' black frames sit under, so the share is stable across them.
    black_share_max = result.measurements[f"{camera_topic}/black_pixel_share_max"]
    black_share_mean = result.measurements[f"{camera_topic}/black_pixel_share_mean"]
    assert isinstance(black_share_max, float)
    assert black_share_max > 90.0
    # 2 s of 4 s blacked out; decode boundaries make the exact count fuzzy.
    assert isinstance(black_share_mean, float)
    assert 25.0 < black_share_mean < 75.0

    # Half the clip near-black must drag the low percentile far below the high
    # one, whatever scale the decoder put them on.
    luma_p10_mean = result.measurements[f"{camera_topic}/luma_p10_mean"]
    luma_p90_mean = result.measurements[f"{camera_topic}/luma_p90_mean"]
    assert isinstance(luma_p10_mean, float)
    assert isinstance(luma_p90_mean, float)
    assert luma_p10_mean < luma_p90_mean / 2.0


def test_registering_both_camera_checks_caches_the_instrument(tmp_path: Path) -> None:
    """Equivalent settings share a decode even when the camera order changes."""
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(
            duration_s=2.0, cameras=("wrist_cam", "overhead"), black_segment=(0.25, 1.5)
        ),
    )
    workdir = tmp_path / "workdir"
    with hflow.Episode(canonical, workdir=workdir) as episode:
        overhead, wrist = episode.cameras
        first = asyncio.run(
            camera_frame_stats(episode, cameras=[wrist, overhead, wrist], freeze_min_duration_s=2)
        )
        assert first.measurements[f"{overhead}/black_frame_pct"] == 0
        assert first.measurements[f"{wrist}/black_frame_pct"] != 0
        assert [
            interval.label
            for interval in first.intervals
            if interval.label and interval.label.startswith("black:")
        ] == [f"black:{wrist}"]
        cached = {file: file.stat() for file in workdir.glob("*.instrument.*.txt")}
        assert len(cached) == 2
        second = asyncio.run(camera_signal_quality(episode))
        for camera_topic in episode.cameras:
            assert (
                first.measurements[f"{camera_topic}/decoded_frame_count"]
                == second.measurements[f"{camera_topic}/signal_frame_count"]
            )
        assert set(workdir.glob("*.instrument.*.txt")) == set(cached)
        for cache_path, before in cached.items():
            after = cache_path.stat()
            assert os.path.samestat(before, after)
            assert before.st_mtime_ns == after.st_mtime_ns


def test_trajectory_metrics_finds_the_injected_hold(held_joints_episode: Path) -> None:
    """A held publisher is motionless, and the fraction is time-weighted over
    the span actually measured rather than the episode span.
    """
    with hflow.Episode(held_joints_episode) as episode:
        result = asyncio.run(trajectory_metrics(episode))

    motionless_fraction = result.measurements["/joint_states/motionless_fraction"]
    assert isinstance(motionless_fraction, float)
    # 1 s held out of 4 s measured.
    assert motionless_fraction == pytest.approx(0.25, abs=0.03)
    assert result.measurements["/joint_states/non_finite_sample_count"] == 0
    assert result.measurements["/joint_states/scale_source"] == "raw"
    peak = result.measurements["/joint_states/peak_velocity"]
    mean = result.measurements["/joint_states/mean_velocity"]
    assert isinstance(peak, float)
    assert isinstance(mean, float)
    assert peak >= mean > 0.0
    assert result.verdict is None


def test_trajectory_metrics_dimension_scales_are_recorded_and_validated(
    tmp_path: Path,
) -> None:
    """Scaling is opt-in and its provenance is recorded, because a normalized
    number and a raw one are not comparable and nothing else would say which.
    """
    source = synthesize_episode(
        tmp_path / "scaled.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=(), joint_count=7),
    )
    with hflow.Episode(source) as episode:
        raw = asyncio.run(trajectory_metrics(episode))
        scaled = asyncio.run(trajectory_metrics(episode, dimension_scales=[2.0] * 7))
        with pytest.raises(ValueError, match="dimension_scales has 3 entries"):
            asyncio.run(trajectory_metrics(episode, dimension_scales=[1.0, 1.0, 1.0]))
        with pytest.raises(ValueError, match="finite and positive"):
            asyncio.run(trajectory_metrics(episode, dimension_scales=[0.0] * 7))

    assert scaled.measurements["/joint_states/scale_source"] == "user"
    raw_peak = raw.measurements["/joint_states/peak_velocity"]
    scaled_peak = scaled.measurements["/joint_states/peak_velocity"]
    assert isinstance(raw_peak, float)
    assert isinstance(scaled_peak, float)
    # Halving every dimension halves the magnitude over all of them.
    assert scaled_peak == pytest.approx(raw_peak / 2.0)


def test_trajectory_segments_localizes_the_hold(held_joints_episode: Path) -> None:
    with hflow.Episode(held_joints_episode) as episode:
        result = asyncio.run(trajectory_segments(episode))

    motionless = [i for i in result.intervals if i.label == "motionless:/joint_states"]
    assert len(motionless) == 1
    held_s = (motionless[0].end_ns - motionless[0].start_ns) / 1e9
    assert held_s == pytest.approx(1.0, abs=0.05)
    assert result.measurements["/joint_states/motionless_span_count"] == 1
    assert result.verdict is None


def test_trajectory_segments_flags_the_injected_jump_as_a_change(tmp_path: Path) -> None:
    """The jump is a step discontinuity, so it is the sharpest curvature in the
    episode and must clear a threshold derived from the episode's own spread.
    """
    source = synthesize_episode(
        tmp_path / "jump.mcap",
        SyntheticEpisodeSpec(duration_s=4.0, cameras=(), joint_jump_at_s=2.0),
    )
    with hflow.Episode(source) as episode:
        result = asyncio.run(trajectory_segments(episode))

    changes = [i for i in result.intervals if i.label == "trajectory_change:/joint_states"]
    assert changes, "the injected jump must register as a trajectory change"
    jump_ns = min(changes, key=lambda i: i.start_ns)
    episode_start_ns = int(episode.channel("/joint_states").timestamps[0])
    assert (jump_ns.start_ns - episode_start_ns) / 1e9 == pytest.approx(2.0, abs=0.1)
    # A curvature sample spans three stamps, so a reported span is never empty.
    assert all(i.end_ns > i.start_ns for i in changes)

    # The episode maximum is owned by trajectory_metrics, so read it there
    # rather than duplicating the key across two checks.
    threshold = result.measurements["/joint_states/trajectory_change_threshold"]
    with hflow.Episode(source) as episode:
        max_change = asyncio.run(trajectory_metrics(episode)).measurements[
            "/joint_states/max_trajectory_change"
        ]
    assert isinstance(threshold, float)
    assert isinstance(max_change, float)
    assert max_change > threshold


def test_trajectory_change_threshold_uses_a_true_weighted_median() -> None:
    """The threshold must come from a value a sample actually took. An
    interpolating quantile invents one, which shifts which spans flag.
    """
    from hflow._trajectory_checks import _duration_weighted_median

    values = np.array([1.0, 2.0, 100.0])
    weights = np.array([1.0, 1.0, 1.0])
    assert _duration_weighted_median(values, weights) == 2.0
    # Weight concentrated on the smallest value moves the median onto it.
    assert _duration_weighted_median(values, np.array([10.0, 1.0, 1.0])) == 1.0


def test_trajectory_profile_rejects_backward_and_duplicate_timestamps_against_accepted_history() -> (
    None
):
    """_trajectory_profile must only accept timestamps strictly newer than the
    running accepted maximum, preventing negative durations and IndexErrors from
    interspersed backward steps.
    """
    from unittest.mock import MagicMock

    from hflow._trajectory_checks import (
        _measure_trajectory_metrics,
        _measure_trajectory_segments,
        _trajectory_profile,
    )

    mock_channel = MagicMock()
    mock_channel.timestamps = np.array(
        [
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            3_000_000_000,  # backward jump relative to accepted 4s -> rejected
            4_000_000_000,  # duplicate of accepted 4s -> rejected
            5_000_000_000,  # forward relative to 4s -> accepted
        ]
    )
    mock_channel.to_numpy.return_value = np.array([[1.0], [2.0], [4.0], [3.0], [4.0], [5.0]])

    mock_episode = MagicMock(spec=hflow.Episode)
    mock_episode.channel.return_value = mock_channel

    profile = _trajectory_profile(
        mock_episode, topic="/joint_states", field=None, dimension_scales=None
    )
    assert profile is not None
    np.testing.assert_array_equal(
        profile.stamps_ns, [1_000_000_000, 2_000_000_000, 4_000_000_000, 5_000_000_000]
    )
    np.testing.assert_allclose(profile.speeds, [1.0, 1.0, 1.0])
    assert np.all(profile.step_durations_s > 0)

    # Both public measurement functions execute cleanly without error
    seg_res = _measure_trajectory_segments(mock_episode, topic="/joint_states")
    assert seg_res.measurements["/joint_states/segment_sample_count"] == 4

    met_res = _measure_trajectory_metrics(mock_episode, topic="/joint_states")
    assert met_res.measurements["/joint_states/trajectory_sample_count"] == 4
    assert met_res.measurements["/joint_states/trajectory_span_s"] == 4.0


def test_trajectory_profile_handles_retrograde_series_retaining_fewer_than_two_samples() -> None:
    """When a backward timestamp leaves fewer than two strictly-increasing samples,
    _trajectory_profile returns None and checks report raw sample counts without crashing (#714).
    """
    from unittest.mock import MagicMock

    from hflow._trajectory_checks import (
        _measure_trajectory_metrics,
        _measure_trajectory_segments,
        _trajectory_profile,
    )

    # Exact reproduction from issue #714
    mock_channel = MagicMock()
    mock_channel.timestamps = np.array(
        [
            10_000_000_000,
            1_000_000_000,
            2_000_000_000,
            3_000_000_000,
            4_000_000_000,
            5_000_000_000,
        ]
    )
    mock_channel.to_numpy.return_value = np.array([[1.0], [2.0], [5.0], [1.0], [7.0], [3.0]])

    mock_episode = MagicMock(spec=hflow.Episode)
    mock_episode.channel.return_value = mock_channel

    assert (
        _trajectory_profile(mock_episode, topic="/joint_states", field=None, dimension_scales=None)
        is None
    )

    seg_res = _measure_trajectory_segments(mock_episode, topic="/joint_states")
    assert seg_res.measurements["/joint_states/segment_sample_count"] == 6

    met_res = _measure_trajectory_metrics(mock_episode, topic="/joint_states")
    assert met_res.measurements["/joint_states/trajectory_sample_count"] == 6


def test_trajectory_metrics_emits_unsettled_ratio_for_a_moving_episode(
    moving_joints_episode: Path,
) -> None:
    """A moving episode has mean_velocity > 0, so the unsettled ratio is
    defined and must be emitted alongside final_pose_speed.
    """
    with hflow.Episode(moving_joints_episode) as episode:
        result = asyncio.run(trajectory_metrics(episode))

    assert result.measurements["/joint_states/motionless_fraction"] == pytest.approx(0.0)
    assert "/joint_states/final_pose_speed" in result.measurements
    assert "/joint_states/final_pose_unsettled_ratio" in result.measurements
    ratio = result.measurements["/joint_states/final_pose_unsettled_ratio"]
    assert isinstance(ratio, float)


def test_trajectory_metrics_omits_unsettled_ratio_for_a_motionless_episode(
    tmp_path: Path,
) -> None:
    """A fully frozen episode has mean_velocity == 0.0, so dividing by it
    is undefined. final_pose_speed is still recorded; the ratio is not.
    """
    source = synthesize_episode(
        tmp_path / "frozen.mcap",
        SyntheticEpisodeSpec(
            duration_s=3.0,
            cameras=(),
            joint_jump_at_s=None,
            joint_freeze_segment=(0.0, 3.0),
        ),
    )
    with hflow.Episode(source) as episode:
        result = asyncio.run(trajectory_metrics(episode))

    assert "/joint_states/final_pose_speed" in result.measurements
    assert "/joint_states/final_pose_unsettled_ratio" not in result.measurements


def test_trajectory_metrics_emits_final_pose_speed_for_low_frequency_stream(
    tmp_path: Path,
) -> None:
    """A stream with sample period exceeding final_pose_window_s (e.g. 1 Hz)
    must still emit final_pose_speed and final_pose_unsettled_ratio for the final step.
    """
    source = synthesize_episode(
        tmp_path / "low_freq.mcap",
        SyntheticEpisodeSpec(
            duration_s=5.0,
            cameras=(),
            joint_hz=1.0,
            joint_jump_at_s=None,
        ),
    )
    with hflow.Episode(source) as episode:
        result = asyncio.run(trajectory_metrics(episode))

    speed = result.measurements.get("/joint_states/final_pose_speed")
    assert isinstance(speed, float)
    assert speed > 0
    ratio = result.measurements.get("/joint_states/final_pose_unsettled_ratio")
    assert isinstance(ratio, float)
    assert ratio > 0


def test_trajectory_metrics_time_weights_final_pose_speed_identically_to_mean_velocity(
    tmp_path: Path,
) -> None:
    """When the final window spans the full episode, duration-weighting guarantees
    final_pose_speed matches mean_velocity identically, so unsettled ratio is 1.0.
    """
    source = synthesize_episode(
        tmp_path / "short.mcap",
        SyntheticEpisodeSpec(
            duration_s=0.4,
            cameras=(),
            joint_jump_at_s=None,
        ),
    )
    with hflow.Episode(source) as episode:
        result = asyncio.run(trajectory_metrics(episode, final_pose_window_s=0.5))

    assert result.measurements["/joint_states/final_pose_unsettled_ratio"] == pytest.approx(1.0)


def test_trajectory_metrics_weights_by_window_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Steps crossing the window boundary are weighted by their overlap with the window."""
    from unittest.mock import MagicMock

    import hflow._trajectory_checks as trajectory_checks_module

    # Window is 0.5s (t in [1.5s, 2.0s]).
    # Step 0: [0.0s, 1.7s], speed 1.0 -> overlaps [1.5s, 1.7s] for 0.2s
    # Step 1: [1.7s, 1.9s], speed 10.0 -> overlaps [1.7s, 1.9s] for 0.2s
    # Step 2: [1.9s, 2.0s], speed 100.0 -> overlaps [1.9s, 2.0s] for 0.1s
    # Total overlap: 0.2 + 0.2 + 0.1 = 0.5s.
    # Weighted speed: (1.0*0.2 + 10.0*0.2 + 100.0*0.1) / 0.5 = 24.4
    profile = trajectory_checks_module._TrajectoryProfile(
        stamps_ns=np.array([0, 1_700_000_000, 1_900_000_000, 2_000_000_000]),
        step_durations_s=np.array([1.7, 0.2, 0.1]),
        speeds=np.array([1.0, 10.0, 100.0]),
        curvatures=np.empty(0),
        non_finite_sample_count=0,
        scale_source="raw",
    )
    monkeypatch.setattr(
        trajectory_checks_module,
        "_trajectory_profile",
        lambda episode, topic, field, dimension_scales: profile,
    )
    mock_ep = MagicMock(spec=hflow.Episode)
    result = trajectory_checks_module._measure_trajectory_metrics(mock_ep, final_pose_window_s=0.5)
    assert result.measurements["/joint_states/final_pose_speed"] == pytest.approx(24.4)


def test_trajectory_metrics_omits_final_pose_speed_when_final_window_is_unmeasurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all steps overlapping the final window are non-finite (unmeasurable),
    final_pose_speed and final_pose_unsettled_ratio must be omitted rather than
    falling back to earlier steps in the episode.
    """
    from unittest.mock import MagicMock

    import hflow._trajectory_checks as trajectory_checks_module

    # Window is 0.5s (t in [1.5s, 2.0s]).
    # Step 0: [0.0s, 1.4s], speed 1.0 (measurable, ends before window starts at 1.5s)
    # Step 1: [1.4s, 2.0s], speed NaN (overlaps window [1.5s, 2.0s], but non-finite)
    profile = trajectory_checks_module._TrajectoryProfile(
        stamps_ns=np.array([0, 1_400_000_000, 2_000_000_000]),
        step_durations_s=np.array([1.4, 0.6]),
        speeds=np.array([1.0, np.nan]),
        curvatures=np.empty(0),
        non_finite_sample_count=1,
        scale_source="raw",
    )
    monkeypatch.setattr(
        trajectory_checks_module,
        "_trajectory_profile",
        lambda episode, topic, field, dimension_scales: profile,
    )
    mock_ep = MagicMock(spec=hflow.Episode)
    result = trajectory_checks_module._measure_trajectory_metrics(mock_ep, final_pose_window_s=0.5)
    assert "/joint_states/final_pose_speed" not in result.measurements
    assert "/joint_states/final_pose_unsettled_ratio" not in result.measurements
    mean = result.measurements.get("/joint_states/mean_velocity")
    assert isinstance(mean, float)
    assert mean > 0


@pytest.fixture(scope="module")
def camera_less_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An episode with no camera topics.

    #445 and #447: these guards used to sit inside the per-camera loop, so on
    an episode with no cameras they never ran and a bad threshold was accepted
    silently. Every case below runs here, because an episode WITH cameras also
    raises ValueError from camera processing and cannot tell the two apart.
    """
    return synthesize_episode(
        tmp_path_factory.mktemp("guards") / "episode.mcap", TINY_STATE_ONLY_SPEC
    )


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("black_frame_amount_pct", True, "black_frame_amount_pct must be an int, got bool"),
        ("black_frame_amount_pct", 101, "black_frame_amount_pct must be in [0, 100], got 101"),
        ("black_pixel_threshold", True, "black_pixel_threshold must be an int, got bool"),
        ("black_pixel_threshold", 256, "black_pixel_threshold must be in [0, 255], got 256"),
        ("freeze_noise_db", True, "freeze_noise_db must be an int or float, got bool"),
        ("freeze_noise_db", float("nan"), "freeze_noise_db must be finite, got nan"),
        ("freeze_min_duration_s", True, "freeze_min_duration_s must be an int or float, got bool"),
        ("freeze_min_duration_s", 0, "freeze_min_duration_s must be > 0, got 0"),
        ("bright_luma_threshold", True, "bright_luma_threshold must be an int or float, got bool"),
        ("bright_luma_threshold", float("inf"), "bright_luma_threshold must be finite, got inf"),
        ("bright_luma_threshold", 255.5, "bright_luma_threshold must be in [0, 255], got 255.5"),
    ],
)
def test_camera_frame_stats_refuses_bad_thresholds_without_cameras(
    camera_less_episode: Path, parameter: str, value: object, message: str
) -> None:
    with (
        hflow.Episode(camera_less_episode) as episode,
        pytest.raises(ValueError, match=f"^{re.escape(message)}$"),
    ):
        asyncio.run(camera_frame_stats(episode, **{parameter: value}))  # ty: ignore


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("black_pixel_threshold", True, "black_pixel_threshold must be an int, got bool"),
        ("black_pixel_threshold", -1, "black_pixel_threshold must be in [0, 255], got -1"),
        ("freeze_noise_db", True, "freeze_noise_db must be an int or float, got bool"),
        ("freeze_noise_db", float("-inf"), "freeze_noise_db must be finite, got -inf"),
        ("freeze_min_duration_s", True, "freeze_min_duration_s must be an int or float, got bool"),
        ("freeze_min_duration_s", -1.0, "freeze_min_duration_s must be > 0, got -1.0"),
    ],
)
def test_camera_signal_quality_refuses_bad_thresholds_without_cameras(
    camera_less_episode: Path, parameter: str, value: object, message: str
) -> None:
    with (
        hflow.Episode(camera_less_episode) as episode,
        pytest.raises(ValueError, match=f"^{re.escape(message)}$"),
    ):
        asyncio.run(camera_signal_quality(episode, **{parameter: value}))  # ty: ignore


def test_camera_threshold_guards_accept_their_defaults_without_cameras(
    camera_less_episode: Path,
) -> None:
    # The guards must not refuse the signature's own defaults, and a
    # camera-less episode measures nothing rather than erroring.
    with hflow.Episode(camera_less_episode) as episode:
        assert asyncio.run(camera_frame_stats(episode)).measurements == {}
        assert asyncio.run(camera_signal_quality(episode)).measurements == {}


@pytest.fixture
def empty_channel_episode(tmp_path: Path) -> Path:
    path = tmp_path / "empty_channel.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream, chunk_size=64 * 1024, compression=CompressionType.NONE)
        writer.start()
        writer.register_channel(topic="/joint_states", message_encoding="json", schema_id=0)
        writer.finish()
    return path


@pytest.mark.parametrize(
    ("check_fn", "sample_count_key"),
    [
        (joint_discontinuity, "/joint_states/velocity_sample_count"),
        (idle_fraction, "/joint_states/idle_sample_count"),
        (trajectory_metrics, "/joint_states/trajectory_sample_count"),
        (trajectory_segments, "/joint_states/segment_sample_count"),
    ],
)
def test_checks_handle_empty_channel(
    empty_channel_episode: Path, check_fn: Any, sample_count_key: str
) -> None:
    with hflow.Episode(empty_channel_episode) as episode:
        result = asyncio.run(check_fn(episode))
        assert result.measurements == {sample_count_key: 0}
