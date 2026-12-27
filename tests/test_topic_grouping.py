"""Canonical layout: which topics share chunks, and saying so in provenance.

Grouping is a READ-PATTERN decision, not a schema one. A training sample
co-reads the cameras and the small state channels and never touches the point
clouds, so a lidar topic sharing chunks with `/imu` makes every `/imu` read
drag bulk bytes along -- 230 MB against 4 MB on the real footage in
docs/BENCHMARKS.md.
"""

import json
from pathlib import Path

import pytest
from episode_test_helpers import synthesize_canonical_episode
from mcap.writer import Writer as StockWriter

import hflow
from hflow.format import (
    BULK_MESSAGE_BYTES,
    DEFAULT_BULK_GROUP,
    DEFAULT_CAMERA_GROUP,
    DEFAULT_STATE_GROUP,
    METADATA_RECORD_EPISODE,
    PROVENANCE_KEY_CHUNK_TARGET_PREFIX,
    PROVENANCE_KEY_TOPIC_GROUP_PREFIX,
)
from hflow.transform import TransformConfig, write_canonical_episode

STATE_TOPIC = "/imu"
BULK_TOPIC = "/lidar/points"
BULK_PAYLOAD = json.dumps({"points": "x" * (BULK_MESSAGE_BYTES * 2)}).encode()


def _source_with_a_bulk_channel(path: Path) -> Path:
    """Small telemetry beside a channel of point-cloud-sized messages."""
    small_payload = json.dumps({"angular_velocity": 0.1}).encode()
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        state_channel = writer.register_channel(
            topic=STATE_TOPIC, message_encoding="json", schema_id=0
        )
        bulk_channel = writer.register_channel(
            topic=BULK_TOPIC, message_encoding="json", schema_id=0
        )
        for index in range(8):
            log_time = index * 10**7
            writer.add_message(
                state_channel, log_time=log_time, data=small_payload, publish_time=log_time
            )
            writer.add_message(
                bulk_channel, log_time=log_time, data=BULK_PAYLOAD, publish_time=log_time
            )
        writer.add_metadata(METADATA_RECORD_EPISODE, {"task": "grouping-demo"})
        writer.finish()
    return path


@pytest.fixture
def canonical_with_bulk(tmp_path: Path) -> Path:
    source = _source_with_a_bulk_channel(tmp_path / "source.mcap")
    canonical = tmp_path / "episode.canonical.mcap"
    write_canonical_episode(source, canonical, TransformConfig())
    return canonical


def _topic_groups(canonical: Path) -> dict[str, str]:
    with hflow.Episode(canonical) as episode:
        return {
            key.removeprefix(PROVENANCE_KEY_TOPIC_GROUP_PREFIX): value
            for key, value in episode.metadata.items()
            if key.startswith(PROVENANCE_KEY_TOPIC_GROUP_PREFIX)
        }


def test_the_resolved_layout_is_readable_from_the_published_episode(
    canonical_with_bulk: Path,
) -> None:
    """Group names appear nowhere in the MCAP itself, and the assignment is
    partly data-derived, so without provenance the layout of a published
    episode could only be guessed at from chunk membership."""
    assert _topic_groups(canonical_with_bulk) == {
        STATE_TOPIC: DEFAULT_STATE_GROUP,
        BULK_TOPIC: DEFAULT_BULK_GROUP,
    }


def test_an_explicit_override_still_wins(tmp_path: Path) -> None:
    """The escape hatch: a user who knows their read pattern beats the proxy."""
    source = _source_with_a_bulk_channel(tmp_path / "source.mcap")
    canonical = tmp_path / "override.canonical.mcap"
    write_canonical_episode(
        source, canonical, TransformConfig(topic_groups={BULK_TOPIC: DEFAULT_STATE_GROUP})
    )

    assert _topic_groups(canonical)[BULK_TOPIC] == DEFAULT_STATE_GROUP


def test_a_manipulation_recording_is_laid_out_exactly_as_before(tmp_path: Path) -> None:
    """Cameras plus proprio: the shape the old default already got right, so
    nothing about it changes except that it now says so in provenance."""
    from hflow.testing import SyntheticEpisodeSpec

    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",), black_segment=None),
        stem="manipulation",
    )

    groups = _topic_groups(canonical)
    assert DEFAULT_BULK_GROUP not in groups.values()
    assert groups["/joint_states"] == DEFAULT_STATE_GROUP
    assert any(group == DEFAULT_CAMERA_GROUP for group in groups.values())


class TestDerivedChunkTargets:
    """Per-group chunk sizing is the default unless a fixed target is configured."""

    def test_the_formula_balances_fetches_against_bytes(self) -> None:
        """C = R*W is where fetches x bytes is minimized. Checked at the
        measured camera rate from docs/BENCHMARKS.md (~5.4 MB/s over a 1 s
        VLA window), which lands between the two published chunk sizes."""
        from hflow.format import derived_chunk_size_bytes

        assert derived_chunk_size_bytes(5_411_000, 1.0) == 5_411_000

    def test_it_is_clamped_to_the_range_that_has_measurements(self) -> None:
        from hflow.format import (
            MAXIMUM_DERIVED_CHUNK_SIZE_BYTES,
            MINIMUM_DERIVED_CHUNK_SIZE_BYTES,
            derived_chunk_size_bytes,
        )

        # A proprio channel: far below the floor, so it keeps today's layout.
        assert derived_chunk_size_bytes(1_000, 1.0) == MINIMUM_DERIVED_CHUNK_SIZE_BYTES
        # Six cameras over a 6 s world-model window: the ceiling does the work.
        assert derived_chunk_size_bytes(5_411_000, 6.0) == MAXIMUM_DERIVED_CHUNK_SIZE_BYTES

    def test_single_timestamp_window_records_the_minimum_chunk_target(self, tmp_path: Path) -> None:
        from hflow.format import MINIMUM_DERIVED_CHUNK_SIZE_BYTES

        source = _source_with_a_bulk_channel(tmp_path / "source.mcap")
        canonical = tmp_path / "instant.mcap"
        write_canonical_episode(source, canonical, topics=[BULK_TOPIC], end_ns=1)

        with hflow.Episode(canonical) as episode:
            assert episode.channel(BULK_TOPIC).timestamps.tolist() == [0]
            target = episode.metadata[f"{PROVENANCE_KEY_CHUNK_TARGET_PREFIX}{DEFAULT_BULK_GROUP}"]
            assert int(target) == MINIMUM_DERIVED_CHUNK_SIZE_BYTES

    def test_the_default_derives_and_records_a_target_per_group(
        self, canonical_with_bulk: Path
    ) -> None:
        with hflow.Episode(canonical_with_bulk) as episode:
            targets = {
                key.removeprefix(PROVENANCE_KEY_CHUNK_TARGET_PREFIX): int(value)
                for key, value in episode.metadata.items()
                if key.startswith(PROVENANCE_KEY_CHUNK_TARGET_PREFIX)
            }

        # Eight messages span 70 ms. The default read window is one second.
        assert targets == {
            DEFAULT_STATE_GROUP: 800_000,
            DEFAULT_BULK_GROUP: 8 * len(BULK_PAYLOAD) * 1000 // 70,
        }

    def test_pinning_a_target_records_none_because_the_config_already_has_it(
        self, tmp_path: Path
    ) -> None:
        source = _source_with_a_bulk_channel(tmp_path / "source.mcap")
        canonical = tmp_path / "pinned.canonical.mcap"
        write_canonical_episode(source, canonical, TransformConfig(chunk_size_bytes=2_000_000))

        with hflow.Episode(canonical) as episode:
            assert not [
                key
                for key in episode.metadata
                if key.startswith(PROVENANCE_KEY_CHUNK_TARGET_PREFIX)
            ]
