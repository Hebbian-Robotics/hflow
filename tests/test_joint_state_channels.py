"""JointState channel access on independently encoded ROS 2 recordings."""

import asyncio
from pathlib import Path

import numpy as np
import pyarrow
import pytest
from mcap.writer import Writer
from mcap_ros2.writer import serialize_dynamic

from hflow import Episode
from hflow.checks import content_digest
from hflow.resample import to_grid
from hflow.testing import _JOINT_STATE_SCHEMA_TEXT, JOINT_STATE_SCHEMA_NAME

_TOPIC = "/arm/joints"
_SECOND_NS = 1_000_000_000


def _write_joint_states(
    path: Path,
    samples: list[tuple[int, int, dict[str, object]]],
    *,
    schema_text: str = _JOINT_STATE_SCHEMA_TEXT,
) -> list[bytes]:
    encode = serialize_dynamic(JOINT_STATE_SCHEMA_NAME, schema_text)[JOINT_STATE_SCHEMA_NAME]
    payloads: list[bytes] = []
    with path.open("wb") as stream:
        # Force separate chunks so log-time ordering must span chunk boundaries.
        writer = Writer(stream, chunk_size=1)
        writer.start(profile="ros2")
        schema_id = writer.register_schema(JOINT_STATE_SCHEMA_NAME, "ros2msg", schema_text.encode())
        channel_id = writer.register_channel(_TOPIC, "cdr", schema_id)
        for log_time, publish_time, fields in samples:
            payload = encode(fields)
            writer.add_message(channel_id, log_time, payload, publish_time)
            payloads.append(payload)
        writer.finish()
    return payloads


def test_joint_state_views_preserve_sample_identity_after_close(tmp_path: Path) -> None:
    path = tmp_path / "unsorted.mcap"
    first, second, third = _write_joint_states(
        path,
        [
            (
                2 * _SECOND_NS,
                900,
                {"name": ["arm"], "position": [4.0], "velocity": [9.0], "effort": [0.5]},
            ),
            (
                _SECOND_NS,
                800,
                {"name": ["arm"], "position": [1.0], "velocity": [3.0], "effort": [0.25]},
            ),
            (
                2 * _SECOND_NS,
                700,
                {"name": ["arm"], "position": [5.0], "velocity": [2.0], "effort": [0.75]},
            ),
        ],
    )
    with Episode(path) as episode:
        # Hashing the recording must leave later numeric reads lazy.
        asyncio.run(content_digest(episode))
        channel = episode.channel(_TOPIC)

    # For equal log times, preserve recording order even when publish times regress.
    np.testing.assert_array_equal(channel.timestamps, [_SECOND_NS, 2 * _SECOND_NS, 2 * _SECOND_NS])
    np.testing.assert_array_equal(channel.publish_times, [800, 900, 700])
    np.testing.assert_array_equal(channel.to_numpy(), [[1.0], [4.0], [5.0]])
    grid = to_grid(channel, 1.0, field="velocity", policy="nearest")
    np.testing.assert_array_equal(grid.values["velocity_0"], [3.0, 9.0])
    assert channel.to_arrow()["effort"].to_pylist() == [[0.25], [0.5], [0.75]]
    assert channel.raw == [second, first, third]

    # Numeric reads must leave message objects lazy. Replacing a raw sample
    # before the first object read must change both views of that sample.
    channel.raw[1] = third
    assert [message.position for message in channel.messages] == [[1.0], [5.0], [5.0]]
    np.testing.assert_array_equal(channel.to_numpy(), [[1.0], [5.0], [5.0]])


def test_joint_state_arrow_keeps_ragged_values_and_omits_absent_effort(tmp_path: Path) -> None:
    path = tmp_path / "partial.mcap"
    _write_joint_states(
        path,
        [
            (10, 9, {"name": ["arm"], "position": [1.0]}),
            (20, 19, {"name": ["arm", "wrist"], "position": [2.0, 3.0], "velocity": [4.0, 5.0]}),
        ],
    )
    with Episode(path) as episode:
        channel = episode.channel(_TOPIC)
        expected = pyarrow.table(
            {
                "log_time_ns": [10, 20],
                "position": [[1.0], [2.0, 3.0]],
                "velocity": [[], [4.0, 5.0]],
            }
        )
        assert channel.to_arrow().equals(expected)
        with pytest.raises(ValueError, match=r"field 'position' of topic '/arm/joints' is ragged"):
            channel.to_numpy("position")
        assert channel.to_numpy("effort").shape == (2, 0)


def test_joint_state_field_order_comes_from_the_recorded_schema(tmp_path: Path) -> None:
    path = tmp_path / "reordered.mcap"
    # The two arrays have identical wire types. Assuming the standard schema
    # would silently report velocities as positions.
    schema_text = _JOINT_STATE_SCHEMA_TEXT.replace(
        "float64[] position\nfloat64[] velocity", "float64[] velocity\nfloat64[] position"
    )
    _write_joint_states(
        path,
        [(10, 9, {"name": ["arm"], "position": [1.0], "velocity": [7.0]})],
        schema_text=schema_text,
    )
    with Episode(path) as episode:
        channel = episode.channel(_TOPIC)
        np.testing.assert_array_equal(channel.to_numpy("position"), [[1.0]])
        expected = pyarrow.table({"log_time_ns": [10], "velocity": [[7.0]], "position": [[1.0]]})
        assert channel.to_arrow().equals(expected)


def test_channel_uses_the_open_recording_if_the_path_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "original.mcap"
    replacement = tmp_path / "replacement.mcap"
    _write_joint_states(path, [(10, 10, {"position": [1.0]})])
    _write_joint_states(replacement, [(20, 20, {"position": [2.0]})])
    with Episode(path) as episode:
        channel_id = episode.topics[_TOPIC].channel_id
        replacement.replace(path)
        np.testing.assert_array_equal(episode.channel(channel_id).to_numpy(), [[1.0]])
