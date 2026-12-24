"""Refusal-branch tests for :meth:`hflow.episode.ChannelData.to_numpy`.

``to_numpy`` stacks one message field into a ``(n_messages, ...)`` array,
selecting the field automatically when ``field=None`` through a priority
ladder -- ``position`` array, lone numeric array, lone numeric scalar -- and
refusing with a specific error when the choice is empty or ambiguous.

These refusals cannot be produced by :func:`hflow.testing.synthesize_episode`,
which only generates well-formed happy-path channels, so the fixtures build
``ChannelData`` objects directly from raw JSON payloads whose decodes yield
exactly the fields each scenario needs.
"""

import json

import numpy as np
import pytest
from foxglove_schemas_protobuf.LaserScan_pb2 import LaserScan

from hflow.episode import ChannelData
from hflow.reader import TopicInfo


def _json_channel(
    topic: str, messages: list[dict[str, object]], *, schema_name: str = "test_schema"
) -> ChannelData:
    """A ``ChannelData`` (no file) whose JSON payloads decode to ``messages``."""
    raw_payloads = [json.dumps(message).encode() for message in messages]
    info = TopicInfo(
        topic=topic,
        channel_id=1,
        schema_name=schema_name,
        schema_encoding="jsonschema",
        message_encoding="json",
        message_count=len(raw_payloads),
        schema_data=b"{}",
    )
    return ChannelData(
        topic=topic,
        channel_id=1,
        info=info,
        log_times=np.asarray([], dtype=np.int64),
        publish_times=np.asarray([], dtype=np.int64),
        raw=raw_payloads,
        decoder=lambda payload: json.loads(payload.decode()),
    )


def _laser_scan_channel(topic: str, messages: list[LaserScan]) -> ChannelData:
    """A ``ChannelData`` (no file) whose protobuf payloads decode to ``messages``."""
    raw_payloads = [message.SerializeToString() for message in messages]
    info = TopicInfo(
        topic=topic,
        channel_id=1,
        schema_name="foxglove.LaserScan",
        schema_encoding="protobuf",
        message_encoding="protobuf",
        message_count=len(raw_payloads),
        schema_data=b"",
    )
    return ChannelData(
        topic=topic,
        channel_id=1,
        info=info,
        log_times=np.asarray([], dtype=np.int64),
        publish_times=np.asarray([], dtype=np.int64),
        raw=raw_payloads,
        decoder=LaserScan.FromString,
    )


def test_empty_channel_refuses() -> None:
    channel = _json_channel("/empty", [])

    with pytest.raises(ValueError, match=r"topic '/empty' has no messages"):
        channel.to_numpy()


@pytest.mark.parametrize(
    ("topic", "message_fields", "expected_message"),
    [
        pytest.param(
            "/multi_array",
            {"field_a": [1.0, 2.0], "field_b": [3.0, 4.0]},
            r"topic '/multi_array' has multiple numeric array fields",
            id="arrays",
        ),
        pytest.param(
            "/multi_scalar",
            {"field_a": 1.0, "field_b": 2.0},
            r"topic '/multi_scalar' has multiple numeric fields",
            id="scalars",
        ),
    ],
)
def test_ambiguous_fields_list_candidates(
    topic: str, message_fields: dict[str, object], expected_message: str
) -> None:
    channel = _json_channel(topic, [message_fields for _ in range(2)])

    with pytest.raises(ValueError, match=expected_message) as excinfo:
        channel.to_numpy()
    message = str(excinfo.value)
    assert "'field_a'" in message
    assert "'field_b'" in message
    assert "pass field=" in message


def test_no_numeric_fields_lists_available_fields() -> None:
    channel = _json_channel(
        "/no_numeric",
        [{"name": "joint", "enabled": True} for _ in range(2)],
    )

    with pytest.raises(
        ValueError,
        match=r"topic '/no_numeric' \([^)]*\) has no numeric fields; available fields:",
    ) as excinfo:
        channel.to_numpy()
    message = str(excinfo.value)
    assert "'name'" in message
    assert "'enabled'" in message


def test_invalid_explicit_field_lists_available_fields() -> None:
    channel = _json_channel(
        "/jpos",
        [{"position": [1.0, 2.0], "velocity": [3.0, 4.0]} for _ in range(2)],
    )

    with pytest.raises(KeyError, match=r"field 'nope' not in topic '/jpos'; available:") as excinfo:
        channel.to_numpy(field="nope")
    message = str(excinfo.value)
    assert "'position'" in message
    assert "'velocity'" in message


def test_ragged_field_is_rejected() -> None:
    channel = _json_channel(
        "/ragged",
        [{"path": [1.0, 2.0]}, {"path": [3.0, 4.0, 5.0]}],
    )

    with pytest.raises(
        ValueError,
        match=r"field 'path' of topic '/ragged' is ragged \(per-message lengths differ\)",
    ):
        channel.to_numpy(field="path")


def test_non_numeric_field_is_rejected() -> None:
    channel = _json_channel(
        "/non_numeric",
        [{"label": "a"}, {"label": "b"}],
    )

    with pytest.raises(
        ValueError, match=r"field 'label' of topic '/non_numeric' is not numeric \(dtype"
    ):
        channel.to_numpy(field="label")


def test_position_field_wins_over_other_arrays() -> None:
    """The first selection clause: ``position`` beats an ambiguous array field."""
    channel = _json_channel(
        "/joint",
        [
            {"position": [1.0, 2.0], "velocity": [3.0, 4.0]},
            {"position": [5.0, 6.0], "velocity": [7.0, 8.0]},
        ],
    )

    result = channel.to_numpy()
    np.testing.assert_array_equal(result, np.array([[1.0, 2.0], [5.0, 6.0]]))


@pytest.mark.parametrize(
    ("topic", "messages", "expected"),
    [
        pytest.param(
            "/lone_array",
            [{"joint_angles": [1.0, 2.0, 3.0]}, {"joint_angles": [4.0, 5.0, 6.0]}],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            id="array",
        ),
        pytest.param(
            "/lone_scalar",
            [{"temperature": 20.5}, {"temperature": 21.0}],
            [20.5, 21.0],
            id="scalar",
        ),
    ],
)
def test_lone_numeric_field_is_selected(
    topic: str, messages: list[dict[str, object]], expected: list[object]
) -> None:
    channel = _json_channel(topic, messages)

    np.testing.assert_array_equal(channel.to_numpy(), np.array(expected))


def test_protobuf_repeated_fields_are_numeric_arrays() -> None:
    channel = _laser_scan_channel(
        "/scan",
        [
            LaserScan(ranges=[1.0, 2.0, 3.0], intensities=[10.0, 20.0, 30.0]),
            LaserScan(ranges=[4.0, 5.0, 6.0], intensities=[40.0, 50.0, 60.0]),
        ],
    )

    np.testing.assert_array_equal(
        channel.to_numpy(field="ranges"), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    )
    with pytest.raises(
        ValueError, match=r"topic '/scan' has multiple numeric array fields"
    ) as excinfo:
        channel.to_numpy()
    assert "['ranges', 'intensities']" in str(excinfo.value)
