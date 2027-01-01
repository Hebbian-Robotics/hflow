"""ChannelData numeric field selection and shape validation."""

import numpy as np
import pytest
from episode_test_helpers import json_channel, laser_scan_channel
from foxglove_schemas_protobuf.LaserScan_pb2 import LaserScan


def test_empty_channel_refuses() -> None:
    channel = json_channel("/empty", [])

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
    channel = json_channel(topic, [message_fields for _ in range(2)])

    with pytest.raises(ValueError, match=expected_message) as excinfo:
        channel.to_numpy()
    message = str(excinfo.value)
    assert "'field_a'" in message
    assert "'field_b'" in message
    assert "pass field=" in message


def test_no_numeric_fields_lists_available_fields() -> None:
    channel = json_channel(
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
    channel = json_channel(
        "/jpos",
        [{"position": [1.0, 2.0], "velocity": [3.0, 4.0]} for _ in range(2)],
    )

    with pytest.raises(KeyError, match=r"field 'nope' not in topic '/jpos'; available:") as excinfo:
        channel.to_numpy(field="nope")
    message = str(excinfo.value)
    assert "'position'" in message
    assert "'velocity'" in message


def test_ragged_field_is_rejected() -> None:
    channel = json_channel(
        "/ragged",
        [{"path": [1.0, 2.0]}, {"path": [3.0, 4.0, 5.0]}],
    )

    with pytest.raises(
        ValueError,
        match=r"field 'path' of topic '/ragged' is ragged \(per-message lengths differ\)",
    ):
        channel.to_numpy(field="path")


def test_non_numeric_field_is_rejected() -> None:
    channel = json_channel(
        "/non_numeric",
        [{"label": "a"}, {"label": "b"}],
    )

    with pytest.raises(
        ValueError, match=r"field 'label' of topic '/non_numeric' is not numeric \(dtype"
    ):
        channel.to_numpy(field="label")


def test_position_field_wins_over_other_arrays() -> None:
    """The first selection clause: ``position`` beats an ambiguous array field."""
    channel = json_channel(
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
    channel = json_channel(topic, messages)

    np.testing.assert_array_equal(channel.to_numpy(), np.array(expected))


def test_protobuf_repeated_fields_are_numeric_arrays() -> None:
    channel = laser_scan_channel(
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
