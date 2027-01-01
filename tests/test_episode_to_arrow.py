"""Regression tests for ChannelData.to_arrow."""

import json

import numpy as np
import pytest
from episode_test_helpers import json_channel, laser_scan_channel
from foxglove_schemas_protobuf.LaserScan_pb2 import LaserScan


def test_to_arrow_rejects_payload_field_that_shadows_log_time() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel(
        "/state",
        [{"log_time_ns": 7}, {"log_time_ns": 3}],
        log_times=[1_000_000_000, 2_000_000_000],
    )

    with pytest.raises(ValueError, match="reserved Arrow column") as excinfo:
        channel.to_arrow()
    message = str(excinfo.value)
    assert "log_time_ns" in message
    assert "/state" in message


def test_to_arrow_backfills_missing_and_null_fields() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel(
        "/state",
        [{"pos": None}, {"pos": 2, "enabled": True}, {"pos": 3, "enabled": False}],
    )

    table = channel.to_arrow().to_pydict()

    assert table["pos"] == [None, 2, 3]
    assert table["enabled"] == [None, True, False]


def test_to_arrow_keeps_a_numeric_list_when_the_first_value_is_empty() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel("/state", [{"pos": []}, {"pos": [1.0, 2.0]}, {"pos": [3.0, 4.0]}])

    assert channel.to_arrow().to_pydict()["pos"] == [[], [1.0, 2.0], [3.0, 4.0]]


def test_to_arrow_includes_numpy_bool_scalars() -> None:
    pytest.importorskip("pyarrow")

    def decode(payload: bytes) -> dict[str, object]:
        decoded = json.loads(payload.decode())
        decoded["flag"] = np.bool_(decoded["flag"])
        return decoded

    channel = json_channel(
        "/state",
        [{"flag": True}, {"flag": False}],
        decoder=decode,
    )

    assert channel.to_arrow().to_pydict()["flag"] == [True, False]


def test_to_arrow_skips_nested_fields_and_untyped_nulls() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel(
        "/state",
        [
            {"nested": {"a": 1}, "unknown": None, "items": []},
            {"nested": {"a": 2}, "unknown": None, "items": [{"a": 1}]},
        ],
    )

    assert channel.to_arrow().column_names == ["log_time_ns"]


def test_to_arrow_preserves_null_elements_only_in_typed_lists() -> None:
    pytest.importorskip("pyarrow")
    positions = [[1.0, 2.0, None], [None, 2.0, 3.0], [None, None, None], [1.0, 2.0, 3.0]]
    channel = json_channel(
        "/joint", [{"position": position, "untyped": [None, None]} for position in positions]
    )
    table = channel.to_arrow()
    assert "untyped" not in table.column_names
    assert table["position"].to_pylist() == positions


def test_to_arrow_keeps_an_empty_numeric_array_before_typed_samples() -> None:
    pytest.importorskip("pyarrow")

    def decode(payload: bytes) -> dict[str, object]:
        decoded = json.loads(payload.decode())
        if decoded["pos"] == "empty":
            decoded["pos"] = np.array([], dtype=np.float64)
        return decoded

    channel = json_channel(
        "/state",
        [{"pos": "empty"}, {"pos": [1.0, 2.0]}],
        decoder=decode,
    )

    assert channel.to_arrow().to_pydict()["pos"] == [[], [1.0, 2.0]]


def test_to_arrow_rejects_a_field_that_mixes_primitives_and_nested_values() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel("/state", [{"pos": 1}, {"pos": {"x": 1}}])

    with pytest.raises(ValueError, match=r"field 'pos' of topic '/state'") as excinfo:
        channel.to_arrow()
    assert "nested" in str(excinfo.value)


def test_to_arrow_rejects_a_field_that_changes_shape() -> None:
    pytest.importorskip("pyarrow")
    channel = json_channel("/state", [{"pos": 1}, {"pos": [1.0, 2.0]}])

    with pytest.raises(ValueError, match=r"field 'pos' of topic '/state'") as excinfo:
        channel.to_arrow()
    assert "scalar" in str(excinfo.value)
    assert "list" in str(excinfo.value)


def test_to_arrow_reads_protobuf_scalar_and_repeated_fields() -> None:
    pytest.importorskip("pyarrow")
    channel = laser_scan_channel(
        "/scan",
        [
            LaserScan(frame_id="lidar", end_angle=1.5, ranges=[1.0, 2.0], intensities=[10.0, 20.0]),
            LaserScan(frame_id="lidar", end_angle=1.5, ranges=[3.0, 4.0]),
        ],
    )

    table = channel.to_arrow()

    # timestamp and pose are nested messages and stay out of the table.
    assert table.column_names == [
        "log_time_ns",
        "frame_id",
        "start_angle",
        "end_angle",
        "ranges",
        "intensities",
    ]
    columns = table.to_pydict()
    assert columns["frame_id"] == ["lidar", "lidar"]
    assert columns["end_angle"] == [1.5, 1.5]
    assert columns["ranges"] == [[1.0, 2.0], [3.0, 4.0]]
    assert columns["intensities"] == [[10.0, 20.0], []]
