"""Adapt native MCAP buffers to HFlow's array and channel semantics."""

from collections.abc import Callable
from functools import cache, cached_property
from inspect import signature
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    import pyarrow
    from hebbian_mcap import JointStateChannel, JointStateColumn


def signed_timestamps(buffer: bytes) -> np.ndarray:
    times = np.frombuffer(buffer, dtype=np.uint64)
    if np.any(times > np.iinfo(np.int64).max):
        raise OverflowError("MCAP timestamp exceeds the signed int64 nanosecond range")
    return times.astype(np.int64)


def ragged_field_error(topic: str, field: str) -> ValueError:
    return ValueError(
        f"field {field!r} of topic {topic!r} is ragged (per-message "
        "lengths differ); extract and align it manually from .messages"
    )


class JointStates:
    def __init__(self, channel: "JointStateChannel") -> None:
        self.channel = channel
        self.log_times = signed_timestamps(channel.log_times)
        self.publish_times = signed_timestamps(channel.publish_times)

    def __len__(self) -> int:
        return len(self.channel)

    def raw(self) -> list[bytes]:
        return self.channel.raw()

    @cached_property
    def _columns(self) -> dict[str, "JointStateColumn"]:
        batch = self.channel.decode()
        return {"position": batch.position, "velocity": batch.velocity, "effort": batch.effort}

    def numeric_array(self, topic: str, field: str | None) -> np.ndarray | None:
        selected = "position" if field is None else field
        if selected not in self._columns:
            return None
        column = self._columns[selected]
        offsets = np.frombuffer(column.offsets, dtype=np.int32)
        width = int(offsets[1])
        if field is None and not width:
            # Automatic field selection examines the first message. Velocity
            # or effort could be its only numeric sequence.
            return None
        if np.any(np.diff(offsets) != width):
            raise ragged_field_error(topic, selected)
        # Each to_numpy() call returns an independently writable array.
        return np.frombuffer(column.values, dtype=np.float64).reshape(len(self), width).copy()

    def arrow_columns(self) -> dict[str, "pyarrow.Array"]:
        import pyarrow

        columns = {}
        for name, column in self._columns.items():
            if not column.values:
                continue
            offsets = np.frombuffer(column.offsets, dtype=np.int32)
            values = np.frombuffer(column.values, dtype=np.float64)
            columns[name] = pyarrow.ListArray.from_arrays(offsets, values)
        return columns


type _TelemetryProjection = tuple[dict[str, tuple[int, bytes]], tuple[bytes, bytes] | None]


@cache
def _supports_field_selection() -> bool:
    from hebbian_mcap import decode_telemetry

    return "numeric_fields" in signature(decode_telemetry).parameters


class Telemetry:
    """Decode a standard ROS 2 numeric body only when a field is requested."""

    def __init__(self, schema_name: str, schema_data: bytes, payloads: list[bytes]) -> None:
        self._schema_name = schema_name
        self._schema_data = schema_data
        self._payloads = payloads
        self._cached: tuple[_TelemetryProjection, bool] | None = None

    def __len__(self) -> int:
        return len(self._payloads)

    def raw(self) -> list[bytes]:
        return self._payloads

    def _project(self, fields: list[str] | None) -> _TelemetryProjection | None:
        """Cache a vector or array first, then all columns on an unrelated read."""
        from hebbian_mcap import decode_telemetry

        if self._cached is not None:
            projection, all_numeric = self._cached
            numeric, _ = projection
            if all_numeric or (fields is not None and all(name in numeric for name in fields)):
                return projection
            if numeric:
                fields = None

        arguments = self._schema_name, self._schema_data, self._payloads
        if _supports_field_selection():
            if fields:
                parent, _, axis = fields[0].rpartition(".")
                if parent and axis in {"x", "y", "z", "w"}:
                    # The decoder ignores w for three-axis vectors.
                    fields = [f"{parent}.{component}" for component in "xyzw"]
            project = cast(Callable[..., _TelemetryProjection | None], decode_telemetry)
            result = project(*arguments, include_child_frame_id=True, numeric_fields=fields)
        else:
            fields = None
            columns = decode_telemetry(*arguments)
            result = None if columns is None else (columns, None)
        if result is not None:
            self._cached = result, fields is None
        return result

    def numeric_array(self, topic: str, field: str | None) -> np.ndarray | None:
        if field is None or (projection := self._project([field])) is None:
            return None
        columns, _ = projection
        if field not in columns:
            return None
        width, buffer = columns[field]
        values = np.frombuffer(buffer, dtype=np.float64)
        return values.copy() if width == 1 else values.reshape(len(self), width).copy()

    def arrow_columns(self) -> dict[str, "pyarrow.Array"] | None:
        import pyarrow

        is_odometry = self._schema_name.endswith("/Odometry")
        if is_odometry and not _supports_field_selection():
            return None
        try:
            # Odometry exposes only child_frame_id. IMU needs its covariance arrays.
            projection = self._project([] if is_odometry else None)
        except ValueError:
            # Odometry previously used the object decoder, including its
            # handling of malformed CDR and invalid UTF-8.
            if is_odometry:
                return None
            raise
        if projection is None:
            return None
        numeric, child_frame_ids = projection
        # Arrow exposes only top-level fields. Odometry has no top-level numbers.
        if child_frame_ids is not None:
            offsets, values = child_frame_ids
            return {
                "child_frame_id": pyarrow.Array.from_buffers(
                    pyarrow.string(),
                    len(self),
                    [None, pyarrow.py_buffer(offsets), pyarrow.py_buffer(values)],
                )
            }
        if not self._schema_name.endswith("/Imu"):
            return None
        columns = {}
        for name, (width, buffer) in numeric.items():
            if "." not in name:
                offsets = np.arange(len(self) + 1, dtype=np.int32) * width
                values = np.frombuffer(buffer, dtype=np.float64)
                columns[name] = pyarrow.ListArray.from_arrays(offsets, values)
        return columns
