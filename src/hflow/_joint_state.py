"""Adapt the native JointState reader to HFlow's channel semantics."""

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyarrow
    from hebbian_mcap import JointStateChannel, JointStateColumn


def _timestamps(buffer: bytes) -> np.ndarray:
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
        self.log_times = _timestamps(channel.log_times)
        self.publish_times = _timestamps(channel.publish_times)

    def __len__(self) -> int:
        return len(self.channel)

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
