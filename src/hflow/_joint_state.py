"""Adapt the optional native JointState reader to HFlow's channel semantics."""

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    import pyarrow


# The pinned 0.2.0 wheel predates the batch reader. Keep the optional interface
# here until the first wheel with these bindings becomes the minimum version.
class _Column(Protocol):
    @property
    def offsets(self) -> bytes: ...
    @property
    def values(self) -> bytes: ...


class _Batch(Protocol):
    @property
    def position(self) -> _Column: ...
    @property
    def velocity(self) -> _Column: ...
    @property
    def effort(self) -> _Column: ...


class _Channel(Protocol):
    @property
    def log_times(self) -> bytes: ...
    @property
    def publish_times(self) -> bytes: ...
    def raw(self) -> list[bytes]: ...
    def decode(self) -> _Batch: ...
    def __len__(self) -> int: ...


def read_joint_states(path: Path, channel_id: int) -> "JointStates | None":
    import hebbian_mcap

    read_channel = getattr(hebbian_mcap, "read_joint_state_channel", None)
    if read_channel is None:
        return None
    # Rust verifies the full recorded layout before reading any payloads.
    channel = read_channel(path, channel_id)
    return JointStates(channel) if channel is not None else None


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
    def __init__(self, channel: _Channel) -> None:
        self.channel = channel
        self.log_times = _timestamps(channel.log_times)
        self.publish_times = _timestamps(channel.publish_times)

    def __len__(self) -> int:
        return len(self.channel)

    @cached_property
    def _columns(self) -> dict[str, _Column]:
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
