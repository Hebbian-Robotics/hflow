"""Hash MCAP messages in stable channel order across different chunk layouts."""

import hashlib
import tempfile
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import batched
from struct import Struct

import numpy as np

from hflow.episode import Episode
from hflow.format import CAMERA_SCHEMA_NAMES
from hflow.reader import TopicInfo

# Signed log time followed by unsigned payload length, both big-endian.
_MESSAGE_HEADER = Struct(">qQ")
_CHANNELS_PER_PASS = 32
_BUFFER_BYTES = 1024 * 1024


def _write_messages(
    write: Callable[[bytes], object], timestamps: np.ndarray, payloads: Iterable[bytes]
) -> None:
    for timestamp, payload in zip(memoryview(timestamps), payloads, strict=True):
        write(_MESSAGE_HEADER.pack(timestamp, len(payload)))
        write(payload)


@dataclass
class _StagedChannel:
    stream: tempfile.SpooledTemporaryFile[bytes]
    count: int = 0


def _stage_telemetry(
    episode: Episode, channels: Sequence[TopicInfo], stack: ExitStack
) -> dict[int, _StagedChannel]:
    """Decompress shared chunks once, keeping each channel's framed bytes in log-time order."""
    # JointState snapshots read one channel at a time and cannot share this pass.
    selected = [
        info.channel_id
        for info in channels
        if info.schema_name not in CAMERA_SCHEMA_NAMES
        and not info.is_joint_state_candidate
        and info.channel_id not in episode._channel_data_by_id
    ]
    if len(selected) < 2:
        return {}
    directory = str(episode.workdir)
    staged = {
        channel_id: _StagedChannel(
            stack.enter_context(
                tempfile.SpooledTemporaryFile(  # noqa: SIM115 -- owned by ExitStack
                    max_size=_BUFFER_BYTES, dir=directory
                )
            )
        )
        for channel_id in selected
    }
    for info, timestamps, payloads in episode._iter_raw_batches(
        selected, batch_max_bytes=_BUFFER_BYTES
    ):
        channel = staged[info.channel_id]
        _write_messages(channel.stream.write, timestamps, payloads)
        channel.count += len(timestamps)
    return staged


class _ContentDigest:
    def __init__(self) -> None:
        self.hash = hashlib.sha256()

    def append_group(self, episode: Episode, channels: Sequence[TopicInfo]) -> None:
        checkpoint = self.hash.copy()
        try:
            with ExitStack() as stack:
                staged = _stage_telemetry(episode, channels, stack)
                for info in channels:
                    self.hash.update(info.topic.encode())
                    if info.channel_id in staged:
                        self.append_staged(staged[info.channel_id])
                    else:
                        self.append_direct(episode, info)
        except OSError:
            # Staging is optional. Retry this group without scratch space.
            # Errors reading the recording itself propagate on the direct pass.
            self.hash = checkpoint
            for info in channels:
                self.hash.update(info.topic.encode())
                self.append_direct(episode, info)

    def append_staged(self, channel: _StagedChannel) -> None:
        self.hash.update(channel.count.to_bytes(8, "big"))
        channel.stream.seek(0)
        hashlib.file_digest(channel.stream, lambda: self.hash)
        channel.stream.close()

    def append_direct(self, episode: Episode, info: TopicInfo) -> None:
        # The count precedes the messages. Retry only if the summary was stale.
        expected_count = info.message_count
        for _ in range(2):
            candidate = self.hash.copy()
            candidate.update(expected_count.to_bytes(8, "big"))
            actual_count = 0
            for _, timestamps, payloads in episode._iter_raw_batches([info.channel_id]):
                _write_messages(candidate.update, timestamps, payloads)
                actual_count += len(timestamps)
            if actual_count == expected_count:
                self.hash = candidate
                return
            expected_count = actual_count
        raise ValueError(f"message count changed while hashing {info.topic!r}")


def compute_content_digest(episode: Episode) -> str:
    digest = _ContentDigest()
    ordered = sorted(episode.channels.values(), key=lambda info: (info.topic, info.channel_id))
    for channels in batched(ordered, _CHANNELS_PER_PASS):
        digest.append_group(episode, channels)
    return digest.hash.hexdigest()
