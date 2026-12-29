"""Bounded MCAP message-index reads for non-validating timestamp queries."""

import os
from dataclasses import dataclass
from itertools import pairwise
from struct import Struct

import numpy as np
from mcap.opcode import Opcode
from mcap.records import ChunkIndex
from mcap.summary import Summary

_MAXIMUM_INDEX_BYTES = 1024 * 1024
_MAXIMUM_TIMESTAMP_BYTES = 32 * 1024 * 1024
# MCAP record header (opcode, length) plus a Message's fixed fields.
_MINIMUM_MESSAGE_BYTES = 9 + 2 + 4 + 8 + 8
# Opcode, record length, channel ID and byte count of timestamp/offset pairs.
_INDEX_HEADER = Struct("<BQHI")


def _read_index_times(
    descriptor: int, chunk: ChunkIndex, channel_id: int, offset: int
) -> np.ndarray | None:
    start = chunk.chunk_start_offset + chunk.chunk_length
    end = start + chunk.message_index_length
    following = (other for other in chunk.message_index_offsets.values() if other > offset)
    length = min(following, default=end) - offset
    entry_bytes = length - _INDEX_HEADER.size
    if length > _MAXIMUM_INDEX_BYTES or entry_bytes <= 0 or entry_bytes % 16:
        return None
    record = os.pread(descriptor, length, offset)
    if len(record) != length or _INDEX_HEADER.unpack_from(record) != (
        Opcode.MESSAGE_INDEX,
        length - 9,
        channel_id,
        entry_bytes,
    ):
        return None
    entries = np.frombuffer(record, dtype="<u8", offset=_INDEX_HEADER.size).reshape(-1, 2)
    timestamps, offsets = entries[:, 0], entries[:, 1]
    if len(entries) < 16:
        # Sparse camera indexes contain only a handful of records per chunk.
        # Checking those few Python integers costs less than several reductions.
        values = timestamps.tolist()
        earliest, latest = min(values), max(values)
        overlap = any(
            right - left < _MINIMUM_MESSAGE_BYTES for left, right in pairwise(offsets.tolist())
        )
    else:
        earliest, latest = int(timestamps.min()), int(timestamps.max())
        # A backwards offset would wrap into a large unsigned difference.
        previous, following_offsets = offsets[:-1], offsets[1:]
        overlap = (following_offsets < previous).any() or (
            following_offsets - previous < _MINIMUM_MESSAGE_BYTES
        ).any()
    if earliest < chunk.message_start_time or latest > chunk.message_end_time or latest >= 2**63:
        return None
    if len(chunk.message_index_offsets) == 1 and (
        earliest != chunk.message_start_time or latest != chunk.message_end_time
    ):
        return None
    if overlap or int(offsets[-1]) + _MINIMUM_MESSAGE_BYTES > chunk.uncompressed_size:
        return None
    return timestamps


@dataclass(frozen=True)
class TimestampIndex:
    descriptor: int
    chunks: list[ChunkIndex]
    counts: dict[int, int]

    def log_times(self, channel_id: int) -> np.ndarray | None:
        """Read one complete column without disturbing active batch iterators."""
        message_count = self.counts.get(channel_id, 0)
        if not 0 < message_count <= _MAXIMUM_TIMESTAMP_BYTES // 8:
            return None
        timestamps = np.empty(message_count, dtype=np.int64)
        count = 0
        for chunk in self.chunks:
            offset = chunk.message_index_offsets.get(channel_id)
            if offset is None:
                continue
            times = _read_index_times(self.descriptor, chunk, channel_id, offset)
            if times is None or count + len(times) > message_count:
                return None
            timestamps[count : count + len(times)] = times
            count += len(times)
        if count != message_count:
            return None
        # Chunks can overlap in time and messages can arrive out of order.
        timestamps.sort()
        return timestamps


def open_index(descriptor: int, summary: Summary | None) -> TimestampIndex | None:
    """Use the original stream when the wheel has no timestamp reader."""
    if summary is None or summary.statistics is None:
        return None
    counts = summary.statistics.channel_message_counts
    if (
        len(summary.chunk_indexes) != summary.statistics.chunk_count
        or sum(counts.values()) != summary.statistics.message_count
        or not counts.keys() <= summary.channels.keys()
    ):
        return None
    file_size = os.fstat(descriptor).st_size
    previous_end = 8  # MCAP magic
    chunks = sorted(summary.chunk_indexes, key=lambda chunk: chunk.chunk_start_offset)
    for chunk in chunks:
        offsets = chunk.message_index_offsets
        start = chunk.chunk_start_offset + chunk.chunk_length
        end = start + chunk.message_index_length
        if (
            chunk.chunk_start_offset < previous_end
            or end > file_size
            or not offsets
            or not offsets.keys() <= summary.channels.keys()
            or len(set(offsets.values())) != len(offsets)
            or not all(start <= offset < end for offset in offsets.values())
        ):
            return None
        previous_end = end
    return TimestampIndex(descriptor, chunks, counts)
