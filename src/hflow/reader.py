"""Batch access to encoded MCAP messages.

:class:`EpisodeReader` groups raw payloads and timestamp arrays by channel ID.
``channels()`` represents every channel. The convenience view ``topics()``
refuses a file when several channels share a topic. Indexed reads cross the Rust boundary once per batch.

Guarantees:

- Within a channel, batches and messages within a batch are ascending in
  ``log_time``. No ordering is guaranteed across channels.
- ``data`` payloads are raw encoded message bytes; decoding happens above the
  seam (see ``hflow.episode``).
"""

import inspect
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import IO, TYPE_CHECKING, Protocol

import numpy as np
from mcap.reader import McapReader, make_reader
from mcap.records import Attachment, Metadata
from mcap.stream_reader import CRCValidationError
from zstandard import ZstdError

from hflow import _mcap_indexes
from hflow._mcap_buffers import JointStates, signed_timestamps

if TYPE_CHECKING:
    from hebbian_mcap import BatchReader

logger = logging.getLogger(__name__)

# MCAP 1.7 renamed the inclusive start and exclusive end arguments.
_EXPLICIT_BOUNDS = "starting_at" in inspect.signature(McapReader.iter_messages).parameters

DEFAULT_BATCH_MAX_MESSAGES = 1024
DEFAULT_BATCH_MAX_BYTES = 32 * 1024 * 1024

# Named reasons a file fails its own integrity stamp, returned by
# :func:`verify_canonical_integrity` and recorded on the check lane's refusal
# row, so downstream tooling can filter for damaged canonicals by exact value.
CANONICAL_CRC_MISMATCH_REASON = "canonical-crc-mismatch"
CANONICAL_DECOMPRESSION_FAILED_REASON = "canonical-decompression-failed"


@dataclass(frozen=True)
class TopicInfo:
    """One MCAP channel, identified by ID even when several share its topic."""

    topic: str
    channel_id: int
    schema_name: str
    schema_encoding: str
    message_encoding: str
    message_count: int
    schema_data: bytes = field(repr=False)
    # False when the channel's schema_id is the MCAP "no schema" sentinel (0);
    # distinguishes that from a schema record that happens to be empty.
    has_schema: bool = True

    @property
    def is_joint_state_candidate(self) -> bool:
        """The native reader verifies the schema body before taking a snapshot."""
        return (
            self.message_encoding == "cdr"
            and self.schema_encoding == "ros2msg"
            and self.schema_name in {"sensor_msgs/msg/JointState", "sensor_msgs/JointState"}
        )


@dataclass(frozen=True)
class EpisodeTimeBounds:
    """The log-time span one episode's messages cover, in nanoseconds.

    Read from the MCAP summary statistics, so it costs no message decode and
    covers every channel, not only the ones a caller happened to load.
    ``start_ns == end_ns`` is a real single-instant episode.
    """

    start_ns: int
    end_ns: int

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000_000_000


@dataclass
class MessageBatch:
    """A contiguous run of raw messages from one channel, ascending in log time.

    Batches are per-CHANNEL: two channels sharing a topic yield separate
    batches, distinguished by ``channel_id``.
    """

    topic: str
    channel_id: int
    log_times: np.ndarray  # int64 nanoseconds, shape (n,)
    publish_times: np.ndarray  # int64 nanoseconds, shape (n,)
    data: list[bytes]

    def __len__(self) -> int:
        return len(self.data)


class EpisodeReader(Protocol):
    """Batch read access to one episode file."""

    def channels(self) -> dict[int, TopicInfo]:
        """All channels in the file, keyed by channel id. The authoritative
        accessor: it represents every channel, including several per topic."""
        ...

    def topics(self) -> dict[str, TopicInfo]:
        """The channels keyed by topic name -- a derived view of
        :meth:`channels` that raises ``ValueError`` when any topic has more
        than one channel. Callers able to handle duplicates use
        :meth:`channels` instead."""
        ...

    def metadata(self) -> dict[str, dict[str, str]]:
        """All MCAP Metadata records, keyed by record name (last record wins)."""
        ...

    def iter_metadata(self) -> Iterator[Metadata]:
        """All MCAP Metadata records as emitted by the file."""
        ...

    def time_bounds(self) -> EpisodeTimeBounds | None:
        """The log-time span of every message in the file, or ``None`` when
        the file records no statistics or holds no messages."""
        ...

    def attachments(self) -> Iterator[Attachment]:
        """All MCAP Attachment records."""
        ...

    def iter_batches(
        self,
        topics: Sequence[str] | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        *,
        channel_ids: Sequence[int] | None = None,
        batch_max_messages: int = DEFAULT_BATCH_MAX_MESSAGES,
        batch_max_bytes: int = DEFAULT_BATCH_MAX_BYTES,
    ) -> Iterator[MessageBatch]:
        """Yield per-channel batches, optionally filtered by topic, channel
        id, and time range (filters intersect when several are given)."""
        ...

    def close(self) -> None:
        """Release underlying file handles and resources."""
        ...


def _native_window(start_ns: int | None, end_ns: int | None) -> bool:
    return (
        (start_ns is None or 0 <= start_ns < 2**64)
        and (end_ns is None or 0 <= end_ns < 2**64)
        and (start_ns is None or end_ns is None or start_ns <= end_ns)
    )


class _TimestampIndex(Protocol):
    def log_times(self, channel_id: int, /) -> bytes | np.ndarray | None: ...


class PythonMcapEpisodeReader:
    """Read MCAP summaries and use Rust for indexed batches and numeric snapshots."""

    def __init__(self, path: Path | str, *, validate_crcs: bool = False) -> None:
        self.path = Path(path)
        self._validate_crcs = validate_crcs
        self._stream: IO[bytes] = self.path.open("rb")
        try:
            self._reader: McapReader = make_reader(self._stream, validate_crcs=validate_crcs)
        except BaseException:
            # make_reader validates the magic bytes; don't leak the handle
            # when it rejects a non-MCAP, empty, or truncated file.
            self._stream.close()
            raise
        self._channels: dict[int, TopicInfo] | None = None

    @cached_property
    def _timestamp_index(self) -> _TimestampIndex | None:
        import hebbian_mcap

        open_index = getattr(hebbian_mcap, "open_timestamp_index", None)
        if open_index is not None:
            index = self._native_read(lambda: open_index(self.path))
            # A rejected native index needs a message read. Only a missing
            # API or a replaced path calls for reading through the original fd.
            if index is not None or self._same_recording():
                return index
        return _mcap_indexes.open_index(self._stream.fileno(), self._reader.get_summary())

    def indexed_log_times(self, info: TopicInfo) -> np.ndarray | None:
        """Use complete message indexes only for non-validating timing reads."""
        if self._validate_crcs or self._timestamp_index is None:
            return None
        column = self._timestamp_index.log_times(info.channel_id)
        if column is None:
            return None
        # The index sorts unsigned times. An out-of-range value makes
        # the final element negative when viewed as signed nanoseconds.
        times = np.frombuffer(column, dtype=np.int64)
        if times.size != info.message_count or (times.size and times[-1] < 0):
            return None
        return times

    def joint_states(self, info: TopicInfo) -> JointStates | None:
        """Read an ordered native snapshot when this channel supports one."""
        if not info.is_joint_state_candidate:
            return None

        from hebbian_mcap import read_joint_state_channel

        snapshot = self._native_read(lambda: read_joint_state_channel(self.path, info.channel_id))
        return JointStates(snapshot) if snapshot is not None else None

    def file_stat(self) -> os.stat_result:
        """Identity of the recording held by this reader."""
        return os.fstat(self._stream.fileno())

    def _same_recording(self) -> bool:
        # Native readers open a second handle. Never mix a replacement file
        # with the summary and metadata from the original open stream.
        try:
            return os.path.samestat(self.file_stat(), self.path.stat())
        except (FileNotFoundError, NotADirectoryError):
            return False

    def _native_read[Result](self, read: Callable[[], Result | None]) -> Result | None:
        if not self._same_recording():
            return None
        try:
            result = read()
        except BufferError:
            return None
        except (OSError, ValueError):
            if self._same_recording():
                raise
            return None
        return result if self._same_recording() else None

    def channels(self) -> dict[int, TopicInfo]:
        if self._channels is not None:
            return self._channels
        summary = self._reader.get_summary()
        if summary is None:
            raise ValueError(
                f"{self.path} has no MCAP summary section (unindexed or truncated file). "
                "Re-record or rewrite the file with a conforming writer."
            )
        message_counts: dict[int, int] = {}
        if summary.statistics is not None:
            message_counts = dict(summary.statistics.channel_message_counts)
        infos: dict[int, TopicInfo] = {}
        for channel in summary.channels.values():
            schema = summary.schemas.get(channel.schema_id)
            infos[channel.id] = TopicInfo(
                topic=channel.topic,
                channel_id=channel.id,
                schema_name=schema.name if schema else "",
                schema_encoding=schema.encoding if schema else "",
                message_encoding=channel.message_encoding,
                message_count=message_counts.get(channel.id, 0),
                schema_data=schema.data if schema else b"",
                has_schema=schema is not None,
            )
        self._channels = infos
        return infos

    def topics(self) -> dict[str, TopicInfo]:
        channel_ids_by_topic: dict[str, list[int]] = {}
        for info in self.channels().values():
            channel_ids_by_topic.setdefault(info.topic, []).append(info.channel_id)
        duplicated = {
            topic: sorted(ids) for topic, ids in channel_ids_by_topic.items() if len(ids) > 1
        }
        if duplicated:
            # MCAP allows several channels per topic; a topic-keyed view would
            # silently merge them under one schema -- refuse loudly instead.
            described = ", ".join(
                f"{topic!r} (channel ids {ids})" for topic, ids in sorted(duplicated.items())
            )
            raise ValueError(
                f"{self.path} has multiple channels for topic {described}; "
                "the topic-keyed view cannot represent them -- use channels() instead"
            )
        return {info.topic: info for info in self.channels().values()}

    def time_bounds(self) -> EpisodeTimeBounds | None:
        summary = self._reader.get_summary()
        if summary is None or summary.statistics is None:
            return None
        if summary.statistics.message_count == 0:
            return None
        return EpisodeTimeBounds(
            start_ns=int(summary.statistics.message_start_time),
            end_ns=int(summary.statistics.message_end_time),
        )

    def metadata(self) -> dict[str, dict[str, str]]:
        records: dict[str, dict[str, str]] = {}
        for record in self._reader.iter_metadata():
            if record.name in records:
                logger.warning(
                    "duplicate metadata record %r in %s: keeping the later one",
                    record.name,
                    self.path,
                )
            records[record.name] = dict(record.metadata)
        return records

    def iter_metadata(self) -> Iterator[Metadata]:
        return self._reader.iter_metadata()

    def attachments(self) -> Iterator[Attachment]:
        return self._reader.iter_attachments()

    def iter_batches(
        self,
        topics: Sequence[str] | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        *,
        channel_ids: Sequence[int] | None = None,
        batch_max_messages: int = DEFAULT_BATCH_MAX_MESSAGES,
        batch_max_bytes: int = DEFAULT_BATCH_MAX_BYTES,
    ) -> Iterator[MessageBatch]:
        wanted_channel_ids = frozenset(channel_ids) if channel_ids is not None else None
        if wanted_channel_ids is not None and not wanted_channel_ids:
            return
        if topics is not None and not topics:
            return
        batches = self._open_native_batches(
            topics, wanted_channel_ids, start_ns, end_ns, batch_max_messages, batch_max_bytes
        )
        delivered: Counter[int] = Counter()
        if batches is not None:
            while True:
                try:
                    batch = next(batches, None)
                except (ValueError, BufferError):
                    if not self._validate_crcs:
                        raise
                    # The original stream supplies the precise exception or
                    # finishes a layout the native decoder cannot read.
                    break
                if batch is None:
                    return
                channel_id, topic, log_times, publish_times, payloads = batch
                if self._validate_crcs:
                    delivered[channel_id] += 1
                yield MessageBatch(
                    topic=topic,
                    channel_id=channel_id,
                    log_times=signed_timestamps(log_times),
                    publish_times=signed_timestamps(publish_times),
                    data=payloads,
                )

        # Both readers apply the same limits per channel. Their relative
        # order across channels is unspecified, so skip each prefix separately.
        for python_batch in self._python_batches(
            topics, wanted_channel_ids, start_ns, end_ns, batch_max_messages, batch_max_bytes
        ):
            if delivered[python_batch.channel_id]:
                delivered[python_batch.channel_id] -= 1
            else:
                yield python_batch

    def _open_native_batches(
        self,
        topics: Sequence[str] | None,
        wanted_channel_ids: frozenset[int] | None,
        start_ns: int | None,
        end_ns: int | None,
        batch_max_messages: int,
        batch_max_bytes: int,
    ) -> "BatchReader | None":
        # Strict selections follow the Python reader's exact chunk coverage,
        # including shared topics and empty time windows.
        if self._validate_crcs and any(
            selection is not None for selection in (topics, wanted_channel_ids, start_ns, end_ns)
        ):
            return None
        if (
            not _native_window(start_ns, end_ns)
            or max(batch_max_messages, batch_max_bytes) > sys.maxsize
        ):
            return None

        from hebbian_mcap import BatchReader, open_batches, verify_integrity

        def open_selected_batches() -> BatchReader | None:
            batches = open_batches(
                self.path,
                channel_ids=(
                    [identifier for identifier in wanted_channel_ids if 0 <= identifier < 2**16]
                    if wanted_channel_ids is not None
                    else None
                ),
                topics=list(topics) if topics is not None else None,
                start_ns=start_ns,
                end_ns=end_ns,
                max_messages=max(1, batch_max_messages),
                max_bytes=max(0, batch_max_bytes),
                validate_crcs=self._validate_crcs,
            )
            if batches is None or not self._validate_crcs:
                return batches
            # CRC checks alone cannot detect malformed schemas or channels.
            if not getattr(batches, "validates_definitions", False):
                try:
                    verify_integrity(self.path)
                except (ValueError, NotImplementedError):
                    return None
            return batches

        return self._native_read(open_selected_batches)

    @cached_property
    def _can_filter_chunks_by_topic(self) -> bool:
        """A channel cannot appear in more chunks than it has messages."""
        summary = self._reader.get_summary()
        if summary is None or summary.statistics is None or not summary.chunk_indexes:
            return True
        counts = summary.statistics.channel_message_counts
        indexed = Counter(
            channel_id
            for chunk in summary.chunk_indexes
            for channel_id in chunk.message_index_offsets
        )
        if any(chunks > counts.get(channel_id, 0) for channel_id, chunks in indexed.items()):
            return False
        # An unindexed chunk could contain a channel absent from every index.
        return any(not chunk.message_index_offsets for chunk in summary.chunk_indexes) or all(
            count == 0 or channel_id in indexed for channel_id, count in counts.items()
        )

    def _python_batches(
        self,
        topics: Sequence[str] | None,
        wanted_channel_ids: frozenset[int] | None,
        start_ns: int | None,
        end_ns: int | None,
        batch_max_messages: int,
        batch_max_bytes: int,
    ) -> Iterator[MessageBatch]:
        # The Python reader can skip chunks by topic. Keep the exact ID
        # filter too, since a topic may be shared by several channels.
        if topics is None and wanted_channel_ids is not None:
            summary = self._reader.get_summary()
            if summary is not None and summary.channels:
                topics = sorted(
                    {
                        channel.topic
                        for channel in summary.channels.values()
                        if channel.id in wanted_channel_ids
                    }
                )
                if not topics:
                    return

        topics_by_channel_id: dict[int, str] = {}
        pending_log_times: dict[int, list[int]] = {}
        pending_publish_times: dict[int, list[int]] = {}
        pending_data: dict[int, list[bytes]] = {}
        pending_bytes: dict[int, int] = {}

        def flush(channel_id: int) -> MessageBatch:
            batch = MessageBatch(
                topic=topics_by_channel_id[channel_id],
                channel_id=channel_id,
                log_times=np.asarray(pending_log_times.pop(channel_id), dtype=np.int64),
                publish_times=np.asarray(pending_publish_times.pop(channel_id), dtype=np.int64),
                data=pending_data.pop(channel_id),
            )
            pending_bytes.pop(channel_id)
            return batch

        selected_topics = list(topics) if topics is not None else None
        if selected_topics and not self._can_filter_chunks_by_topic:
            # The stock reader trusts the index. Filter on the actual records
            # when the chunk membership disagrees with the summary counts.
            selected_topics = None
        if _EXPLICIT_BOUNDS:
            messages = self._reader.iter_messages(
                topics=selected_topics,
                starting_at=start_ns,
                ending_before=end_ns,
                log_time_order=True,
            )
        else:
            messages = self._reader.iter_messages(
                topics=selected_topics, start_time=start_ns, end_time=end_ns, log_time_order=True
            )
        for _schema, channel, message in messages:
            if selected_topics is None and topics is not None and channel.topic not in topics:
                continue
            # The stock reader filters by topic only. Channels can share a topic.
            if wanted_channel_ids is not None and channel.id not in wanted_channel_ids:
                continue
            channel_id = channel.id
            topics_by_channel_id[channel_id] = channel.topic
            pending_log_times.setdefault(channel_id, []).append(message.log_time)
            pending_publish_times.setdefault(channel_id, []).append(message.publish_time)
            pending_data.setdefault(channel_id, []).append(message.data)
            pending_bytes[channel_id] = pending_bytes.get(channel_id, 0) + len(message.data)
            if (
                len(pending_data[channel_id]) >= batch_max_messages
                or pending_bytes[channel_id] >= batch_max_bytes
            ):
                yield flush(channel_id)

        for channel_id in list(pending_data):
            yield flush(channel_id)

    def close(self) -> None:
        self.__dict__.pop("_timestamp_index", None)
        self._stream.close()

    def __enter__(self) -> "PythonMcapEpisodeReader":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def open_reader(path: Path | str, *, validate_crcs: bool = False) -> EpisodeReader:
    """Open an episode file with the default reader backend.

    ``validate_crcs`` checks each chunk's CRC as it is decoded, catching
    payload damage that magic-byte and summary checks alone cannot see. It
    defaults to ``False`` because most callers re-read a canonical file HFlow
    already produced and already identifies by content hash; pass ``True``
    only when reading a source that has not been trusted yet (see
    ``hflow.transform``).
    """
    return PythonMcapEpisodeReader(path, validate_crcs=validate_crcs)


def verify_canonical_integrity(path: Path | str) -> tuple[bool, str | None]:
    """Validate one episode file's decompression and chunk CRCs with a strict full read.

    Indexed recordings use a Rust scan without materializing Python messages.
    For unsupported layouts or failed validation, the strict Python reader
    supplies the same corruption reasons and exceptions as source ingestion.
    Filesystem errors always propagate.
    """
    from hebbian_mcap import verify_integrity

    try:
        verify_integrity(path)
    except (ValueError, NotImplementedError):
        pass
    else:
        return (True, None)

    with Path(path).open("rb") as stream:
        try:
            reader = make_reader(stream, validate_crcs=True)
            for _schema, _channel, _message in reader.iter_messages(log_time_order=False):
                pass
        except CRCValidationError:
            return (False, CANONICAL_CRC_MISMATCH_REASON)
        except ZstdError:
            return (False, CANONICAL_DECOMPRESSION_FAILED_REASON)
    return (True, None)
