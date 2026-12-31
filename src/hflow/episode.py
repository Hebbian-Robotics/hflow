"""The Episode handle: the porting surface for existing QC code.

Accessors extract the input dialects existing robotics QC scripts already
expect -- numpy arrays (``channel().to_numpy()``), an MP4 path (``video()``),
JPEG frames (``frames()``), a metadata dict (``metadata``) -- so user check
functions run unchanged. Users who want none of it can open ``ep.path`` with
the raw ``mcap`` package: the file is standard MCAP.

Standard JointState, Imu and Odometry numeric fields use ``hebbian-mcap``. The general
decoders use ``mcap-ros2-support`` for CDR, ``mcap-protobuf-support`` for
protobuf and the standard library for JSON.
"""

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from mcap.records import Attachment, Schema

from hflow import video as video_module
from hflow._frame_sampling import DECODED_TIMESTAMP_OUTPUT_ARGS, FrameSampling, StagedFrameSamples
from hflow._mcap_buffers import JointStates, Telemetry, ragged_field_error
from hflow._video_measurements._frame_integrity import cleanly_decoded_frame_indices
from hflow.ffmpeg import ffmpeg_path, ffprobe_path
from hflow.ffmpeg._binary import _ffmpeg_filter_script_flag
from hflow.format import (
    CAMERA_SCHEMA_NAMES,
    CANONICAL_VIDEO_SCHEMA_NAME,
    METADATA_RECORD_EPISODE,
    METADATA_RECORD_PROVENANCE,
)
from hflow.reader import (
    DEFAULT_BATCH_MAX_BYTES,
    DEFAULT_BATCH_MAX_MESSAGES,
    EpisodeReader,
    EpisodeTimeBounds,
    MessageBatch,
    PythonMcapEpisodeReader,
    TopicInfo,
    open_reader,
)

if TYPE_CHECKING:
    import pyarrow

logger = logging.getLogger(__name__)

RawDecoder = Callable[[bytes], Any]


@dataclass(frozen=True)
class ExtractedFrame:
    """One JPEG frame extracted from a camera stream."""

    path: Path
    log_time_ns: int


@dataclass(frozen=True)
class DecodedMessageBatch:
    """Decoded messages from one episode channel, with aligned timestamps."""

    topic: str
    channel_id: int
    log_times: np.ndarray
    publish_times: np.ndarray
    messages: list[Any]

    def __len__(self) -> int:
        return len(self.messages)


def _sanitize_topic(topic: str, *, recording: bytes = b"") -> str:
    """A readable, collision-resistant cache name for one topic (#535).

    Sanitizing is not identifying: ``/cam/front`` and ``/cam_front`` both
    collapse to ``cam_front``, and the existence-keyed scratch caches would
    then serve the first camera's remuxed pixels to the second camera's
    checks, contact sheets, and published artifacts. The digest of the FULL
    topic makes the name injective, the same shape as
    ``App._source_artifact_directory_name``: readable stem, dash, and the
    first twelve hex characters of the sha256.
    """
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "_", topic.strip("/")) or "root"
    digest = hashlib.sha256(recording + topic.encode()).hexdigest()[:12]
    return f"{readable}-{digest}"


# The cache directory name is the cache key, so the layout tag retires every
# directory written before the selection moved to timestamps (#727): those hold
# the decoded-counter pictures, which are shifted after a lost keyframe. "v3"
# also retires caches that hold a concealed picture after a lost keyframe.
_FRAMES_AT_INDICES_CACHE_LAYOUT = "v3-clean"


def _frame_selection_expression(frame_indices: Sequence[int], *, fps: float) -> str:
    """Build a compact ffmpeg select expression for sorted, unique indices.

    Pictures are selected by time, not by ffmpeg's decoded-picture counter
    ``n``: a decoder that loses a reference frame drops every picture that
    depends on it, so decoded picture *n* stops being message *n* after a
    missing keyframe and each later index returns a picture shifted by the
    shortfall, labelled with the requested message's log time (#727). The MP4
    is constant rate, so message *k* is the picture nearest ``k / fps``, and a
    picture the decoder never produced matches nothing -- the caller's
    extracted-count check then reports the request instead of returning a
    shifted frame.
    """

    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    consecutive_ranges: list[tuple[int, int]] = []
    range_start = frame_indices[0]
    range_end = range_start
    for frame_index in frame_indices[1:]:
        if frame_index == range_end + 1:
            range_end = frame_index
            continue
        consecutive_ranges.append((range_start, range_end))
        range_start = frame_index
        range_end = frame_index
    consecutive_ranges.append((range_start, range_end))

    def half_frame_before(index: int) -> str:
        return f"{(index - 0.5) / fps:.17g}"

    def half_frame_after(index: int) -> str:
        return f"{(index + 0.5) / fps:.17g}"

    return "+".join(
        f"between(t\\,{half_frame_before(range_start)}\\,{half_frame_after(range_end)})"
        for range_start, range_end in consecutive_ranges
    )


@contextmanager
def _frame_staging_directory(output_dir: Path) -> Generator[Path]:
    staging_dir = Path(
        tempfile.mkdtemp(dir=output_dir.parent, prefix=f"{output_dir.name}.", suffix=".tmp")
    )
    try:
        yield staging_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _decoded_frame_indices(framecrc_path: Path, *, source_fps: float) -> set[int]:
    """Recover remuxed source-frame positions from decoded PTS, not decoder output order.

    The remux is constant-rate and index-preserving, but damaged GOPs can leave
    holes in its decoded PTS sequence. The trace preserves timestamps at
    microsecond precision, independently of the decoder's nominal frame rate.
    """
    frames_per_tick: Fraction | None = None
    indices: set[int] = set()
    try:
        with framecrc_path.open(encoding="utf-8") as source:
            for line in source:
                if line.startswith("#tb 0:"):
                    frames_per_tick = Fraction(line.partition(":")[2].strip()) * Fraction(
                        str(source_fps)
                    )
                elif not line.startswith("#") and line.strip():
                    fields = line.split(",", 4)
                    if frames_per_tick is None or len(fields) < 3 or fields[0].strip() != "0":
                        raise RuntimeError(f"Invalid decoded frame timestamps in {framecrc_path}")
                    indices.add(round(int(fields[2]) * frames_per_tick))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Invalid decoded frame timestamps in {framecrc_path}") from error
    if not indices:
        raise RuntimeError(f"No decoded frame timestamps in {framecrc_path}")
    return indices


def _message_field_names(message: Any) -> list[str]:
    # Protobuf messages inherit ``__slots__`` from their base class (empty, or
    # internal names), so the descriptor goes first.
    descriptor = getattr(message, "DESCRIPTOR", None)
    if descriptor is not None:
        return [field.name for field in descriptor.fields]
    slots = getattr(message, "__slots__", None)
    if slots is not None:
        return list(slots)
    if isinstance(message, dict):
        return list(message.keys())
    return list(vars(message).keys())


def _message_field(message: Any, name: str) -> Any:
    if isinstance(message, dict):
        return message[name]
    return getattr(message, name)


def _is_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_sequence(value: Any) -> bool:
    """Lists, tuples, and protobuf repeated fields; text and byte strings are not."""
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview)
    )


def _is_numeric_sequence(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.size > 0 and value.dtype.kind in "iuf"
    if _is_sequence(value):
        for item in value:
            if item is not None:
                return _is_numeric_scalar(item)
    return False


def _is_arrow_scalar(value: Any) -> bool:
    """Primitive Arrow cell: numbers, strings, and bools, including NumPy scalars.

    ``np.bool_`` is not a Python ``bool`` and not an ``np.integer``, so the
    numeric-scalar check used by ``to_numpy`` would drop it.
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    return isinstance(value, (int, float, str, np.integer, np.floating))


def _is_empty_sequence(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.size == 0
    if _is_sequence(value):
        return len(value) == 0 or all(item is None for item in value)
    return False


def _arrow_field_values(messages: Sequence[Any]) -> dict[str, list[Any]]:
    """Field values in first-seen order, collected in one pass.

    JSON objects can introduce keys at any point, so names must be collected
    across every message. Values are gathered in the same walk so skipping a
    nested-only or all-null field does not rescan the channel per key. Every
    value list ends with one slot per message: a key introduced mid-stream is
    backfilled with nulls for the earlier rows, and a message that omits a
    known key appends null in its position.
    """
    values_by_name: dict[str, list[Any]] = {}
    for row_count, message in enumerate(messages, start=1):
        items: Iterator[tuple[str, Any]]
        if isinstance(message, dict):
            items = iter(message.items())
        else:
            items = (
                (name, _message_field(message, name)) for name in _message_field_names(message)
            )
        for name, value in items:
            values = values_by_name.get(name)
            if values is None:
                values_by_name[name] = [None] * (row_count - 1) + [value]
            else:
                values.append(value)
        # A message that omits a key still occupies a row in that column.
        for values in values_by_name.values():
            while len(values) < row_count:
                values.append(None)
    return values_by_name


def _arrow_column_values(topic: str, field_name: str, values: Sequence[Any]) -> list[Any] | None:
    """Normalize one field, or return None when it is not an Arrow column.

    A column is emitted when any sample is a primitive or a numeric list.
    Nulls and empty lists stay in that column. A field that is only nested,
    only null, or only an empty list is skipped: an empty list has no element
    type, and nested messages are not flattened. Mixing those shapes is a
    property of the recording, so it fails naming the topic and field instead
    of asking pyarrow to guess.
    """
    saw_scalar = False
    saw_list = False
    saw_nested = False
    for value in values:
        if value is None:
            continue
        if _is_arrow_scalar(value):
            saw_scalar = True
        elif _is_numeric_sequence(value) or (
            isinstance(value, np.ndarray) and value.dtype.kind in "iuf"
        ):
            # An empty numeric array keeps its dtype, so it types the column.
            saw_list = True
        elif _is_empty_sequence(value):
            # `[]` or an all-null sequence carries no element type; an empty numeric ndarray above
            # does. Keep the slot null unless a typed sample arrives.
            continue
        else:
            saw_nested = True
    if saw_nested and (saw_scalar or saw_list):
        raise ValueError(
            f"field {field_name!r} of topic {topic!r} mixes nested values with primitive values"
        )
    if saw_scalar and saw_list:
        raise ValueError(f"field {field_name!r} of topic {topic!r} mixes scalar and list values")
    if saw_nested or not (saw_scalar or saw_list):
        return None
    normalized: list[Any] = []
    for value in values:
        if isinstance(value, np.ndarray):
            normalized.append(value.tolist())
        elif isinstance(value, np.generic):
            normalized.append(value.item())
        elif _is_sequence(value) and not isinstance(value, list):
            normalized.append(list(value))
        else:
            normalized.append(value)
    return normalized


class ChannelData:
    """All messages of one channel: timestamps plus lazily decoded payloads."""

    def __init__(
        self,
        topic: str,
        channel_id: int,
        info: TopicInfo,
        log_times: np.ndarray,
        publish_times: np.ndarray,
        raw: list[bytes] | JointStates | Telemetry,
        decoder: RawDecoder | None,
    ) -> None:
        self.topic = topic
        self.channel_id = channel_id
        self.info = info
        self._log_times = log_times
        self._publish_times = publish_times
        self._raw = raw
        self._decoder = decoder

    def __len__(self) -> int:
        return len(self._raw)

    @property
    def timestamps(self) -> np.ndarray:
        """Log times in nanoseconds, ascending, shape (n,). Does not decode."""
        return self._log_times

    @property
    def publish_times(self) -> np.ndarray:
        """Publish times in nanoseconds, shape (n,). Does not decode.

        These are when the publisher stamped each message, not when the
        recorder wrote it -- unlike :attr:`timestamps`, they are **not**
        guaranteed to be ascending, since messages can be logged out of
        publish order. Compare against :attr:`timestamps` to measure
        recording latency.
        """
        return self._publish_times

    @property
    def raw(self) -> list[bytes]:
        """Raw encoded message payloads. Does not decode."""
        if not isinstance(self._raw, list):
            # Once exposed, the mutable Python list owns all later reads.
            self._raw = self._raw.raw()
        return self._raw

    def _iter_raw(self) -> Iterator[bytes]:
        """Visit immutable payloads without exposing the list or dropping native columns."""
        return iter(self._raw if isinstance(self._raw, list) else self._raw.raw())

    def iter_decoded(self) -> Iterator[Any]:
        """Decode messages one at a time WITHOUT caching the decoded objects.

        Use this for payload-heavy channels (video) where keeping a second,
        decoded copy of every message alive would double memory; ``messages``
        below caches for the repeated-random-access case.
        """
        self._require_decoder()
        assert self._decoder is not None
        for payload in self.raw:
            yield self._decoder(payload)

    @cached_property
    def messages(self) -> list[Any]:
        """Decoded message objects (CDR/protobuf/JSON by channel encoding)."""
        return list(self.iter_decoded())

    def _require_decoder(self) -> None:
        if self._decoder is None:
            raise ValueError(
                f"no decoder for topic {self.topic!r} "
                f"(message_encoding={self.info.message_encoding!r}, "
                f"schema_encoding={self.info.schema_encoding!r}). "
                "Supported encodings: cdr (ros2msg), protobuf, json. "
                "You can still access .raw bytes or open ep.path with the mcap package."
            )

    def _numeric_field_candidates(self) -> tuple[list[str], list[str]]:
        first = self.messages[0]
        names = _message_field_names(first)
        sequence_fields = [n for n in names if _is_numeric_sequence(_message_field(first, n))]
        scalar_fields = [n for n in names if _is_numeric_scalar(_message_field(first, n))]
        return sequence_fields, scalar_fields

    def to_numpy(self, field: str | None = None) -> np.ndarray:
        """Stack one message field into an array of shape (n_messages, ...).

        For ROS 2 CDR, use a dotted name for a nested numeric field,
        such as ``linear_acceleration.x`` or ``pose.pose.position.x``.

        With ``field=None``, picks the field automatically: the numeric
        array field named ``position`` if present (the JointState case),
        otherwise the only numeric array field, otherwise the only numeric
        scalar field -- and raises with the candidate list when ambiguous.
        """
        if not self:
            raise ValueError(f"topic {self.topic!r} has no messages")
        if not isinstance(self._raw, list):
            numeric = self._raw.numeric_array(self.topic, field)
            if numeric is not None:
                return numeric
        return self._stack_messages(field)

    def _stack_messages(self, field: str | None) -> np.ndarray:
        if field is None:
            sequence_fields, scalar_fields = self._numeric_field_candidates()
            if "position" in sequence_fields:
                field = "position"
            elif len(sequence_fields) == 1:
                field = sequence_fields[0]
            elif len(sequence_fields) > 1:
                raise ValueError(
                    f"topic {self.topic!r} has multiple numeric array fields "
                    f"{sequence_fields}; pass field=..."
                )
            elif len(scalar_fields) == 1:
                field = scalar_fields[0]
            elif len(scalar_fields) > 1:
                raise ValueError(
                    f"topic {self.topic!r} has multiple numeric fields "
                    f"{scalar_fields}; pass field=..."
                )
            else:
                raise ValueError(
                    f"topic {self.topic!r} ({self.info.schema_name}) has no numeric "
                    f"fields; available fields: {_message_field_names(self.messages[0])}"
                )
        else:
            if self.info.message_encoding == "cdr" and "." in field:
                return self._stack_nested_field(field)
            available = _message_field_names(self.messages[0])
            if field not in available:
                raise KeyError(
                    f"field {field!r} not in topic {self.topic!r}; available: {available}"
                )
        return self._numeric_values(
            field, [_message_field(message, field) for message in self.messages]
        )

    def _stack_nested_field(self, field: str) -> np.ndarray:
        values = self.messages
        for name in field.split("."):
            # Restrict traversal to recorded fields, including after a caller
            # has materialized or modified the Python messages.
            if name not in getattr(values[0], "__slots__", ()):
                raise KeyError(f"field {field!r} not in topic {self.topic!r}")
            values = [getattr(value, name) for value in values]
        return self._numeric_values(field, values)

    def _numeric_values(self, field: str, values: list[Any]) -> np.ndarray:
        try:
            array = np.asarray(values)
        except ValueError as error:
            raise ragged_field_error(self.topic, field) from error
        if array.dtype.kind not in "iuf":
            raise ValueError(
                f"field {field!r} of topic {self.topic!r} is not numeric (dtype {array.dtype})"
            )
        return array

    def to_arrow(self) -> "pyarrow.Table":
        """The channel as a ``pyarrow.Table``: ``log_time_ns`` plus one column
        per primitive field (numeric/string/bool scalars and numeric lists;
        nested fields are skipped). Requires the ``arrow`` extra.

        A field is included when any message carries a primitive or numeric-list
        value. Samples before the first typed value stay null, and an empty
        list stays empty. A field that changes between scalar, list, and nested
        values raises ``ValueError`` naming the topic and field.
        """
        try:
            import pyarrow
        except ImportError as error:
            raise ImportError(
                "pyarrow is required for to_arrow(); install the 'arrow' extra"
            ) from error
        columns: dict[str, Any] = {
            "log_time_ns": pyarrow.array(self._log_times, type=pyarrow.int64())
        }
        if not self:
            return pyarrow.table(columns)
        if not isinstance(self._raw, list):
            projected = self._raw.arrow_columns()
            if projected is not None:
                columns.update(projected)
                return pyarrow.table(columns)
        # JSON objects can carry a key on any message, and the first sample of
        # a field may be null, empty, or nested. Typing the column from message
        # 0 drops every later value (#656).
        for name, values in _arrow_field_values(self.messages).items():
            normalized_values = _arrow_column_values(self.topic, name, values)
            if normalized_values is None:
                continue
            if name in columns:
                raise ValueError(
                    f"field {name!r} of topic {self.topic!r} conflicts with "
                    f"reserved Arrow column {name!r}"
                )
            columns[name] = pyarrow.array(normalized_values)
        return pyarrow.table(columns)


class Episode:
    """Read access to one episode file (canonical or any standard MCAP)."""

    def __init__(self, path: Path | str, workdir: Path | str | None = None) -> None:
        self.path = Path(path)
        self._explicit_workdir = Path(workdir) if workdir is not None else None
        self._media_scope: bytes | None = None if workdir is not None else b""
        self._temp_workdir: tempfile.TemporaryDirectory[str] | None = None
        self._channel_data_by_id: dict[int, ChannelData] = {}
        self._recorded_log_times_by_id: dict[int, np.ndarray] = {}
        self._video_fps: dict[str, float] = {}
        self._keyframe_indices: dict[str, frozenset[int]] = {}

    @classmethod
    def _for_canonical(cls, path: Path, *, workdir: Path) -> "Episode":
        """App already keys its scratch directory by the canonical content hash."""
        episode = cls(path, workdir=workdir)
        episode._media_scope = b""
        return episode

    def _media_stem(self, topic: str) -> str:
        if self._media_scope is None:
            # A caller-selected directory can serve multiple recordings.
            # Use the open file, even if its path has since been replaced.
            reader = self._reader
            state = (
                reader.file_stat()
                if isinstance(reader, PythonMcapEpisodeReader)
                else self.path.stat()
            )
            self._media_scope = (
                f"{state.st_dev}:{state.st_ino}:{state.st_size}:"
                f"{state.st_mtime_ns}:{state.st_ctime_ns}:"
            ).encode()
        return _sanitize_topic(topic, recording=self._media_scope)

    @property
    def workdir(self) -> Path:
        """Where materialized artifacts (MP4s, frames) land. A temp dir by
        default; pass ``workdir=`` to keep them somewhere inspectable."""
        if self._explicit_workdir is not None:
            self._explicit_workdir.mkdir(parents=True, exist_ok=True)
            return self._explicit_workdir
        if self._temp_workdir is None:
            self._temp_workdir = tempfile.TemporaryDirectory(prefix="episode-")
        return Path(self._temp_workdir.name)

    @cached_property
    def _reader(self) -> EpisodeReader:
        return open_reader(self.path, index_timestamps=True)

    def close(self) -> None:
        if "_reader" in self.__dict__:
            self._reader.close()
        if self._temp_workdir is not None:
            self._temp_workdir.cleanup()
            self._temp_workdir = None

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @cached_property
    def _decoder_factories(self) -> list[Any]:
        from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
        from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory

        return [Ros2DecoderFactory(), ProtobufDecoderFactory()]

    def _decoder_for(self, info: TopicInfo) -> RawDecoder | None:
        if info.message_encoding == "json":
            return lambda payload: json.loads(payload.decode())
        # The decoder factories cache by schema id, so each channel needs a
        # distinct, nonzero id; the channel id (offset past the "no schema"
        # sentinel 0) is unique per file.
        schema_id = 1 + info.channel_id
        schema = Schema(
            id=schema_id,
            name=info.schema_name,
            encoding=info.schema_encoding,
            data=info.schema_data,
        )
        for factory in self._decoder_factories:
            decoder = factory.decoder_for(info.message_encoding, schema)
            if decoder is not None:
                return decoder
        return None

    @cached_property
    def topics(self) -> dict[str, TopicInfo]:
        """Channels keyed by topic name; raises when any topic has more than
        one channel (use :attr:`channels` to handle those files)."""
        return self._reader.topics()

    @cached_property
    def channels(self) -> dict[int, TopicInfo]:
        """All channels keyed by channel id -- the authoritative view; unlike
        :attr:`topics` it represents files with several channels per topic."""
        return self._reader.channels()

    @cached_property
    def metadata_records(self) -> dict[str, dict[str, str]]:
        """All MCAP Metadata records, keyed by record name."""
        return self._reader.metadata()

    @cached_property
    def attachments(self) -> list[Attachment]:
        """All MCAP Attachment records (e.g., calibration files, URDFs). Does not decode message data."""
        return list(self._reader.attachments())

    @cached_property
    def metadata(self) -> dict[str, str]:
        """Episode semantics and version stamps, flattened: the ``episode/v1``
        record merged with ``provenance/v1``. See ``metadata_records`` for
        everything else."""
        merged: dict[str, str] = {}
        merged.update(self.metadata_records.get(METADATA_RECORD_EPISODE, {}))
        merged.update(self.metadata_records.get(METADATA_RECORD_PROVENANCE, {}))
        return merged

    @cached_property
    def time_bounds(self) -> EpisodeTimeBounds | None:
        """The log-time span every message in the file falls within, or
        ``None`` when the file records no statistics or holds no messages.

        This is the episode's time axis: interval bounds and message
        timestamps are absolute log-time nanoseconds, so a timeline or a
        video scrubber places them relative to ``start_ns``. Read from the
        MCAP summary, so asking costs no message decode."""
        return self._reader.time_bounds()

    @property
    def cameras(self) -> list[str]:
        """Topics carrying camera streams (by schema name), sorted. Derived
        from :attr:`channels`, so duplicated non-camera topics don't break it."""
        return sorted(
            {
                info.topic
                for info in self.channels.values()
                if info.schema_name in CAMERA_SCHEMA_NAMES
            }
        )

    def _resolve_channel_info(self, key: str | int) -> TopicInfo:
        if isinstance(key, int):
            info = self.channels.get(key)
            if info is None:
                raise KeyError(
                    f"channel id {key} not in episode; channel ids: {sorted(self.channels)}"
                )
            return info
        matches = [info for info in self.channels.values() if info.topic == key]
        if not matches:
            topics = sorted({info.topic for info in self.channels.values()})
            raise KeyError(f"topic {key!r} not in episode; topics: {topics}")
        if len(matches) > 1:
            ids = sorted(info.channel_id for info in matches)
            raise ValueError(
                f"topic {key!r} has {len(matches)} channels (ids {ids}); "
                f"address one by id, e.g. ep.channel({ids[0]})"
            )
        return matches[0]

    def channel(self, key: str | int) -> ChannelData:
        """All messages of one channel, with decode-on-demand accessors.

        ``key`` is a topic name or a channel id (see :attr:`channels`); a
        topic name that several channels share raises with the channel ids.
        """
        info = self._resolve_channel_info(key)
        cached = self._channel_data_by_id.get(info.channel_id)
        if cached is not None:
            return cached
        log_times, publish_times, payloads = self._load_channel(info)
        data = ChannelData(
            topic=info.topic,
            channel_id=info.channel_id,
            info=info,
            log_times=log_times,
            publish_times=publish_times,
            raw=payloads,
            decoder=self._decoder_for(info),
        )
        self._channel_data_by_id[info.channel_id] = data
        return data

    def _joint_state_snapshot(self, info: TopicInfo) -> JointStates | None:
        if isinstance(self._reader, PythonMcapEpisodeReader):
            return self._reader.joint_states(info)
        return None

    def _iter_raw_batches(
        self, keys: Iterable[str | int], *, batch_max_bytes: int = 8 * 1024 * 1024
    ) -> Iterator[tuple[TopicInfo, np.ndarray, Iterable[bytes]]]:
        """Visit loaded edits and stream cold channels without filling the channel cache."""
        pending_ids: list[int] = []
        for key in keys:
            info = self._resolve_channel_info(key)
            loaded = self._channel_data_by_id.get(info.channel_id)
            if loaded is not None:
                yield info, loaded.timestamps, loaded._iter_raw()
                continue
            # Preserve channel schema checks and native JointState CRC validation.
            self._decoder_for(info)
            joints = self._joint_state_snapshot(info)
            if joints is not None:
                yield info, joints.log_times, joints.raw()
            else:
                pending_ids.append(info.channel_id)
        # Decompress chunks shared by several selected channels once.
        if pending_ids:
            for batch in self._reader.iter_batches(
                channel_ids=pending_ids, batch_max_bytes=batch_max_bytes
            ):
                yield self.channels[batch.channel_id], batch.log_times, batch.data

    def _load_channel(
        self, info: TopicInfo
    ) -> tuple[np.ndarray, np.ndarray, list[bytes] | JointStates | Telemetry]:
        joints = self._joint_state_snapshot(info)
        if joints is not None:
            return joints.log_times, joints.publish_times, joints
        log_time_parts: list[np.ndarray] = []
        publish_time_parts: list[np.ndarray] = []
        raw: list[bytes] = []
        for batch in self._reader.iter_batches(
            topics=[info.topic],
            channel_ids=[info.channel_id],
        ):
            log_time_parts.append(batch.log_times)
            publish_time_parts.append(batch.publish_times)
            raw.extend(batch.data)
        payloads: list[bytes] | Telemetry = raw
        if (
            info.message_encoding == "cdr"
            and info.schema_encoding == "ros2msg"
            and info.schema_name
            in {
                "sensor_msgs/msg/Imu",
                "sensor_msgs/Imu",
                "nav_msgs/msg/Odometry",
                "nav_msgs/Odometry",
            }
        ):
            payloads = Telemetry(info.schema_name, info.schema_data, raw)
        empty = np.asarray([], dtype=np.int64)
        return (
            np.concatenate(log_time_parts) if log_time_parts else empty,
            np.concatenate(publish_time_parts) if publish_time_parts else empty,
            payloads,
        )

    def timestamps(self, key: str | int) -> np.ndarray:
        """Read-only log times in nanoseconds, including edits to a loaded channel.

        Otherwise reads the recorded times in ascending order, using MCAP message
        indexes when available without checking payloads or chunk CRCs.
        """
        channel_id = self._resolve_channel_info(key).channel_id
        loaded = self._channel_data_by_id.get(channel_id)
        times = loaded.timestamps if loaded is not None else self._recorded_log_times(channel_id)
        return np.asarray(memoryview(times).toreadonly())

    def _recorded_log_times_if_available(
        self, info: TopicInfo, *, cache: bool = True
    ) -> np.ndarray | None:
        """Return recorded timestamps from the cache or a complete message index."""
        times = self._recorded_log_times_by_id.get(info.channel_id)
        if times is None and isinstance(self._reader, PythonMcapEpisodeReader):
            times = self._reader.indexed_log_times(info)
            if times is not None and cache:
                times.flags.writeable = False
                self._recorded_log_times_by_id[info.channel_id] = times
        return times

    def _recorded_log_times(self, key: str | int) -> np.ndarray:
        """Recorded times for source video and frames, independent of channel edits."""
        info = self._resolve_channel_info(key)
        times = self._recorded_log_times_if_available(info)
        if times is not None:
            return times
        parts = [
            batch.log_times for batch in self._reader.iter_batches(channel_ids=[info.channel_id])
        ]
        log_times = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        log_times.flags.writeable = False
        self._recorded_log_times_by_id[info.channel_id] = log_times
        return log_times

    def _iter_topic_log_times(
        self, topics: Iterable[str], *, include_edits: bool
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Read each selected clock without caching a whole episode's timestamps."""
        pending_ids: list[int] = []
        for topic in topics:
            info = self._resolve_channel_info(topic)
            loaded = self._channel_data_by_id.get(info.channel_id) if include_edits else None
            times = (
                loaded.timestamps
                if loaded is not None
                else self._recorded_log_times_if_available(info, cache=False)
            )
            if times is None:
                pending_ids.append(info.channel_id)
            else:
                yield topic, times
        # Scan shared chunks just once for channels without usable indexes.
        if pending_ids:
            for batch in self._reader.iter_batches(channel_ids=pending_ids):
                yield batch.topic, batch.log_times

    def iter_decoded_batches(
        self,
        topics: Sequence[str] | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        *,
        channel_ids: Sequence[int] | None = None,
        batch_max_messages: int = DEFAULT_BATCH_MAX_MESSAGES,
        batch_max_bytes: int = DEFAULT_BATCH_MAX_BYTES,
    ) -> Iterator[DecodedMessageBatch]:
        """Stream decoded, per-channel batches from several topics in one pass.

        Topic and channel filters have the same intersecting semantics as
        :meth:`hflow.EpisodeReader.iter_batches`. Batches and messages within
        each channel are ordered by log time; no ordering is promised across
        channels. This is the bounded-memory alternative to materializing
        several complete :meth:`channel` results.
        """

        batches = self._reader.iter_batches(
            topics=topics,
            start_ns=start_ns,
            end_ns=end_ns,
            channel_ids=channel_ids,
            batch_max_messages=batch_max_messages,
            batch_max_bytes=batch_max_bytes,
        )
        for batch, decoder in self._batches_with_decoders(batches):
            yield DecodedMessageBatch(
                topic=batch.topic,
                channel_id=batch.channel_id,
                log_times=batch.log_times,
                publish_times=batch.publish_times,
                messages=[decoder(payload) for payload in batch.data],
            )

    def _batches_with_decoders(
        self, batches: Iterable[MessageBatch]
    ) -> Iterator[tuple[MessageBatch, RawDecoder]]:
        """Resolve each channel's decoder once, when its first batch arrives."""
        decoder_by_channel_id: dict[int, RawDecoder] = {}
        for batch in batches:
            decoder = decoder_by_channel_id.get(batch.channel_id)
            if decoder is None:
                channel_info = self.channels[batch.channel_id]
                decoder = self._decoder_for(channel_info)
                if decoder is None:
                    raise ValueError(
                        f"no decoder for topic {channel_info.topic!r} "
                        f"(message_encoding={channel_info.message_encoding!r}, "
                        f"schema_encoding={channel_info.schema_encoding!r}). "
                        "Supported encodings: cdr (ros2msg), protobuf, json. "
                        "Use EpisodeReader.iter_batches() when raw bytes are required."
                    )
                decoder_by_channel_id[batch.channel_id] = decoder
            yield batch, decoder

    def _resolve_camera(self, camera: str | None) -> str:
        cameras = self.cameras
        if not cameras:
            raise ValueError(f"episode {self.path.name} has no camera topics")
        if camera is None:
            if len(cameras) == 1:
                return cameras[0]
            raise ValueError(f"episode has multiple cameras {cameras}; pass one explicitly")
        if camera in cameras:
            return camera
        substring_matches = [topic for topic in cameras if camera in topic]
        if len(substring_matches) == 1:
            return substring_matches[0]
        raise ValueError(f"camera {camera!r} is ambiguous or unknown; camera topics: {cameras}")

    def resolve_camera(self, camera: str | None = None) -> str:
        """The camera topic ``camera`` names, the way :meth:`video` and
        :meth:`frames` read it: ``None`` selects the only camera, a full
        topic matches exactly, and a unique substring matches one topic.
        Raises ``ValueError`` when the choice is ambiguous or unknown."""
        return self._resolve_camera(camera)

    def video(self, camera: str | None = None) -> Path:
        """Losslessly remux a camera's in-band H.264 into an MP4 file.

        Requires ``foxglove.CompressedVideo`` and caches the MP4 in
        ``workdir``. Transform JPEG/PNG channels first. For ROS 2
        ``foxglove_msgs/msg/CompressedVideo``, use
        ``hflow.mcap_video.export_mcap_camera`` with the video extra.
        """
        path, _ = self._video_with_fps(self._resolve_camera(camera))
        return path

    def _video_with_fps(self, topic: str) -> tuple[Path, float]:
        """Return the MP4 together with the frame rate used to mux it."""
        info = self._resolve_channel_info(topic)
        if info.schema_name != CANONICAL_VIDEO_SCHEMA_NAME:
            raise ValueError(
                f"Episode.video requires {CANONICAL_VIDEO_SCHEMA_NAME!r}. "
                f"Camera {topic!r} uses {info.schema_name!r}. "
                "For ROS 2 CompressedVideo, use hflow.mcap_video.export_mcap_camera "
                "with the video extra. For JPEG or PNG, run hflow.write_canonical_episode first."
            )
        output = self.workdir / f"{self._media_stem(topic)}.mp4"
        if topic in self._video_fps and output.exists():
            return output, self._video_fps[topic]
        times = self._recorded_log_times_if_available(info)
        if times is not None:
            fps = video_module.estimate_fps_from_log_times(times, topic=topic)
        else:
            fps = video_module.estimate_fps_from_streaming_log_times(
                (
                    int(timestamp)
                    for batch in self._reader.iter_batches(
                        topics=[topic], channel_ids=[info.channel_id]
                    )
                    for timestamp in batch.log_times
                ),
                topic=topic,
            )

        def validated_access_units() -> "Iterator[bytes]":
            batches = self._reader.iter_batches(topics=[topic], channel_ids=[info.channel_id])
            for batch, decoder in self._batches_with_decoders(batches):
                # A decoded batch would retain a second copy of every video payload.
                for payload in batch.data:
                    message = decoder(payload)
                    if message.format != "h264":
                        raise ValueError(
                            f"camera {topic!r} carries {message.format!r}, expected 'h264'"
                        )
                    yield message.data

        # The writer publishes atomically, so an existing MP4 is complete.
        if not output.exists():
            video_module.write_access_units_to_mp4(validated_access_units(), fps=fps, output=output)
        self._video_fps[topic] = fps
        return output, fps

    def _log_time_at_video_seconds(
        self, topic: str, seconds: float, *, stamps_ns: np.ndarray
    ) -> int:
        """Log time of the message shown at an MP4 presentation time.

        The remux is constant-rate and index-preserving, so elapsed MP4 time
        differs from elapsed log time after a recording gap or irregular stamps.
        A time past the last frame keeps its distance from that frame.
        ``stamps_ns`` is the camera clock to report on, recorded or edited.
        """
        _, fps = self._video_with_fps(topic)
        frame_index = round(seconds * fps)
        last_index = len(stamps_ns) - 1
        if frame_index <= last_index:
            return int(stamps_ns[frame_index])
        return int(stamps_ns[last_index]) + round((frame_index - last_index) * 1e9 / fps)

    def _keyframe_message_indices(self, topic: str) -> frozenset[int]:
        """Message positions of the camera's keyframes.

        Read from the remuxed MP4's packet flags rather than the recording, so
        cached timestamps and a cached MP4 spare a second pass over the MCAP.
        The remux copies one access unit per message, so packet *i* is message *i*.
        """
        cached = self._keyframe_indices.get(topic)
        if cached is not None:
            return cached
        completed = subprocess.run(
            [
                str(ffprobe_path()),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=flags",
                "-of",
                "csv=p=0",
                str(self.video(topic)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"ffprobe could not read the packets of {topic!r}: {completed.stderr.strip()}"
            )
        self._keyframe_indices[topic] = frozenset(
            packet_index
            for packet_index, flags in enumerate(completed.stdout.split())
            if flags.startswith("K")
        )
        return self._keyframe_indices[topic]

    def _cleanly_decoded_indices(
        self, topic: str, decoded_trace_path: Path, *, frame_count: int
    ) -> set[int]:
        """Source-frame positions the decoder reproduced from intact references."""
        return cleanly_decoded_frame_indices(
            _decoded_frame_indices(decoded_trace_path, source_fps=self._video_fps[topic]),
            keyframe_indices=self._keyframe_message_indices(topic),
            frame_count=frame_count,
        )

    def _publish_frame_samples(
        self, topic: str, staging_dir: Path, output_dir: Path, sampling: FrameSampling
    ) -> None:
        """Discard missing or concealed samples before atomically exposing the cache."""
        source_count = len(self._recorded_log_times(topic))
        trace = staging_dir / "decoded.framecrc"
        decoded_indices = self._cleanly_decoded_indices(topic, trace, frame_count=source_count)
        sample_rate = sampling.sample_rate
        first_tick = sampling.first_tick
        for frame_path in staging_dir.glob("frame_*.jpg"):
            sample_index = int(frame_path.stem.removeprefix("frame_")) - 1
            sample_time = (first_tick + sample_index) / sample_rate
            source_index = min(
                int(float(sample_time) * self._video_fps[topic] + 1e-6),
                source_count - 1,
            )
            if source_index not in decoded_indices:
                frame_path.unlink()
        trace.unlink()
        if not any(staging_dir.glob("frame_*.jpg")):
            raise RuntimeError(
                f"ffmpeg frame extraction produced no decodable frames for {topic!r}"
            )
        try:
            staging_dir.rename(output_dir)
        except OSError:
            # Another worker may have won the race.
            if not output_dir.exists():
                raise

    @contextmanager
    def _stage_frame_samples(
        self, videos: Mapping[str, Path], fps: float | None
    ) -> Generator[dict[Path, StagedFrameSamples]]:
        """Let the camera check prepare JPEGs without depending on media success."""
        if fps is None:
            yield {}
            return
        sampling = FrameSampling(fps)
        staged: dict[Path, StagedFrameSamples] = {}
        with ExitStack() as stack:
            for video in videos.values():
                output_dir = sampling.cache_directory(video)
                if output_dir.exists():
                    continue
                try:
                    directory = stack.enter_context(_frame_staging_directory(output_dir))
                except OSError:
                    # The media stage owns extraction errors and can try again.
                    continue
                staged[video] = StagedFrameSamples(directory.absolute(), sampling)
            yield staged
            for topic, video in videos.items():
                samples = staged.get(video)
                if samples is None or not samples.decoded:
                    continue
                try:
                    self._publish_frame_samples(
                        topic, samples.directory, sampling.cache_directory(video), sampling
                    )
                except (RuntimeError, OSError, ValueError):
                    logger.debug("Could not prefetch frames for %s", topic, exc_info=True)

    def frames(
        self,
        camera: str | None = None,
        *,
        fps: float = 1.0,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[ExtractedFrame]:
        """Extract JPEG frames at a user-declared ``fps`` (the input dialect
        for frames-only VLM calls and frame-based checks).

        ``start_s``/``end_s`` are seconds from the start of the camera
        stream. Each frame's ``log_time_ns`` is the log time of the source
        message it was extracted from, exact to within one source frame
        interval even across recording gaps. Samples whose source frames could
        not be decoded are omitted, so damaged recordings may return fewer
        frames than the requested sampling ticks. So are samples of a picture
        whose reference keyframe was lost: the decoder conceals those from an
        unrelated picture.
        """
        topic = self._resolve_camera(camera)
        camera_log_times = self._recorded_log_times(topic)
        mp4 = self.video(topic)
        sampling = FrameSampling(fps, start_s, end_s)
        output_dir = sampling.cache_directory(mp4)
        if not output_dir.exists():
            with _frame_staging_directory(output_dir) as staging_dir:
                command = [
                    str(ffmpeg_path()),
                    "-hide_banner",
                    "-y",
                    "-i",
                    str(mp4),
                    *sampling.output_arguments(staging_dir),
                ]
                completed = subprocess.run(
                    command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
                )
                if completed.returncode != 0 or not any(staging_dir.glob("frame_*.jpg")):
                    stderr_tail = completed.stderr.strip().splitlines()[-5:]
                    raise RuntimeError(
                        f"ffmpeg frame extraction produced no frames for {topic!r} "
                        f"(exit {completed.returncode}): {stderr_tail}"
                    )
                self._publish_frame_samples(topic, staging_dir, output_dir, sampling)

        frame_paths = sorted(output_dir.glob("frame_*.jpg"))
        if not frame_paths:
            raise RuntimeError(f"Incomplete frame cache at {output_dir}")

        # Numbering starts at 1 and retains gaps for undecodable sample ticks.
        # Output seeking starts at the first absolute fps tick >= start_s.
        log_times_ns = video_module.source_log_times_for_sampled_frames(
            camera_log_times,
            source_fps=self._video_fps[topic],
            sample_fps=fps,
            start_s=float(sampling.first_tick / sampling.sample_rate),
            frame_count=int(frame_paths[-1].stem.removeprefix("frame_")),
        )
        return [
            ExtractedFrame(
                path=frame_path,
                log_time_ns=log_times_ns[int(frame_path.stem.removeprefix("frame_")) - 1],
            )
            for frame_path in frame_paths
        ]

    def frames_at_indices(
        self,
        camera: str | None = None,
        *,
        frame_indices: Sequence[int | np.integer[Any]],
    ) -> list[ExtractedFrame]:
        """Extract JPEGs at exact, ascending source-message frame indices.

        This accessor is intended for labeled datasets whose annotations refer
        to source frame numbers rather than a sampling rate. Indices must be
        unique and ascending so returned paths and source log times have an
        unambiguous one-to-one order. A request that names a frame the camera
        cannot decode cleanly (its reference keyframe is missing) raises
        ``RuntimeError`` naming those indices, rather than returning a concealed
        picture under the requested message's log time.
        """

        selected_frame_indices = [
            frame_index.item() if isinstance(frame_index, np.generic) else frame_index
            for frame_index in frame_indices
        ]
        if any(isinstance(frame_index, bool) for frame_index in selected_frame_indices):
            raise ValueError("frame indices must be integers, not booleans")
        if any(not isinstance(frame_index, int) for frame_index in selected_frame_indices):
            raise ValueError("frame indices must be integers")
        if selected_frame_indices != sorted(set(selected_frame_indices)):
            raise ValueError("frame indices must be unique and ascending")
        if selected_frame_indices and selected_frame_indices[0] < 0:
            raise ValueError("frame indices must be nonnegative")

        topic = self._resolve_camera(camera)
        if not selected_frame_indices:
            return []
        camera_log_times = self._recorded_log_times(topic)
        final_frame_index = selected_frame_indices[-1]
        if final_frame_index >= len(camera_log_times):
            raise IndexError(
                f"frame index {final_frame_index} is outside camera {topic!r}, "
                f"which contains {len(camera_log_times)} frames"
            )

        mp4_path = self.video(topic)
        serialized_indices = ",".join(str(frame_index) for frame_index in selected_frame_indices)
        selection_digest = hashlib.sha256(serialized_indices.encode()).hexdigest()[:16]
        output_directory = self.workdir / (
            f"frames_{mp4_path.stem}_indices_{selection_digest}_"
            f"count_{len(selected_frame_indices)}_{_FRAMES_AT_INDICES_CACHE_LAYOUT}"
        )
        expected_frame_paths = [
            output_directory / f"frame_{output_index:06d}.jpg"
            for output_index in range(len(selected_frame_indices))
        ]
        if not output_directory.exists():
            self.workdir.mkdir(parents=True, exist_ok=True)
            staging_directory = Path(
                tempfile.mkdtemp(
                    dir=self.workdir, prefix=f"{output_directory.name}.", suffix=".tmp"
                )
            )
            try:
                filter_script_path = staging_directory / "select.filter"
                selection_expression = _frame_selection_expression(
                    selected_frame_indices, fps=self._video_fps[topic]
                )
                filter_script_path.write_text(f"select={selection_expression}")
                command = [
                    str(ffmpeg_path()),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(mp4_path),
                    _ffmpeg_filter_script_flag(),
                    str(filter_script_path),
                    "-fps_mode",
                    "vfr",
                    "-frames:v",
                    str(len(selected_frame_indices)),
                    "-q:v",
                    "2",
                    "-start_number",
                    "0",
                    str(staging_directory / "frame_%06d.jpg"),
                    "-map",
                    "0:v:0",
                    *DECODED_TIMESTAMP_OUTPUT_ARGS,
                    "-to",
                    f"{(final_frame_index + 0.5) / self._video_fps[topic]:.17g}",
                    str(staging_directory / "decoded.framecrc"),
                ]
                completed_process = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                staged_frame_paths = sorted(staging_directory.glob("frame_*.jpg"))
                decoded_trace_path = staging_directory / "decoded.framecrc"
                if decoded_trace_path.exists():
                    clean_indices = self._cleanly_decoded_indices(
                        topic, decoded_trace_path, frame_count=len(camera_log_times)
                    )
                    unclean_indices = [
                        frame_index
                        for frame_index in selected_frame_indices
                        if frame_index not in clean_indices
                    ]
                    if unclean_indices:
                        raise RuntimeError(
                            f"frame indices {unclean_indices} of {topic!r} cannot be decoded "
                            "cleanly: the keyframe they depend on is missing from the "
                            "recording, so the decoder drops or conceals them"
                        )
                    decoded_trace_path.unlink()
                if completed_process.returncode != 0 or len(staged_frame_paths) != len(
                    selected_frame_indices
                ):
                    stderr_tail = completed_process.stderr.strip().splitlines()[-5:]
                    raise RuntimeError(
                        f"ffmpeg extracted {len(staged_frame_paths)} of "
                        f"{len(selected_frame_indices)} selected frames from {topic!r} "
                        f"(exit {completed_process.returncode}): {stderr_tail}"
                    )
                filter_script_path.unlink()
                try:
                    staging_directory.rename(output_directory)
                except OSError:
                    # Another worker may have won the race.
                    if not output_directory.exists():
                        raise
            finally:
                if staging_directory.exists():
                    shutil.rmtree(staging_directory, ignore_errors=True)

        if not all(path.is_file() for path in expected_frame_paths):
            raise RuntimeError(f"Incomplete frame cache at {output_directory}")

        return [
            ExtractedFrame(
                path=frame_path,
                log_time_ns=int(camera_log_times[frame_index]),
            )
            for frame_index, frame_path in zip(
                selected_frame_indices, expected_frame_paths, strict=True
            )
        ]
