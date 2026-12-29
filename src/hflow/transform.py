"""The built-in transform: one or more MCAP recordings into a canonical episode.

Run ``hflow doctor`` on a source file to inspect its video and container.

- Camera image channels (``sensor_msgs/msg/CompressedImage`` /
  ``foxglove.CompressedImage``, JPEG or PNG payloads) are transcoded to
  in-band H.264 ``foxglove.CompressedVideo`` (protobuf), with
  GOP length from the preset and the stream's measured frame rate.
- H.264 channels carrying ``foxglove.CompressedVideo`` (protobuf) or
  ``foxglove_msgs/msg/CompressedVideo`` (ROS 2 CDR) pass through after
  every message is validated against the canonical video constraints
  (``format="h264"``, one AUD-delimited access unit per message, SPS+PPS on
  keyframes, each channel starts on a keyframe). A missing AUD is prepended
  losslessly because the message already supplies the access-unit boundary;
  conforming messages remain byte-for-byte identical. Other violations fail
  loudly because the provenance stamp asserts conformance.
  Raw ``sensor_msgs/msg/Image``/``foxglove.RawImage`` is not supported in v1
  (explicit error).
- Other channels retain their payloads, message encoding and schema.
  A topic must identify one channel per source. Multiple sources may
  contribute compatible signals at disjoint times. The transform drops
  message sequence numbers and channel metadata maps.
- Topic-group chunking: camera-schema topics to the ``cameras`` group, bulk
  non-camera channels (mean payload over ``BULK_MESSAGE_BYTES`` -- point
  clouds, occupancy grids) to ``bulk``, everything else to ``state``, with
  per-topic overrides in the config that beat all of it (an override applies
  to every channel of that topic). The resolved topic-to-group map is written
  into ``provenance/v1``, because the assignment is partly data-derived and
  group names appear nowhere in the MCAP itself.
- Derived signals (``derived=``): each :class:`~hflow.resample.DerivedSeries`
  becomes a new channel in the state group by default -- message encoding ``json``, one
  message per grid point, schema ``derived/v1`` (jsonschema). Each derived
  channel's version and the resample policy version are stamped into
  ``provenance/v1``, and the derived topics+versions fold into
  ``pipeline_version`` so a changed derivation changes the content hash.
- ``ffmpeg_version`` is stamped only when video work actually happened (a
  transcode ran); otherwise the literal ``not-used`` is
  written, so camera-less episodes never trigger the pinned-ffmpeg download.
- Source metadata common to all inputs is retained, except for
  ``provenance/v1``, which the transform writes. Selected attachments
  receive the same clock offsets as the messages.
- Messages are written in global log-time order; the writer distributes them
  to per-group chunk streams.
"""

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import IO, Any, Literal

from hebbian_mcap import (
    COMPRESSED_VIDEO_SCHEMA,
    NO_SCHEMA_ID,
    ChannelId,
    CompressedVideoCodec,
    GroupedMcapWriter,
    SchemaId,
    encode_compressed_video,
)

from hflow import video as video_module
from hflow._field_guards import (
    require_int_in_range,
    require_non_negative_int,
    require_positive_float,
    require_positive_int,
)
from hflow.behavior import TRANSFORM_BEHAVIOR_VERSION
from hflow.ffmpeg import ffmpeg_version
from hflow.format import (
    BULK_MESSAGE_BYTES,
    CAMERA_SCHEMA_NAMES,
    CANONICAL_LIBRARY_IDENTIFIER,
    CANONICAL_VIDEO_SCHEMA_NAME,
    DEFAULT_BULK_GROUP,
    DEFAULT_CAMERA_GROUP,
    DEFAULT_STATE_GROUP,
    DERIVED_SCHEMA_NAME,
    EPISODE_FORMAT_VERSION,
    EPISODE_KEY_ROBOT_SOFTWARE_VERSION,
    FFMPEG_VERSION_NOT_USED,
    GOP_SECONDS,
    METADATA_RECORD_EPISODE,
    METADATA_RECORD_PROVENANCE,
    NANOSECONDS_PER_SECOND,
    PASSTHROUGH_VIDEO_SCHEMA_NAMES,
    PROVENANCE_KEY_CHUNK_TARGET_PREFIX,
    PROVENANCE_KEY_DERIVED_PREFIX,
    PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX,
    PROVENANCE_KEY_PIPELINE_VERSION,
    PROVENANCE_KEY_RESAMPLE_POLICY_VERSION,
    PROVENANCE_KEY_SCHEMA_VERSION,
    PROVENANCE_KEY_TOPIC_GROUP_PREFIX,
    READ_WINDOW_SECONDS,
    RESAMPLE_POLICY_VERSION,
    GopPreset,
    derived_chunk_size_bytes,
)
from hflow.reader import EpisodeReader, MessageBatch, TopicInfo, open_reader
from hflow.resample import DerivedSeries

# Image-carrying schemas the v1 transform can transcode to in-band H.264.
_TRANSCODABLE_IMAGE_SCHEMAS = frozenset(
    {"sensor_msgs/msg/CompressedImage", "foxglove.CompressedImage"}
)
_RAW_IMAGE_SCHEMAS = frozenset({"sensor_msgs/msg/Image", "foxglove.RawImage"})


class SourceNotConforming(ValueError):
    """The recording refuses transcoding on its contents, not the machine.

    Raised where the transform has looked at what a channel actually carries
    and found it outside what v1 supports or bridges -- an unsupported image
    format, a compressed-image channel mixing formats, a passthrough video
    channel violating the canonical convention, an unsupported raw image
    schema, a derived-topic collision. A subclass of ``ValueError`` so existing
    callers matching on that type keep working.

    This is the ONLY path into
    :attr:`~hflow.ingest_ledger.IngestFailureKind.SOURCE_UNSUPPORTED`:
    ``classify_ingest_failure`` tests ``isinstance(error, SourceNotConforming)``
    and nothing else routes there, so a bug that raises a bare ``ValueError``
    for a new refusal falls back to ``infrastructure`` (the safe default)
    rather than silently landing here. Any new content refusal must raise
    this type explicitly to be classified correctly.
    """


@dataclass(frozen=True)
class TransformConfig:
    """Configuration for :func:`write_canonical_episode`. This is the
    "step configuration" whose content hash becomes ``pipeline_version``."""

    gop_preset: GopPreset = GopPreset.VLA
    gop_seconds: float | None = None  # overrides the preset's default when set
    crf: int = 23
    # ``None`` (the default) derives a target PER GROUP from the rate that
    # group is written at and the preset's read window; an int pins one target
    # for every group. Deriving is the default because it is measured: on the
    # reference recording it fetches 3.79 chunks per sample against 9.18 at
    # the flat 800 KB it replaced, for 1.7x the bytes. It is NOT the optimum
    # there -- a flat 5.41 MB beat it -- but 5.41 MB is that recording's
    # camera rate and would mis-fit the next corpus, which is the mistake the
    # flat default already made. Pin an int when you can measure your own
    # workload; docs/BENCHMARKS.md has the full table.
    chunk_size_bytes: int | None = None
    compression: Literal["zstd", "none"] = "zstd"
    # topic -> group name, beating the defaults; topics not listed go to
    # ``cameras`` by schema, ``bulk`` by mean message size, else ``state``.
    topic_groups: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject invalid settings before they become a pipeline identity."""
        require_int_in_range(self.crf, "crf", minimum=0, maximum=51)
        if self.gop_seconds is not None:
            require_positive_float(self.gop_seconds, "gop_seconds")
        if self.chunk_size_bytes is not None:
            require_positive_int(self.chunk_size_bytes, "chunk_size_bytes")


@dataclass(frozen=True)
class EpisodeStamps:
    """The version stamps written into ``provenance/v1``."""

    schema_version: str
    pipeline_version: str
    ffmpeg_version: str
    robot_software_version: str | None


def stamps_from_provenance(metadata: dict[str, str]) -> EpisodeStamps:
    """Reconstruct :class:`EpisodeStamps` from a canonical episode's metadata.

    ``metadata`` is the merged flat dict ``Episode.metadata`` exposes (the
    ``episode/v1`` record merged with ``provenance/v1``), so an opened
    canonical Episode is enough. ``robot_software_version`` lives in the
    episode record and is optional; the provenance keys are not -- a file
    missing them was never written by the canonical transform.
    """
    try:
        return EpisodeStamps(
            schema_version=metadata[PROVENANCE_KEY_SCHEMA_VERSION],
            pipeline_version=metadata[PROVENANCE_KEY_PIPELINE_VERSION],
            ffmpeg_version=metadata["ffmpeg_version"],
            robot_software_version=metadata.get(EPISODE_KEY_ROBOT_SOFTWARE_VERSION),
        )
    except KeyError as error:
        raise ValueError(
            f"episode metadata is missing provenance key {error.args[0]!r}: this is "
            "not a canonical episode (no provenance/v1 record from the transform)"
        ) from error


def compute_pipeline_version(
    config: TransformConfig,
    derived_versions: Mapping[str, str] | None = None,
) -> str:
    """Content hash of the transform configuration (12 hex chars).

    ``derived_versions`` (derived topic -> derived-channel version) folds the
    derived signals into the hash: a passed-in mapping rather than App state,
    so the transform stays a library function.

    The engine's contribution is :data:`hflow.behavior.TRANSFORM_BEHAVIOR_VERSION`,
    NOT the release number: this hash is stamped into ``provenance/v1``, which
    lives inside the bytes ``content_episode_id`` hashes, so folding in
    ``hflow.__version__`` gave every release a new ``pipeline_version`` AND a
    new ``episode_id`` for byte-identical inputs -- breaking dedupe and making
    ``hflow stale`` list the whole corpus after a change that processed
    nothing differently.
    """
    payload = json.dumps(
        {
            "format": EPISODE_FORMAT_VERSION,
            "transform_behavior": TRANSFORM_BEHAVIOR_VERSION,
            "gop_preset": str(config.gop_preset),
            "gop_seconds": config.gop_seconds,
            "crf": config.crf,
            "chunk_size_bytes": config.chunk_size_bytes,
            "compression": config.compression,
            "topic_groups": dict(sorted(config.topic_groups.items())),
            "derived": dict(sorted(derived_versions.items())) if derived_versions else {},
            # Only when the episode HAS derived channels: the policy decides
            # their samples, so a bump must make them stale -- but folding it
            # unconditionally would re-version corpora that never resampled
            # anything. The pipeline author owns each derived-channel version;
            # this HFlow-owned policy therefore needs its own identity here.
            **({"resample_policy": RESAMPLE_POLICY_VERSION} if derived_versions else {}),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _input_codec_for_image_format(image_format: str, topic: str) -> Literal["mjpeg", "png"]:
    """Map a CompressedImage ``format`` field to an ffmpeg input codec.

    ROS ``compressed_image_transport`` writes strings like
    ``"bgr8; jpeg compressed bgr8"``, so match by substring.
    """
    lowered = image_format.lower()
    if "png" in lowered:
        return "png"
    if "jpeg" in lowered or "jpg" in lowered:
        return "mjpeg"
    raise SourceNotConforming(
        f"camera topic {topic!r} carries unsupported compressed-image format "
        f"{image_format!r}; v1 transcodes jpeg and png"
    )


# The group targets require a full pass over the final payload sizes. Keep
# small episodes in memory and spill only the excess beside the destination.
_PAYLOAD_MEMORY_LIMIT_BYTES = 96 * 1024 * 1024
_TRANSFORM_BATCH_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _PayloadRange:
    offset: int
    size: int

    def __len__(self) -> int:
        return self.size


class _PayloadStore:
    def __init__(self, directory: Path, stack: ExitStack) -> None:
        self.directory = directory
        self._stack = stack
        self._remaining = _PAYLOAD_MEMORY_LIMIT_BYTES
        self._file: IO[bytes] | None = None
        self._staged_size = 0
        self._flushed_size = 0

    def store(self, payload: bytes) -> bytes | _PayloadRange:
        # Reserve space for small telemetry to avoid a disk read per sample.
        reserve = _PAYLOAD_MEMORY_LIMIT_BYTES // 3 if len(payload) > 1024 else 0
        if len(payload) + reserve <= self._remaining:
            self._remaining -= len(payload)
            return payload
        if self._file is None:
            self._file = self._stack.enter_context(
                tempfile.TemporaryFile(  # noqa: SIM115 -- owned by ExitStack
                    mode="w+b", dir=self.directory, buffering=1024 * 1024
                )
            )
        offset = self._staged_size
        self._staged_size += self._file.write(payload)
        return _PayloadRange(offset, len(payload))

    def read(self, payload: bytes | _PayloadRange) -> bytes:
        if isinstance(payload, bytes):
            return payload
        assert self._file is not None
        # Transcoding can append new payloads while reading staged images.
        # Only flush when a positional read reaches the newly buffered bytes.
        if payload.offset + payload.size > self._flushed_size:
            self._file.flush()
            self._flushed_size = self._staged_size
        descriptor = self._file.fileno()
        data = os.pread(descriptor, payload.size, payload.offset)
        # A single kernel read may be shorter than a large MCAP message.
        while len(data) < payload.size:
            more = os.pread(descriptor, payload.size - len(data), payload.offset + len(data))
            if not more:
                raise OSError("incomplete read of staged MCAP payload")
            data += more
        return data


@dataclass(slots=True)
class _StagedMessage:
    log_time: int
    publish_time: int
    topic: str
    data: bytes | _PayloadRange


@dataclass(slots=True)
class _TopicStatistics:
    first_time_ns: int
    last_time_ns: int
    payload_bytes: int
    message_count: int


def _topic_statistics(outgoing: Sequence[_StagedMessage]) -> dict[str, _TopicStatistics]:
    """Measure the payloads once, after transcoding and window selection."""
    statistics: dict[str, _TopicStatistics] = {}
    for message in outgoing:
        topic = statistics.get(message.topic)
        if topic is None:
            statistics[message.topic] = _TopicStatistics(
                message.log_time, message.log_time, len(message.data), 1
            )
            continue
        topic.payload_bytes += len(message.data)
        topic.message_count += 1
        # Aligned recordings can contribute disjoint runs in either order.
        if message.log_time < topic.first_time_ns:
            topic.first_time_ns = message.log_time
        if message.log_time > topic.last_time_ns:
            topic.last_time_ns = message.log_time
    return statistics


def _group_for_topic(
    info: TopicInfo, statistics: _TopicStatistics | None, overrides: Mapping[str, str]
) -> str:
    override = overrides.get(info.topic)
    if override is not None:
        return override
    if info.schema_name in CAMERA_SCHEMA_NAMES:
        return DEFAULT_CAMERA_GROUP
    # Keep point clouds and other large payloads out of small telemetry reads.
    if statistics and statistics.payload_bytes / statistics.message_count > BULK_MESSAGE_BYTES:
        return DEFAULT_BULK_GROUP
    return DEFAULT_STATE_GROUP


def _derived_group_chunk_sizes(
    statistics: Mapping[str, _TopicStatistics],
    topic_groups: Mapping[str, str],
    read_window_seconds: float,
) -> dict[str, int]:
    """Size each group for a read window at its combined payload rate."""
    groups: dict[str, list[_TopicStatistics]] = {}
    for topic, measurements in statistics.items():
        groups.setdefault(topic_groups[topic], []).append(measurements)

    targets: dict[str, int] = {}
    for group_name, members in groups.items():
        first_time_ns = min(member.first_time_ns for member in members)
        last_time_ns = max(member.last_time_ns for member in members)
        span_ns = last_time_ns - first_time_ns
        payload_bytes = sum(member.payload_bytes for member in members)
        bytes_per_second = payload_bytes / (span_ns / 1e9) if span_ns else 0.0
        targets[group_name] = derived_chunk_size_bytes(bytes_per_second, read_window_seconds)
    return targets


def _resolve_decoder(topic: str, info: TopicInfo) -> Callable[[bytes], Any]:
    """A decoder for one topic's payloads, or a loud error naming the topic."""
    # Imported here: decoder support packages are only needed on this path.
    from mcap.records import Schema
    from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
    from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory

    schema = Schema(
        id=1, name=info.schema_name, encoding=info.schema_encoding, data=info.schema_data
    )
    for factory in (Ros2DecoderFactory(), ProtobufDecoderFactory()):
        decoder = factory.decoder_for(info.message_encoding, schema)
        if decoder is not None:
            return decoder
    raise ValueError(
        f"camera topic {topic!r} has message encoding {info.message_encoding!r} "
        "that no available decoder handles"
    )


def _resolve_passthrough_video_codec(topic: str, info: TopicInfo) -> CompressedVideoCodec:
    """The codec for one pass-through video channel, or a loud error naming the topic."""
    try:
        return CompressedVideoCodec(
            info.message_encoding, info.schema_encoding, info.schema_name, info.schema_data
        )
    except ValueError as error:
        raise ValueError(
            f"camera topic {topic!r} has message encoding {info.message_encoding!r} "
            f"that no available decoder handles ({error})"
        ) from error


def _canonical_picture(
    topic: str, codec: CompressedVideoCodec, message: bytes, *, is_first_message: bool
) -> video_module.VideoPicture:
    """Apply the canonical GOP and parameter-set rules to a single picture."""
    try:
        picture = video_module.inspect_video_picture(codec, message)
    except ValueError as error:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} violates the canonical convention: {error}"
        ) from error
    if picture.is_keyframe and not picture.has_parameter_sets:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} has a keyframe without SPS/PPS; "
            "the canonical convention requires parameter sets on every keyframe"
        )
    if is_first_message and not picture.is_keyframe:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} starts mid-GOP: its first message "
            "is not a keyframe, so the stream is not decodable from the start"
        )
    if picture.reorder_depth:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} carries B-frames (reorder depth "
            f"{picture.reorder_depth}); the canonical convention requires "
            "bframes=0 because a stream-copy MP4 remux can drop the reorder tail"
        )
    return picture


def _observed_keyframe_interval_seconds(keyframe_log_times: list[int]) -> float | None:
    """Median interval between consecutive keyframes, in seconds.

    ``None`` when fewer than two keyframes were seen, because one keyframe
    states no interval at all and inventing one would put a number in
    provenance that nothing measured. The median rather than the mean so a
    single long gap (a dropped segment, a scene cut the recorder honoured)
    does not move the stamp away from the cadence the channel actually runs
    at; how far the stream strays from it is a doctor finding, not something
    this scalar can carry.
    """
    if len(keyframe_log_times) < 2:
        return None
    intervals = [later - earlier for earlier, later in pairwise(keyframe_log_times)]
    if any(interval <= 0 for interval in intervals):
        return None
    return median(intervals) / NANOSECONDS_PER_SECOND


def _transcode_camera(
    info: TopicInfo,
    frames: list[_StagedMessage],
    *,
    offset_ns: int,
    gop_seconds: float,
    crf: int,
    payload_store: _PayloadStore,
) -> Iterator[_StagedMessage]:
    """Decode after source validation and feed one camera at a time to FFmpeg."""
    topic = info.topic
    decoder = _resolve_decoder(topic, info)
    formats: set[str] = set()
    frame_ids: list[str] = []
    with tempfile.TemporaryFile(dir=payload_store.directory) as images:
        for frame in frames:
            decoded = decoder(payload_store.read(frame.data))
            formats.add(str(decoded.format))
            # ROS nests the frame ID in the header. Foxglove stores it directly.
            header = getattr(decoded, "header", None)
            frame_id = header.frame_id if header is not None else getattr(decoded, "frame_id", "")
            frame_ids.append(str(frame_id) or topic.strip("/"))
            images.write(bytes(decoded.data))
        if len(formats) != 1:
            raise SourceNotConforming(
                f"camera topic {topic!r} mixes image formats {sorted(formats)}"
            )
        input_codec = _input_codec_for_image_format(formats.pop(), topic)
        fps = (
            video_module.estimate_fps_from_log_times(
                [frame.log_time for frame in frames], topic=topic
            )
            if len(frames) >= 2
            else 1.0
        )
        access_units = video_module.encode_images_to_h264(
            video_module.ImageSequenceFile(images, len(frames)),
            fps=fps,
            gop_frames=max(1, round(gop_seconds * fps)),
            crf=crf,
            input_codec=input_codec,
        )

    for frame, frame_id, unit in zip(frames, frame_ids, access_units, strict=True):
        # Only container times move. Preserve the original source clock in the video.
        payload = encode_compressed_video(frame.log_time - offset_ns, frame_id, unit.data, "h264")
        yield replace(frame, data=payload_store.store(payload))


def _video_decode_start(
    reader: EpisodeReader, info: TopicInfo, start_ns: int, end_ns: int | None, floor_ns: int
) -> int:
    """Look back only for a selected interframe, stopping at the encoder restart."""
    if start_ns <= floor_ns:
        return start_ns
    first = next(reader.iter_batches([info.topic], start_ns, end_ns, batch_max_messages=1), None)
    if first is None:
        return start_ns
    codec = _resolve_passthrough_video_codec(info.topic, info)

    def keyframe(payload: bytes) -> bool:
        return _canonical_picture(info.topic, codec, payload, is_first_message=False).is_keyframe

    if keyframe(first.data[0]):
        return start_ns
    # Search disjoint ranges through the existing indexed batch reader.
    upper = start_ns
    span = NANOSECONDS_PER_SECOND
    while upper > floor_ns:
        lower = max(floor_ns, upper - span)
        latest = None
        for batch in reader.iter_batches([info.topic], lower, upper):
            for position in reversed(range(len(batch))):
                if keyframe(batch.data[position]):
                    latest = int(batch.log_times[position])
                    break
        if latest is not None:
            return latest
        upper = lower
        span *= 2
    raise SourceNotConforming(f"no keyframe in the selected camera segment on {info.topic!r}")


def _select_channels(
    reader: EpisodeReader,
    start_ns: int | None,
    end_ns: int | None,
    topics: Sequence[str] | Mapping[str, str] | None,
    camera_restarts: Mapping[str, Sequence[int]],
) -> tuple[dict[int, TopicInfo], Iterator[MessageBatch]]:
    """Plan channel names and disjoint encoder intervals before canonicalization."""
    sources = reader.channels()
    if topics is None and start_ns is None and end_ns is None and not camera_restarts:
        return sources, reader.iter_batches(batch_max_bytes=_TRANSFORM_BATCH_BYTES)
    if isinstance(topics, str) or (topics is not None and not topics):
        raise ValueError("topics must be a nonempty sequence or mapping of topic names")
    names = {info.topic for info in sources.values()}
    requested = names if topics is None else set(topics)
    if requested - names:
        raise ValueError(f"unknown topics: {sorted(requested - names)}")
    if set(camera_restarts) - requested:
        raise ValueError("camera_restarts must reference selected topics")
    aliases = topics if isinstance(topics, Mapping) else {}
    infos: dict[int, TopicInfo] = {}
    ordinary: list[int] = []
    windows: list[tuple[int, TopicInfo, int, int | None]] = []
    next_id = max(sources, default=0) + 1
    for channel_id, info in sources.items():
        if info.topic not in requested:
            continue
        name = aliases.get(info.topic, info.topic)
        if not isinstance(name, str) or not name:
            raise ValueError("output topics must be nonempty strings")
        restarts = camera_restarts.get(info.topic, ())
        if info.topic in camera_restarts and info.schema_name not in CAMERA_SCHEMA_NAMES:
            raise ValueError(f"expected a camera topic for restarts on {info.topic!r}")
        boundaries = [0]
        for timestamp in restarts:
            require_positive_int(timestamp, "camera restart")
            if timestamp <= boundaries[-1]:
                raise ValueError("camera restarts must be strictly increasing")
            boundaries.append(timestamp)
        if not restarts and not (start_ns and info.schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES):
            infos[channel_id] = replace(info, topic=name)
            ordinary.append(channel_id)
            continue
        for number, floor in enumerate(boundaries):
            stop = end_ns
            if number < len(restarts):
                stop = min(stop, restarts[number]) if stop is not None else restarts[number]
            if stop is not None and max(start_ns or 0, floor) >= stop:
                continue
            output_topic = f"{name}/segments/{number:04d}" if restarts else name
            infos[next_id] = replace(info, topic=output_topic, channel_id=next_id)
            windows.append((next_id, info, floor, stop))
            next_id += 1

    def batches() -> Iterator[MessageBatch]:
        if ordinary:
            yield from reader.iter_batches(
                start_ns=start_ns,
                end_ns=end_ns,
                channel_ids=ordinary,
                batch_max_bytes=_TRANSFORM_BATCH_BYTES,
            )
        for destination, source, floor, stop in windows:
            begin = max(start_ns or 0, floor)
            if source.schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES:
                begin = _video_decode_start(reader, source, begin, stop, floor)
            for batch in reader.iter_batches(
                [source.topic], begin, stop, batch_max_bytes=_TRANSFORM_BATCH_BYTES
            ):
                yield replace(batch, channel_id=destination, topic=infos[destination].topic)

    return infos, batches()


@dataclass(frozen=True)
class McapSource:
    """One input, with source-local topics and restart times. Add offset_ns to align clocks."""

    path: Path | str
    offset_ns: int = 0
    topics: Sequence[str] | Mapping[str, str] | None = None
    camera_restarts: Mapping[str, Sequence[int]] | None = None
    source_uri: str | None = None

    def __post_init__(self) -> None:
        require_int_in_range(self.offset_ns, "offset_ns", minimum=-(2**63 - 1), maximum=2**63 - 1)


@dataclass(frozen=True)
class EpisodeSelection:
    """One output file and an optional half-open window in aligned log time."""

    output: Path | str
    start_ns: int | None = None
    end_ns: int | None = None
    derived: Sequence[tuple[str, DerivedSeries, str]] | None = None

    def __post_init__(self) -> None:
        if self.start_ns is not None:
            require_non_negative_int(self.start_ns, "start_ns")
        if self.end_ns is not None and require_positive_int(self.end_ns, "end_ns") <= (
            self.start_ns or 0
        ):
            raise ValueError("end_ns must be greater than start_ns")
        derived_topics = [topic for topic, _, _ in self.derived or ()]
        if len(set(derived_topics)) != len(derived_topics):
            raise ValueError(f"derived topics must be unique, got {derived_topics}")


@dataclass(frozen=True)
class _Recording:
    source: McapSource
    reader: EpisodeReader
    metadata: dict[str, dict[str, str]]


@dataclass
class _Input:
    source: McapSource
    reader: EpisodeReader
    channels: dict[int, TopicInfo]
    batches: Iterator[MessageBatch]
    metadata: dict[str, dict[str, str]]


def _aligned(timestamp: int, offset: int) -> int:
    value = int(timestamp) + offset
    if not 0 <= value < 2**63:
        raise SourceNotConforming("aligned timestamp outside supported nanosecond range")
    return value


def _check_unique_topics(infos: Mapping[int, TopicInfo]) -> None:
    # One channel per topic. MCAP allows several, but topic-keyed reads
    # (and the default checks) cannot represent them; publishing both used
    # to surface later as an infrastructure error (#597).
    channel_ids_by_topic: dict[str, list[int]] = {}
    for channel_id, info in infos.items():
        channel_ids_by_topic.setdefault(info.topic, []).append(channel_id)
    duplicated_topics = {
        topic: sorted(channel_ids)
        for topic, channel_ids in channel_ids_by_topic.items()
        if len(channel_ids) > 1
    }
    if duplicated_topics:
        described = ", ".join(
            f"{topic!r} (channel ids {channel_ids})"
            for topic, channel_ids in sorted(duplicated_topics.items())
        )
        raise SourceNotConforming(
            f"source has multiple channels for topic {described}; "
            "topic-keyed reads cannot represent them"
        )


def _combine_inputs(
    inputs: list[_Input],
) -> tuple[dict[int, TopicInfo], Iterator[MessageBatch], dict[int, int]]:
    """Coalesce compatible, disjoint signal runs. Each camera encoder stays independent."""
    groups: dict[str, list[tuple[int, TopicInfo]]] = {}
    for index, item in enumerate(inputs):
        _check_unique_topics(item.channels)
        for info in item.channels.values():
            groups.setdefault(info.topic, []).append((index, info))

    destinations: dict[tuple[int, int], int] = {}
    image_channel_offsets: dict[int, int] = {}
    channels: dict[int, TopicInfo] = {}
    for topic, members in groups.items():
        first = members[0][1]
        shared_id = len(channels)
        split = len(members) > 1 and first.schema_name in CAMERA_SCHEMA_NAMES
        for index, info in members:
            if (
                replace(info, channel_id=first.channel_id, message_count=first.message_count)
                != first
            ):
                raise SourceNotConforming(
                    f"incompatible schemas for shared topic {topic!r}, rename one source"
                )
            identifier = len(channels) if split else shared_id
            name = f"{topic}/sources/{index:04d}" if split else topic
            channels[identifier] = replace(info, channel_id=identifier, topic=name)
            destinations[index, info.channel_id] = identifier
            if info.schema_name in _TRANSCODABLE_IMAGE_SCHEMAS:
                image_channel_offsets[identifier] = inputs[index].source.offset_ns

    # Segment suffixes can collide with a literal source topic.
    _check_unique_topics(channels)

    def batches() -> Iterator[MessageBatch]:
        intervals: dict[str, list[tuple[int, int]]] = {}
        for index, item in enumerate(inputs):
            bounds: dict[str, tuple[int, int]] = {}
            offset = item.source.offset_ns
            for batch in item.batches:
                identifier = destinations[index, batch.channel_id]
                output_topic = channels[identifier].topic
                first_time = _aligned(batch.log_times[0], offset)
                last_time = _aligned(batch.log_times[-1], offset)
                bounds[output_topic] = (
                    bounds.get(output_topic, (first_time, last_time))[0],
                    last_time,
                )
                if offset:
                    _aligned(batch.publish_times.min(), offset)
                    _aligned(batch.publish_times.max(), offset)
                yield replace(
                    batch,
                    channel_id=identifier,
                    topic=channels[identifier].topic,
                    log_times=batch.log_times + offset if offset else batch.log_times,
                    publish_times=batch.publish_times + offset if offset else batch.publish_times,
                )
            for topic, interval in bounds.items():
                intervals.setdefault(topic, []).append(interval)
        for topic, runs in intervals.items():
            for previous, following in pairwise(sorted(runs)):
                if following[0] <= previous[1]:
                    raise SourceNotConforming(
                        f"overlapping sources for topic {topic!r}, rename one source"
                    )

    return channels, batches(), image_channel_offsets


def _source_description(item: _Input) -> dict[str, object]:
    source = item.source
    return {
        "uri": source.source_uri,
        "offset_ns": source.offset_ns,
        "topics": dict(source.topics)
        if isinstance(source.topics, Mapping)
        else sorted(source.topics)
        if source.topics is not None
        else None,
        "camera_restarts_ns": {
            name: list(times) for name, times in (source.camera_restarts or {}).items()
        },
        "metadata": item.metadata,
    }


def _open_recording(
    stack: ExitStack,
    source: McapSource,
    transform_config: TransformConfig,
    gop_seconds: float,
) -> _Recording:
    reader = open_reader(source.path, validate_crcs=True)
    stack.callback(reader.close)
    metadata: dict[str, dict[str, str]] = {}
    for record in reader.iter_metadata():
        if record.name in metadata:
            raise SourceNotConforming(
                f"duplicate metadata record {record.name!r} in source; "
                "canonical episodes require unique metadata record names"
            )
        metadata[record.name] = dict(record.metadata)

    # First-party direct-H.264 imports commit quality/GOP at import time.
    # Never silently accept incompatible transform requests or introduce
    # another lossy generation. Ordinary recorded H.264 remains pass-through.
    import_settings = metadata.get("video_import/v1", {})
    if import_settings.get("landing_format") == "h264":
        try:
            settings_match = (
                int(import_settings["crf"]) == transform_config.crf
                and float(import_settings["gop_seconds"]) == gop_seconds
            )
        except (KeyError, ValueError):
            settings_match = False
        if not settings_match:
            raise SourceNotConforming(
                "imported H.264 encoding settings do not match TransformConfig; "
                "re-import the source video with the requested transform_config"
            )

    return _Recording(source, reader, metadata)


def _select_input(recording: _Recording, selection: EpisodeSelection) -> _Input:
    source, reader, metadata = recording.source, recording.reader, recording.metadata
    start_ns, end_ns = selection.start_ns, selection.end_ns
    local_start = max(0, start_ns - source.offset_ns) if start_ns is not None else None
    local_end = end_ns - source.offset_ns if end_ns is not None else None
    if local_end is not None and local_end <= 0:
        return _Input(source, reader, {}, iter(()), metadata)
    channels, batches = _select_channels(
        reader, local_start, local_end, source.topics, source.camera_restarts or {}
    )
    return _Input(source, reader, channels, batches, metadata)


def write_canonical_episode(
    source: Path | str | None = None,
    output: Path | str | None = None,
    config: TransformConfig | None = None,
    *,
    source_uri: str | None = None,
    sources: Sequence[McapSource] | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    topics: Sequence[str] | Mapping[str, str] | None = None,
    camera_restarts: Mapping[str, Sequence[int]] | None = None,
    derived: Sequence[tuple[str, DerivedSeries, str]] | None = None,
) -> EpisodeStamps:
    """Transform one or more supported MCAP recordings into a canonical episode at
    ``output`` and return the stamps written into its provenance record.

    Pass sources=[McapSource(...), ...] instead of source for aligned files.
    Offsets shift MCAP log and publish times while payloads retain device clocks.
    Select MCAP log times in [start_ns, end_ns) and optionally list topics
    or map source names to output names. For cameras that restart, supply
    each subsequent first frame time by source topic. H.264 may include
    earlier decoder frames from the same segment. Metadata is file-wide.

    ``derived`` entries are ``(topic, series, version)``: each series is
    written as a new JSON channel on ``topic`` (see the module docstring).
    """
    if output is None or (source is None) == (sources is None):
        raise ValueError("provide output and exactly one of source or sources")
    if source is not None:
        selected = [McapSource(source, topics=topics, camera_restarts=camera_restarts)]
    else:
        if (
            not sources
            or topics is not None
            or camera_restarts is not None
            or (source_uri is not None and len(sources) != 1)
        ):
            raise ValueError("supply nonempty sources with per-source topics and camera_restarts")
        selected = list(sources)
    selection = EpisodeSelection(output, start_ns, end_ns, derived)
    return write_canonical_episodes(selected, [selection], config, source_uri=source_uri)[0]


def write_canonical_episodes(
    sources: Sequence[McapSource],
    selections: Sequence[EpisodeSelection],
    config: TransformConfig | None = None,
    *,
    source_uri: str | None = None,
) -> list[EpisodeStamps]:
    """Write selections in order, reusing the indexed readers across windows.

    Validate output paths before writing. Stop on the first error, retaining
    files already completed. Each selection has its own decoder and writer.
    """
    if not sources:
        raise ValueError("provide at least one source")
    if len(sources) == 1 and sources[0].source_uri is not None:
        if source_uri is not None and source_uri != sources[0].source_uri:
            raise ValueError("conflicting source_uri values")
        source_uri = sources[0].source_uri
    if source_uri is not None and len(sources) != 1:
        raise ValueError("source_uri requires exactly one source")
    if not selections:
        return []
    destinations: set[Path] = set()
    existing_outputs: set[tuple[int, int]] = set()
    paths = {Path(source.path).resolve() for source in sources}
    for selection in selections:
        destination = Path(selection.output).resolve()
        if destination in destinations:
            raise ValueError(f"duplicate episode output {destination}")
        if destination in paths or (
            destination.exists() and any(destination.samefile(path) for path in paths)
        ):
            raise ValueError("output would overwrite an input")
        if destination.exists():
            stat = destination.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in existing_outputs:
                raise ValueError(f"duplicate episode output {destination}")
            existing_outputs.add(identity)
        destinations.add(destination)

    transform_config = config if config is not None else TransformConfig()
    gop_seconds = (
        transform_config.gop_seconds
        if transform_config.gop_seconds is not None
        else GOP_SECONDS[transform_config.gop_preset]
    )
    with ExitStack() as stack:
        recordings = [
            _open_recording(stack, source, transform_config, gop_seconds) for source in sources
        ]
        stamps: list[EpisodeStamps] = []
        for selection in selections:
            with ExitStack() as selection_stack:
                payloads = _PayloadStore(Path(selection.output).parent, selection_stack)
                stamps.append(
                    _write_selection(
                        recordings, selection, transform_config, gop_seconds, source_uri, payloads
                    )
                )
        return stamps


def _write_selection(
    recordings: list[_Recording],
    selection: EpisodeSelection,
    transform_config: TransformConfig,
    gop_seconds: float,
    source_uri: str | None,
    payload_store: _PayloadStore,
) -> EpisodeStamps:
    inputs = [_select_input(recording, selection) for recording in recordings]
    single = inputs[0].source if len(inputs) == 1 and inputs[0].source.offset_ns == 0 else None
    start_ns, end_ns = selection.start_ns, selection.end_ns
    output_path = Path(selection.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    derived_channels = list(selection.derived or ())
    derived_topics = [topic for topic, _, _ in derived_channels]
    pipeline_version = compute_pipeline_version(
        transform_config,
        {derived_topic: version for derived_topic, _series, version in derived_channels},
    )
    infos, batches, image_channel_offsets = _combine_inputs(inputs)
    for info in infos.values():
        if info.schema_name in _RAW_IMAGE_SCHEMAS:
            raise SourceNotConforming(
                f"raw image channel {info.topic!r} ({info.schema_name}) is not supported "
                "in v1; record compressed images upstream"
            )
    source_topic_names = {info.topic for info in infos.values()}
    for derived_topic in derived_topics:
        if derived_topic in source_topic_names:
            # A second channel on the topic would be MCAP-legal but make
            # topic-keyed reads ambiguous forever; refuse loudly instead.
            raise SourceNotConforming(
                f"derived channel topic {derived_topic!r} collides with a source "
                "channel topic; pick a topic not present in the source"
            )

    outgoing: list[_StagedMessage] = []
    camera_frames: dict[int, list[_StagedMessage]] = {}
    passthrough_video_codecs: dict[int, CompressedVideoCodec] = {}
    # Measure cadence from the accepted pictures. The encoder's GOP setting
    # has no effect on a camera that already supplied H.264.
    passthrough_keyframe_log_times: dict[int, list[int]] = {}
    for batch in batches:
        channel_id = batch.channel_id
        info = infos[channel_id]
        codec = passthrough_video_codecs.get(channel_id)
        if codec is None and info.schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES:
            codec = _resolve_passthrough_video_codec(batch.topic, info)
            passthrough_video_codecs[channel_id] = codec

        destination = (
            camera_frames.setdefault(channel_id, [])
            if channel_id in image_channel_offsets
            else outgoing
        )
        # Convert each bounded timestamp column once. Stage repaired pictures
        # immediately so the batch never holds a second set of video payloads.
        for log_time, publish_time, payload in zip(
            batch.log_times.tolist(), batch.publish_times.tolist(), batch.data, strict=True
        ):
            if codec is not None:
                picture = _canonical_picture(
                    batch.topic,
                    codec,
                    payload,
                    is_first_message=channel_id not in passthrough_keyframe_log_times,
                )
                if picture.is_keyframe:
                    passthrough_keyframe_log_times.setdefault(channel_id, []).append(log_time)
                if picture.repaired_message is not None:
                    payload = picture.repaired_message
            destination.append(
                _StagedMessage(log_time, publish_time, batch.topic, payload_store.store(payload))
            )

    if single is None or start_ns is not None or end_ns is not None or single.camera_restarts:
        active_topics = {message.topic for message in outgoing}
        infos = {
            channel_id: info
            for channel_id, info in infos.items()
            if info.topic in active_topics or channel_id in camera_frames
        }
        if not infos:
            raise SourceNotConforming("no source messages in the selected interval")

    # Fully consume the source before image decoding so CRC failures and
    # invalid source overlaps take precedence over camera content errors.
    video_transcode_ran = bool(camera_frames)
    for channel_id in sorted(camera_frames):
        outgoing.extend(
            _transcode_camera(
                infos[channel_id],
                camera_frames.pop(channel_id),
                offset_ns=image_channel_offsets[channel_id],
                gop_seconds=gop_seconds,
                crf=transform_config.crf,
                payload_store=payload_store,
            )
        )

    for derived_topic, series, _version in derived_channels:
        column_values = {
            column_name: column_array.tolist()  # native Python scalars: json-encodable
            for column_name, column_array in series.values.items()
        }
        for point_index, timestamp_ns in enumerate(series.timestamps_ns.tolist()):
            if (start_ns is not None and timestamp_ns < start_ns) or (
                end_ns is not None and timestamp_ns >= end_ns
            ):
                continue
            payload_object = {
                column_name: values[point_index] for column_name, values in column_values.items()
            }
            outgoing.append(
                _StagedMessage(
                    log_time=timestamp_ns,
                    publish_time=timestamp_ns,
                    topic=derived_topic,
                    data=payload_store.store(json.dumps(payload_object, sort_keys=True).encode()),
                )
            )

    statistics = _topic_statistics(outgoing)
    resolved_topic_groups = {
        info.topic: _group_for_topic(
            info, statistics.get(info.topic), transform_config.topic_groups
        )
        for info in infos.values()
    }
    for derived_topic in derived_topics:
        resolved_topic_groups[derived_topic] = transform_config.topic_groups.get(
            derived_topic, DEFAULT_STATE_GROUP
        )

    source_metadata = inputs[0].metadata
    if single is None:
        source_metadata = {
            name: values
            for name, values in source_metadata.items()
            if all(item.metadata.get(name) == values for item in inputs)
        }
    episode_record_present = METADATA_RECORD_EPISODE in source_metadata
    episode_record = dict(source_metadata.get(METADATA_RECORD_EPISODE, {}))
    robot_software_version = episode_record.get(EPISODE_KEY_ROBOT_SOFTWARE_VERSION)
    stamps = EpisodeStamps(
        schema_version=EPISODE_FORMAT_VERSION,
        pipeline_version=pipeline_version,
        # Resolving ffmpeg for a file it never touched would both lie in
        # the provenance and force the pinned download on camera-less
        # episodes -- stamp the honest "not-used" literal instead.
        ffmpeg_version=ffmpeg_version() if video_transcode_ran else FFMPEG_VERSION_NOT_USED,
        robot_software_version=robot_software_version,
    )

    resolved_chunk_sizes: dict[str, int] = {}
    if transform_config.chunk_size_bytes is None:
        resolved_chunk_sizes = _derived_group_chunk_sizes(
            statistics,
            resolved_topic_groups,
            READ_WINDOW_SECONDS[transform_config.gop_preset],
        )
    with GroupedMcapWriter(
        output_path,
        chunk_size=(
            resolved_chunk_sizes
            if transform_config.chunk_size_bytes is None
            else transform_config.chunk_size_bytes
        ),
        compression=transform_config.compression,
        library=CANONICAL_LIBRARY_IDENTIFIER,
    ) as writer:
        video_schema_id: SchemaId | None = None
        # Registration order determines channel IDs and therefore the output bytes.
        output_channel_ids: dict[str, ChannelId] = {}
        for source_channel_id in sorted(infos, key=lambda cid: (infos[cid].topic, cid)):
            info = infos[source_channel_id]
            if source_channel_id in image_channel_offsets:
                if video_schema_id is None:
                    video_schema_id = writer.register_schema(
                        name=CANONICAL_VIDEO_SCHEMA_NAME,
                        encoding="protobuf",
                        data=COMPRESSED_VIDEO_SCHEMA,
                    )
                output_channel_ids[info.topic] = writer.register_channel(
                    info.topic,
                    message_encoding="protobuf",
                    schema_id=video_schema_id,
                    group=resolved_topic_groups[info.topic],
                )
            else:
                if info.has_schema:
                    schema_id = writer.register_schema(
                        name=info.schema_name,
                        encoding=info.schema_encoding,
                        data=info.schema_data,
                    )
                else:
                    # Preserve the source's "no schema" sentinel instead of
                    # fabricating an empty Schema record.
                    schema_id = NO_SCHEMA_ID
                output_channel_ids[info.topic] = writer.register_channel(
                    info.topic,
                    message_encoding=info.message_encoding,
                    schema_id=schema_id,
                    group=resolved_topic_groups[info.topic],
                )

        derived_schema_id: SchemaId | None = None
        for derived_topic, _series, _version in sorted(
            derived_channels, key=lambda entry: entry[0]
        ):
            if derived_schema_id is None:
                # One shared minimal object schema: the record name stays
                # neutral and format-versioned (never the project name).
                derived_schema_id = writer.register_schema(
                    name=DERIVED_SCHEMA_NAME,
                    encoding="jsonschema",
                    data=json.dumps({"type": "object"}).encode(),
                )
            output_channel_ids[derived_topic] = writer.register_channel(
                derived_topic,
                message_encoding="json",
                schema_id=derived_schema_id,
                group=resolved_topic_groups[derived_topic],
            )

        # write_merged collects the entire iterable. Sort only headers with
        # the same stable tie-break and hand the writer one payload at a time.
        outgoing.sort(key=lambda message: (message.log_time, message.topic))
        for message in outgoing:
            writer.write_message(
                output_channel_ids[message.topic],
                message.log_time,
                payload_store.read(message.data),
                message.publish_time,
            )

        for record_name, record_data in source_metadata.items():
            if record_name in (METADATA_RECORD_EPISODE, METADATA_RECORD_PROVENANCE):
                continue
            writer.add_metadata(record_name, record_data)
        # Present-but-empty records copy through too: presence is source
        # information, distinct from content.
        if episode_record_present or episode_record:
            writer.add_metadata(METADATA_RECORD_EPISODE, episode_record)
        provenance: dict[str, str] = {
            PROVENANCE_KEY_SCHEMA_VERSION: stamps.schema_version,
            PROVENANCE_KEY_PIPELINE_VERSION: stamps.pipeline_version,
            "ffmpeg_version": stamps.ffmpeg_version,
            "gop_preset": str(transform_config.gop_preset),
            "gop_seconds": f"{gop_seconds:g}",
        }
        if start_ns is not None:
            provenance["source_start_ns"] = str(start_ns)
        if end_ns is not None:
            provenance["source_end_ns"] = str(end_ns)
        if single is not None and isinstance(single.topics, Mapping):
            provenance["source_topics"] = json.dumps(dict(single.topics), sort_keys=True)
        if single is not None and single.camera_restarts:
            provenance["camera_restarts_ns"] = json.dumps(
                {name: list(times) for name, times in single.camera_restarts.items()},
                sort_keys=True,
            )
        if single is None:
            provenance["sources"] = json.dumps(
                [_source_description(item) for item in inputs], sort_keys=True
            )
        if source_uri is not None:
            provenance["source_uri"] = source_uri
        # The resolved layout, per topic. Group names live nowhere in the
        # MCAP itself, and the assignment is now partly data-derived, so
        # without this a published episode's layout could only be inferred
        # from chunk membership.
        for topic, group_name in sorted(resolved_topic_groups.items()):
            provenance[f"{PROVENANCE_KEY_TOPIC_GROUP_PREFIX}{topic}"] = group_name
        # Only when the policy actually chose them. A derived target is a
        # fact about this episode's own byte rates, so unlike the
        # configured value it cannot be read back off the config.
        for group_name, chunk_target in sorted(resolved_chunk_sizes.items()):
            provenance[f"{PROVENANCE_KEY_CHUNK_TARGET_PREFIX}{group_name}"] = str(chunk_target)
        # Measured off the copied bytes, per pass-through video channel.
        # ``gop_seconds`` above describes the encoder, which never ran for
        # these, so without this the record would state a cadence nothing
        # applied (#376). Absent for a channel with fewer than two
        # keyframes: no interval was observed, and a default would be the
        # same invention in a new place.
        for channel_id, keyframe_log_times in sorted(passthrough_keyframe_log_times.items()):
            observed_interval_seconds = _observed_keyframe_interval_seconds(keyframe_log_times)
            if observed_interval_seconds is None:
                continue
            topic = infos[channel_id].topic
            provenance[f"{PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX}{topic}"] = (
                f"{observed_interval_seconds:g}"
            )
        if derived_channels:
            # The alignment policy is part of every derived channel's
            # identity: this is where format converters silently diverge.
            provenance[PROVENANCE_KEY_RESAMPLE_POLICY_VERSION] = RESAMPLE_POLICY_VERSION
            for derived_topic, _series, version in derived_channels:
                provenance[f"{PROVENANCE_KEY_DERIVED_PREFIX}{derived_topic}"] = version
        writer.add_metadata(METADATA_RECORD_PROVENANCE, provenance)

        for item in inputs:
            for attachment in item.reader.attachments():
                log_time = attachment.log_time + item.source.offset_ns
                if (start_ns is not None and log_time < start_ns) or (
                    end_ns is not None and log_time >= end_ns
                ):
                    continue
                writer.add_attachment(
                    attachment.name,
                    attachment.media_type,
                    attachment.data,
                    log_time=_aligned(attachment.log_time, item.source.offset_ns),
                    create_time=_aligned(attachment.create_time, item.source.offset_ns),
                )

    return stamps
