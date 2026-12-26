"""The built-in transform: one or more MCAP recordings into a canonical episode.

Not any MCAP. v1 transcodes JPEG/PNG camera images and losslessly inserts a
missing access-unit delimiter into already-encoded H.264 video. Other video
violations are refused rather than transcoded into shape, and raw image
channels are refused outright. Both fail loudly and name what is wrong. Run
``hflow doctor`` on a source file to see what the transform may need to bridge.

v1 behavior:

- Camera image channels (``sensor_msgs/msg/CompressedImage`` /
  ``foxglove.CompressedImage``, JPEG or PNG payloads) are transcoded to
  in-band H.264 ``foxglove.CompressedVideo`` (protobuf) on the same topic,
  GOP length from the preset and the stream's measured frame rate.
- Channels already carrying ``foxglove.CompressedVideo`` pass through after
  every message is validated against the canonical video constraints
  (``format="h264"``, one AUD-delimited access unit per message, SPS+PPS on
  keyframes, each channel starts on a keyframe). A missing AUD is prepended
  losslessly because the message already supplies the access-unit boundary;
  conforming messages remain byte-for-byte identical. Other violations fail
  loudly because the provenance stamp asserts conformance.
  Raw ``sensor_msgs/msg/Image``/``foxglove.RawImage`` is not supported in v1
  (explicit error).
- Every other channel passes through byte-for-byte with its original schema.
  A topic may name only one source channel. MCAP allows several channels to
  share a topic, but topic-keyed reads cannot represent that, and the default
  checks use those reads. The transform refuses the file with
  ``SourceNotConforming`` instead of publishing both channels (#597). The
  reader can still open an already-written file by channel id. Per-message
  ``sequence`` numbers and per-channel metadata maps are not carried through
  the batch reader seam and are dropped; both are rare and advisory.
- Topic-group chunking: camera-schema topics to the ``cameras`` group, bulk
  non-camera channels (mean payload over ``BULK_MESSAGE_BYTES`` -- point
  clouds, occupancy grids) to ``bulk``, everything else to ``state``, with
  per-topic overrides in the config that beat all of it (an override applies
  to every channel of that topic). The resolved topic-to-group map is written
  into ``provenance/v1``, because the assignment is partly data-derived and
  group names appear nowhere in the MCAP itself.
- Derived signals (``derived=``): each :class:`~hflow.resample.DerivedSeries`
  becomes a NEW channel in the state group -- message encoding ``json``, one
  message per grid point, schema ``derived/v1`` (jsonschema). Each derived
  channel's version and the resample policy version are stamped into
  ``provenance/v1``, and the derived topics+versions fold into
  ``pipeline_version`` so a changed derivation changes the content hash.
- ``ffmpeg_version`` is stamped only when video work actually happened (a
  transcode ran); otherwise the literal ``FFMPEG_VERSION_NOT_USED`` is
  written, so camera-less episodes never trigger the pinned-ffmpeg download.
- Source Metadata records and Attachments are copied through -- except a
  stale ``provenance/v1``, which is replaced by this transform's own stamps
  (schema_version, pipeline_version, ffmpeg_version, gop_preset, gop_seconds,
  source_uri).
- Messages are written in global log-time order; the writer distributes them
  to per-group chunk streams.
"""

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any, Literal

from hebbian_mcap import (
    COMPRESSED_VIDEO_SCHEMA,
    NO_SCHEMA_ID,
    ChannelId,
    CompressedVideo,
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
    MINIMUM_DERIVED_CHUNK_SIZE_BYTES,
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


@dataclass
class _OutgoingMessage:
    log_time: int
    publish_time: int
    # Source channel id for pass-through/transcoded messages; the derived
    # topic (a str, disjoint from int ids) for derived-signal messages. Both
    # key ``output_channel_ids`` when messages are written.
    source_channel_id: int | str
    data: bytes


def _bulk_topics(
    outgoing: "Sequence[_OutgoingMessage]", infos: "Mapping[int, TopicInfo]"
) -> frozenset[str]:
    """Non-camera topics too large per message to share the state group.

    Grouping is a read-pattern decision. A training sample co-reads the
    cameras and the small state channels and never touches the point clouds,
    so a lidar topic sharing chunks with ``/imu`` makes every ``/imu`` read
    drag bulk bytes along -- measured at 230 MB versus 4 MB on real footage
    in docs/BENCHMARKS.md. Mean payload size is the proxy that separates them
    without needing to know what any particular topic means.

    Costs nothing extra: the transform has already buffered every message by
    the time this is asked, so this is arithmetic over data in hand rather
    than another pass over the input.
    """
    payload_bytes: dict[str, int] = {}
    message_counts: dict[str, int] = {}
    for message in outgoing:
        info = (
            infos.get(message.source_channel_id)
            if isinstance(message.source_channel_id, int)
            else None
        )
        if info is None or info.schema_name in CAMERA_SCHEMA_NAMES:
            # Cameras have their own group, and derived channels (a str id)
            # are grids the state group is meant for.
            continue
        payload_bytes[info.topic] = payload_bytes.get(info.topic, 0) + len(message.data)
        message_counts[info.topic] = message_counts.get(info.topic, 0) + 1
    return frozenset(
        topic
        for topic, total_bytes in payload_bytes.items()
        if total_bytes / message_counts[topic] > BULK_MESSAGE_BYTES
    )


def _group_for_topic(
    info: TopicInfo, *, bulk_topics: "frozenset[str]", topic_group_overrides: Mapping[str, str]
) -> str:
    """Which chunk group one topic's channel is written into.

    Topic-keyed on purpose: an override names a topic, and the transform has
    already refused any topic that has more than one source channel.
    """
    override = topic_group_overrides.get(info.topic)
    if override is not None:
        return override
    if info.schema_name in CAMERA_SCHEMA_NAMES:
        return DEFAULT_CAMERA_GROUP
    return DEFAULT_BULK_GROUP if info.topic in bulk_topics else DEFAULT_STATE_GROUP


def _derived_group_chunk_sizes(
    outgoing: "Sequence[_OutgoingMessage]",
    *,
    topic_group_by_message: Mapping[str, str],
    infos: "Mapping[int, TopicInfo]",
    read_window_seconds: float,
) -> dict[str, int]:
    """A chunk target per group, from the rate that group is written at.

    Groups differ by orders of magnitude -- six cameras produce megabytes a
    second where a proprio channel produces kilobytes -- so one threshold
    cannot be right for both. Sizing each to what a read of this workload
    actually spans is what makes a chunk a useful unit of fetching rather
    than an arbitrary one.

    Rate is measured over the episode's own span, which is what the file
    records; a group with no span (one message, or all messages at one
    instant) falls back to the floor rather than dividing by zero.
    """
    group_bytes: dict[str, int] = {}
    group_first_time: dict[str, int] = {}
    group_last_time: dict[str, int] = {}
    for message in outgoing:
        source_channel = message.source_channel_id
        topic = source_channel if isinstance(source_channel, str) else infos[source_channel].topic
        group_name = topic_group_by_message.get(topic)
        if group_name is None:
            continue
        group_bytes[group_name] = group_bytes.get(group_name, 0) + len(message.data)
        group_first_time.setdefault(group_name, message.log_time)
        group_first_time[group_name] = min(group_first_time[group_name], message.log_time)
        group_last_time[group_name] = max(
            group_last_time.get(group_name, message.log_time), message.log_time
        )
    derived: dict[str, int] = {}
    for group_name, total_bytes in group_bytes.items():
        span_ns = group_last_time[group_name] - group_first_time[group_name]
        if span_ns <= 0:
            derived[group_name] = MINIMUM_DERIVED_CHUNK_SIZE_BYTES
            continue
        bytes_per_second = total_bytes / (span_ns / 1e9)
        derived[group_name] = derived_chunk_size_bytes(bytes_per_second, read_window_seconds)
    return derived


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


@dataclass(frozen=True)
class _PassthroughVideoMessage:
    """The H.264 payload parsed at the codec boundary, independent of its encoding."""

    format: Literal["h264"]
    data: bytes


def _parse_passthrough_video_message(
    topic: str, decoded_message: CompressedVideo
) -> _PassthroughVideoMessage:
    if decoded_message.format != "h264":
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} carries format "
            f"{decoded_message.format!r}; the canonical convention requires 'h264' "
            "(re-encode upstream -- v1 does not transcode CompressedVideo)"
        )
    return _PassthroughVideoMessage(format="h264", data=decoded_message.data)


def _insert_missing_passthrough_video_aud(
    topic: str, message: _PassthroughVideoMessage
) -> _PassthroughVideoMessage:
    """Repair the one canonical constraint that is lossless to bridge."""
    try:
        canonical_data = video_module.ensure_access_unit_delimiter(message.data)
    except ValueError as error:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} violates the canonical convention: {error}"
        ) from error
    return _PassthroughVideoMessage(format=message.format, data=canonical_data)


def _validate_passthrough_video_payload(
    topic: str, message: _PassthroughVideoMessage, *, is_first_message: bool
) -> "video_module.AccessUnit":
    """Parse a pass-through message into its single access unit, refusing any
    that violates the canonical video constraints.

    The provenance stamp asserts the whole file conforms (FORMAT.md), so a
    pre-encoded video channel from another recorder must be proven
    conforming, not trusted.

    Returns what it parsed rather than a validity flag: the caller needs
    ``is_keyframe`` to measure the channel's cadence, and re-splitting the
    stream to recover it would parse every message twice. A bool return would
    be the second job, because "was it valid" is already carried by whether
    this raised.
    """
    try:
        access_units = video_module.split_annex_b_stream(message.data)
    except ValueError as error:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} violates the canonical convention: "
            f"{error} (re-encode upstream -- v1 does not transcode CompressedVideo)"
        ) from error
    if len(access_units) != 1:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} has a message containing "
            f"{len(access_units)} access units; the canonical convention requires "
            "exactly one decodable frame per message"
        )
    access_unit = access_units[0]
    if access_unit.is_keyframe and not access_unit.has_parameter_sets:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} has a keyframe without SPS/PPS; "
            "the canonical convention requires parameter sets on every keyframe"
        )
    if is_first_message and not access_unit.is_keyframe:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} starts mid-GOP: its first message "
            "is not a keyframe, so the stream is not decodable from the start"
        )
    coding_types = video_module.scan_picture_coding_types(message.data)
    if coding_types.b_picture_count:
        raise SourceNotConforming(
            f"pass-through video topic {topic!r} carries B-frames (reorder depth "
            f"{coding_types.reorder_depth}); the canonical convention requires "
            "bframes=0 because a -c:v copy MP4 remux drops the reorder tail "
            "(measured 301 of 303 in #250) -- re-encode upstream with bframes=0"
        )
    return access_unit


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


def _decode_compressed_images(
    topic: str, info: TopicInfo, raw_payloads: list[bytes]
) -> tuple[list[bytes], list[str], str]:
    """Decode CompressedImage payloads to (image bytes, frame ids, ffmpeg codec)."""
    decoder = _resolve_decoder(topic, info)

    images: list[bytes] = []
    frame_ids: list[str] = []
    formats: set[str] = set()
    for payload in raw_payloads:
        decoded = decoder(payload)
        images.append(bytes(decoded.data))
        formats.add(str(decoded.format))
        # sensor_msgs/msg/CompressedImage nests the frame in its header;
        # foxglove.CompressedImage has no header and carries it at top level.
        header = getattr(decoded, "header", None)
        frame_id = header.frame_id if header is not None else getattr(decoded, "frame_id", "")
        frame_ids.append(str(frame_id))
    if len(formats) != 1:
        raise SourceNotConforming(f"camera topic {topic!r} mixes image formats {sorted(formats)}")
    return images, frame_ids, _input_codec_for_image_format(formats.pop(), topic)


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
        message = _parse_passthrough_video_message(info.topic, codec.decode(payload))
        repaired = _insert_missing_passthrough_video_aud(info.topic, message)
        return _validate_passthrough_video_payload(
            info.topic, repaired, is_first_message=False
        ).is_keyframe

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
        return sources, reader.iter_batches()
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
            yield from reader.iter_batches(start_ns=start_ns, end_ns=end_ns, channel_ids=ordinary)
        for destination, source, floor, stop in windows:
            begin = max(start_ns or 0, floor)
            if source.schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES:
                begin = _video_decode_start(reader, source, begin, stop, floor)
            for batch in reader.iter_batches([source.topic], begin, stop):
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
    camera_offsets: dict[int, int] = {}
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
                camera_offsets[identifier] = inputs[index].source.offset_ns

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

    return channels, batches(), camera_offsets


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
        return [
            _write_selection(recordings, selection, transform_config, gop_seconds, source_uri)
            for selection in selections
        ]


def _write_selection(
    recordings: list[_Recording],
    selection: EpisodeSelection,
    transform_config: TransformConfig,
    gop_seconds: float,
    source_uri: str | None,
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
    infos, batches, camera_offsets = _combine_inputs(inputs)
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

    # The resolved layout, recorded into provenance below so it is a fact
    # about the published episode rather than a rule to re-derive. Filled
    # once, after the read, because the bulk rule needs message sizes; the
    # per-group chunk targets read the same map, so the assignment cannot
    # be computed one way for the writer and another for registration.
    resolved_topic_groups: dict[str, str] = {}

    def group_for(info: TopicInfo) -> str:
        return resolved_topic_groups[info.topic]

    transcode_channel_ids = sorted(
        channel_id
        for channel_id, info in infos.items()
        if info.schema_name in _TRANSCODABLE_IMAGE_SCHEMAS
    )

    # Buffering the episode in memory is intentional at the supported recording scale.
    outgoing: list[_OutgoingMessage] = []
    camera_log_times: dict[int, list[int]] = {cid: [] for cid in transcode_channel_ids}
    camera_publish_times: dict[int, list[int]] = {cid: [] for cid in transcode_channel_ids}
    camera_payloads: dict[int, list[bytes]] = {cid: [] for cid in transcode_channel_ids}
    passthrough_video_channel_ids = {
        channel_id
        for channel_id, info in infos.items()
        if info.schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES
    }
    passthrough_video_codecs: dict[int, CompressedVideoCodec] = {}
    passthrough_video_channels_with_messages: set[int] = set()
    # Log time of every keyframe on each pass-through channel, so the
    # cadence stamped into provenance is measured off the bytes being
    # copied rather than read off a config the copy never applied.
    passthrough_keyframe_log_times: dict[int, list[int]] = {}
    for batch in batches:
        if batch.channel_id in camera_payloads:
            camera_log_times[batch.channel_id].extend(int(t) for t in batch.log_times)
            camera_publish_times[batch.channel_id].extend(int(t) for t in batch.publish_times)
            camera_payloads[batch.channel_id].extend(batch.data)
        else:
            if batch.channel_id in passthrough_video_channel_ids:
                if batch.channel_id not in passthrough_video_codecs:
                    passthrough_video_codecs[batch.channel_id] = _resolve_passthrough_video_codec(
                        batch.topic, infos[batch.channel_id]
                    )
                codec = passthrough_video_codecs[batch.channel_id]
                canonical_payloads: list[bytes] = []
                for message_index, payload in enumerate(batch.data):
                    is_first_message = (
                        batch.channel_id not in passthrough_video_channels_with_messages
                    )
                    video_message = _parse_passthrough_video_message(
                        batch.topic, codec.decode(payload)
                    )
                    repaired_video_message = _insert_missing_passthrough_video_aud(
                        batch.topic, video_message
                    )
                    access_unit = _validate_passthrough_video_payload(
                        batch.topic,
                        repaired_video_message,
                        is_first_message=is_first_message,
                    )
                    if access_unit.is_keyframe:
                        passthrough_keyframe_log_times.setdefault(batch.channel_id, []).append(
                            int(batch.log_times[message_index])
                        )
                    if repaired_video_message.data != video_message.data:
                        payload = codec.replace_data(payload, repaired_video_message.data)
                    canonical_payloads.append(payload)
                    passthrough_video_channels_with_messages.add(batch.channel_id)
            else:
                canonical_payloads = batch.data
            outgoing.extend(
                _OutgoingMessage(
                    log_time=int(batch.log_times[index]),
                    publish_time=int(batch.publish_times[index]),
                    source_channel_id=batch.channel_id,
                    data=payload,
                )
                for index, payload in enumerate(canonical_payloads)
            )

    if single is None or start_ns is not None or end_ns is not None or single.camera_restarts:
        active = {message.source_channel_id for message in outgoing}
        active.update(channel_id for channel_id, frames in camera_payloads.items() if frames)
        infos = {channel_id: info for channel_id, info in infos.items() if channel_id in active}
        if not infos:
            raise SourceNotConforming("no source messages in the selected interval")

    for channel_id in transcode_channel_ids:
        payloads = camera_payloads[channel_id]
        if not payloads:
            # Nothing to encode. The declared channel is still written
            # below with no messages, like any other empty channel (#528).
            continue
        topic = infos[channel_id].topic
        images, frame_ids, input_codec = _decode_compressed_images(
            topic, infos[channel_id], payloads
        )
        log_times = camera_log_times[channel_id]
        if len(log_times) >= 2:
            fps = video_module.estimate_fps_from_log_times(log_times, topic=topic)
        else:
            fps = 1.0  # degenerate single-frame stream; GOP collapses to 1
        gop_frames = max(1, round(gop_seconds * fps))
        access_units = video_module.encode_images_to_h264(
            images,
            fps=fps,
            gop_frames=gop_frames,
            crf=transform_config.crf,
            input_codec=input_codec,
        )
        for index, access_unit in enumerate(access_units):
            outgoing.append(
                _OutgoingMessage(
                    log_time=log_times[index],
                    publish_time=camera_publish_times[channel_id][index],
                    source_channel_id=channel_id,
                    data=encode_compressed_video(
                        # Preserve the same source-clock timestamp an unaligned
                        # transcode would emit. Only the container times move.
                        log_times[index] - camera_offsets[channel_id],
                        frame_ids[index] or topic.strip("/"),
                        access_unit.data,
                        "h264",
                    ),
                )
            )

    video_transcode_ran = any(payloads for payloads in camera_payloads.values())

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
                _OutgoingMessage(
                    log_time=timestamp_ns,
                    publish_time=timestamp_ns,
                    source_channel_id=derived_topic,
                    data=json.dumps(payload_object, sort_keys=True).encode(),
                )
            )

    # A TOTAL order, because these bytes are the episode's identity.
    #
    # log_time alone leaves ties -- on a realistic multi-stream episode
    # roughly 40% of messages share a timestamp with another -- and a
    # stable sort then settles them by the order this function happened to
    # append them in: passthrough during the read, then transcoded video,
    # then derived channels. That is a property of the code, not of the
    # episode, so reordering any of those appends would silently change
    # every content-addressed episode_id in every corpus.
    #
    # Topic breaks the tie instead: it is semantic and comparable across
    # recordings, where a recorder-assigned channel id is neither. Within
    # one topic the sort's stability preserves the source's own order for
    # that topic, which is already well defined.
    def output_topic(message: _OutgoingMessage) -> str:
        source_channel = message.source_channel_id
        return source_channel if isinstance(source_channel, str) else infos[source_channel].topic

    # Every message is in hand now, so which non-camera topics are bulk is
    # arithmetic rather than another pass over the input. Resolved before
    # the writer block, which is where group_for is first called.
    bulk_topics = _bulk_topics(outgoing, infos)
    resolved_topic_groups.update(
        {
            info.topic: _group_for_topic(
                info,
                bulk_topics=bulk_topics,
                topic_group_overrides=transform_config.topic_groups,
            )
            for info in infos.values()
        }
    )
    for derived_topic, _series, _version in derived_channels:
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
            outgoing,
            topic_group_by_message=resolved_topic_groups,
            infos=infos,
            read_window_seconds=READ_WINDOW_SECONDS[transform_config.gop_preset],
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
        output_channel_ids: dict[int | str, ChannelId] = {}
        for source_channel_id in sorted(infos, key=lambda cid: (infos[cid].topic, cid)):
            info = infos[source_channel_id]
            if source_channel_id in camera_payloads:
                if video_schema_id is None:
                    video_schema_id = writer.register_schema(
                        name=CANONICAL_VIDEO_SCHEMA_NAME,
                        encoding="protobuf",
                        data=COMPRESSED_VIDEO_SCHEMA,
                    )
                output_channel_ids[source_channel_id] = writer.register_channel(
                    info.topic,
                    message_encoding="protobuf",
                    schema_id=video_schema_id,
                    group=group_for(info),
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
                output_channel_ids[source_channel_id] = writer.register_channel(
                    info.topic,
                    message_encoding=info.message_encoding,
                    schema_id=schema_id,
                    group=group_for(info),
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
                group=transform_config.topic_groups.get(derived_topic, DEFAULT_STATE_GROUP),
            )

        # write_merged performs the same stable (log time, topic) sort in Rust.
        # Older hebbian-mcap wheels expose only single-message writes.
        write_merged = getattr(writer, "write_merged", None)
        if write_merged is not None:
            write_merged(
                (
                    output_channel_ids[message.source_channel_id],
                    message.log_time,
                    message.data,
                    message.publish_time,
                    0,
                )
                for message in outgoing
            )
        else:
            outgoing.sort(key=lambda message: (message.log_time, output_topic(message)))
            for message in outgoing:
                writer.write_message(
                    output_channel_ids[message.source_channel_id],
                    log_time=message.log_time,
                    data=message.data,
                    publish_time=message.publish_time,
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
