"""The conformance doctor: docs/FORMAT.md as an executable tool.

``hflow doctor <file>`` / :func:`diagnose` check a file against the
canonical-episode convention, in the spirit of ``mcap doctor``: container
integrity (CRC-validated read, summary section, chunk indexes, statistics),
the metadata records and their required stamps, one channel per topic,
chunk-group layout, per-topic time ordering, and every in-band video
constraint (h264, one AUD-delimited access unit per message, SPS/PPS on
keyframes, no B-frames, streams start on a keyframe, fixed GOP against the
stamped interval).

Findings, not exceptions: the doctor accumulates everything it can observe
and reports levels. ``error`` breaks the convention; ``warning`` is legal but
deviates from the defaults this project writes (e.g. custom topic-group
assignments cannot be distinguished from accidental mixing by reading the
file alone).
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from hebbian_mcap import CompressedVideoCodec
from mcap.reader import make_reader
from mcap.records import Channel, Schema

from hflow import video as video_module
from hflow.format import (
    FFMPEG_VERSION_NOT_USED,
    METADATA_RECORD_EPISODE,
    METADATA_RECORD_PROVENANCE,
    PASSTHROUGH_VIDEO_SCHEMA_NAMES,
    PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX,
    PROVENANCE_KEY_PIPELINE_VERSION,
    PROVENANCE_KEY_SCHEMA_VERSION,
)
from hflow.storage import fetch_uri

# Every complete MCAP file starts and ends with these bytes (MCAP spec, "Magic").
_MCAP_MAGIC = b"\x89MCAP0\r\n"

_MAX_FINDINGS_PER_CODE = 3


class DiagnosticLevel(StrEnum):
    """Doctor finding severity: ``error`` breaks the convention, ``warning`` is legal but non-default."""

    ERROR = "error"
    WARNING = "warning"


class DiagnosticCode(StrEnum):
    level: DiagnosticLevel
    description: str

    def __new__(cls, identifier: str, level: DiagnosticLevel, description: str) -> Self:
        code = str.__new__(cls, identifier)
        code._value_ = identifier
        code.level = level
        code.description = description
        return code

    UNREADABLE = (
        "unreadable",
        DiagnosticLevel.ERROR,
        "The path cannot be opened or parsed as an MCAP file.",
    )
    NO_SUMMARY = ("no-summary", DiagnosticLevel.ERROR, "The file has no summary section.")
    NO_STATISTICS = (
        "no-statistics",
        DiagnosticLevel.ERROR,
        "The summary has no `Statistics` record.",
    )
    NO_CHUNK_INDEXES = (
        "no-chunk-indexes",
        DiagnosticLevel.ERROR,
        "The summary has no `ChunkIndex` records.",
    )
    CHUNK_MISSING_MESSAGE_INDEXES = (
        "chunk-missing-message-indexes",
        DiagnosticLevel.ERROR,
        "A chunk index has no per-channel `MessageIndex` offsets.",
    )
    CHUNK_CHANNEL_MISSING = (
        "chunk-channel-missing",
        DiagnosticLevel.ERROR,
        "A chunk index references a channel ID that has no Channel record in the summary section.",
    )
    CHUNK_MIXES_GROUPS = (
        "chunk-mixes-groups",
        DiagnosticLevel.WARNING,
        "One chunk contains channels assigned to different groups; custom grouping can make this intentional.",
    )
    GROUP_CHUNKS_OUT_OF_ORDER = (
        "group-chunks-out-of-order",
        DiagnosticLevel.WARNING,
        "A group's chunks are not ascending by `message_start_time`.",
    )
    CHUNK_MIXES_VIDEO_AND_STATE = (
        "chunk-mixes-video-and-state",
        DiagnosticLevel.WARNING,
        "One chunk contains both video and state channels, reported only when the file has no group map; custom grouping can make this intentional.",
    )
    MISSING_PROVENANCE = (
        "missing-provenance",
        DiagnosticLevel.ERROR,
        "The `provenance/v1` metadata record is absent.",
    )
    PROVENANCE_MISSING_KEY = (
        "provenance-missing-key",
        DiagnosticLevel.ERROR,
        "`provenance/v1` lacks `schema_version` or `pipeline_version`.",
    )
    MISSING_EPISODE_RECORD = (
        "missing-episode-record",
        DiagnosticLevel.WARNING,
        "The optional `episode/v1` semantics record is absent.",
    )
    MULTIPLE_CHANNELS_FOR_TOPIC = (
        "multiple-channels-for-topic",
        DiagnosticLevel.ERROR,
        "One topic names more than one channel. Topic-keyed reads cannot represent that.",
    )
    TOPIC_TIME_ORDER = (
        "topic-time-order",
        DiagnosticLevel.ERROR,
        "A channel's `log_time` decreases between messages.",
    )
    VIDEO_FORMAT = (
        "video-format",
        DiagnosticLevel.ERROR,
        'A supported video message does not declare `format="h264"`.',
    )
    VIDEO_INVALID_SLICE_HEADER = (
        "video-invalid-slice-header",
        DiagnosticLevel.ERROR,
        "The H.264 payload's picture count cannot be determined from its slice headers.",
    )
    VIDEO_B_PICTURE = (
        "video-b-picture",
        DiagnosticLevel.ERROR,
        "A video message's slice headers classify at least one picture as a B picture; canonical video requires no B-frames.",
    )
    VIDEO_MULTIPLE_ACCESS_UNITS = (
        "video-multiple-access-units",
        DiagnosticLevel.ERROR,
        "A video message contains more than one picture or access unit.",
    )
    VIDEO_NOT_AUD_DELIMITED = (
        "video-not-aud-delimited",
        DiagnosticLevel.ERROR,
        "No AUD is present, or VCL data precedes the first AUD.",
    )
    VIDEO_KEYFRAME_MISSING_PARAMETER_SETS = (
        "video-keyframe-missing-parameter-sets",
        DiagnosticLevel.ERROR,
        "A keyframe does not carry both SPS and PPS.",
    )
    VIDEO_STREAM_STARTS_MID_GOP = (
        "video-stream-starts-mid-gop",
        DiagnosticLevel.ERROR,
        "A video channel's first message is not a keyframe.",
    )
    VIDEO_KEYFRAME_CADENCE = (
        "video-keyframe-cadence",
        DiagnosticLevel.ERROR,
        "A structurally valid video channel's keyframes do not match the message-index grid derived from stamped `gop_seconds` and its measured frame rate, or that frame rate cannot be inferred from a populated multi-message channel.",
    )
    READ_FAILED = (
        "read-failed",
        DiagnosticLevel.ERROR,
        "Full message reading, CRC validation, or video decoding fails.",
    )
    DUPLICATE_METADATA = (
        "duplicate-metadata",
        DiagnosticLevel.ERROR,
        "A canonical metadata record appears more than once.",
    )
    CHANNEL_SCHEMA_MISSING = (
        "channel-schema-missing",
        DiagnosticLevel.ERROR,
        "A channel names a nonzero schema ID absent from the summary.",
    )
    VIDEO_ENCODING_UNSUPPORTED = (
        "video-encoding-unsupported",
        DiagnosticLevel.ERROR,
        "A video channel uses an unsupported schema encoding or message encoding.",
    )


@dataclass(frozen=True)
class Finding:
    level: DiagnosticLevel
    code: DiagnosticCode
    message: str


@dataclass
class DoctorReport:
    path: Path
    findings: list[Finding] = field(default_factory=list)
    suppressed_counts: dict[DiagnosticCode, int] = field(default_factory=dict)

    @property
    def conforming(self) -> bool:
        return not any(finding.level is DiagnosticLevel.ERROR for finding in self.findings)

    def summary(self) -> str:
        lines = [f"doctor: {self.path}"]
        if not self.findings:
            lines.append("  conforming: no findings")
        for finding in self.findings:
            lines.append(f"  [{finding.level}] {finding.code}: {finding.message}")
        for code, suppressed in sorted(self.suppressed_counts.items()):
            lines.append(f"  ... {code}: {suppressed} further occurrences suppressed")
        verdict = "CONFORMING" if self.conforming else "NOT CONFORMING"
        lines.append(f"  verdict: {verdict}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


class _FindingCollector:
    def __init__(self) -> None:
        self.findings: list[Finding] = []
        self.suppressed_counts: dict[DiagnosticCode, int] = {}
        self._counts: dict[DiagnosticCode, int] = {}

    def add(self, diagnostic: DiagnosticCode, message: str) -> None:
        seen = self._counts.get(diagnostic, 0)
        self._counts[diagnostic] = seen + 1
        if seen < _MAX_FINDINGS_PER_CODE:
            self.findings.append(Finding(level=diagnostic.level, code=diagnostic, message=message))
        else:
            self.suppressed_counts[diagnostic] = self.suppressed_counts.get(diagnostic, 0) + 1


def _check_video_payload(
    collector: _FindingCollector,
    topic: str,
    message_index: int,
    video_format: str,
    payload: bytes,
    is_first_message: bool,
) -> bool | None:
    if video_format != "h264":
        collector.add(
            DiagnosticCode.VIDEO_FORMAT,
            f"{topic} message {message_index}: format {video_format!r}, convention requires 'h264'",
        )
        return None
    try:
        try:
            coding_scan = video_module.scan_picture_coding_types(payload)
        except ValueError:
            # The scan fails closed on any unparseable slice header, but
            # count_h264_pictures only needs first_mb_in_slice and can still
            # succeed. Delegating to it keeps the doctor hot path to one walk
            # while its own ValueError, caught below, keeps the finding text
            # byte-identical for both count failure kinds. Its count also
            # reproduces the pre-classification behavior exactly when the
            # first_mb_in_slice field parses and slice_type does not.
            picture_count = video_module.count_h264_pictures(payload)
            b_picture_count = None
        else:
            picture_count = coding_scan.picture_count
            b_picture_count = coding_scan.b_picture_count
    except ValueError as error:
        collector.add(
            DiagnosticCode.VIDEO_INVALID_SLICE_HEADER,
            f"{topic} message {message_index}: {error}",
        )
        return None
    if b_picture_count is None:
        # The scan could not classify; no B-frame claim is possible.
        pass
    elif b_picture_count > 0:
        collector.add(
            DiagnosticCode.VIDEO_B_PICTURE,
            f"{topic} message {message_index}: {b_picture_count} B picture(s), "
            "canonical video requires no B-frames; a remux would drop the reorder tail",
        )
    if picture_count > 1:
        collector.add(
            DiagnosticCode.VIDEO_MULTIPLE_ACCESS_UNITS,
            f"{topic} message {message_index}: {picture_count} pictures, "
            "convention requires exactly one decodable frame per message",
        )
        return None
    try:
        access_units = video_module.split_annex_b_stream(payload)
    except ValueError as error:
        collector.add(
            DiagnosticCode.VIDEO_NOT_AUD_DELIMITED,
            f"{topic} message {message_index}: {error}",
        )
        return None
    if len(access_units) != 1:
        collector.add(
            DiagnosticCode.VIDEO_MULTIPLE_ACCESS_UNITS,
            f"{topic} message {message_index}: {len(access_units)} access units, "
            "convention requires exactly one decodable frame per message",
        )
        return None
    unit = access_units[0]
    if unit.is_keyframe and not unit.has_parameter_sets:
        collector.add(
            DiagnosticCode.VIDEO_KEYFRAME_MISSING_PARAMETER_SETS,
            f"{topic} message {message_index}: keyframe without SPS/PPS",
        )
    if is_first_message and not unit.is_keyframe:
        collector.add(
            DiagnosticCode.VIDEO_STREAM_STARTS_MID_GOP,
            f"{topic}: first message is not a keyframe; the stream is not decodable from the start",
        )
    return unit.is_keyframe


class VideoEncodingUnsupported(ValueError):
    """The channel's message encoding or schema is outside the supported set.

    A subclass of ``ValueError`` because every existing caller treats
    resolution failure as a ``ValueError``; the distinct type lets the video
    check report the true cause, an encoding outside the supported set, a
    fact about the file paired with the reader, instead of wrapping it in a
    corruption assertion. #460.
    """


def _resolve_video_codec(topic: str, channel: Channel, schema: Schema) -> CompressedVideoCodec:
    """Resolve either supported encoded-video payload representation."""
    try:
        return CompressedVideoCodec(
            channel.message_encoding, schema.encoding, schema.name, schema.data
        )
    except ValueError as error:
        raise VideoEncodingUnsupported(
            f"video topic {topic!r} has message encoding {channel.message_encoding!r} "
            f"that no available decoder handles ({error})"
        ) from error


def _unreadable_message(stream: Any, error: Exception) -> str:
    """Explain why a file could not be opened as MCAP.

    The reader's own message is blank for an empty file, and for a file cut off
    mid-write it describes whatever bytes happen to sit where the footer should
    be, so name those two cases before falling back to the reader's text.
    """
    detail = str(error) or type(error).__name__
    try:
        stream.seek(0, 2)
        size = stream.tell()
        if size == 0:
            return "not readable as MCAP: the file is empty (0 bytes)"
        stream.seek(0)
        starts_as_mcap = stream.read(len(_MCAP_MAGIC)) == _MCAP_MAGIC
        # The end marker is a second copy of the magic, so a file too short to
        # hold both cannot have one, even though its last bytes match the first.
        ends_as_mcap = False
        if size >= 2 * len(_MCAP_MAGIC):
            stream.seek(size - len(_MCAP_MAGIC))
            ends_as_mcap = stream.read(len(_MCAP_MAGIC)) == _MCAP_MAGIC
    except OSError:
        return f"not readable as MCAP: {detail}"
    if starts_as_mcap and not ends_as_mcap:
        return (
            "not readable as MCAP: the file is truncated (it starts like an MCAP file but its "
            f"end marker is missing, so the recording or copy may be incomplete): {detail}"
        )
    return f"not readable as MCAP: {detail}"


def diagnose(path: Path | str) -> DoctorReport:
    """Check one file against the canonical-episode convention."""
    file_path = fetch_uri(path)
    collector = _FindingCollector()
    report = DoctorReport(path=file_path)

    with file_path.open("rb") as stream:
        try:
            reader = make_reader(stream, validate_crcs=True)
            summary = reader.get_summary()
        except Exception as error:
            collector.add(DiagnosticCode.UNREADABLE, _unreadable_message(stream, error))
            report.findings = collector.findings
            return report

        if summary is None:
            collector.add(
                DiagnosticCode.NO_SUMMARY,
                "no summary section: the file is unindexed (or truncated)",
            )
            report.findings = collector.findings
            return report

        schema_names_by_channel_id = {
            channel.id: (
                summary.schemas[channel.schema_id].name
                if channel.schema_id in summary.schemas
                else ""
            )
            for channel in summary.channels.values()
        }
        topics_by_channel_id = {channel.id: channel.topic for channel in summary.channels.values()}
        channel_ids_by_topic: dict[str, list[int]] = {}
        for channel in summary.channels.values():
            channel_ids_by_topic.setdefault(channel.topic, []).append(channel.id)
        for topic, channel_ids in sorted(channel_ids_by_topic.items()):
            if len(channel_ids) < 2:
                continue
            ids = ", ".join(str(channel_id) for channel_id in sorted(channel_ids))
            collector.add(
                DiagnosticCode.MULTIPLE_CHANNELS_FOR_TOPIC,
                f"{topic}: {len(channel_ids)} channels (ids {ids}); "
                "topic-keyed reads cannot represent them",
            )
        video_channel_ids = {
            channel_id
            for channel_id, schema_name in schema_names_by_channel_id.items()
            if schema_name in PASSTHROUGH_VIDEO_SCHEMA_NAMES
        }

        metadata_records: dict[str, dict[str, str]] = {}
        metadata_name_counts: dict[str, int] = {}
        for record in reader.iter_metadata():
            metadata_name_counts[record.name] = metadata_name_counts.get(record.name, 0) + 1
            metadata_records[record.name] = dict(record.metadata)

        for record_name, count in sorted(metadata_name_counts.items()):
            if count > 1:
                collector.add(
                    DiagnosticCode.DUPLICATE_METADATA,
                    f"duplicate metadata record {record_name!r} ({count} occurrences); "
                    "convention requires unique metadata record names",
                )

        provenance = metadata_records.get(METADATA_RECORD_PROVENANCE)

        def _positive_finite_seconds(raw_value: str) -> float | None:
            try:
                parsed = float(raw_value)
            except ValueError:
                return None
            return parsed if math.isfinite(parsed) and parsed > 0 else None

        # ``gop_seconds`` is the encoder's target, so it speaks only for channels
        # the transform encoded. ``ffmpeg_version`` reads "not-used" when it
        # encoded none: every video channel was then copied, and one left
        # without a measured stamp below carries fewer than two keyframes,
        # which states no cadence to check.
        stamped_gop_seconds: float | None = None
        if (
            provenance is not None
            and "gop_seconds" in provenance
            and provenance.get("ffmpeg_version") != FFMPEG_VERSION_NOT_USED
        ):
            stamped_gop_seconds = _positive_finite_seconds(provenance["gop_seconds"])
        # A pass-through channel's cadence is whatever the upstream recorder
        # produced, so the transform measures it and stamps it per topic
        # (#376). Prefer it over ``gop_seconds``, which describes the encoder
        # and therefore describes nothing on a channel that was copied.
        measured_interval_seconds_by_topic: dict[str, float] = {}
        for key, raw_value in (provenance or {}).items():
            if not key.startswith(PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX):
                continue
            measured = _positive_finite_seconds(raw_value)
            if measured is not None:
                measured_interval_seconds_by_topic[
                    key[len(PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX) :]
                ] = measured

        # Schema ID 0 is valid for schemaless channels. Exclude dangling references
        # from the message scan so the reader's KeyError does not mask the defect.
        topics_with_missing_schema = [
            channel.topic
            for channel in summary.channels.values()
            if channel.schema_id != 0 and channel.schema_id not in summary.schemas
        ]
        for topic in topics_with_missing_schema:
            collector.add(
                DiagnosticCode.CHANNEL_SCHEMA_MISSING,
                f"{topic}: channel names a schema id that has no schema record in "
                "the file; its messages are unreadable and its checks are skipped",
            )

        group_by_topic = {}
        if provenance:
            for provenance_key, provenance_value in provenance.items():
                if provenance_key.startswith("group/"):
                    topic_name = provenance_key[len("group/") :]
                    group_by_topic[topic_name] = provenance_value

        if summary.statistics is None:
            collector.add(DiagnosticCode.NO_STATISTICS, "summary has no Statistics record")
        if not summary.chunk_indexes:
            collector.add(
                DiagnosticCode.NO_CHUNK_INDEXES,
                "no ChunkIndex records: the file is unchunked or unindexed",
            )
        last_chunk_start_by_group: dict[str, int] = {}
        out_of_order_groups: set[str] = set()

        for chunk_number, chunk_index in enumerate(summary.chunk_indexes):
            chunk_channel_ids = set(chunk_index.message_index_offsets.keys())
            if not chunk_channel_ids:
                collector.add(
                    DiagnosticCode.CHUNK_MISSING_MESSAGE_INDEXES,
                    f"chunk {chunk_number} has no MessageIndex records",
                )
                continue

            missing_channel_ids = sorted(
                channel_id for channel_id in chunk_channel_ids if channel_id not in summary.channels
            )
            if missing_channel_ids:
                for channel_id in missing_channel_ids:
                    collector.add(
                        DiagnosticCode.CHUNK_CHANNEL_MISSING,
                        f"chunk {chunk_number} references channel id {channel_id} which has no "
                        "Channel record in the summary section",
                    )

            valid_chunk_channel_ids = {
                channel_id for channel_id in chunk_channel_ids if channel_id in summary.channels
            }

            if group_by_topic:
                chunk_groups = set()
                for channel_id in valid_chunk_channel_ids:
                    topic = topics_by_channel_id[channel_id]
                    if topic in group_by_topic:
                        chunk_groups.add(group_by_topic[topic])

                for group in chunk_groups:
                    if (
                        group in last_chunk_start_by_group
                        and chunk_index.message_start_time < last_chunk_start_by_group[group]
                    ):
                        out_of_order_groups.add(group)
                    last_chunk_start_by_group[group] = chunk_index.message_start_time

                if len(chunk_groups) > 1:
                    mixed_topics = sorted(
                        topics_by_channel_id[channel_id] for channel_id in valid_chunk_channel_ids
                    )
                    collector.add(
                        DiagnosticCode.CHUNK_MIXES_GROUPS,
                        f"chunk {chunk_number} mixes groups {sorted(chunk_groups)} (channels {mixed_topics}); "
                        "the default convention separates them",
                    )
            else:
                has_video = any(
                    channel_id in video_channel_ids for channel_id in valid_chunk_channel_ids
                )
                has_state = any(
                    channel_id not in video_channel_ids for channel_id in valid_chunk_channel_ids
                )
                if has_video and has_state:
                    mixed_topics = sorted(
                        topics_by_channel_id[channel_id] for channel_id in valid_chunk_channel_ids
                    )
                    collector.add(
                        # A custom topic-group assignment could legally do this;
                        # the file alone cannot distinguish that from a writer bug.
                        DiagnosticCode.CHUNK_MIXES_VIDEO_AND_STATE,
                        f"chunk {chunk_number} mixes video and state channels {mixed_topics}; "
                        "the default convention separates them",
                    )

        for group in sorted(out_of_order_groups):
            collector.add(
                DiagnosticCode.GROUP_CHUNKS_OUT_OF_ORDER,
                f"chunks for group {group!r} are not time-ordered",
            )

        if provenance is None:
            collector.add(
                DiagnosticCode.MISSING_PROVENANCE,
                f"no {METADATA_RECORD_PROVENANCE!r} metadata record (version stamps)",
            )
        else:
            for required_key in (PROVENANCE_KEY_SCHEMA_VERSION, PROVENANCE_KEY_PIPELINE_VERSION):
                if required_key not in provenance:
                    collector.add(
                        DiagnosticCode.PROVENANCE_MISSING_KEY,
                        f"{METADATA_RECORD_PROVENANCE} lacks {required_key!r}",
                    )
        if METADATA_RECORD_EPISODE not in metadata_records:
            collector.add(
                DiagnosticCode.MISSING_EPISODE_RECORD,
                f"no {METADATA_RECORD_EPISODE!r} metadata record (task/operator/success "
                "semantics live there)",
            )

        # Reading every chunk also validates its CRC.
        def iter_all_messages() -> Iterator[tuple[int, int, bytes]]:
            readable_topics = [
                topic
                for topic in topics_by_channel_id.values()
                if topic not in set(topics_with_missing_schema)
            ]
            for _schema, channel, message in reader.iter_messages(
                log_time_order=False, topics=readable_topics
            ):
                yield channel.id, message.log_time, message.data

        last_log_time_by_channel: dict[int, int] = {}
        video_message_counts: dict[int, int] = {}
        video_check_skipped_topics: set[str] = set(topics_with_missing_schema)
        video_log_times: dict[int, list[int]] = {}
        video_keyframes: dict[int, list[bool | None]] = {}
        try:
            video_codecs: dict[int, CompressedVideoCodec] = {}

            for channel_id, log_time, payload in iter_all_messages():
                previous = last_log_time_by_channel.get(channel_id)
                if previous is not None and log_time < previous:
                    collector.add(
                        DiagnosticCode.TOPIC_TIME_ORDER,
                        f"{topics_by_channel_id[channel_id]}: log_time decreases "
                        f"({previous} -> {log_time})",
                    )
                last_log_time_by_channel[channel_id] = log_time
                if channel_id in video_channel_ids:
                    if topics_by_channel_id[channel_id] in video_check_skipped_topics:
                        # Already reported for this topic: its payloads cannot
                        # be video-checked, but they are not damage and must
                        # not read as such.
                        continue
                    message_index = video_message_counts.get(channel_id, 0)
                    video_message_counts[channel_id] = message_index + 1
                    codec = video_codecs.get(channel_id)
                    if codec is None:
                        channel = summary.channels[channel_id]
                        schema = summary.schemas[channel.schema_id]
                        try:
                            codec = _resolve_video_codec(channel.topic, channel, schema)
                        except VideoEncodingUnsupported as error:
                            video_check_skipped_topics.add(topics_by_channel_id[channel_id])
                            collector.add(
                                DiagnosticCode.VIDEO_ENCODING_UNSUPPORTED,
                                f"{topics_by_channel_id[channel_id]}: {error}; video checks "
                                "cannot run on this topic (the file bytes are not implicated)",
                            )
                            continue
                        video_codecs[channel_id] = codec
                    decoded = codec.decode(payload)
                    is_keyframe = _check_video_payload(
                        collector,
                        topics_by_channel_id[channel_id],
                        message_index,
                        decoded.format,
                        decoded.data,
                        is_first_message=message_index == 0,
                    )
                    video_log_times.setdefault(channel_id, []).append(log_time)
                    video_keyframes.setdefault(channel_id, []).append(is_keyframe)
        except Exception as error:
            collector.add(
                DiagnosticCode.READ_FAILED,
                f"reading messages failed (corrupt chunk or bad CRC?): {error}",
            )
        else:
            for channel_id in sorted(video_channel_ids):
                topic = topics_by_channel_id[channel_id]
                # The measured stamp wins: on a pass-through channel it is the
                # only one describing these bytes. Neither present means the
                # episode states no cadence to check against.
                cadence_seconds = measured_interval_seconds_by_topic.get(topic)
                if cadence_seconds is None:
                    cadence_seconds = stamped_gop_seconds
                if cadence_seconds is not None:
                    keyframes = video_keyframes.get(channel_id, [])
                    if not keyframes or any(is_keyframe is None for is_keyframe in keyframes):
                        continue
                    log_times = video_log_times[channel_id]
                    if len(log_times) < 2:
                        # One message states no frame rate, so there is no grid
                        # to compare against. Inventing fps=1.0 made the check
                        # assert a cadence the episode never claimed.
                        continue
                    try:
                        fps = video_module.estimate_fps_from_log_times(log_times, topic=topic)
                    except ValueError as error:
                        collector.add(
                            DiagnosticCode.VIDEO_KEYFRAME_CADENCE,
                            f"{topic} channel {channel_id}: cannot validate fixed GOP cadence: "
                            f"{error}",
                        )
                        continue
                    gop_frames_value = cadence_seconds * fps
                    if not math.isfinite(gop_frames_value):
                        collector.add(
                            DiagnosticCode.VIDEO_KEYFRAME_CADENCE,
                            f"{topic} channel {channel_id}: cannot validate fixed GOP cadence: "
                            f"keyframe interval={cadence_seconds:g} and fps={fps:g} produce a "
                            "non-finite GOP frame count",
                        )
                        continue
                    gop_frames = max(1, round(gop_frames_value))
                    for message_index, is_keyframe in enumerate(keyframes):
                        if message_index == 0:
                            continue
                        keyframe_expected = message_index % gop_frames == 0
                        if is_keyframe != keyframe_expected:
                            collector.add(
                                DiagnosticCode.VIDEO_KEYFRAME_CADENCE,
                                f"{topic} channel {channel_id} message {message_index}: "
                                f"is_keyframe={is_keyframe}, expected {keyframe_expected} "
                                f"(gop_frames={gop_frames})",
                            )

    report.findings = collector.findings
    report.suppressed_counts = collector.suppressed_counts
    return report
