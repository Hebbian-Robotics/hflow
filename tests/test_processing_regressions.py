"""Processing, publication, and user-step boundary regressions."""

import asyncio
import functools
import hashlib
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import cast

import pytest
from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
from mcap.exceptions import InvalidMagic
from mcap.reader import make_reader
from mcap.writer import Writer as StockWriter
from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory
from mcap_test_helpers import (
    B_FRAME_ACCESS_UNIT,
    KEYFRAME_ACCESS_UNIT,
    KEYFRAME_WITHOUT_AUD,
    NON_KEYFRAME_ACCESS_UNIT,
    NON_KEYFRAME_WITHOUT_AUD,
    ROS2_COMPRESSED_VIDEO_SCHEMA,
    write_compressed_video_mcap,
    write_ros2_compressed_video_mcap,
)

import hflow
from hflow.catalog import content_episode_id
from hflow.checks import required_topics
from hflow.doctor import diagnose
from hflow.format import (
    FFMPEG_VERSION_NOT_USED,
    METADATA_RECORD_EPISODE,
    METADATA_RECORD_PROVENANCE,
    PROVENANCE_KEY_TOPIC_GROUP_PREFIX,
)
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode
from hflow.transform import SourceNotConforming, write_canonical_episode
from hflow.video import estimate_fps_from_log_times


def test_estimate_fps_normal_stream() -> None:
    log_times = [i * 100_000_000 for i in range(10)]
    assert estimate_fps_from_log_times(log_times, topic="/cam") == pytest.approx(10.0)


def test_estimate_fps_rejects_duplicate_timestamps() -> None:
    with pytest.raises(ValueError, match="/stereo"):
        estimate_fps_from_log_times([1000, 1000], topic="/stereo")


def test_estimate_fps_rejects_single_timestamp() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        estimate_fps_from_log_times([1000], topic="/cam")


@pytest.fixture()
def state_only_source(tmp_path: Path) -> Path:
    path = tmp_path / "state_only.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        channel_id = writer.register_channel(topic="/status", message_encoding="json", schema_id=0)
        for index in range(5):
            payload = json.dumps({"ok": True, "index": index}).encode()
            writer.add_message(
                channel_id, log_time=index * 10**9, data=payload, publish_time=index * 10**9
            )
        writer.add_metadata(METADATA_RECORD_EPISODE, {})
        writer.finish()
    return path


def test_transform_preserves_no_schema_sentinel_and_empty_episode_record(
    state_only_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "out.mcap"
    write_canonical_episode(state_only_source, output)
    with output.open("rb") as stream:
        reader = make_reader(stream)
        summary = reader.get_summary()
        assert summary is not None
        (channel,) = summary.channels.values()
        assert channel.schema_id == 0
        record_names = [record.name for record in reader.iter_metadata()]
    assert METADATA_RECORD_EPISODE in record_names


def _write_status_source(path: Path, *, declare_empty_camera: bool) -> Path:
    from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
    from mcap_protobuf.schema import build_file_descriptor_set

    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        if declare_empty_camera:
            image_schema_id = writer.register_schema(
                name="foxglove.CompressedImage",
                encoding="protobuf",
                data=build_file_descriptor_set(CompressedImage).SerializeToString(),
            )
            writer.register_channel(
                topic="/cam", message_encoding="protobuf", schema_id=image_schema_id
            )
        status_channel_id = writer.register_channel(
            topic="/status", message_encoding="json", schema_id=0
        )
        for index in range(3):
            writer.add_message(
                status_channel_id,
                log_time=index * 10**9,
                data=json.dumps({"index": index}).encode(),
                publish_time=index * 10**9,
            )
        writer.finish()
    return path


def test_transform_keeps_a_declared_camera_channel_with_no_messages(tmp_path: Path) -> None:
    """A camera that recorded nothing is still a declared channel (#528).

    Dropping it made the canonical byte-identical to a source that never
    declared the camera, so both got one episode_id, and provenance still
    named the camera's topic group with no channel behind it.
    """
    with_camera = tmp_path / "with-camera.mcap"
    without_camera = tmp_path / "without-camera.mcap"
    write_canonical_episode(
        _write_status_source(tmp_path / "with-camera-source.mcap", declare_empty_camera=True),
        with_camera,
    )
    write_canonical_episode(
        _write_status_source(tmp_path / "without-camera-source.mcap", declare_empty_camera=False),
        without_camera,
    )

    assert content_episode_id(with_camera) != content_episode_id(without_camera)

    with with_camera.open("rb") as stream:
        reader = make_reader(stream)
        summary = reader.get_summary()
        assert summary is not None
        assert summary.statistics is not None
        channels_by_topic = {channel.topic: channel for channel in summary.channels.values()}
        assert set(channels_by_topic) == {"/cam", "/status"}
        camera_channel = channels_by_topic["/cam"]
        assert summary.schemas[camera_channel.schema_id].name == "foxglove.CompressedVideo"
        assert summary.statistics.channel_message_counts.get(camera_channel.id, 0) == 0
        provenance = next(
            record.metadata
            for record in reader.iter_metadata()
            if record.name == METADATA_RECORD_PROVENANCE
        )
    grouped_topics = {
        key.removeprefix(PROVENANCE_KEY_TOPIC_GROUP_PREFIX)
        for key in provenance
        if key.startswith(PROVENANCE_KEY_TOPIC_GROUP_PREFIX)
    }
    assert grouped_topics == set(channels_by_topic)
    # Nothing was transcoded, so ffmpeg is still not an instrument here.
    assert provenance["ffmpeg_version"] == FFMPEG_VERSION_NOT_USED

    with hflow.Episode(with_camera) as episode:
        result = asyncio.run(required_topics(episode, topics=["/cam"]))
    assert result.measurements == {
        "/cam/present": True,
        "/cam/message_count": 0,
        "missing_topic_count": 0,
    }


def _declare_an_empty_camera(source: Path, output: Path, *, empty_topic: str) -> Path:
    """Copy ``source`` and declare one more camera channel that records nothing."""
    with source.open("rb") as source_stream, output.open("wb") as output_stream:
        reader = make_reader(source_stream)
        header = reader.get_header()
        summary = reader.get_summary()
        assert summary is not None
        writer = StockWriter(output_stream)
        writer.start(profile=header.profile, library=header.library)
        schema_ids = {
            schema_id: writer.register_schema(
                name=schema.name, encoding=schema.encoding, data=schema.data
            )
            for schema_id, schema in summary.schemas.items()
        }
        channel_ids = {
            channel_id: writer.register_channel(
                topic=channel.topic,
                message_encoding=channel.message_encoding,
                schema_id=schema_ids[channel.schema_id],
            )
            for channel_id, channel in summary.channels.items()
        }
        camera_channel = next(
            channel for channel in summary.channels.values() if channel.topic != "/joint_states"
        )
        writer.register_channel(
            topic=empty_topic,
            message_encoding=camera_channel.message_encoding,
            schema_id=schema_ids[camera_channel.schema_id],
        )
        for _schema, channel, message in reader.iter_messages(log_time_order=True):
            writer.add_message(
                channel_ids[channel.id],
                log_time=message.log_time,
                data=message.data,
                publish_time=message.publish_time,
                sequence=message.sequence,
            )
        writer.finish()
    return output


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_an_empty_camera_does_not_break_the_checks_and_media_of_populated_ones(
    tmp_path: Path,
) -> None:
    """A declared camera with no messages is skipped, not decoded (#528).

    Keeping the empty channel puts it in ``Episode.cameras``, and every
    consumer that remuxed each camera then asked ffmpeg for a video with no
    frames: ``camera_frame_stats`` and the contact sheet errored, and the
    populated camera beside it lost its results with them.
    """
    from hflow.app import MEDIA_CONTACT_SHEET_STEP_NAME
    from hflow.camera_video import CAMERA_VIDEO_VERSION, camera_video, video_artifact_name
    from hflow.checks import camera_signal_quality

    populated = "/wrist_cam/compressed"
    empty = "/empty_cam/compressed"
    source = _declare_an_empty_camera(
        synthesize_episode(
            tmp_path / "one-camera.mcap",
            SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",), black_segment=None),
        ),
        tmp_path / "with-empty-camera.mcap",
        empty_topic=empty,
    )
    app = hflow.App("empty-camera", data_root=tmp_path / "data")
    app.check(version="1")(camera_signal_quality)
    app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)

    report = asyncio.run(app.test(source, verbose=False))

    with hflow.Episode(report.canonical_path) as episode:
        assert episode.cameras == [empty, populated]
    errors = {run.check.name: run.error for run in report.checks if run.error} | {
        run.enrichment.name: run.error for run in report.enrichments if run.error
    }
    assert errors == {}
    measurements = {
        run.check.name: run.result.measurements for run in report.checks if run.result is not None
    }

    frame_stats = measurements["camera_frame_stats"]
    assert {key for key in frame_stats if key.startswith(f"{empty}/")} == {f"{empty}/message_count"}
    assert frame_stats[f"{empty}/message_count"] == 0
    assert cast(int, frame_stats[f"{populated}/decoded_frame_count"]) > 0
    assert "camera_instrument" in frame_stats

    signal_quality = measurements["camera_signal_quality"]
    assert {key for key in signal_quality if key.startswith(f"{empty}/")} == {
        f"{empty}/signal_frame_count"
    }
    assert signal_quality[f"{empty}/signal_frame_count"] == 0
    assert cast(int, signal_quality[f"{populated}/signal_frame_count"]) > 0

    enrichments = {run.enrichment.name: run for run in report.enrichments}
    video_result = enrichments["camera_video"].result
    assert video_result is not None
    assert set(video_result.artifacts) == {video_artifact_name(populated)}
    assert {key for key in video_result.labels if key.startswith(f"{empty}/")} == {
        f"{empty}/video_frame_count"
    }
    assert video_result.labels[f"{empty}/video_frame_count"] == 0
    assert cast(int, video_result.labels[f"{populated}/video_frame_count"]) > 0

    sheet_result = enrichments[MEDIA_CONTACT_SHEET_STEP_NAME].result
    assert sheet_result is not None
    assert set(sheet_result.artifacts) == {populated}


def test_transform_rejects_nonconforming_passthrough_video(tmp_path: Path) -> None:
    source = tmp_path / "h265.mcap"
    write_compressed_video_mcap(
        source, [("/cam", 10**9, b"\x00\x00\x00\x01\x40junk")], video_format="h265"
    )
    with pytest.raises(SourceNotConforming, match="requires 'h264'"):
        write_canonical_episode(source, tmp_path / "out.mcap")


def test_transform_rejects_passthrough_video_carrying_b_frames(tmp_path: Path) -> None:
    source = tmp_path / "bframe.mcap"
    write_compressed_video_mcap(
        source,
        [("/cam", 1, KEYFRAME_ACCESS_UNIT), ("/cam", 2, B_FRAME_ACCESS_UNIT)],
    )

    with pytest.raises(SourceNotConforming, match=r"/cam.*B-frames"):
        write_canonical_episode(source, tmp_path / "out.mcap")


def test_transform_rejects_each_passthrough_video_channel_starting_mid_gop(
    tmp_path: Path,
) -> None:
    source = tmp_path / "interleaved-mid-gop.mcap"
    write_compressed_video_mcap(
        source,
        [
            ("/cam/left", 1, KEYFRAME_ACCESS_UNIT),
            ("/cam/right", 2, NON_KEYFRAME_ACCESS_UNIT),
            ("/cam/left", 3, NON_KEYFRAME_ACCESS_UNIT),
        ],
    )

    with pytest.raises(SourceNotConforming, match=r"/cam/right.*starts mid-GOP"):
        write_canonical_episode(source, tmp_path / "out.mcap")


def test_transform_accepts_independent_interleaved_passthrough_video_channels(
    tmp_path: Path,
) -> None:
    source = tmp_path / "interleaved-keyframes.mcap"
    expected_payloads = write_compressed_video_mcap(
        source,
        [
            ("/cam/left", 1, KEYFRAME_ACCESS_UNIT),
            ("/cam/right", 2, KEYFRAME_ACCESS_UNIT),
            ("/cam/left", 3, NON_KEYFRAME_ACCESS_UNIT),
            ("/cam/right", 4, NON_KEYFRAME_ACCESS_UNIT),
        ],
    )
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    with output.open("rb") as stream:
        reader = make_reader(stream)
        actual_payloads: dict[str, list[bytes]] = {}
        for _schema, channel, message in reader.iter_messages(log_time_order=True):
            actual_payloads.setdefault(channel.topic, []).append(message.data)
    assert actual_payloads == expected_payloads
    report = diagnose(output)
    assert report.conforming, report.summary()


def test_transform_losslessly_inserts_missing_passthrough_video_auds(tmp_path: Path) -> None:
    source = tmp_path / "missing-auds.mcap"
    original_payloads = write_compressed_video_mcap(
        source,
        [
            ("/cam", 1, KEYFRAME_WITHOUT_AUD),
            ("/cam", 2, NON_KEYFRAME_WITHOUT_AUD),
        ],
    )["/cam"]
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    for original, repaired in _assert_only_an_aud_was_prepended(original_payloads, output):
        assert repaired.timestamp == original.timestamp
        assert repaired.frame_id == original.frame_id
        assert repaired.format == original.format
    report = diagnose(output)
    assert report.conforming, report.summary()


def _assert_only_an_aud_was_prepended(
    original_payloads: list[bytes], output: Path
) -> list[tuple[CompressedVideo, CompressedVideo]]:
    """Pair each source message with its output and check the 6-byte AUD repair.

    Returns the ``(original, repaired)`` pairs for any further field checks.
    """
    with output.open("rb") as stream:
        output_payloads = [
            message.data for _schema, _channel, message in make_reader(stream).iter_messages()
        ]
    original_messages = [CompressedVideo.FromString(payload) for payload in original_payloads]
    output_messages = [CompressedVideo.FromString(payload) for payload in output_payloads]
    pairs = list(zip(original_messages, output_messages, strict=True))
    for original, repaired in pairs:
        assert bytes(repaired.data).endswith(bytes(original.data))
        assert len(repaired.data) == len(original.data) + 6
    return pairs


def _provenance_of(episode: Path) -> dict[str, str]:
    with episode.open("rb") as stream:
        for record in make_reader(stream).iter_metadata():
            if record.name == METADATA_RECORD_PROVENANCE:
                return dict(record.metadata)
    raise AssertionError(f"{episode} carries no {METADATA_RECORD_PROVENANCE} record")


def test_transform_repairs_auds_without_refusing_irregular_passthrough_gop(
    tmp_path: Path,
) -> None:
    source = tmp_path / "irregular-gop-missing-auds.mcap"
    original_payloads = write_compressed_video_mcap(
        source,
        [
            ("/cam", 0, KEYFRAME_WITHOUT_AUD),
            ("/cam", 100_000_000, NON_KEYFRAME_WITHOUT_AUD),
            ("/cam", 200_000_000, KEYFRAME_WITHOUT_AUD),
        ],
    )["/cam"]
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    _assert_only_an_aud_was_prepended(original_payloads, output)

    # A keyframe every two frames IS a regular cadence. Before the transform
    # measured it, the doctor compared this stream against the encoder's
    # configured gop_seconds, which no pass-through copy ever applied, and
    # reported the disagreement as the stream's fault (#376).
    report = diagnose(output)
    assert [
        finding for finding in report.findings if finding.code == "video-keyframe-cadence"
    ] == []


def test_doctor_still_reports_a_genuinely_irregular_passthrough_cadence(tmp_path: Path) -> None:
    """Measuring the cadence must not turn the check into a rubber stamp.

    Keyframes at message 0, 2, 4 and then 5: the median interval is still two
    frames, so the stamp is 0.2 s, and the frame that breaks step is reported
    against the stream's own cadence rather than against a configured value.
    """
    source = tmp_path / "irregular-gop.mcap"
    write_compressed_video_mcap(
        source,
        [
            (
                "/cam",
                index * 100_000_000,
                KEYFRAME_ACCESS_UNIT if keyframe else NON_KEYFRAME_ACCESS_UNIT,
            )
            for index, keyframe in enumerate([True, False, True, False, True, True])
        ],
    )
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    provenance = _provenance_of(output)
    assert provenance["keyframe-interval//cam"] == "0.2"
    report = diagnose(output)
    cadence_findings = [
        finding for finding in report.findings if finding.code == "video-keyframe-cadence"
    ]
    assert cadence_findings
    assert any(
        "message 5: is_keyframe=True, expected False" in finding.message
        for finding in cadence_findings
    )


def test_doctor_checks_no_cadence_on_a_copied_channel_with_one_keyframe(tmp_path: Path) -> None:
    """A recorder's keyframe interval can outlast the episode it was cut into.

    One keyframe states no interval, so the transform stamps none. The forty
    frames here span four of the encoder's one-second groups, but that target
    belongs to an encoder that never ran on this copy.
    """
    source = tmp_path / "one-keyframe.mcap"
    write_compressed_video_mcap(
        source,
        [
            (
                "/cam",
                index * 100_000_000,
                KEYFRAME_ACCESS_UNIT if index == 0 else NON_KEYFRAME_ACCESS_UNIT,
            )
            for index in range(40)
        ],
    )
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    provenance = _provenance_of(output)
    assert provenance["ffmpeg_version"] == FFMPEG_VERSION_NOT_USED
    assert provenance["gop_seconds"] == "1"
    assert "keyframe-interval//cam" not in provenance
    report = diagnose(output)
    assert report.conforming, report.summary()


def test_transform_still_rejects_undelimited_video_starting_mid_gop(tmp_path: Path) -> None:
    source = tmp_path / "undelimited-mid-gop.mcap"
    write_compressed_video_mcap(source, [("/cam", 1, NON_KEYFRAME_WITHOUT_AUD)])

    with pytest.raises(SourceNotConforming, match="starts mid-GOP"):
        write_canonical_episode(source, tmp_path / "out.mcap")


def test_transform_and_doctor_reject_multiple_pictures_without_auds(tmp_path: Path) -> None:
    source = tmp_path / "two-pictures-without-auds.mcap"
    write_compressed_video_mcap(
        source, [("/cam", 1, KEYFRAME_WITHOUT_AUD + NON_KEYFRAME_WITHOUT_AUD)]
    )

    with pytest.raises(SourceNotConforming, match="message contains 2 pictures"):
        write_canonical_episode(source, tmp_path / "out.mcap")

    report = diagnose(source)
    assert "video-multiple-access-units" in {finding.code for finding in report.findings}


def test_transform_inserts_missing_aud_into_ros2_video(tmp_path: Path) -> None:
    source = tmp_path / "ros2-missing-aud.mcap"
    write_ros2_compressed_video_mcap(source, KEYFRAME_WITHOUT_AUD, log_time=1)
    output = tmp_path / "out.mcap"

    write_canonical_episode(source, output)

    with output.open("rb") as stream:
        schema, channel, message = next(make_reader(stream).iter_messages())
        assert schema is not None
        decode = Ros2DecoderFactory().decoder_for(channel.message_encoding, schema)
        assert decode is not None
        repaired = decode(message.data)
    assert channel.message_encoding == "cdr"
    assert bytes(repaired.data).endswith(KEYFRAME_WITHOUT_AUD)
    assert len(repaired.data) == len(KEYFRAME_WITHOUT_AUD) + 6
    assert repaired.frame_id == "cam"
    assert repaired.format == "h264"


@pytest.mark.parametrize("encoding", ["protobuf", "cdr"])
@pytest.mark.parametrize(
    "data", [KEYFRAME_ACCESS_UNIT, KEYFRAME_WITHOUT_AUD], ids=["conforming", "repaired"]
)
def test_transform_preserves_every_field_of_passthrough_video_messages(
    tmp_path: Path, encoding: str, data: bytes
) -> None:
    source = tmp_path / "passthrough-video.mcap"
    if encoding == "protobuf":
        write_compressed_video_mcap(source, [("/cam", 1, data)])
    else:
        write_ros2_compressed_video_mcap(
            source,
            data,
            log_time=1,
            schema_text=ROS2_COMPRESSED_VIDEO_SCHEMA.replace(
                "string frame_id", "string frame_id\nstring original"
            ),
            original="source-recorder",
        )

    output = tmp_path / "out.mcap"
    write_canonical_episode(source, output)

    with output.open("rb") as stream:
        schema, channel, message = next(make_reader(stream).iter_messages())
        assert schema is not None
    if encoding == "protobuf":
        written = CompressedVideo.FromString(message.data)
    else:
        decode = Ros2DecoderFactory().decoder_for(channel.message_encoding, schema)
        assert decode is not None
        written = decode(message.data)
        assert written.original == "source-recorder"
    assert bytes(written.data).endswith(KEYFRAME_WITHOUT_AUD)
    assert written.format == "h264"
    assert written.frame_id == "cam"
    report = diagnose(output)
    assert report.conforming, report.summary()


def test_sources_with_the_same_basename_get_distinct_artifact_paths(tmp_path: Path) -> None:
    first_source = synthesize_episode(
        tmp_path / "robot-a" / "run.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=(), task="task-a"),
    )
    second_source = synthesize_episode(
        tmp_path / "robot-b" / "run.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=(), task="task-b"),
    )
    app = hflow.App("artifact-identity", data_root=tmp_path / "data", default_checks=())

    first_report = asyncio.run(app.process(first_source, record=False, stages={hflow.Stage.SYNC}))
    first_canonical_bytes = first_report.canonical_path.read_bytes()
    second_report = asyncio.run(app.process(second_source, record=False, stages={hflow.Stage.SYNC}))

    assert first_report.canonical_path != second_report.canonical_path
    assert first_report.canonical_path.read_bytes() == first_canonical_bytes


@pytest.mark.parametrize("replace_file", [False, True], ids=["in-place", "replacement"])
def test_catalog_identifies_canonical_bytes_after_a_check_changes_the_file(
    state_only_source: Path, tmp_path: Path, replace_file: bool
) -> None:
    app = hflow.App("catalog-identity", data_root=tmp_path / "data", default_checks=())
    replacement = tmp_path / "replacement.mcap"
    source_uri = app.source_identity(state_only_source)
    write_canonical_episode(state_only_source, replacement, source_uri=source_uri.upper())
    replacement_bytes = replacement.read_bytes()

    @app.check(version="1")
    async def change_file(episode: hflow.Episode) -> hflow.CheckResult:
        path = episode.path
        original = path.stat()
        assert original.st_size == len(replacement_bytes)
        assert path.read_bytes() != replacement_bytes
        if replace_file:
            replacement.replace(path)
        else:
            path.write_bytes(replacement_bytes)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        return hflow.CheckResult()

    report = asyncio.run(app.process(state_only_source))
    assert not report.has_errors
    assert report.catalog_entry is not None
    assert report.catalog_entry.episode_id == hashlib.sha256(replacement_bytes).hexdigest()[:16]


def test_failed_sync_clears_completion_proof_and_blocks_later_stages(tmp_path: Path) -> None:
    source = synthesize_episode(
        tmp_path / "source.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
    )
    app = hflow.App("sync-proof", data_root=tmp_path / "data", default_checks=())
    successful_report = asyncio.run(app.process(source, record=False, stages={hflow.Stage.SYNC}))
    previous_canonical_bytes = successful_report.canonical_path.read_bytes()

    source.write_bytes(b"not an mcap file")
    with pytest.raises(InvalidMagic):
        asyncio.run(app.process(source, record=False, stages={hflow.Stage.SYNC}))

    # Atomic publication preserves the last valid artifact, but its missing
    # completion marker prevents a later stage from mistaking it for this run.
    assert successful_report.canonical_path.read_bytes() == previous_canonical_bytes
    with pytest.raises(FileNotFoundError, match="sync completion marker"):
        asyncio.run(app.process(source, record=False, stages={hflow.Stage.META}))


def test_check_returning_wrong_type_is_an_error_not_a_crash(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = synthesize_episode(
        tmp_path / "episode.mcap", SyntheticEpisodeSpec(duration_s=2.0, cameras=())
    )
    app = hflow.App("boundary", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1")
    async def returns_a_dict(ep: hflow.Episode) -> hflow.CheckResult:
        # Deliberate misuse: the cast smuggles a dict past the type checker,
        # which is exactly what un-typechecked user code would do.
        return cast(hflow.CheckResult, {"black_pct": 1.0})

    @app.check(version="1")
    async def well_behaved(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"ran": True})

    report = asyncio.run(app.test(source, verbose=False))
    by_name = {run.check.name: run for run in report.checks}
    assert by_name["returns_a_dict"].status == hflow.CheckStatus.ERROR
    assert by_name["returns_a_dict"].error is not None
    assert "expected hflow.CheckResult" in by_name["returns_a_dict"].error
    assert by_name["well_behaved"].status == hflow.CheckStatus.MEASURED
    assert report.has_errors
    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert "returns_a_dict" in record.getMessage()
    assert str(report.canonical_path) in record.getMessage()
    assert "expected hflow.CheckResult" in record.getMessage()


_ERROR_LOOP_SCRIPT = """\
import asyncio
import sys
from pathlib import Path
{configure_logging}
import hflow

source = Path(sys.argv[1])
app = hflow.App("error-loop", data_root=source.parent / "data", default_checks=())

@app.check(version="1", critical=True)
async def exploding(ep: hflow.Episode) -> hflow.CheckResult:
    raise RuntimeError("intentional probe failure")

completed = 0
for index in range(3):
    episode = source.with_name(f"episode_{{index}}.mcap")
    episode.write_bytes(source.read_bytes())
    report = asyncio.run(app.process(episode))
    assert report.has_errors
    assert not report.quarantined
    completed += 1
assert completed == 3
"""


def _run_error_loop(source: Path, *, configure_logging: str) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(_ERROR_LOOP_SCRIPT).format(configure_logging=configure_logging)
    return subprocess.run(
        [sys.executable, "-c", script, str(source)], capture_output=True, text=True, check=False
    )


def test_direct_process_loop_stays_silent_without_logging_configuration(tmp_path: Path) -> None:
    """An unconfigured host gets nothing on its streams (#586).

    Before the package-level NullHandler this leaked three check failures to
    stderr through Python's lastResort handler, which is the library printing
    behind its host's back. The errors did not go missing: the loop below
    asserts ``report.has_errors`` on every episode, so the programmatic signal
    is what carries them, and the next test proves a host that asks for the
    records still receives them.
    """
    result = _run_error_loop(_state_only_episode(tmp_path), configure_logging="")

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_direct_process_loop_logs_errors_once_the_host_configures_a_handler(
    tmp_path: Path,
) -> None:
    """Silence is the default, not a gag: propagation still reaches a handler."""
    result = _run_error_loop(
        _state_only_episode(tmp_path),
        configure_logging=(
            "import logging\n"
            "logging.basicConfig(level=logging.WARNING, format='%(name)s %(message)s')"
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr.count("RuntimeError: intentional probe failure") == 3
    assert result.stderr.count("exploding") == 3
    for index in range(3):
        assert f"episode_{index}" in result.stderr
    # The host's own format string carries the logger name, so the records
    # arrive under hflow.* rather than as anonymous text.
    assert "hflow." in result.stderr
    assert "Traceback" not in result.stderr


def _state_only_episode(tmp_path: Path) -> Path:
    """A cheap episode with no cameras, so no ffmpeg runs."""
    return synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=()),
    )


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("prefix", ["Camera", "ÉCamera"])
def test_one_check_with_case_colliding_measurement_keys_is_refused(
    tmp_path: Path, record: bool, prefix: str
) -> None:
    app = hflow.App("case-collision", data_root=tmp_path / "data", default_checks=())
    first_key = f"/{prefix}/score"
    second_key = first_key.replace("Camera", "camera")

    @app.check(version="1")
    async def scores(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={first_key: 0.1, second_key: 0.9})

    with pytest.raises(ValueError, match=r"measurement keys.*collide") as failure:
        asyncio.run(app.process(_state_only_episode(tmp_path), record=record))

    message = str(failure.value)
    assert repr(first_key) in message
    assert repr(second_key) in message
    assert "Rename" in message
    assert list((tmp_path / "data" / "catalog").rglob("*.parquet")) == []


def test_two_checks_recording_one_measurement_key_are_refused(tmp_path: Path) -> None:
    """Every step of one run shares its fingerprint and timestamp, so a shared
    key is a tie the catalog resolves arbitrarily -- one step's value silently
    disappears. Refuse it where it is still fixable.
    """
    app = hflow.App("key-collision", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1")
    async def first(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"shared_count": 1})

    @app.check(version="1")
    async def second(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"shared_count": 2})

    with pytest.raises(ValueError, match="same measurement key") as failure:
        asyncio.run(app.test(_state_only_episode(tmp_path), verbose=False))
    message = str(failure.value)
    assert "'shared_count'" in message
    assert "'first'" in message
    assert "'second'" in message
    # The suggested fix is pasteable, so it has to parse as written.
    suggestion = message.split("Namespacing looks like:", 1)[1]
    compile(textwrap.dedent(suggestion).strip(), "<suggestion>", "exec")


def test_a_check_and_an_enrichment_label_collision_is_refused(tmp_path: Path) -> None:
    """Checks and enrichment labels share one measurement-key namespace."""
    app = hflow.App("key-collision-enrich", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1")
    async def measures(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"overlap": 1})

    @app.enrich(version="1")
    def labels(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"overlap": 2})

    with pytest.raises(ValueError, match="same measurement key"):
        asyncio.run(app.test(_state_only_episode(tmp_path), verbose=False))


def test_a_refused_collision_records_nothing(tmp_path: Path) -> None:
    """The guard runs before the append, so a refused run leaves no row behind.

    Recorded on purpose: ``record=True`` is what ``process`` defaults to and
    what every DAG batch uses, so testing the non-recording path would prove
    the ordering only by implication.
    """
    app = hflow.App("key-collision-record", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1")
    async def left(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"same": 1.0})

    @app.check(version="1")
    async def right(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"same": 2.0})

    with pytest.raises(ValueError, match="same measurement key"):
        asyncio.run(app.process(_state_only_episode(tmp_path), record=True))

    catalog_root = tmp_path / "data" / "catalog"
    assert list(catalog_root.rglob("*.parquet")) == []


def test_two_steps_may_share_a_tag(tmp_path: Path) -> None:
    """Tags carry check_name and have no per-key latest ranking, so sharing one
    loses nothing -- the guard must not overreach into them.
    """
    app = hflow.App("shared-tag", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1")
    async def first(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"first_count": 1}, tags=["reviewed"])

    @app.check(version="1")
    async def second(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"second_count": 2}, tags=["reviewed"])

    report = asyncio.run(app.test(_state_only_episode(tmp_path), verbose=False))
    assert not report.has_errors


def _check_requiring_topics(ep: hflow.Episode, *, topics: list[str]) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"n": len(topics)})


def _check_without_an_episode() -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"n": 1})


def _check_taking_only_kwargs(**kwargs: object) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"n": len(kwargs)})


async def _check_with_an_optional_topic(
    ep: hflow.Episode, *, topics: tuple[str, ...] = ("/joint_states",)
) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"n": len(topics)})


async def _check_taking_varargs(*args: object) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"n": len(args)})


@pytest.mark.parametrize(
    ("check_function", "message"),
    [
        pytest.param(_check_requiring_topics, "topics", id="required-extra-parameter"),
        pytest.param(_check_without_an_episode, "cannot accept the episode", id="no-episode"),
        pytest.param(_check_taking_only_kwargs, "cannot accept the episode", id="only-kwargs"),
    ],
)
def test_a_check_the_runtime_cannot_call_fails_at_registration(
    check_function: object, message: str
) -> None:
    app = hflow.App("signature-guard", data_root=Path("/tmp"), default_checks=())

    with pytest.raises(ValueError, match=message):
        app.check(version="1")(cast(hflow.steps.CheckFunction, check_function))

    assert app.checks == []


@pytest.mark.parametrize(
    ("check_function", "expected_name"),
    [
        pytest.param(
            _check_with_an_optional_topic,
            "_check_with_an_optional_topic",
            id="optional-extra-parameter",
        ),
        pytest.param(_check_taking_varargs, "_check_taking_varargs", id="varargs"),
    ],
)
def test_a_check_the_runtime_can_call_registers(
    check_function: hflow.steps.CheckFunction, expected_name: str
) -> None:
    app = hflow.App("signature-accepted", data_root=Path("/tmp"), default_checks=())

    app.check(version="1")(check_function)

    assert [check.name for check in app.checks] == [expected_name]


def test_check_whose_episode_parameter_has_a_default_registers_and_runs() -> None:
    """A default on the episode parameter does not stop it receiving the episode.

    The check is called as ``function(canonical_episode)``, so the default is
    never used and the signature is satisfiable. An earlier form of the
    accepts-the-episode test skipped every defaulted positional parameter
    before claiming the episode's slot, which rejected this at registration
    even though it had always worked.
    """
    app = hflow.App("signature-defaulted-episode", data_root=Path("/tmp"), default_checks=())

    @app.check(version="1")
    async def defaulted_episode(episode: hflow.Episode | None = None) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"episode_arrived": episode is not None})

    assert {check.name for check in app.checks} == {"defaulted_episode"}
    # Registration is the regression, but assert it is callable the way the
    # runtime calls it, so the test fails if the call convention ever changes.
    assert asyncio.run(defaulted_episode(cast(hflow.Episode, object()))).measurements == {
        "episode_arrived": True
    }


@pytest.mark.parametrize("step_kind", ["enrichment", "derived channel"])
def test_enrichments_and_derives_reject_unsatisfiable_signatures(step_kind: str) -> None:
    """The same guard as checks: all three are called with one Episode.

    #86 and #93 fixed this for ``app.check(version="1")`` only, leaving the two
    structurally identical registration paths accepting a signature the
    runtime could never call.
    """
    app = hflow.App(f"guard-{step_kind.split()[0]}", data_root=Path("/tmp"), default_checks=())

    def needs_topics(episode: hflow.Episode, *, topics: list[str]) -> object:
        return None

    def takes_nothing() -> object:
        return None

    def register(function: object) -> None:
        if step_kind == "enrichment":
            app.enrich(version="1", name="guarded")(cast(hflow.steps.EnrichmentFunction, function))
        else:
            app.derive("/derived", version="1")(cast(hflow.steps.DerivedFunction, function))

    with pytest.raises(ValueError, match="topics"):
        register(needs_topics)
    with pytest.raises(ValueError, match="cannot accept the episode"):
        register(takes_nothing)
    assert app.enrichments == []
    assert app.derived == []


def test_wrapper_example_binds_every_missing_parameter() -> None:
    """The example is meant to be pasted, so it must bind all of them.

    Binding only the first left a snippet that still raised TypeError on the
    second parameter.
    """
    app = hflow.App("wrapper-example", data_root=Path("/tmp"), default_checks=())

    def two_missing(
        episode: hflow.Episode, *, topics: list[str], threshold: float
    ) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"n": len(topics) + threshold})

    with pytest.raises(ValueError, match="required parameter") as raised:
        app.check(version="1")(cast(hflow.steps.CheckFunction, two_missing))
    message = str(raised.value)
    assert "threshold=..." in message
    assert "topics=..." in message


def test_registration_accepts_a_partial_with_an_explicit_version() -> None:
    app = hflow.App("partial-registration", data_root=Path("/tmp"), default_checks=())
    bound = functools.partial(hflow.checks.action_rate, topics=["/joint_states"])

    app.check(version="action-rate-v2", name="bound")(bound)

    assert {check.name for check in app.checks} == {"bound"}
    assert app.checks[0].version == "action-rate-v2"


def test_explicit_version_supports_opaque_callable_configuration() -> None:
    class OpaqueClient:
        pass

    async def scored_by_client(episode: hflow.Episode, *, client: object) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"ok": client is not None})

    app = hflow.App("opaque-registration", data_root=Path("/tmp"), default_checks=())
    bound = functools.partial(scored_by_client, client=OpaqueClient())

    app.check(version="vendor-model-v2", name="opaque")(bound)

    assert app.checks[0].version == "vendor-model-v2"


def test_step_version_changes_only_when_the_author_bumps_it() -> None:
    async def before_refactor(_episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"n": 0})

    async def after_refactor(_episode: hflow.Episode) -> hflow.CheckResult:
        running_total = 0
        return hflow.CheckResult(measurements={"n": running_total})

    before = hflow.App("before", data_root=Path("/tmp"), default_checks=())
    before.check(version="3", name="owned")(before_refactor)
    after = hflow.App("after", data_root=Path("/tmp"), default_checks=())
    after.check(version="3", name="owned")(after_refactor)
    bumped = hflow.App("bumped", data_root=Path("/tmp"), default_checks=())
    bumped.check(version="4", name="owned")(after_refactor)

    assert before.checks[0].version == after.checks[0].version
    assert bumped.checks[0].version != before.checks[0].version


def test_contract_step_versions_are_stable_and_change_with_the_contract() -> None:
    first_contract = {
        "model": "vision-model",
        "prompt": "count the hands",
        "labels": ["zero", "one", "two"],
        "settings": {"temperature": 0.0, "max_tokens": 64},
    }
    equivalent_contract_with_different_container_order = {
        "settings": {"max_tokens": 64, "temperature": 0.0},
        "labels": ("zero", "one", "two"),
        "prompt": "count the hands",
        "model": "vision-model",
    }
    changed_contract = {**first_contract, "prompt": "count visible hands"}

    first_version = hflow.step_version_from_contract("hand-count-v1", first_contract)
    equivalent_version = hflow.step_version_from_contract(
        "hand-count-v1",
        equivalent_contract_with_different_container_order,
    )
    changed_version = hflow.step_version_from_contract("hand-count-v1", changed_contract)

    assert first_version == equivalent_version
    assert changed_version != first_version
    assert str(first_version).startswith("hand-count-v1-")
    assert len(hflow.fingerprint_contract(first_contract)) == 64


@pytest.mark.parametrize("unsupported_value", (float("nan"), Path("prompt.txt")))
def test_contract_fingerprints_refuse_values_outside_canonical_json(
    unsupported_value: object,
) -> None:
    with pytest.raises((TypeError, ValueError), match=r"contract value at \$\.value"):
        hflow.fingerprint_contract({"value": unsupported_value})


def test_all_step_registration_surfaces_reject_invalid_versions() -> None:
    app = hflow.App("versions", data_root=Path("/tmp"), default_checks=())

    with pytest.raises(ValueError, match="must not be empty"):
        app.check(version="")
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        app.enrich(version=" 1")
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        app.derive("/derived", version="1 ")


def test_non_sync_stages_never_fetch_the_raw_source(tmp_path: Path) -> None:
    """Relabel on a fresh worker must not download the (possibly huge) raw file.

    Proven behaviorally: after a full run, the remote source object is
    DELETED; a labels-only rerun still succeeds because it reads only the
    canonical episode and the sync-completion marker.
    """
    from hflow.storage import BucketStorageRoot

    pytest.importorskip("obstore")
    remote_dir = tmp_path / "bucket"
    remote_dir.mkdir()
    data_root = BucketStorageRoot(f"file://{remote_dir}", mirror=tmp_path / "mirror-a")
    episode_file = synthesize_episode(
        tmp_path / "e.mcap", SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0)
    )
    data_root.publish(episode_file, "landing/e.mcap")

    app = hflow.App("fetchless", data_root=data_root, default_checks=())
    asyncio.run(app.process("landing/e.mcap", record=True))

    data_root.delete("landing/e.mcap")
    # A different worker: same bucket, fresh mirror (no cached source).
    fresh_root = BucketStorageRoot(f"file://{remote_dir}", mirror=tmp_path / "mirror-b")
    relabel_app = hflow.App("fetchless", data_root=fresh_root, default_checks=())
    report = asyncio.run(
        relabel_app.process("landing/e.mcap", record=True, stages={hflow.Stage.LABELS})
    )
    assert report.stamps.pipeline_version


def test_missing_artifact_is_the_steps_error_not_the_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:

    episode_file = synthesize_episode(
        tmp_path / "e.mcap", SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0)
    )
    app = hflow.App("artifact-crash", data_root=tmp_path / "data", default_checks=())

    written_artifact = tmp_path / "written.txt"
    written_artifact.write_text("real output")

    @app.enrich(version="1")
    def declares_a_ghost(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(
            labels={"ghost_step_label": "kept"},
            artifacts={
                "ghost": tmp_path / "never-written.png",
                "second_ghost": tmp_path / "also-missing.png",
                "written": written_artifact,
            },
        )

    @app.enrich(version="1")
    def completes_normally(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"sibling_step_label": "kept"})

    report = asyncio.run(app.process(episode_file, record=True))
    enrichment_run, sibling_run = report.enrichments
    assert enrichment_run.status is hflow.CheckStatus.ERROR
    error = enrichment_run.error
    assert error is not None
    assert error.index("never-written.png") < error.index("also-missing.png")
    assert Path(enrichment_run.artifact_uris["written"]).read_text() == "real output"
    assert "ghost" not in enrichment_run.artifact_uris
    assert sibling_run.status is hflow.CheckStatus.MEASURED
    assert report.catalog_entry is not None
    assert report.catalog_entry.written
    connection = hflow.open_catalog_connection(app.workspace.catalog_root)
    try:
        cataloged = dict(
            connection.execute(
                "SELECT key, value_text FROM measurements_latest WHERE episode_id = ?",
                [report.catalog_entry.episode_id],
            ).fetchall()
        )
    finally:
        connection.close()
    assert cataloged["ghost_step_label"] == "kept"
    assert cataloged["sibling_step_label"] == "kept"
    assert cataloged["artifact/written"] == enrichment_run.artifact_uris["written"]
    assert "artifact/ghost" not in cataloged
    assert report.has_errors
    assert not report.quarantined
    first_error, second_error = caplog.records
    assert "also-missing.png" in second_error.getMessage()
    assert first_error.levelno == logging.ERROR
    assert "declares_a_ghost" in first_error.getMessage()
    assert str(report.canonical_path) in first_error.getMessage()
    assert "FileNotFoundError:" in first_error.getMessage()
    assert "never-written.png" in first_error.getMessage()
    assert "Traceback" not in first_error.getMessage()
    assert capsys.readouterr().out == ""


def test_source_identity_is_stable_across_vantage_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every spelling of one data-root episode shares one identity and run dir.

    This is the host-vs-container case: /opt/airflow/data/landing/e.mcap in
    the runtime, ./data/landing/e.mcap on the host, and the bare key accepted
    by ingest are the same episode.
    """

    data_root = tmp_path / "data"
    episode_file = synthesize_episode(
        data_root / "landing" / "e.mcap",
        SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0),
    )
    app = hflow.App("vantage", data_root=data_root, default_checks=())
    monkeypatch.chdir(tmp_path)

    assert {
        app.source_identity("landing/e.mcap"),
        app.source_identity(Path("data") / "landing/e.mcap"),
        app.source_identity(episode_file.resolve()),
    } == {"landing/e.mcap"}

    full_report = asyncio.run(app.process(episode_file.resolve(), record=True))

    relative_app = hflow.App("vantage", data_root=Path("data"), default_checks=())
    prefixed_report = asyncio.run(
        relative_app.process("data/landing/e.mcap", record=True, stages={hflow.Stage.LABELS})
    )
    episode_file.unlink()

    assert relative_app.source_identity("landing/e.mcap") == "landing/e.mcap"
    bare_report = asyncio.run(
        relative_app.process("landing/e.mcap", record=True, stages={hflow.Stage.LABELS})
    )

    assert prefixed_report.canonical_path.resolve() == full_report.canonical_path.resolve()
    assert bare_report.canonical_path.resolve() == full_report.canonical_path.resolve()


def test_source_identity_refuses_two_different_relative_local_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root_source = tmp_path / "data" / "landing" / "e.mcap"
    cwd_source = tmp_path / "landing" / "e.mcap"
    data_root_source.parent.mkdir(parents=True)
    cwd_source.parent.mkdir(parents=True)
    data_root_source.write_bytes(b"data-root recording")
    cwd_source.write_bytes(b"working-directory recording")
    monkeypatch.chdir(tmp_path)

    app = hflow.App("ambiguous", data_root=tmp_path / "data", default_checks=())

    with pytest.raises(ValueError, match=r"relative source reference.*is ambiguous"):
        app.source_identity("landing/e.mcap")


def test_vanished_cwd_relative_source_keeps_its_persisted_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root-key fallback must not rename a prior outside-root source."""

    source = synthesize_episode(
        tmp_path / "external" / "e.mcap",
        SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0),
    )
    monkeypatch.chdir(tmp_path)
    app = hflow.App("outside-root", data_root=tmp_path / "data", default_checks=())
    full_report = asyncio.run(app.process("external/e.mcap", record=True))
    expected_identity = str(source.resolve())
    source.unlink()

    assert app.source_identity("external/e.mcap") == expected_identity
    relabel_report = asyncio.run(
        app.process("external/e.mcap", record=True, stages={hflow.Stage.LABELS})
    )
    assert relabel_report.canonical_path.resolve() == full_report.canonical_path.resolve()
