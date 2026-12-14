"""The canonical episode format as an executable conformance check."""

import io
import logging
import os
import sys
from pathlib import Path

import pytest
from episode_test_helpers import synthesize_canonical_episode
from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
from mcap.writer import Writer as StockWriter
from mcap_protobuf.schema import build_file_descriptor_set
from mcap_test_helpers import (
    KEYFRAME_ACCESS_UNIT,
    NON_KEYFRAME_ACCESS_UNIT,
    write_compressed_video_mcap,
    write_ros2_compressed_video_mcap,
)

from hflow.cli import main as cli_main
from hflow.doctor import DiagnosticCode, DiagnosticLevel, _unreadable_message, diagnose
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode


@pytest.fixture(scope="module")
def canonical_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synthesize_canonical_episode(
        tmp_path_factory.mktemp("doctor"), SyntheticEpisodeSpec(duration_s=4.0)
    )


def test_transform_output_is_conforming(canonical_episode: Path) -> None:
    report = diagnose(canonical_episode)
    assert report.conforming, report.summary()
    assert "CONFORMING" in report.summary()


def test_raw_input_recording_is_not_conforming(tmp_path: Path) -> None:
    source = synthesize_episode(tmp_path / "raw.mcap", SyntheticEpisodeSpec(duration_s=2.0))
    report = diagnose(source)
    assert not report.conforming
    codes = {finding.code for finding in report.findings}
    assert "missing-provenance" in codes


def test_unsupported_video_encoding_is_reported_not_corrupt(tmp_path: Path) -> None:
    """An encoding outside hflow's supported decoder set stops video checks
    on that topic, but the finding says exactly that instead of asserting
    corrupt chunk or bad CRC. Real path: json encoding, which neither the
    ros2 nor the protobuf decoder factory handles (#460)."""
    path = tmp_path / "unsupported_encoding.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo",
            encoding="protobuf",
            data=build_file_descriptor_set(CompressedVideo).SerializeToString(),
        )
        channel_id = writer.register_channel(
            topic="/cam", message_encoding="json", schema_id=schema_id
        )
        writer.add_message(channel_id, log_time=10**9, data=b"{}", publish_time=10**9)
        writer.finish()

    report = diagnose(path)

    codes = {finding.code for finding in report.findings}
    assert "video-encoding-unsupported" in codes
    encoding_finding = next(
        finding for finding in report.findings if finding.code == "video-encoding-unsupported"
    )
    assert "/cam" in encoding_finding.message
    assert "no available decoder handles" in encoding_finding.message
    assert "video checks cannot run" in encoding_finding.message
    assert not any(finding.code == "read-failed" for finding in report.findings)


def test_video_channel_with_missing_schema_is_reported_not_corrupt(tmp_path: Path) -> None:
    """A channel naming a schema id the file does not carry is a real defect,
    but a missing record is not a damaged chunk: it gets its own finding, the
    reader never KeyErrors on it, and a healthy sibling topic on the same
    file is still fully checked (#460)."""
    path = tmp_path / "missing_schema.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(
            name="foxglove.CompressedVideo",
            encoding="protobuf",
            data=build_file_descriptor_set(CompressedVideo).SerializeToString(),
        )
        broken_channel_id = writer.register_channel(
            topic="/broken-cam", message_encoding="protobuf", schema_id=99
        )
        good_channel_id = writer.register_channel(
            topic="/good-cam", message_encoding="protobuf", schema_id=schema_id
        )
        writer.add_message(broken_channel_id, log_time=10**9, data=b"payload", publish_time=10**9)
        message = CompressedVideo()
        message.timestamp.FromNanoseconds(10**9)
        message.frame_id = "cam"
        message.data = b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x41\xa8"
        message.format = "h264"
        writer.add_message(
            good_channel_id, log_time=10**9, data=message.SerializeToString(), publish_time=10**9
        )
        writer.finish()

    report = diagnose(path)

    codes = {finding.code for finding in report.findings}
    assert "channel-schema-missing" in codes
    schema_finding = next(
        finding for finding in report.findings if finding.code == "channel-schema-missing"
    )
    assert "/broken-cam" in schema_finding.message
    assert "no schema record" in schema_finding.message
    assert not any(finding.code == "read-failed" for finding in report.findings)
    # The healthy sibling is still video-checked: its payload is a deliberate
    # B picture, so the video path must have run and classified it.
    b_finding = next(finding for finding in report.findings if finding.code == "video-b-picture")
    assert "/good-cam" in b_finding.message


def test_chunk_with_missing_channel_is_reported_not_crash(tmp_path: Path) -> None:
    """A chunk index referencing a channel id the file does not carry in its
    summary is a real defect, but it gets its own finding, never raises KeyError,
    and reports chunk-channel-missing (#620)."""
    bad_path = tmp_path / "missing_channel.mcap"
    good_path = tmp_path / "valid.mcap"

    with bad_path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(name="json", encoding="json", data=b"{}")
        valid_channel_id = writer.register_channel(
            topic="/valid", message_encoding="json", schema_id=schema_id
        )
        writer.add_message(valid_channel_id, log_time=10**9, data=b"{}", publish_time=10**9)
        writer.add_message(99, log_time=10**9, data=b"{}", publish_time=10**9)
        writer.add_metadata(
            "provenance/v1",
            {"group//valid": "state", "schema_version": "1", "pipeline_version": "1"},
        )
        writer.finish()

    with good_path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(name="json", encoding="json", data=b"{}")
        valid_channel_id = writer.register_channel(
            topic="/valid", message_encoding="json", schema_id=schema_id
        )
        writer.add_message(valid_channel_id, log_time=10**9, data=b"{}", publish_time=10**9)
        writer.add_metadata(
            "provenance/v1",
            {"group//valid": "state", "schema_version": "1", "pipeline_version": "1"},
        )
        writer.finish()

    report = diagnose(bad_path)
    assert not report.conforming
    codes = {finding.code for finding in report.findings}
    assert "chunk-channel-missing" in codes
    assert "read-failed" in codes
    missing_finding = next(
        finding for finding in report.findings if finding.code == "chunk-channel-missing"
    )
    assert "channel id 99" in missing_finding.message
    assert "summary section" in missing_finding.message

    # CLI batch execution diagnoses both files and returns 1 without crashing
    exit_code = cli_main(["doctor", str(bad_path), str(good_path)])
    assert exit_code == 1


def test_duplicate_topic_channels_are_an_error(tmp_path: Path) -> None:
    """A file that already has two channels on one topic is not canonical,
    even when the transform was never asked to rewrite it (#597)."""
    path = tmp_path / "duplicate_topic.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        gripper_ids = [
            writer.register_channel(topic="/gripper", message_encoding="json", schema_id=0)
            for _ in range(2)
        ]
        joint_ids = [
            writer.register_channel(topic="/joint_states", message_encoding="json", schema_id=0)
            for _ in range(2)
        ]
        unique_id = writer.register_channel(topic="/wrench", message_encoding="json", schema_id=0)
        for index, channel_id in enumerate([*gripper_ids, *joint_ids, unique_id]):
            writer.add_message(channel_id, log_time=index + 1, data=b"{}", publish_time=index + 1)
        writer.finish()

    report = diagnose(path)

    findings = [
        finding for finding in report.findings if finding.code == "multiple-channels-for-topic"
    ]
    assert [finding.level for finding in findings] == [
        DiagnosticLevel.ERROR,
        DiagnosticLevel.ERROR,
    ]

    def described(topic: str, channel_ids: list[int]) -> str:
        ids = ", ".join(str(channel_id) for channel_id in sorted(channel_ids))
        return f"{topic}: 2 channels (ids {ids}); topic-keyed reads cannot represent them"

    assert [finding.message for finding in findings] == [
        described("/gripper", gripper_ids),
        described("/joint_states", joint_ids),
    ]
    assert not any("/wrench" in finding.message for finding in findings)
    assert not report.conforming


def test_unique_topics_do_not_report_multiple_channels(tmp_path: Path) -> None:
    path = tmp_path / "unique_topics.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        channel_id = writer.register_channel(
            topic="/joint_states", message_encoding="json", schema_id=0
        )
        writer.add_message(channel_id, log_time=1, data=b"{}", publish_time=1)
        writer.finish()

    report = diagnose(path)
    assert not any(finding.code == "multiple-channels-for-topic" for finding in report.findings)


def test_nonconforming_video_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad_video.mcap"
    _write_video_message_mcap(path, b"\x00\x00\x00\x01\x41not-aud-delimited")
    report = diagnose(path)
    assert not report.conforming
    codes = {finding.code for finding in report.findings}
    assert "video-not-aud-delimited" in codes


def test_nonconforming_ros2_video_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad_ros2_video.mcap"
    write_ros2_compressed_video_mcap(path, b"\x00\x00\x00\x01\x41not-aud-delimited", log_time=10**9)

    report = diagnose(path)

    assert not report.conforming
    codes = {finding.code for finding in report.findings}
    assert "video-not-aud-delimited" in codes


def _write_video_message_mcap(path: Path, payload: bytes) -> None:
    """One ``foxglove.CompressedVideo`` message carrying ``payload`` on /cam."""
    write_compressed_video_mcap(path, [("/cam", 10**9, payload)])


def _write_video_cadence_mcap(
    path: Path, *, keyframe_positions: set[int], message_count: int, gop_seconds: str = "1"
) -> None:
    write_compressed_video_mcap(
        path,
        [
            (
                "/cam",
                message_index * 33_333_333,
                KEYFRAME_ACCESS_UNIT
                if message_index in keyframe_positions
                else NON_KEYFRAME_ACCESS_UNIT,
            )
            for message_index in range(message_count)
        ],
        metadata={
            "provenance/v1": {
                "schema_version": "1",
                "pipeline_version": "test",
                "gop_seconds": gop_seconds,
            }
        },
    )


def test_doctor_reports_passthrough_keyframes_off_stamped_fixed_gop_grid(
    tmp_path: Path,
) -> None:
    path = tmp_path / "off_grid_keyframes.mcap"
    _write_video_cadence_mcap(path, keyframe_positions={0, 7, 8, 90, 91}, message_count=100)

    report = diagnose(path)

    assert not report.conforming
    cadence_findings = [
        finding for finding in report.findings if finding.code == "video-keyframe-cadence"
    ]
    assert cadence_findings
    assert all(finding.level is DiagnosticLevel.ERROR for finding in cadence_findings)
    assert any(
        "message 7: is_keyframe=True, expected False (gop_frames=30)" in finding.message
        for finding in cadence_findings
    )
    assert any(
        "message 30: is_keyframe=False, expected True (gop_frames=30)" in finding.message
        for finding in cadence_findings
    )


def test_doctor_accepts_keyframes_on_stamped_fixed_gop_grid(tmp_path: Path) -> None:
    path = tmp_path / "fixed_grid_keyframes.mcap"
    _write_video_cadence_mcap(path, keyframe_positions={0, 30, 60, 90}, message_count=100)

    report = diagnose(path)

    assert not any(finding.code == "video-keyframe-cadence" for finding in report.findings)


def test_doctor_reports_non_finite_gop_frame_count_instead_of_raising(tmp_path: Path) -> None:
    path = tmp_path / "overflowing_gop_frames.mcap"
    _write_video_cadence_mcap(
        path,
        keyframe_positions={0},
        message_count=2,
        gop_seconds="1e308",
    )

    report = diagnose(path)

    finding = next(
        finding for finding in report.findings if finding.code == "video-keyframe-cadence"
    )
    assert finding.level is DiagnosticLevel.ERROR
    assert "cannot validate fixed GOP cadence" in finding.message
    assert "non-finite GOP frame count" in finding.message


def test_doctor_does_not_duplicate_first_message_mid_gop_as_cadence(tmp_path: Path) -> None:
    path = tmp_path / "starts_mid_gop.mcap"
    _write_video_cadence_mcap(path, keyframe_positions=set(), message_count=1)

    report = diagnose(path)

    codes = [finding.code for finding in report.findings]
    assert "video-stream-starts-mid-gop" in codes
    assert "video-keyframe-cadence" not in codes


def test_doctor_reports_a_b_picture_from_slice_headers(tmp_path: Path) -> None:
    # Slice header RBSP 0xa8: first_mb_in_slice = 0 (ue "1"), slice_type = 1
    # (ue "010", B in H.264 Table 7-6), stop bit, zero padding. The payload is
    # AUD-first with exactly one picture, so the B classification is the only
    # non-conformance besides the first-message keyframe rule.
    path = tmp_path / "b_picture.mcap"
    _write_video_message_mcap(path, b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x41\xa8")

    report = diagnose(path)

    assert not report.conforming
    b_finding = next(finding for finding in report.findings if finding.code == "video-b-picture")
    assert "1 B picture" in b_finding.message
    assert "no B-frames" in b_finding.message
    assert "video-invalid-slice-header" not in {finding.code for finding in report.findings}


@pytest.mark.parametrize(
    ("malformed_rbsp", "pinned_message"),
    [
        (b"\x00", "slice header has no complete first_mb_in_slice value"),
        (b"\x04", "slice header truncates its first_mb_in_slice value"),
    ],
)
def test_doctor_keeps_both_pinned_count_messages_when_the_scan_refuses(
    tmp_path: Path, malformed_rbsp: bytes, pinned_message: str
) -> None:
    # The scan fails closed on both payloads; the doctor delegates the count
    # on that error path, so the emitted text is count_h264_pictures' own.
    path = tmp_path / "malformed.mcap"
    _write_video_message_mcap(
        path, b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x65" + malformed_rbsp
    )

    report = diagnose(path)

    finding = next(
        finding for finding in report.findings if finding.code == "video-invalid-slice-header"
    )
    assert finding.message.endswith(pinned_message)
    assert not any(finding.code == "video-b-picture" for finding in report.findings)


def test_doctor_reports_invalid_slice_header_over_b_picture_when_a_header_is_malformed(
    tmp_path: Path,
) -> None:
    # A B slice follows a malformed first slice. The scan refuses before any
    # picture is classified, so the count message wins and no B code appears.
    path = tmp_path / "b_after_malformed.mcap"
    _write_video_message_mcap(
        path, b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x65\x00\x00\x00\x00\x01\x41\xa8"
    )

    report = diagnose(path)

    finding = next(
        finding for finding in report.findings if finding.code == "video-invalid-slice-header"
    )
    assert finding.message.endswith("slice header has no complete first_mb_in_slice value")
    assert not any(finding.code == "video-b-picture" for finding in report.findings)


def test_not_an_mcap_file(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.mcap"
    bogus.write_bytes(b"definitely not mcap")
    report = diagnose(bogus)
    assert not report.conforming
    assert report.findings[0].code == "unreadable"
    assert report.findings[0].level is DiagnosticLevel.ERROR


def test_cli_doctor_exit_codes(
    canonical_episode: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["doctor", str(canonical_episode)]) == 0
    assert "CONFORMING" in capsys.readouterr().out

    bogus = tmp_path / "bogus.mcap"
    bogus.write_bytes(b"nope")
    assert cli_main(["doctor", str(bogus)]) == 1
    assert "NOT CONFORMING" in capsys.readouterr().out

    assert cli_main(["doctor", str(canonical_episode), str(canonical_episode)]) == 0
    both_conforming = capsys.readouterr().out
    assert both_conforming.count(str(canonical_episode)) == 2
    assert "NOT CONFORMING" not in both_conforming

    assert cli_main(["doctor", str(canonical_episode), str(bogus)]) == 1
    mixed = capsys.readouterr().out
    assert str(canonical_episode) in mixed
    assert str(bogus) in mixed


def test_cli_logs_library_warning_to_stderr(
    canonical_episode: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("hflow.test")

    def diagnose_with_warning(path: Path) -> object:
        logger.warning("test library warning")
        return diagnose(path)

    monkeypatch.setattr("hflow.cli.diagnose", diagnose_with_warning)

    root_logger = logging.getLogger()
    handlers = root_logger.handlers.copy()
    root_logger.handlers.clear()

    try:
        assert cli_main(["doctor", str(canonical_episode)]) == 0
    finally:
        root_logger.handlers[:] = handlers

    captured = capsys.readouterr()
    assert "WARNING hflow.test: test library warning" in captured.err


def test_cli_doctor_continues_past_unreadable_file(
    canonical_episode: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = "C:/definitely/not/here.mcap"
    assert cli_main(["doctor", str(canonical_episode), missing, str(canonical_episode)]) == 1
    out = capsys.readouterr().out
    first = out.index(str(canonical_episode))
    missing_at = out.index(missing)
    last = out.rindex(str(canonical_episode))
    assert first < missing_at < last
    assert out.count("[error] unreadable:") == 1
    assert "NOT CONFORMING" in out
    assert "Traceback" not in out


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a file the current user cannot open",
)
def test_cli_doctor_continues_past_file_without_read_permission(
    canonical_episode: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    locked = tmp_path / "locked.mcap"
    locked.write_bytes(canonical_episode.read_bytes())
    locked.chmod(0)
    try:
        assert cli_main(["doctor", str(locked), str(canonical_episode)]) == 1
    finally:
        locked.chmod(0o644)
    out = capsys.readouterr().out
    assert out.index(str(locked)) < out.index(str(canonical_episode))
    assert out.count("[error] unreadable:") == 1
    assert "Permission denied" in out
    assert "verdict: CONFORMING" in out


def test_empty_file_is_reported_as_empty(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mcap"
    empty.write_bytes(b"")
    report = diagnose(empty)
    assert [f.code for f in report.findings] == ["unreadable"]
    message = report.findings[0].message
    assert "empty" in message
    assert not message.rstrip().endswith(":")


def test_truncated_file_is_reported_as_truncated(canonical_episode: Path, tmp_path: Path) -> None:
    data = canonical_episode.read_bytes()
    truncated = tmp_path / "truncated.mcap"
    truncated.write_bytes(data[: len(data) // 2])
    report = diagnose(truncated)
    assert [f.code for f in report.findings] == ["unreadable"]
    assert "truncated" in report.findings[0].message


@pytest.mark.parametrize("extra", [b"", b"\x01" * 7])
def test_file_cut_off_after_the_opening_marker_is_reported_as_truncated(
    canonical_episode: Path, tmp_path: Path, extra: bytes
) -> None:
    data = canonical_episode.read_bytes()
    truncated = tmp_path / "truncated.mcap"
    truncated.write_bytes(data[:8] + extra)
    report = diagnose(truncated)
    assert [f.code for f in report.findings] == ["unreadable"]
    assert "truncated" in report.findings[0].message


def test_read_error_while_explaining_falls_back_to_the_reader_message() -> None:
    class FailingStream(io.BytesIO):
        def seek(self, *args: object) -> int:
            raise OSError("device not ready")

    message = _unreadable_message(FailingStream(b"\x89MCAP0\r\n"), ValueError("bad footer"))
    assert message == "not readable as MCAP: bad footer"


@pytest.mark.parametrize("unreadable_file_count", [1, 2])
def test_cli_doctor_all_unreadable_prints_one_line_each_and_exits_2(
    capsys: pytest.CaptureFixture[str], unreadable_file_count: int
) -> None:
    missing = "C:/definitely/not/here.mcap"
    assert cli_main(["doctor", *[missing] * unreadable_file_count]) == 2
    captured = capsys.readouterr()
    assert "doctor:" in captured.out
    assert captured.out.count("[error] unreadable:") == unreadable_file_count
    assert "No such file or directory" in captured.out
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err


def test_cli_curate_bad_catalog_prints_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_catalog = tmp_path / "not-a-catalog"
    bad_catalog.mkdir()
    assert (
        cli_main(
            [
                "curate",
                "SELECT 1",
                "--catalog",
                str(bad_catalog),
                "--output",
                str(tmp_path / "m.parquet"),
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "curate:" in captured.err
    assert "Traceback" not in captured.err


def _write_grouped_json_mcap(
    path: Path,
    *,
    group_by_topic: dict[str, str],
    messages: list[tuple[str, int, bytes]],
    chunk_size: int | None = None,
) -> None:
    """JSON channels under a ``provenance/v1`` record mapping topics to groups.

    ``messages`` is ``(topic, log_time_ns, data)`` in write order; channels
    are registered in first-appearance order. An empty ``group_by_topic``
    writes the provenance record with no group map at all.
    """
    with path.open("wb") as stream:
        writer = (
            StockWriter(stream)
            if chunk_size is None
            else StockWriter(stream, chunk_size=chunk_size)
        )
        writer.start(profile="", library="test")
        writer.add_metadata(
            name="provenance/v1",
            data={
                **{f"group/{topic}": group for topic, group in group_by_topic.items()},
                "schema_version": "1",
                "pipeline_version": "1",
            },
        )
        schema_id = writer.register_schema(name="dummy", encoding="json", data=b"{}")
        channel_ids = {
            topic: writer.register_channel(
                topic=topic, message_encoding="json", schema_id=schema_id
            )
            for topic in dict.fromkeys(topic for topic, _log_time, _data in messages)
        }
        for topic, log_time, data in messages:
            writer.add_message(
                channel_ids[topic], log_time=log_time, data=data, publish_time=log_time
            )
        writer.finish()


@pytest.mark.parametrize(
    ("group_by_topic", "messages", "mixes_groups"),
    [
        pytest.param(
            {"/joint_states": "state", "/lidar_points": "bulk"},
            [("/joint_states", 1000, b"{}"), ("/lidar_points", 1000, b"{}")],
            True,
            id="two-groups-in-one-chunk",
        ),
        pytest.param(
            {"/joint_states": "state"},
            [("/joint_states", 1000, b"{}")],
            False,
            id="one-group",
        ),
    ],
)
def test_chunk_mixes_groups_with_map(
    tmp_path: Path,
    group_by_topic: dict[str, str],
    messages: list[tuple[str, int, bytes]],
    mixes_groups: bool,
) -> None:
    path = tmp_path / "grouped.mcap"
    _write_grouped_json_mcap(path, group_by_topic=group_by_topic, messages=messages)

    report = diagnose(path)
    codes = {finding.code for finding in report.findings}
    assert ("chunk-mixes-groups" in codes) is mixes_groups


def test_chunk_mix_without_map(tmp_path: Path) -> None:
    path = tmp_path / "nomap.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        writer.add_metadata(
            name="provenance/v1", data={"schema_version": "1", "pipeline_version": "1"}
        )
        video_schema = writer.register_schema(
            name="foxglove.CompressedVideo",
            encoding="protobuf",
            data=build_file_descriptor_set(CompressedVideo).SerializeToString(),
        )
        state_schema = writer.register_schema(name="dummy", encoding="json", data=b"{}")

        ch_vid = writer.register_channel(
            topic="/cam", message_encoding="protobuf", schema_id=video_schema
        )
        ch_state = writer.register_channel(
            topic="/joint_states", message_encoding="json", schema_id=state_schema
        )

        # We also have to supply valid video otherwise read-failed or other things might mask or spam
        # But even if it does, chunk-mixes-video-and-state should be there.
        message = CompressedVideo()
        message.timestamp.FromNanoseconds(10**9)
        message.frame_id = "cam"
        message.data = b"\x00\x00\x00\x01\x41not-aud-delimited"
        message.format = "h264"

        writer.add_message(
            ch_vid, log_time=1000, data=message.SerializeToString(), publish_time=1000
        )
        writer.add_message(ch_state, log_time=1000, data=b"{}", publish_time=1000)
        writer.finish()

    report = diagnose(path)
    codes = {finding.code for finding in report.findings}
    assert "chunk-mixes-video-and-state" in codes
    assert "chunk-mixes-groups" not in codes


# chunk_size=1 puts every message in its own chunk, so each message's log
# time is its chunk's start time.
@pytest.mark.parametrize(
    ("group_by_topic", "messages", "out_of_order"),
    [
        pytest.param(
            {"/alpha": "state"},
            [("/alpha", 1000, b"{" + b"a" * 2000 + b"}"), ("/alpha", 500, b"{}")],
            True,
            id="descending-within-a-group",
        ),
        pytest.param(
            {"/alpha": "state"},
            [("/alpha", 500, b"x" * 2000), ("/alpha", 1000, b"x" * 2000)],
            False,
            id="ascending-within-a-group",
        ),
        pytest.param(
            {"/alpha": "state1", "/beta": "state2"},
            [
                # alpha chunk 1: t=1000
                ("/alpha", 1000, b"x" * 2000),
                # beta chunk 1: t=500
                ("/beta", 500, b"x" * 2000),
                # alpha chunk 2: t=2000 (ascending for alpha)
                ("/alpha", 2000, b"x" * 2000),
            ],
            False,
            id="interleaved-different-groups",
        ),
        pytest.param(
            {},
            [("/alpha", 1000, b"x" * 2000), ("/alpha", 500, b"x" * 2000)],
            False,
            id="descending-without-a-group-map",
        ),
    ],
)
def test_group_chunks_out_of_order(
    tmp_path: Path,
    group_by_topic: dict[str, str],
    messages: list[tuple[str, int, bytes]],
    out_of_order: bool,
) -> None:
    path = tmp_path / "grouped.mcap"
    _write_grouped_json_mcap(path, group_by_topic=group_by_topic, messages=messages, chunk_size=1)

    report = diagnose(path)
    codes = {finding.code for finding in report.findings}
    assert ("group-chunks-out-of-order" in codes) is out_of_order


def test_duplicate_metadata_record_is_reported_by_doctor(tmp_path: Path) -> None:
    path = tmp_path / "duplicate_metadata.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(name="dummy", encoding="json", data=b"{}")
        channel_id = writer.register_channel(
            topic="/state", message_encoding="json", schema_id=schema_id
        )
        writer.add_message(channel_id, log_time=10**9, data=b"{}", publish_time=10**9)
        writer.add_metadata("episode/v1", {"task": "first", "success": "false"})
        writer.add_metadata("episode/v1", {"task": "second", "success": "true"})
        writer.add_metadata(
            "provenance/v1",
            {"schema_version": "1", "pipeline_version": "1"},
        )
        writer.finish()

    report = diagnose(path)

    assert not report.conforming
    codes = {finding.code for finding in report.findings}
    assert "duplicate-metadata" in codes
    dup_finding = next(f for f in report.findings if f.code == "duplicate-metadata")
    assert dup_finding.level is DiagnosticLevel.ERROR
    assert "episode/v1" in dup_finding.message
    assert "2 occurrences" in dup_finding.message


def test_finding_codes_and_suppressed_counts_use_public_diagnostic_code(tmp_path: Path) -> None:
    import hflow

    assert hflow.DiagnosticCode is DiagnosticCode
    path = tmp_path / "out_of_order.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        schema_id = writer.register_schema(name="dummy", encoding="json", data=b"{}")
        channel_id = writer.register_channel(
            topic="/state", message_encoding="json", schema_id=schema_id
        )
        for log_time in (500, 400, 300, 200, 100):
            writer.add_message(channel_id, log_time=log_time, data=b"{}", publish_time=log_time)
        writer.finish()

    report = diagnose(path)
    assert all(isinstance(finding.code, DiagnosticCode) for finding in report.findings)
    assert DiagnosticCode.TOPIC_TIME_ORDER in {finding.code for finding in report.findings}
    assert report.suppressed_counts.get(DiagnosticCode.TOPIC_TIME_ORDER) == 1
    assert report.suppressed_counts.get("topic-time-order") == 1
