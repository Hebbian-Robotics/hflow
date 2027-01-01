"""Video measurement settings reject invalid values before starting a decoder."""

from dataclasses import replace
from pathlib import Path

import pytest

from hflow._video_measurements._camera_motion import CameraMotionSettings
from hflow._video_measurements._frame_statistics import (
    FrameStatisticsSettings,
    VideoTimeInterval,
)
from hflow._video_measurements._toolchain import VideoMeasurementToolchain


@pytest.mark.parametrize(
    ("field_name", "message"),
    [
        ("ffmpeg_executable", "ffmpeg executable does not exist"),
        ("ffprobe_executable", "ffprobe executable does not exist"),
    ],
)
def test_toolchain_refuses_missing_executables(
    tmp_path: Path, field_name: str, message: str
) -> None:
    executable = tmp_path / "executable"
    executable.touch()
    toolchain = VideoMeasurementToolchain(executable, executable, "7.0", "7.0")
    with pytest.raises(ValueError, match=message):
        replace(toolchain, **{field_name: tmp_path / "missing"})


@pytest.mark.parametrize("field_name", ["ffmpeg_version", "ffprobe_version"])
@pytest.mark.parametrize("version", ["", "   "])
def test_toolchain_refuses_blank_versions(tmp_path: Path, field_name: str, version: str) -> None:
    executable = tmp_path / "executable"
    executable.touch()
    toolchain = VideoMeasurementToolchain(executable, executable, "7.0", "7.0")
    with pytest.raises(ValueError, match=field_name):
        replace(toolchain, **{field_name: version})


@pytest.mark.parametrize(
    "start_seconds",
    [-1.0, float("-inf"), float("inf"), float("nan")],
    ids=["negative", "-inf", "+inf", "nan"],
)
def test_video_time_interval_refuses_a_bad_start(start_seconds: float) -> None:
    with pytest.raises(ValueError, match="start_seconds must be finite and nonnegative"):
        VideoTimeInterval(start_seconds=start_seconds, end_seconds=10.0)


@pytest.mark.parametrize(
    "end_seconds",
    [0.5, float("-inf"), float("inf"), float("nan")],
    ids=["before_start", "-inf", "+inf", "nan"],
)
def test_video_time_interval_refuses_a_bad_end(end_seconds: float) -> None:
    with pytest.raises(
        ValueError, match="end_seconds must be finite and no earlier than start_seconds"
    ):
        VideoTimeInterval(start_seconds=1.0, end_seconds=end_seconds)


def test_video_time_interval_accepts_a_zero_length_interval() -> None:
    interval = VideoTimeInterval(start_seconds=0, end_seconds=0)
    assert interval.start_seconds == 0
    assert interval.end_seconds == 0.0


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("black_frame_minimum_pixel_share_percent", -1),
        ("black_frame_minimum_pixel_share_percent", 101),
        ("black_pixel_luma_threshold", -1),
        ("black_pixel_luma_threshold", 256),
        ("freeze_noise_tolerance_decibels", float("nan")),
        ("freeze_noise_tolerance_decibels", float("inf")),
        ("freeze_minimum_duration_seconds", 0.0),
        ("freeze_minimum_duration_seconds", -1.0),
        ("freeze_minimum_duration_seconds", float("nan")),
        ("overexposed_average_luma_threshold", -1.0),
        ("overexposed_average_luma_threshold", 256.0),
        ("overexposed_average_luma_threshold", float("nan")),
    ],
)
def test_frame_statistics_settings_refuses_out_of_range_fields(
    field_name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=field_name):
        replace(FrameStatisticsSettings(), **{field_name: value})


def test_frame_statistics_settings_defaults_are_valid() -> None:
    settings = FrameStatisticsSettings()
    assert settings.black_pixel_luma_threshold == 17


def test_frame_statistics_settings_accepts_zero_where_in_range() -> None:
    settings = FrameStatisticsSettings(
        black_frame_minimum_pixel_share_percent=0,
        black_pixel_luma_threshold=0,
        overexposed_average_luma_threshold=0.0,
        freeze_minimum_duration_seconds=2,
    )
    assert settings.black_frame_minimum_pixel_share_percent == 0
    assert settings.black_pixel_luma_threshold == 0
    assert settings.overexposed_average_luma_threshold == 0.0
    assert settings.freeze_minimum_duration_seconds == 2


@pytest.mark.parametrize(
    "frames_per_second",
    [0.0, -1.0, float("nan"), float("inf")],
    ids=["zero", "negative", "nan", "inf"],
)
def test_camera_motion_settings_refuses_a_bad_frame_rate(frames_per_second: float) -> None:
    with pytest.raises(ValueError, match="frames_per_second must be finite and positive"):
        CameraMotionSettings(frames_per_second=frames_per_second)


@pytest.mark.parametrize(
    "horizontal_field_of_view_degrees",
    [0.0, -1.0, 360.1, float("nan"), float("inf")],
    ids=["zero", "negative", "above_360", "nan", "inf"],
)
def test_camera_motion_settings_refuses_a_bad_field_of_view(
    horizontal_field_of_view_degrees: float,
) -> None:
    with pytest.raises(
        ValueError, match=r"horizontal_field_of_view_degrees must be finite and in \(0, 360\]"
    ):
        CameraMotionSettings(
            frames_per_second=30.0,
            horizontal_field_of_view_degrees=horizontal_field_of_view_degrees,
        )


def test_camera_motion_settings_accepts_the_boundary_of_360() -> None:
    settings = CameraMotionSettings(frames_per_second=30.0, horizontal_field_of_view_degrees=360.0)
    assert settings.horizontal_field_of_view_degrees == 360.0


@pytest.mark.parametrize(
    ("settings", "field_name"),
    [
        (FrameStatisticsSettings(), "black_frame_minimum_pixel_share_percent"),
        (FrameStatisticsSettings(), "black_pixel_luma_threshold"),
        (FrameStatisticsSettings(), "freeze_noise_tolerance_decibels"),
        (FrameStatisticsSettings(), "freeze_minimum_duration_seconds"),
        (FrameStatisticsSettings(), "overexposed_average_luma_threshold"),
        (VideoTimeInterval(0, 1), "start_seconds"),
        (VideoTimeInterval(0, 1), "end_seconds"),
        (CameraMotionSettings(30), "frames_per_second"),
        (CameraMotionSettings(30), "horizontal_field_of_view_degrees"),
    ],
)
def test_numeric_settings_refuse_boolean_values(
    settings: FrameStatisticsSettings | CameraMotionSettings | VideoTimeInterval, field_name: str
) -> None:
    with pytest.raises(ValueError, match=rf"{field_name}.*bool"):
        replace(settings, **{field_name: True})


@pytest.mark.parametrize(
    ("settings", "field_name", "value"),
    [
        (FrameStatisticsSettings(), "black_pixel_luma_threshold", 17.5),
        (FrameStatisticsSettings(), "black_frame_minimum_pixel_share_percent", "98"),
        (CameraMotionSettings(30), "frames_per_second", "30"),
        (CameraMotionSettings(30), "frames_per_second", None),
    ],
)
def test_invalid_types_name_the_field(
    settings: FrameStatisticsSettings | CameraMotionSettings, field_name: str, value: object
) -> None:
    with pytest.raises(ValueError, match=rf"{field_name}.*{type(value).__name__}"):
        replace(settings, **{field_name: value})
