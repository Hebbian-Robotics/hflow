"""Camera motion is isolated by moving the crop of one static textured image."""

import asyncio
from pathlib import Path

import pytest
from media_test_helpers import render_lavfi, run_ffmpeg

import hflow
from hflow._video_measurement_toolchain import resolved_video_measurement_toolchain
from hflow._video_measurements import (
    CameraMotionMeasurements,
    CameraMotionSettings,
    InsufficientVideoFrames,
    measure_camera_motion,
)
from hflow.checks import camera_stability
from hflow.testing import VideoEpisodeSpec, write_video_episode
from hflow.transform import TransformConfig, write_canonical_episode

pytest.importorskip("cv2", reason="camera-motion measurement needs the 'motion' extra")

_FRAMES_PER_SECOND = 30
_DURATION_S = 2
_SHAKE_HZ = 8
_H264_FIXED_GOP_ARGUMENTS = (
    "-c:v",
    "libx264",
    "-preset",
    "ultrafast",
    "-pix_fmt",
    "yuv420p",
    "-x264-params",
    "keyint=30:min-keyint=30:scenecut=0:bframes=0",
)


@pytest.fixture(scope="module")
def still_texture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One frame of dense static texture, large enough to crop a window from."""
    return render_lavfi(
        tmp_path_factory.mktemp("motion") / "still.png",
        "testsrc2=size=640x480:rate=1:duration=1",
        output_arguments=("-frames:v", "1"),
    )


def _render_camera_path(still_texture: Path, output: Path, offset_x: str, offset_y: str) -> Path:
    run_ffmpeg(
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-loop",
        "1",
        "-framerate",
        str(_FRAMES_PER_SECOND),
        "-t",
        str(_DURATION_S),
        "-i",
        str(still_texture),
        "-vf",
        f"crop=320:240:{offset_x}:{offset_y}",
        *_H264_FIXED_GOP_ARGUMENTS,
        str(output),
    )
    return output


def _canonical_episode(video: Path, directory: Path) -> Path:
    """Wrap ``video`` as a one-camera episode and canonicalize it."""
    source = write_video_episode(
        video,
        directory / "episode.mcap",
        VideoEpisodeSpec(
            duration_s=float(_DURATION_S),
            image_hz=float(_FRAMES_PER_SECOND),
            image_width=320,
            image_height=240,
            camera_name="head_camera",
        ),
    )
    canonical = directory / "episode.canonical.mcap"
    write_canonical_episode(source, canonical, TransformConfig())
    return canonical


def _shake(amplitude_px: int) -> tuple[str, str]:
    return (
        f"160+{amplitude_px}*sin(2*PI*{_SHAKE_HZ}*t)",
        f"120+{amplitude_px}*cos(2*PI*{_SHAKE_HZ}*t)",
    )


def _measure(video: Path) -> CameraMotionMeasurements:
    camera_motion_result = measure_camera_motion(
        video,
        toolchain=resolved_video_measurement_toolchain(),
        settings=CameraMotionSettings(frames_per_second=_FRAMES_PER_SECOND),
    )
    assert isinstance(camera_motion_result, CameraMotionMeasurements), (
        "the fixture must contain an adjacent frame pair"
    )
    return camera_motion_result


def test_a_single_frame_is_an_explicit_recoverable_result(
    still_texture: Path,
) -> None:
    camera_motion_result = measure_camera_motion(
        still_texture,
        toolchain=resolved_video_measurement_toolchain(),
        settings=CameraMotionSettings(frames_per_second=_FRAMES_PER_SECOND),
    )
    assert isinstance(camera_motion_result, InsufficientVideoFrames)
    assert camera_motion_result.observed_frame_count == 1
    assert camera_motion_result.minimum_required_frame_count == 2


def test_a_static_camera_reports_no_unstable_footage(still_texture: Path, tmp_path: Path) -> None:
    motion = _measure(_render_camera_path(still_texture, tmp_path / "static.mp4", "160", "120"))
    assert motion.unstable_share == 0.0
    assert motion.shake_rate_p50_degrees_per_second < motion.resolution_floor_degrees_per_second


def test_a_smooth_pan_is_not_reported_as_unstable(still_texture: Path, tmp_path: Path) -> None:
    motion = _measure(_render_camera_path(still_texture, tmp_path / "pan.mp4", "160+60*t", "120"))
    assert motion.unstable_share == 0.0
    expected_pairs = _FRAMES_PER_SECOND * _DURATION_S - 1
    assert motion.measured_seconds + motion.unclassified_seconds == pytest.approx(
        expected_pairs / _FRAMES_PER_SECOND
    )
    assert motion.unstable_seconds <= motion.measured_seconds


def test_measured_shake_is_linear_in_its_amplitude(still_texture: Path, tmp_path: Path) -> None:
    amplitudes_px = (2, 8, 24)
    rates_per_pixel = []
    for amplitude_px in amplitudes_px:
        motion = _measure(
            _render_camera_path(
                still_texture, tmp_path / f"shake{amplitude_px}.mp4", *_shake(amplitude_px)
            )
        )
        assert motion.unstable_share > 0.5, f"{amplitude_px}px of wobble is shake"
        rates_per_pixel.append(motion.shake_rate_p50_degrees_per_second / amplitude_px)

    assert max(rates_per_pixel) / min(rates_per_pixel) < 1.3, rates_per_pixel


def test_shake_below_the_resolution_floor_is_not_called_unstable(
    still_texture: Path, tmp_path: Path
) -> None:
    motion = _measure(
        _render_camera_path(
            still_texture,
            tmp_path / "subpixel.mp4",
            f"160+0.25*sin(2*PI*{_SHAKE_HZ}*t)",
            f"120+0.25*cos(2*PI*{_SHAKE_HZ}*t)",
        )
    )
    assert motion.resolution_floor_degrees_per_second > 0.0
    assert motion.shake_rate_p50_degrees_per_second < motion.resolution_floor_degrees_per_second
    assert motion.unstable_share == 0.0


def test_footage_with_nothing_to_track_reports_no_coverage_not_steadiness(
    tmp_path: Path,
) -> None:
    flat = render_lavfi(
        tmp_path / "flat.mp4",
        f"color=c=gray:size=320x240:rate={_FRAMES_PER_SECOND}:duration={_DURATION_S}",
        output_arguments=_H264_FIXED_GOP_ARGUMENTS,
    )
    motion = _measure(flat)

    pair_count = _FRAMES_PER_SECOND * _DURATION_S - 1
    assert motion.measured_seconds == 0.0
    assert motion.unclassified_seconds == pytest.approx(pair_count / _FRAMES_PER_SECOND)
    assert motion.unstable_seconds == 0.0
    assert motion.unstable_share == 0.0

    with hflow.Episode(_canonical_episode(flat, tmp_path)) as episode:
        camera_topic = episode.cameras[0]
        result = asyncio.run(camera_stability(episode))
    assert result.measurements[f"{camera_topic}/coverage_share"] == 0.0
    assert result.intervals == []


@pytest.fixture(scope="module")
def stability_episode(still_texture: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_path = tmp_path_factory.mktemp("stability-episode")
    shaky = _render_camera_path(still_texture, tmp_path / "shaky.mp4", *_shake(24))
    return _canonical_episode(shaky, tmp_path)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
def test_camera_stability_validates_thresholds_before_camera_selection(
    one_second_camera_less_episode: Path, value: float
) -> None:
    with hflow.Episode(one_second_camera_less_episode) as episode:
        with pytest.raises(ValueError, match="shake_threshold_dps"):
            asyncio.run(camera_stability(episode, shake_threshold_dps=value))
        with pytest.raises(ValueError, match="unstable_min_duration_s"):
            asyncio.run(camera_stability(episode, unstable_min_duration_s=value))


@pytest.mark.parametrize("value", [-1.0, 0.0, 361.0, float("nan"), float("inf"), True])
def test_camera_stability_validates_field_of_view_before_camera_selection(
    one_second_camera_less_episode: Path, value: float
) -> None:
    with (
        hflow.Episode(one_second_camera_less_episode) as episode,
        pytest.raises(ValueError, match="horizontal_field_of_view_degrees"),
    ):
        asyncio.run(camera_stability(episode, horizontal_field_of_view_degrees=value))


def test_camera_stability_accepts_full_field_of_view(one_second_camera_less_episode: Path) -> None:
    with hflow.Episode(one_second_camera_less_episode) as episode:
        result = asyncio.run(camera_stability(episode, horizontal_field_of_view_degrees=360.0))
    assert result.measurements == {}


def test_camera_stability_reports_coverage_and_threshold_independent_rates(
    stability_episode: Path,
) -> None:
    with hflow.Episode(stability_episode) as episode:
        camera_topic = episode.cameras[0]
        baseline = asyncio.run(camera_stability(episode))
        above_every_rate = asyncio.run(camera_stability(episode, shake_threshold_dps=1e6))
        longer_than_the_episode = asyncio.run(
            camera_stability(episode, unstable_min_duration_s=float(_DURATION_S) + 1.0)
        )

    unstable_share = baseline.measurements[f"{camera_topic}/unstable_share"]
    coverage_share = baseline.measurements[f"{camera_topic}/coverage_share"]
    assert isinstance(unstable_share, float)
    assert unstable_share > 0.5
    assert isinstance(coverage_share, float)
    assert coverage_share > 0.9
    assert baseline.measurements[f"{camera_topic}/horizontal_fov_degrees"] == 90.0
    assert baseline.intervals
    assert all(interval.label == f"unstable:{camera_topic}" for interval in baseline.intervals)
    assert baseline.verdict is None

    assert above_every_rate.intervals == []
    assert above_every_rate.measurements[f"{camera_topic}/unstable_share"] == 0.0
    assert longer_than_the_episode.intervals == []
    assert (
        longer_than_the_episode.measurements[f"{camera_topic}/unstable_share"]
        == baseline.measurements[f"{camera_topic}/unstable_share"]
    )
    for key in ("shake_rate_p50_dps", "shake_rate_p95_dps"):
        assert (
            above_every_rate.measurements[f"{camera_topic}/{key}"]
            == (baseline.measurements[f"{camera_topic}/{key}"])
        )
