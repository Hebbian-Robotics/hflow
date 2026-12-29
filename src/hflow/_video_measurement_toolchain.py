"""HFlow's toolchain and workdir-cache video-measurement adapters."""

import os
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock

from hflow._camera_frame_summary import camera_summary_graph, measure_camera_summary
from hflow._frame_sampling import StagedFrameSamples
from hflow._video_measurements import (
    FrameStatisticsSettings,
    VideoFrameStatistics,
    VideoMeasurementToolchain,
    measure_video_frame_statistics,
)
from hflow._video_measurements._frame_statistics import (
    CameraFrameSummary,
    FrameStatisticsParseError,
    frame_statistics_filter_graph,
    frame_statistics_instrument_id,
    read_cached_video_frame_statistics,
)
from hflow.ffmpeg import _binary
from hflow.ffmpeg._process import MediaToolError


def resolved_video_measurement_toolchain() -> VideoMeasurementToolchain:
    """Describe the exact FFmpeg pair selected by HFlow's binary policy."""
    return VideoMeasurementToolchain(
        ffmpeg_executable=_binary.ffmpeg_path(),
        ffprobe_executable=_binary.ffprobe_path(),
        ffmpeg_version=_binary.ffmpeg_version(),
        ffprobe_version=_binary.ffprobe_version(),
    )


def _frame_statistics_cache_path(
    video: Path,
    settings: FrameStatisticsSettings,
    toolchain: VideoMeasurementToolchain,
) -> Path | None:
    return _instrument_cache_path(video, toolchain, frame_statistics_filter_graph(settings))


def _instrument_cache_path(
    video: Path, toolchain: VideoMeasurementToolchain, graph: str
) -> Path | None:
    """Return HFlow's workdir cache path for one effective instrument."""
    if video.suffix.lower() != ".mp4":
        return None
    instrument = frame_statistics_instrument_id(toolchain.ffmpeg_version, graph)
    return video.with_name(f"{video.stem}.instrument.{instrument[:16]}.txt")


def measure_video_frame_statistics_for_hflow(
    video: Path, *, settings: FrameStatisticsSettings
) -> VideoFrameStatistics:
    """Measure with HFlow's pinned toolchain and persistent workdir cache."""
    toolchain = resolved_video_measurement_toolchain()
    return measure_video_frame_statistics(
        video,
        toolchain=toolchain,
        settings=settings,
        instrument_output_cache_path=_frame_statistics_cache_path(video, settings, toolchain),
    )


def _measure_camera_summary_for_hflow(
    video: Path,
    *,
    settings: FrameStatisticsSettings,
    staged: Mapping[Path, StagedFrameSamples] | None,
) -> CameraFrameSummary | VideoFrameStatistics:
    toolchain = resolved_video_measurement_toolchain()
    cached = read_cached_video_frame_statistics(
        video,
        settings=settings,
        toolchain=toolchain,
        cache_path=_frame_statistics_cache_path(video, settings, toolchain),
    )
    if cached is not None:
        return cached
    summary_cache = _instrument_cache_path(video, toolchain, camera_summary_graph(settings))
    if staged is not None and (samples := staged.get(video)) is not None:
        try:
            return measure_camera_summary(
                video,
                settings=settings,
                toolchain=toolchain,
                cache_path=summary_cache,
                samples=samples,
            )
        except (MediaToolError, FrameStatisticsParseError):
            # A failed JPEG branch must not turn a valid measurement into a check error.
            pass
    try:
        return measure_camera_summary(
            video, settings=settings, toolchain=toolchain, cache_path=summary_cache
        )
    except (MediaToolError, FrameStatisticsParseError):
        # A custom build may lack extractplanes or the Y4M muxer. Use the
        # full instrument for unsupported layouts and its original diagnostics.
        return measure_video_frame_statistics_for_hflow(video, settings=settings)


def measure_camera_summaries(
    videos: Mapping[str, Path],
    *,
    settings: FrameStatisticsSettings,
    staged: Mapping[Path, StagedFrameSamples] | None = None,
) -> dict[str, CameraFrameSummary | VideoFrameStatistics]:
    return _measure_cameras(
        videos, partial(_measure_camera_summary_for_hflow, settings=settings, staged=staged)
    )


# Each FFmpeg child already uses several threads. Allow only one episode in
# this process to add a second child, even during App.process_many().
_extra_camera_slot = Lock()


def measure_camera_videos(
    videos: Mapping[str, Path], *, settings: FrameStatisticsSettings
) -> dict[str, VideoFrameStatistics]:
    return _measure_cameras(
        videos, partial(measure_video_frame_statistics_for_hflow, settings=settings)
    )


def _measure_cameras[Result](
    videos: Mapping[str, Path], measure: Callable[[Path], Result]
) -> dict[str, Result]:
    """Measure independent MP4s in topic order. The caller owns the MCAP reader."""
    available_cpus = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    if len(videos) < 2 or available_cpus < 8 or not _extra_camera_slot.acquire(blocking=False):
        return {topic: measure(video) for topic, video in videos.items()}
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            return dict(zip(videos, workers.map(measure, videos.values()), strict=True))
    finally:
        _extra_camera_slot.release()
