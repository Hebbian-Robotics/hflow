"""Measure the automatic camera check when no step needs signal quality."""

import subprocess
import tempfile
from array import array
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from hflow._frame_budget import DEFAULT_MAXIMUM_FRAME_PIXELS
from hflow._frame_sampling import StagedFrameSamples
from hflow._video_measurements._frame_statistics import (
    FRAME_STATISTICS_DEFINITION_VERSION,
    CameraFrameSummary,
    FrameStatisticsParseError,
    FrameStatisticsProvenance,
    FrameStatisticsSettings,
    _aggregate_camera_frames,
    _copy_instrument_output_lines,
    _validate_frame_statistics_filters,
    aggregate_cached_frame_statistics,
    frame_statistics_input,
    frame_statistics_prefix,
    instrument_cache_output,
    instrument_header,
)
from hflow._video_measurements._toolchain import VideoMeasurementToolchain
from hflow._y4m import Y4mLumaFrames
from hflow.ffmpeg._process import MediaToolError

# Some FFmpeg builds sum YAVG in a signed 32-bit integer. Above this size,
# use the original instrument so both checks agree even on those builds.
_MAXIMUM_SUMMARY_PIXELS = min(DEFAULT_MAXIMUM_FRAME_PIXELS, (2**31 - 1) // 255)


def _mean_luma(frame: np.ndarray) -> float:
    # The pixel budget also makes the faster 32-bit reduction exact.
    return int(frame.sum(dtype=np.uint32)) / frame.size


def _camera_metadata(
    video: Path,
    toolchain: VideoMeasurementToolchain,
    graph: str,
    directory: Path,
    samples: StagedFrameSamples | None,
) -> Iterator[str]:
    """Join FFmpeg's timestamps and events with one mean per decoded luma plane."""
    command = frame_statistics_input(video, toolchain)
    if samples is not None:
        # The two outputs share the decoder. Sample the original frames before
        # any range or pixel-format conversion in the measurement graph.
        command.extend(samples.sampling.output_arguments(samples.directory))
        command.extend(["-map", "0:v:0"])
    command.extend(
        [
            "-vf",
            graph,
            "-fps_mode",
            "passthrough",
            "-f",
            "yuv4mpegpipe",
            "-",
        ]
    )
    # Keep metadata on a separate file so the child never blocks on a second pipe.
    # A private working directory keeps arbitrary paths out of FFmpeg filter syntax.
    with subprocess.Popen(
        command,
        cwd=directory,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        assert process.stdout is not None
        frames = Y4mLumaFrames(process.stdout, maximum_frame_pixels=_MAXIMUM_SUMMARY_PIXELS)
        try:
            averages = array("d", map(_mean_luma, frames))
        except BaseException:
            process.kill()
            raise
        if process.wait() != 0:
            raise MediaToolError("FFmpeg could not extract luma frames")

    # Reproduce the signalstats YAVG column, including FFmpeg's six significant
    # digits before thresholding and aggregation. Reinitialization can restart
    # frame numbering. In that case only the full graph can pair the results.
    index = 0
    metadata_path = directory / "frames.txt"
    if not metadata_path.is_file():
        raise FrameStatisticsParseError("missing camera frame metadata")
    with metadata_path.open(encoding="utf-8") as metadata:
        for line in metadata:
            yield line
            if line.startswith("frame:"):
                if index >= len(averages) or line.split()[0] != f"frame:{index}":
                    raise FrameStatisticsParseError("luma and metadata frame indices disagree")
                yield f"lavfi.signalstats.YAVG={averages[index]:g}\n"
                index += 1
    if index != len(averages):
        raise FrameStatisticsParseError("luma and metadata frame counts disagree")


def camera_summary_graph(settings: FrameStatisticsSettings) -> str:
    # extractplanes copies the decoded Y values. Converting to gray rescales
    # limited-range video and would change blackout and exposure measurements.
    return frame_statistics_prefix(settings) + "metadata=mode=print:file=frames.txt,extractplanes=y"


def measure_camera_summary(
    video: Path,
    *,
    settings: FrameStatisticsSettings,
    toolchain: VideoMeasurementToolchain,
    cache_path: Path | None,
    samples: StagedFrameSamples | None = None,
) -> CameraFrameSummary:
    graph = camera_summary_graph(settings)
    provenance = FrameStatisticsProvenance(
        FRAME_STATISTICS_DEFINITION_VERSION, toolchain.ffmpeg_version, graph, settings
    )
    header = instrument_header(video, provenance)
    if cache_path is not None:
        cached = aggregate_cached_frame_statistics(
            cache_path, settings, header, _aggregate_camera_frames
        )
        if cached is not None:
            return CameraFrameSummary(**vars(cached), provenance=provenance)
    _validate_frame_statistics_filters(toolchain)
    with (
        tempfile.TemporaryDirectory(prefix="hflow-luma-") as directory,
        instrument_cache_output(cache_path, header) as output,
    ):
        lines = _camera_metadata(video, toolchain, graph, Path(directory), samples)
        if output is not None:
            lines = _copy_instrument_output_lines(lines, output)
        summary = _aggregate_camera_frames(lines, settings)
        if samples is not None:
            samples.decoded = True
        return CameraFrameSummary(**vars(summary), provenance=provenance)
