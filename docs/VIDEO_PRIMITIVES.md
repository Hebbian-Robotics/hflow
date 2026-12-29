# Local video preparation and measurements

These file-level APIs do not require a catalog, scheduler, model service, or
persistent workspace. Callers retain source identity and own output lifetimes.
FFmpeg-based APIs use HFlow's binary policy and may download managed binaries
unless the caller configures an installed toolchain.

## MCAP camera export

Install `hflow[video]` to export one camera to MP4. Supply an exact topic
for recordings with multiple cameras. The destination must be a new path.

```python
from pathlib import Path

from hflow.mcap_video import export_mcap_camera

video = export_mcap_camera(Path("session.mcap"), Path("front.mp4"), camera_topic="/front")
print(video.video_path, video.camera_topic, video.start_timestamp_ns, video.duration_millis)
```

This API accepts both protobuf `foxglove.CompressedVideo` and ROS 2
`foxglove_msgs/msg/CompressedVideo` in CDR. The latter retains its encoding
through ingest. The [episode video helpers](./PORTING.md#dialect-2-an-mp4-path)
require the protobuf schema.

Frame times are MCAP log times relative to the first selected frame, rounded to
microseconds. Each frame lasts until the next; the final frame repeats the prior
positive interval. At least two frames are required. Duplicate rounded timestamps,
unsupported formats, changing dimensions, B-frames, missing H.264 codec headers,
and gaps beyond the MP4 duration representation are rejected. H.264 access units
are remuxed with lossless AUD repair; supported JPEG/PNG and 8-bit raw images are
encoded as lossless RGB H.264. Raw recordings remain unchanged.

This is synchronous native decoding. A caller needing a hard execution deadline
must isolate it in a process and reap that process before deleting temporary media.
The `camera_video` enrichment produces constant-rate video.

## Direct model-video preparation

`hflow.importers.prepare_model_video(source, output, config, limits=...,
transform_config=...)` uses `VideoImportConfig` and `TransformConfig` to produce
canonical model-input pixels without first writing an MCAP. It shares the video
importer's direct source-to-H.264 encoding: fixed-rate sampling, aspect-preserving
resize and letterboxing, then libx264, with no JPEG intermediate. Output is an
atomically published caller-owned MP4.

`import_video_episode` and `prepare_video_episode` also accept `transform_config`.
Use the same `TransformConfig` for import, canonical SYNC, and direct preparation
to obtain identical decoded pixels. Custom `crf`, `gop_preset`, and explicit
`gop_seconds` are applied at import/direct preparation; explicit seconds override
the preset. Canonical SYNC validates and copies the encoded access units without
a second lossy encode. If requested CRF or effective GOP seconds differ from the
import metadata (or those settings are missing), SYNC raises `SourceNotConforming`
with instructions to re-import the original video with the requested settings.
Changing only grouping/compression settings does not require re-import. HFlow passes through
recorded H.264 without a first-party import record. It transcodes JPEG
and PNG images during SYNC.

For example, pass `TransformConfig(crf=18, gop_seconds=2.0)` as `transform_config`
to either import function and to `prepare_model_video`, and as `config` to
`write_canonical_episode`. Encoding choices live in `video_import/v1`, along with
source identity, sampling settings, and the actual FFmpeg version. Landing remains
a source episode: only caller metadata enters `episode/v1`; the canonical
transform still owns grouping, QC boundaries, and `provenance/v1`.

Samples retain the half-open excerpt grid and MCAP timestamps. When there is only
one sample, its H.264 encoder timing and exported MP4 packet/container duration
are one second, even for sampling rates below or above 1 Hz. Multi-frame output
uses the requested sampling rate.

`VideoImportConfig.maximum_encoded_bytes` defaults to 64 MiB (exclusive) for all
three entrypoints. FFmpeg is asked to stop at that size (it may overshoot by one
encoded packet); size is checked before Python reads/splits/validates the stream.
Reaching the limit rejects the excerpt without publishing output. Split larger
excerpts or explicitly raise the budget. Buffering is bounded by the selected
encoded-byte budget but includes copied access units, parser objects and validation
buffers: this is not a 64 MiB total-memory/RSS guarantee. Existing source/output
dimension limits, timeouts, bounded diagnostics, and temporary-file cleanup remain.

Expected media failures return `UnreadableVideo` or `UnsupportedVideo`; operational
failures raise. The exception-style `import_video_episode` raises `ValueError` for
unsupported excerpts, including the encoded-byte limit. Existing destinations raise
`FileExistsError`.

## Frame statistics

`hflow.video_statistics.measure_video_frame_statistics(video, settings=...,
toolchain=None, instrument_output_cache_path=None)` exposes file-level statistics,
settings, provenance, and errors as a public API. It creates a persistent
cache only when you pass a path.

Use a separate, disposable local file for `instrument_output_cache_path`.
HFlow reuses per-frame output when the measurement definition, FFmpeg
version, filter graph and local source file match. HFlow checks the file's
device, inode, size, modification time and status change time without
hashing the video. It also checks the completed cache size before parsing,
so a file cut short at a frame boundary triggers a fresh decode. This size
check cannot detect same-length edits. Changing only the aggregation
settings reuses that output. A successful decode replaces the cache atomically.

`FrameStatisticsSettings.luma_range` accepts `LumaRangePolicy.PRESERVE`
or `FULL`. The latter converts the declared input range to full-range luma
inside the filter graph without an intermediate video encode. Provenance
records the graph and settings. Measure the unpadded source because black
borders affect pixel statistics.

FFmpeg can recover a damaged picture by estimating missing pixels. It
counts as a decoded frame, so a zero decode deficit does not guarantee
intact footage. Brightness measurements for recovered pictures can vary
between decodes of the same recording.

### Automatic camera checks

When `App` runs only automatic checks and no custom enrichments,
`camera_frame_stats` can skip the signal-quality filters. FFmpeg runs
`blackframe` and `freezedetect` and streams each 8-bit luma plane through
`extractplanes=y` and `yuv4mpegpipe`. NumPy sums every pixel. HFlow rounds
the mean to the six significant digits used by `signalstats` before
applying exposure thresholds. The temporary file holds frame timestamps
and events. Raw frames stay in memory one at a time.

HFlow uses the full graph if a matching full cache exists, the build
cannot extract luma, or the frame numbers or counts disagree. A change
in resolution can cause this mismatch. Frames above 8,421,504 pixels also
use the full graph because some FFmpeg builds accumulate luma in a signed
32-bit integer. Use the pinned build for large frames. FFmpeg 6.1.1 can
report invalid luma on 8K footage.

When a full `App.process` call runs noncritical automatic checks and
contact sheets together, FFmpeg also samples JPEGs from the original
decoded pictures at 0.5 fps. Sampling at 1 fps or slower uses one JPEG
encoder thread to limit the number of full-resolution pictures in memory.
HFlow stages each camera's samples privately, filters out missing and
concealed frames using the same timestamp and
keyframe checks as `Episode.frames`, then publishes the frame directory
atomically. A sampling failure lets the check retry independently. The
media step can extract any missing samples itself.

Separate META and MEDIA invocations, selected-step runs and runs with
critical checks leave extraction to MEDIA. This preserves the quarantine
decision before media work begins. A cached summary also leaves any
missing samples to MEDIA.

The automatic summary has its own cache key. Direct calls, runs with
custom steps and the file-level API use the full graph, which also
computes temporal outliers and broadcast-range measurements.

## Raw blur and shake summaries

`hflow.blur.measure_video_blur(video, timeout_seconds=120, executable=None)` uses
FFmpeg's default `blurdetect` settings at the supplied frame cadence and resolution.
`BlurSummary` contains observed/scored frame counts and the mean finite raw score.
Nonfinite scores are unassessed, zero assessed frames produce a null mean, and
negative scores fail. `summarize_blur_scores` applies the same accounting to a
caller-supplied score stream.

`hflow.camera_motion.summarize_camera_shake(observations)` consumes filtered motion
observations in constant summary memory. Mean and RMS weight adjacent-pair duration;
maximum, assessment duration, and missing-context counts remain explicit. The final
frame has no following pair and contributes no extra duration. Missing observations
never become zero shake. Field of view is caller configuration, not calibration.

These measurements do not classify footage as blurry or unstable and are not
accuracy estimates. See [streaming camera motion](how-to/stream-camera-motion.md)
for extraction and filtering contracts, and [source sampling](how-to/sample-source-video.md)
for original-frame evidence selection.

## Shared window measurements

`measure_video_window_independently` uses the same single decode and selection,
but returns an `IndependentVideoWindowMeasurements` with a typed
`MeasurementFailure` for a branch whose Python motion calculation or output
parsing fails. `None` still means the branch was not selected. Source probe,
FFmpeg graph, timeout, and filesystem failures are shared and cannot yield
independent measurements. The original `measure_video_window` keeps its strict
all-or-nothing behavior.

`hflow.window_measurements.measure_video_window(source, window, selection,
limits=VideoLimits(), toolchain=None)` measures one `VideoWindow` of the original
source with a single decode. FFmpeg seeks the source, applies the window's `fps`
filter and its default display-rotation handling, then splits the frames between
the measurements chosen by `WindowMeasurementSelection`: `frame_statistics`
settings, `blur`, and `camera_shake` settings. No intermediate video is written.

Each branch applies exactly the filters of its file-level measurement, so results
equal measuring an uncompressed copy of the same window with
`measure_video_frame_statistics`, `measure_video_blur`, and `stream_camera_motion`.
They differ from measuring `prepare_video_window` output, whose lossy H.264 encode
changes pixel values. Unselected results are `None`. The window is clamped to the
source end. A start at or beyond the source end, a damaged source, or a window that
decodes to less than half its duration (at most 0.5 seconds) returns
`UnreadableVideo`; unsupported sources return `UnsupportedVideo`, as
`prepare_video_window` does. Timeouts and other process failures raise.
