# Sample original video frames with complete window coverage

Use this when a worker needs bounded previews of an original video before
importing it into a canonical episode. The video can be a local file or, through
a byte-range reader, an object in storage that is never downloaded in full (see
[Sample a video in object storage](#sample-a-video-in-object-storage)). The
[runnable example](../../examples/sample_source_video.py) probes the original
duration, plans complete windows, writes JPEGs, and prints one JSON record per
window with source timestamps and any keyframe fallback reason. To send each
window's frames to a model while later windows are sampled, see
[Score source windows with a model](./score-source-windows-with-a-model.md).

## Run the example

From the repository root, with the normal uv environment and a local video:

```bash
uv run python examples/sample_source_video.py recording.mp4 \
  --output data/source-frames --maximum-window-millis 120000 \
  --maximum-frames 16 --mode keyframes_first
```

FFmpeg and ffprobe follow HFlow's normal binary policy, which may download a
managed build. The example reads the source and writes JPEGs under the new output
directory. It makes no model calls and uses no cloud credentials or scheduler.
Use a fresh output directory for each run; existing output is never overwritten.

## Plan every part of the source

`hflow.plan_source_windows(duration_millis, maximum_window_millis=...)` produces
the fewest windows that cover the entire duration. Windows are half-open
`SourceWindow(start_millis, end_millis)` values in playback time. Integer
millisecond arithmetic prevents gaps and overlaps. Window lengths differ by at
most one millisecond, with longer windows first.

For example, a 120,001 ms source with a 120,000 ms maximum becomes `[0, 60001)`
and `[60001, 120001)`. It never creates or discards a 1 ms tail.

`minimum_window_millis` defaults to 1 and `maximum_windows` to 10,000. An
impossible minimum or excessive count raises `ValueError` before allocating the
plan. Obtain the duration from `hflow.media.probe_video` and its
`VideoProperties.duration_millis`, which rounds the measured duration up to the
next millisecond. Object identity, revisions, hashes, source grouping, and worker
admission limits remain the caller's responsibility.

The planning module uses only the standard library and numeric guards. It can
run in an owner-side process without loading media, model, or pipeline modules.

## Choose a frame policy

Pass a `SourceFrameSampling` configuration to `hflow.sample_source_frames`:

| Mode | Selection |
| --- | --- |
| `UNIFORM` | First original frame in each temporal bin. Bin length is the greater of `minimum_interval_millis` (default 1,000) and window duration divided by `maximum_frames` (default 16). |
| `KEYFRAMES` | First encoded keyframe in each of `maximum_frames` equal temporal bins. The sampler seeks to each bin, so it reads only the bytes near the selected keyframes. |
| `KEYFRAMES_FIRST` | Try keyframes; fall back to uniform if fewer than two were selected or their timestamp span covers less than half the window. |

For [nearest keyframes](#nearest-keyframes-and-unpadded-evidence), choose relative positions instead of bins.

Bins start at the window boundary. The sampler probes the source time base and
selects bins using integer presentation timestamps, avoiding floating-point
rounding at frame boundaries. Timelines exceeding FFmpeg's exact arithmetic
range are rejected. A frame belongs to at most one bin. Empty
bins stay empty: the sampler neither duplicates frames nor invents presentation
timestamps to fill gaps. An empty keyframe window is a valid empty result;
callers must not interpret it as a negative model observation. Fallback depends
only on temporal coverage and is reported through `KeyframeFallbackReason`.

The result pairs every JPEG path with its actual `timestamp_seconds` as a Python
`Fraction`. Times are relative to the source container's playback origin, even
when its stored timestamps begin at a nonzero offset. They are not relative to
the requested window and are not MCAP log times. The example converts them to
floating-point seconds for JSON display; library callers can retain the exact
fractions. A preceding keyframe or a frame at the exclusive end is never included.

## Set limits and handle failures

See [SourceFrameSampling](../../src/hflow/source_sampling.py) for the frame,
canvas, byte and timeout limits. The default canvas preserves aspect ratio
with black padding. Width and height must be positive even integers. Increase
`maximum_window_millis` explicitly to sample a longer excerpt with the same frame
cap. Sparse samples over a long excerpt do not represent continuous 1 fps coverage.

The timeout starts after FFmpeg/ffprobe binary resolution and includes the time-base
probe. The existing media runner
kills and reaps the process on timeout or excessive diagnostics. Frame size is
checked after encoding. Source download limits and decoder memory limits belong
to the surrounding worker.

`SourceSamplingError` reports extraction failures without raw diagnostics. A
failed extraction removes its new output directory; completed earlier windows
in the example remain available. The caller owns successful local output and its
cleanup. These files do not establish resumable or durable run state.

## Sample a video in object storage

Wrap one pinned object version in `hflow.sources.PinnedSourceRangeReader`, which
takes an obstore store and a `SourceExpectation` with the revision and size. It
refuses an expectation that carries a SHA-256, because byte ranges cannot verify
a whole-object digest. Then pass the source that `hflow.serve_byte_ranges` yields to
`hflow.media.probe_video` and `hflow.sample_source_frames` in place of a path:

```python
import hflow
from hflow.media import probe_video
from hflow.sources import PinnedSourceRangeReader, SourceExpectation, SourceRevision

reader = PinnedSourceRangeReader(
    object_store,
    SourceExpectation(SourceRevision(object_key, object_version), size_bytes=object_size),
)
with hflow.serve_byte_ranges(reader) as source:
    duration_millis = probe_video(source).duration_millis
    samples = hflow.sample_source_frames(
        source,
        output_directory,
        window=hflow.SourceWindow(0, duration_millis),
        settings=hflow.SourceFrameSampling(
            mode=hflow.SourceSamplingMode.KEYFRAMES,
            maximum_frames=3,
            maximum_window_millis=duration_millis,
        ),
    )
    fetched_bytes = source.bytes_fetched
```

Any object with a `size_bytes` property and a `read_range(start, stop)` method
that returns exactly `stop - start` bytes or raises also works (see
`hflow.ByteRangeReader`). `PinnedSourceRangeReader` re-checks the revision, path,
and size on every range, so a replaced object fails with `SourceReadError`.

`serve_byte_ranges` runs a server on 127.0.0.1 with a random path until the
`with` block exits. FFmpeg and ffprobe read the object through it, so a probe or
sample returns the same result as it would for a local copy of the same bytes.
The server [caches recently read blocks](../../src/hflow/byte_range_source.py)
across probes and seeks. Evicted blocks can be fetched again. HTTP proxy
environment variables are removed for these runs. Credentials and object
versions stay in your reader and never appear in FFmpeg's arguments. The URL
does: while the block runs, any local process that can read FFmpeg's command
line can read the object's bytes. Use it on hosts that do not run untrusted
local users. Leaving the block waits for any read still in progress.

What is read depends on the mode. `KEYFRAMES` reads the container header and
the bytes from half a second before each bin start to its first keyframe. `UNIFORM`,
`NEAREST_KEYFRAMES`, and a `KEYFRAMES_FIRST` fallback read the whole window.
`UNIFORM` and the fallback first read one packet at the window start. In a
container without an index, such as MPEG-TS, they also read back from the
window start to the keyframe before it, since the window's first frames decode
only from that keyframe. `NEAREST_KEYFRAMES` does the same from the first
keyframe it selected, which can be decoded before the window starts.

If your reader raises, the consuming call re-raises that exception, not
`UnreadableVideo` or `SourceSamplingError`, so a storage or credential failure
is never recorded as unreadable media.

## Include sampling in check identity

Checks that adopt this sampler should include `SOURCE_FRAME_SAMPLING_VERSION`,
their effective `SourceFrameSampling` settings, window bounds, source identity,
and selected FFmpeg build in their version or input contract. Changing selection
can change measured results. This is a new original-source API; existing
`Episode.frames()` and Build AI `FrameSampling` keep their declared frame-rate
behavior. No canonical transform version changes are needed to use these helpers.

## Nearest keyframes and unpadded evidence

```bash
uv run python examples/sample_source_video.py recording.mp4 \
  --output data/keyframes --mode nearest_keyframes --keyframe-positions 0.15 0.5 0.85
```

`SourceSamplingMode.NEAREST_KEYFRAMES` selects unique codec keyframes nearest
caller-supplied `keyframe_positions`, expressed as fractions of the requested
window. Ties choose the earlier frame; results are chronological. Empty windows
remain empty and this mode has no uniform fallback. Position count must fit
`maximum_frames`.

Import `SourceFrameResize` from `hflow.source_sampling`. Set `resize=SourceFrameResize.FIT`
to fit within `width` and `height` without adding padding; the default `PAD` retains
the existing padded canvas. `scaling_algorithm` accepts `lanczos` (default) or
`bicubic`, and `jpeg_quality` accepts FFmpeg quality values 1 through 31 (default 5).
For example, a caller can choose positions `(0.15, 0.5, 0.85)`, a 960×960 fit box,
and JPEG quality 2. These are evidence settings, not a classification policy.

Nearest-keyframe probing shares the extraction deadline and is bounded by
`maximum_probe_bytes`. Returned timestamps retain the source's playback clock and
rational time base; subtract the window start explicitly for relative timestamps.
