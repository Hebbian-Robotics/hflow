# Embedded integration boundaries

These APIs support local services, external schedulers, and workers that own
their temporary storage. They do not schedule jobs, retain run state, or infer
customer quality policy. See [embedded workers](./how-to/run-embedded-workers.md)
for processing with `App.process_many(record=False)`.

## Video preparation

[`hflow.importers.prepare_model_frames`](../src/hflow/importers/video.py) selects JPEGs from
the fixed-rate H.264 excerpt produced by `prepare_model_video`. Supply distinct
indices in increasing order on that excerpt's timeline. The caller owns the
returned JPEGs. HFlow removes the intermediate video and publishes no output
directory for unreadable or unsupported inputs.

[`hflow.media.probe_video`](../src/hflow/media.py) accepts a local path or
[a loopback source](./how-to/sample-source-video.md#sample-a-video-in-object-storage).
Handle the returned `VideoInspection` by type.

- `VideoProperties` provides positive dimensions, frame rate and duration.
  Duration uses decimal arithmetic and `duration_millis` rounds up for coverage plans.
- `UnreadableVideo` indicates a recognized input decode failure or malformed properties.
- `UnsupportedVideo` indicates properties outside the supplied `VideoLimits`.

Duration comes from the first video stream, its `DURATION` tag, or the container
when it contains exactly one stream. Longer audio never extends video coverage.
Limits include input frame pixels, frame rate, duration, command timeout, and
combined probe/diagnostic output bytes. Limits are per command, not a deadline
for an entire multi-command pipeline. Filesystem failures, missing tools,
timeouts, output limits, and ambiguous tool failures propagate as operational
errors. Bounded diagnostic text is used internally to recognize input decode
failures; it is never included in public error messages.

`prepare_video_window(source, output, VideoWindow(...), limits=...)` produces
`PreparedVideoWindow` or a rejection outcome. It selects the inspected first
video stream, seeks with millisecond precision, resamples using FFmpeg's `fps`
filter, and encodes H.264 with the `veryfast` preset. The caller owns its output.
Existing output paths are refused and unsuccessful work leaves no partial output.
The result's `source_window` retains the logical source start, duration, and
sampling rate; its duration is clipped to the source's remaining duration at EOF.
`properties` describes the encoded file, whose last frame can pad its duration.
Use `source_window.duration_seconds` for source coverage and metric weights.
An interval starting at or beyond EOF returns `UnreadableVideo` without an output.

## Utility imports

Import `hflow.statistics` or `hflow.batching` for summaries and planning. These
modules use only the standard library. Public exports load lazily, so these
imports and their package-level equivalents do not initialize pipeline, media,
or model code. All modules ship in the single `hflow` distribution; its normal
installation dependencies are unchanged.

## Batch planning

[`plan_batches` and `plan_batches_from_files`](../src/hflow/batching.py)
balance bytes and keep each input whole. Set `maximum_items_per_batch` to cap
the item count. A fixed `batch_count` that cannot accommodate all items under
that cap raises before returning a plan. With `target_batch_bytes`, the planner
opens additional batches as needed and gives an oversized item its own batch.

## Bounded media commands

`hflow.ffmpeg.run_media_command` and `media_input_was_rejected` are public
process-boundary utilities for callers with custom FFmpeg commands. The runner
bounds combined output and elapsed time, reaps its process, and retains raw
diagnostics only in a non-repr result field. The classifier recognizes known
input decode errors; ambiguous and operational failures raise `MediaToolError`.
Callers remain responsible for choosing a safe command and for cleaning any
files that command writes.

## Logging ownership

HFlow library modules emit standard-library logging records under the `hflow.*`
namespace but do not configure application logging. Importing `hflow` leaves the
root logger and its handlers unchanged, and an embedding application that has not
configured logging receives no fallback output. Records continue to propagate,
so a host can enable HFlow logs through its own handler and formatting policy:

```python
import logging

handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

hflow_logger = logging.getLogger("hflow")
hflow_logger.setLevel(logging.INFO)
hflow_logger.addHandler(handler)
```

The installed `hflow` CLI is an application and therefore owns its presentation:
it shows `WARNING` and above by default, while `--verbose` enables `INFO`. The
workspace server is also an application boundary; its launcher delegates server
and access-log configuration to Uvicorn. Embedding applications and external
servers should configure handlers themselves instead of relying on either
command-line entry point's policy.

## Episode preparation

`hflow.importers.prepare_video_episode(source, output, config, limits=...)`
returns `ImportedVideoEpisode` or a rejection outcome. It shares the importer
implementation and preserves `VideoImportConfig`'s covering-frame sampling grid.
The existing `import_video_episode` API returns a path and raises for rejected
media. Both import APIs use the shared bounded probe and command execution.
Window encoding and episode import have distinct sampling contracts; bypassing
window encoding in an existing integration requires checking metric equivalence.

## Immutable source transfers

[`hflow.sources.download_source`](../src/hflow/sources.py)
uses a caller-configured obstore store, available through `hflow[bucket]`.
A custom `object_getter` may implement `SourceObjectGetter` instead; that path
does not require obstore. Core never discovers credentials or writes to the store.

`SourceExpectation` contains a `SourceRevision(object_name, version)` and optional
expected size and lowercase SHA-256. A planner may not know the hash yet; a worker
can require the planner's verified hash. The transfer verifies returned revision,
object key when supplied by the provider, declared and streamed size, and any
expected hash before atomically replacing the destination. Failures preserve an
existing destination and remove temporary files.

`DownloadedSource` retains the verified revision, byte count, and hash. It describes
the completed transfer; callers remain responsible for subsequent file mutation
and lifetime. `SourceReadError` has a generic public message; its exception cause
is private provider context and must not be serialized into external results.
The elapsed budget is checked between chunks. Configure provider request/read
timeouts as well, since a synchronous provider can block inside a read.

For [range reads](./how-to/sample-source-video.md#sample-a-video-in-object-storage),
`PinnedSourceRangeReader` requires a positive pinned size and refuses a SHA-256
expectation because partial reads cannot verify a whole-object digest.

## Evidence and result projection

`CameraQualityEvidence.from_measurements(measurements, camera_topic)` parses the
built-in black/highlight/shadow percentages and freeze duration into typed fields.
`measurement_names(camera_topic)` defines the corresponding measurement selection.
These measurements describe the processed stream; the caller defines coverage,
assessment duration, and acceptance thresholds. `finite_measurement` rejects
booleans, nonfinite values, and values outside an explicit range.

[`hflow.results.project_results`](../src/hflow/results.py) takes explicit
`CheckSelection` values mapping public check and measurement names to internal
ones. Unknown checks raise. For a measured check, an unknown measurement key
also raises. A selected measurement that
the pipeline superseded makes the whole selection unavailable, even if other
measurements survived.

A `MeasuredCheck` keeps scalar measurements separate from the optional quality
verdict. An `UnavailableCheck` distinguishes errors, skips and superseded checks.
See [projection examples](../tests/test_result_projection.py) for the exact
payload. It excludes paths, registration objects, diagnostics, tags and
unselected measurements. Callers own disclosure of selected values.
`to_json(maximum_bytes=...)` caps UTF-8 output size. It cannot bound memory
already occupied by the input report.

## Offline tool verification

`hflow.ffmpeg.verify_media_binary(path, MediaBinarySpec(...))` verifies SHA-256
before running a bounded version command and returns `VerifiedMediaBinary`.
It resolves the path before both operations and never downloads binaries.
`PINNED_LINUX_X86_64_FFMPEG` and `PINNED_LINUX_X86_64_FFPROBE` describe the retained
executables from the pinned Linux x86-64 distribution. Other builds supply their
reviewed specifications. Callers own directory permissions and protection against
concurrent modification; verification is not a filesystem sandbox.
