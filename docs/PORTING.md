# Add existing robotics quality checks to HFlow

A check can wrap existing code that consumes a NumPy array, MP4 path,
JPEG frames or a metadata dictionary. Start with the
[runnable quickstart](../examples/quickstart.py) to see how a joint
velocity calculation becomes a catalog measurement.

## Migrating synchronous pipelines

Check callbacks and the built-in checks are async-only. Define checks with
`async def` and await any check you call. `App.process`, `process_many`, `test`,
`test_many`, `process_stage_batch`, and `run_stages_directly` must also be awaited.
The `CheckResult` and report data models stay the same.

Use `asyncio.run(app.test("episode.mcap"))` at a synchronous script entry point.
Inside an existing event loop, use `await app.test("episode.mcap")` instead.
Transforms, enrichments, derived-channel hooks, and progress callbacks retain
synchronous signatures; HFlow runs blocking pipeline phases off the event loop.
Progress callbacks run on the caller's loop and should be brief.

For an existing blocking check, keep its implementation and adapt it explicitly:

```python
import hflow
from hflow.asyncio_utils import run_blocking

app = hflow.App("my-pipeline")


@app.check(version="1")
async def measure_episode(episode: hflow.Episode) -> hflow.CheckResult:
    return await run_blocking(existing_blocking_check, episode)
```

`run_blocking` waits for started thread work before propagating cancellation,
so episode files remain alive while that work uses them. Use it for blocking
media decoding and file work. Use native async clients for HTTP/model requests
so cancellation and `asyncio.timeout(...)` can interrupt waiting for I/O.

If the blocking work waits on something outside its thread, such as a local
model server reading the same files, use
`run_blocking_with_cancel_hook(stop_server, operation, ...)`. On cancellation it
runs the hook to completion before draining the thread, so the drain cannot wait
on a reader that only the hook can stop.

If existing code loops over windows, preparing each one and then waiting on a
model, `prefetch` from `hflow.asyncio_utils` prepares the next windows while the
current one is scored. See
[Score source windows with a model](./how-to/score-source-windows-with-a-model.md).

## The model: evidence, not verdicts

A [`CheckResult`](#what-your-check-returns) preserves measurements,
observations, intervals and tags even if the check fails. This lets you
[revise thresholds in SQL](./CATALOG.md#worked-queries) without running
the check again.

A check can also return a boolean `verdict`. A `False` verdict on a check
registered with `critical=True` tags the episode `quarantined:<check>`.
HFlow keeps the episode and skips later user checks, enrichments and media
generation. Automatic checks can still collect diagnostics. See
[check ordering and coverage](./CATALOG.md#coverage-denominators).

A noncritical failure adds a `failed:<check>` tag and processing continues.
If a check raises an exception, HFlow reports an execution error without
assigning a quality verdict.

## The pattern

Register a check with `@app.check(version="1")`. The
[decorator](../src/hflow/app.py) uses the function name by default. Set
`name=` to give the check a stable name across function renames.
[Version the result contract](#what-your-check-returns) when you change
what the check measures or how it gates an episode.

HFlow calls the function with one positional argument, an `Episode`.
Bind other required arguments in the wrapper. Registration rejects
incompatible signatures before processing begins. Checks without resource
requirements run first, so cheap checks can gate expensive model calls.
Declaring `requires={"gpu"}` leaves resource provisioning and worker
placement to your deployment.

## Dialect 1: numpy arrays

The [quickstart](../examples/quickstart.py) reads an `(N, joints)` array
from `/joint_states` and passes it to `check_joint_smoothness`. The wrapper
offloads both decoding and computation with `run_blocking`.

`to_numpy()` prefers a numeric array named `position`, then a single
numeric array, then a single numeric scalar. If several fields match at
the same priority, pass the name explicitly, as in `to_numpy("effort")`.
For nested ROS 2 CDR fields, use a dotted path such as
`to_numpy("linear_acceleration.x")` for IMU data or
`to_numpy("pose.pose.position.x")` for odometry.

When a check only needs timing, use `ep.timestamps(topic)` or pass a
channel ID. The result is a read-only `int64` array of MCAP log times
in nanoseconds. Recorded times are sorted and include duplicates. If
you edit a loaded channel's `timestamps` array, subsequent calls to
`ep.timestamps()` reflect those edits. Video and frame alignment keep
using the recorded clock.

An indexed query can read these times without loading video or other
payloads. This assumes the recorder indexed each message accurately.
The integrity scan does not compare every index entry to the corresponding
message header.

```python
stamps_ns = ep.timestamps("/joint_states")
dt_s = np.diff(stamps_ns) / 1e9
```

When working with a loaded channel, `channel.timestamps` aligns
row-for-row with `channel.to_numpy()`. Use a
[separate integrity check](./ARCHITECTURE.md#language-choice) to verify
the recording's compressed chunks.

With the `arrow` extra, `channel.to_arrow()` returns a `pyarrow.Table`
containing `log_time_ns`, top-level primitive scalars and numeric lists.
For example, IMU covariance arrays become columns. Nested messages stay
out of the table.

For standard ROS 2 telemetry, call `to_numpy()` or `to_arrow()` directly
to use [native decoding where supported](./ARCHITECTURE.md#language-choice).
If you need Python objects, choose how to access them.

- `channel.raw` exposes a mutable list of encoded payloads. Accessing it
  switches this channel to Python decoding for subsequent conversions.
- `channel.messages` decodes from that list once and caches the objects.
  Later conversions see edits to those objects. Replacing raw payloads
  does not invalidate the cache.
- `channel.iter_decoded()` decodes from `raw` on each pass. Edits to the
  objects it yields do not affect subsequent reads.

### Checks on encoded messages

Checks on the same `Episode` share cached channels. `content_digest`,
`media_digest` and `keyframe_interval` see edits to loaded encoded payloads.
They stream unloaded channels in batches without filling the channel cache.
Native JointState reads use a temporary snapshot and preserve lazy numeric
decoding. The content digest includes timestamps. The media digest hashes
the encoded frames and their lengths, so editing only the log times or
the timestamps inside the camera messages leaves the media digest unchanged.

The [digest implementation](../src/hflow/_content_digest.py) groups
unloaded telemetry channels to avoid repeatedly decompressing shared
chunks. Allow temporary storage for the uncompressed telemetry plus
16 bytes per message. If storage is unavailable, HFlow retries the affected
group one channel at a time.

`keyframe_interval` inspects the `data` field of each H.264 video message.
It counts an IDR picture only when the message contains a single, delimited
access unit. Malformed messages and other formats still count toward the
frame total but cannot contribute a keyframe.

## Dialect 2: an MP4 path

If your existing `measure_sharpness` function takes a video path, pass
it a cached MP4.

```python
@app.check(version="1")
async def sharpness(ep: hflow.Episode) -> hflow.CheckResult:
    mp4 = await run_blocking(ep.video, "wrist_cam")
    return hflow.CheckResult(measurements=await run_blocking(measure_sharpness, str(mp4)))
```

`ep.video()` remuxes H.264 to MP4 one message at a time without re-encoding.
Supply a full topic or a unique substring such as `"wrist_cam"`, or omit the argument
when the episode has just one camera.

When you pass a shared `workdir` to `Episode`, the cached MP4 and extracted
frames are keyed by both the recording and the topic. Replacing the file or
changing its metadata can trigger a fresh remux. `App.process` keeps a
separate work directory for each canonical content ID.

`ep.video()`, `ep.frames()` and `ep.frames_at_indices()` require the
`foxglove.CompressedVideo` schema. Ingest preserves existing ROS 2
`foxglove_msgs/msg/CompressedVideo` channels in CDR. Use the
[MCAP camera exporter](./VIDEO_PRIMITIVES.md#mcap-camera-export) from
`hflow[video]` for those channels or to preserve irregular frame timing.

The [automatic camera check](./VIDEO_PRIMITIVES.md#automatic-camera-checks)
`camera_frame_stats` uses `ep.video()` to measure blackout, freeze,
exposure and frame counts. It records black runs and freezes as
`black:<topic>` and `freeze:<topic>` intervals.

To make it *reject* episodes rather than only measure them, attach a gate at
registration instead of computing a verdict inside the check --
[enabling the built-in checks](./how-to/enable-built-in-checks.md#gate-on-one)
covers the shipped gates, writing your own, and why registration order matters.
Gating that way keeps the evidence: a verdict computed inside the check and
returned as a fresh `CheckResult(verdict=...)` throws away the measurements,
observations, intervals, and tags the instrument already produced.

For [file-level statistics](./VIDEO_PRIMITIVES.md#frame-statistics)
outside a pipeline, use the public API.

```python
from hflow.video_statistics import measure_video_frame_statistics

statistics = measure_video_frame_statistics(ep.video("wrist_cam"))
```

## Dialect 3: JPEG frames and your own VLM client

Choose the sampling rate, model, prompt and how per-frame responses
become an episode measurement. Include those choices in your
[version contract](#what-your-check-returns). For example, inside an
async check you can sample one frame every two seconds.

```python
sampled_frames = await run_blocking(ep.frames, "wrist_cam", fps=0.5)
```

Each frame has a JPEG `path` and a `log_time_ns` for timestamped evidence.
Account for missing samples on damaged recordings before aggregating.
When sending frames to a model, choose the example that fits your client.

- [OpenAI Responses API](../examples/openai_vision/pipeline.py) sends
  timestamped contact sheets inside a check. Follow the
  [setup guide](./how-to/call-openai-vision.md) for credentials and usage.
- [Chat Completions](../examples/score_source_windows.py) sends sampled
  JPEGs to an OpenAI-compatible endpoint, including a local server. This
  example works directly on [source video windows](./how-to/score-source-windows-with-a-model.md).
- [Build AI checks](./how-to/run-build-ai-evaluation.md) implement a
  published hand-visibility and active-manipulation methodology.

When annotations name exact source frame numbers, use the index accessor rather
than approximating them with an FPS:

```python
labeled_frames = await run_blocking(ep.frames_at_indices, "wrist_cam", frame_indices=[12, 87, 143])
```

Both frame helpers use FFmpeg's `wrapped_avframe` encoder and `framecrc`
muxer to trace decoded timestamps. A missing reference frame invalidates
dependent frames until the next decoded keyframe. If you supply a custom
FFmpeg build, include both components.

For synchronized annotations spread across several topics, stream decoded
batches in one pass instead of materializing each complete channel:

```python
for batch in ep.iter_decoded_batches(topics=["/pose/left_hand", "/camera/intrinsic"]):
    for log_time_ns, message in zip(batch.log_times, batch.messages, strict=True):
        process_annotation(batch.topic, int(log_time_ns), message)
```

For single-image models, combine samples into a timestamped grid.

```python
sheet = await run_blocking(
    hflow.ffmpeg.contact_sheet,
    sampled_frames,
    ep.workdir / "sheet.jpg",
    columns=4,
    max_tiles=24,
)
```

Send `sheet.path` as one image. If there are more frames than tiles,
HFlow samples them evenly. Use `sheet.tile_log_times_ns` to map the
selected tiles back to the episode and include those times in the prompt
if `sheet.timestamps_burned` is false.

## Dialect 4: the metadata dict

Your script keys off task labels or collection outcomes:

```python
def validate_labels(meta: dict[str, str]) -> dict[str, bool]:
    return {"has_task": bool(meta.get("task")), "labeled_success": "success" in meta}
```

The wrapper:

```python
@app.check(version="1")
async def labels(ep: hflow.Episode) -> hflow.CheckResult:
    metadata = await run_blocking(lambda: ep.metadata)
    return hflow.CheckResult(measurements=dict(validate_labels(metadata)))
```

`ep.metadata` is a flat `dict[str, str]`: the episode semantics record (task, operator, success, embodiment, robot_software_version, plus whatever your rig recorded) merged with the version stamps (schema_version, pipeline_version, ffmpeg_version). Values are strings: `success` is `"true"`/`"false"`. `ep.metadata_records` exposes every MCAP Metadata record in the file, keyed by record name, when you need more than the merged view.
* Use `ep.attachments` to access episode-scoped files (like URDFs and calibration data) preserved by the format.

## Dialect 5: the escape hatch

If your existing function reads MCAP directly, pass it `ep.path`.

```python
@app.check(version="1")
async def my_raw_check(ep: hflow.Episode) -> hflow.CheckResult:
    measurements = await run_blocking(measure_recording, ep.path)
    return hflow.CheckResult(measurements=measurements)
```

## What your check returns

| Field | Type | Meaning |
|---|---|---|
| `measurements` | `dict[str, float \| int \| str \| bool]` | Named facts that become catalog columns (record a run with `app.test(..., record=True)`, then query with `hflow.curate()` or any Parquet reader). Name them `<topic>/<metric>_<unit>`: the topic prefix keeps two steps from claiming one key, and the unit suffix lets downstream tools label the value without guessing. |
| `observations` | `list[hflow.Observation]` | Repeated structured evidence at episode timestamps. Each observation has a stable id, `timestamp_ns`, and scalar `values`; use it for per-frame predictions, references, human annotations, or event-level outputs without creating one episode column per sample. |
| `intervals` | `list[hflow.Interval]` | Labeled time spans; `Interval(start_ns, end_ns, label)` in nanoseconds of log time (the same clock as `ChannelData.timestamps`). |
| `tags` | `list[str]` | Free-form labels routed to the catalog. |
| `verdict` | `bool \| None` | Optional, user-owned. `None` means evidence only. `False` on a `critical` check quarantines the episode. Prefer `@app.check(version="1", gate=...)` over computing this inline: a gate is evaluated over the measurements you already returned, so a threshold aimed at a missing key cannot cost you the evidence. |

One measurement key may have only one owner, and the runner refuses a run where
two steps claim the same one --
[the naming rules](./CATALOG.md#naming-measurement-keys) explain why a shared
key is unrecoverable rather than merely untidy.

Every recorded result also carries the version the pipeline declared. Bump it when a changed check or retuned threshold should append new-version rows instead of being treated as comparable with the old results.

When comparability depends on data such as a prompt, model, response schema, or
threshold set, derive the version from that complete contract instead of
manually keeping a version string in sync:

```python
model_contract = {
    "endpoint": model_base_url,
    "model": model_name,
    "prompt": prompt,
    "temperature": 0.0,
    "response_schema": response_schema,
}


@app.check(
    version=hflow.step_version_from_contract("scene-judge-v1", model_contract),
    requires=("vision-model",),
)
async def scene_judge(episode: hflow.Episode) -> hflow.CheckResult: ...
```

`hflow.fingerprint_contract()` exposes the corresponding full canonical
SHA-256 for sample, method, and protocol identities. Contracts accept nested
JSON values, treat mapping order and list-versus-tuple representation as
equivalent, and reject non-string keys, non-finite numbers, and non-JSON
objects.

## The dev loop

```python
report = await app.test("episode_0001.mcap")
```

`app.test()` runs the whole registered pipeline on one episode **in-process**, with no Docker and no scheduler. It transforms the input into a canonical episode under `<data_root>/test-runs/`, runs every check with the ordering and gate semantics described above, prints a summary, and returns the full `TestReport` (per-check status, measurements, durations, quarantine tags). Iterate on a check in seconds; the canonical file it writes opens directly in Foxglove or Rerun for eyeballing.

Use `report.check("scene_judge")` to retrieve one check's typed run report.
HFlow guarantees registered step names are unique; requesting a name that is
not present raises `KeyError` and lists the available checks.

For a bounded local corpus experiment, use the same loop without rebuilding
concurrency plumbing in every pipeline:

```python
def print_progress(progress: hflow.TestManyProgress) -> None:
    print(f"[{progress.completed_count}/{progress.total_count}] {progress.report.source_path.name}")


batch_report = await app.test_many(
    ["episode_0001.mcap", "episode_0002.mcap"],
    max_workers=4,
    stages=(hflow.Stage.SYNC, hflow.Stage.META),
    on_progress=print_progress,
)
reports = batch_report.reports
```

`app.test_many()` returns a `TestManyReport` whose `reports` tuple preserves
input order and keeps at most `max_workers` episodes submitted at once. The
optional progress callback runs on the caller's event loop as episodes finish;
each event carries its original input index because completion order may differ
from report order. Sources must be distinct because each source owns one
test-run directory. A source-preparation or progress-callback failure stops new
submissions, cancels active checks, and drains started blocking work before
raising. No worker keeps writing after control returns to the caller. This remains an in-process
development convenience. Use [`app.process_many()`](./how-to/run-embedded-workers.md)
for an embedded production worker, or `app.run()` / a deployed runtime when the
corpus needs durable scheduling and retries.

### Test one check directly

For the tightest loop on one check, open an existing canonical episode and call
the [quickstart check](../examples/quickstart.py) directly from the repository root.
Substitute the canonical file path from the quickstart report.

```python
import hflow

from examples.quickstart import app, camera_blackout

with hflow.Episode("episode_0001.canonical.mcap") as episode:
    result = await camera_blackout(episode)

print(result.measurements)
print(result.intervals)
print(result.tags)
print(result.verdict)
```

The decorator returns the original function, so a check defined with
`@app.check(version="1")` remains directly callable. Use a canonical episode when you want
the same input shape the pipeline supplies at run time.

Calling the function directly skips registered gates, timing, quarantine
and catalog writes. To exercise the runner with just that check, select
its registered name on the application that owns it.

```python
report = await app.test("data/sample/episode_0001.mcap", step_names={"camera_blackout"})
print(report.check("camera_blackout").status)
```

Set `record=True` to append the result to the catalog. Omit `step_names`
to test ordering and interactions with other checks.

When the in-process loop is stable, `app.run()` or `hflow up` executes the
same pipeline as an Airflow DAG in the local Docker Compose runtime. For an
existing Airflow 3 deployment, `hflow deploy` emits the DAG and user-venv
bundle without calling a platform API. See the [runtime guide](./RUNTIME.md) for
both paths.

## See also

- [Documentation home](./README.md): choose a tutorial, how-to guide, reference, or explanation
- [Enable the built-in quality checks](./how-to/enable-built-in-checks.md): available checks and how to gate on one
- [Query quality evidence and create a manifest](./CATALOG.md): where measurements land, and the naming rules for keys
- [Runnable examples](../examples/README.md): commands, prerequisites, and expected output
- [OpenAI vision how-to](./how-to/call-openai-vision.md): a complete Responses API check
- [How HFlow fits the robotics data stack](./INTEGRATIONS.md): which responsibilities stay in HFlow and which stay in surrounding tools
- [Frequently asked questions](./FAQ.md): direct answers about formats, infrastructure, and project scope
- [Architecture](./ARCHITECTURE.md): the full design, with per-decision provenance
- [`examples/quickstart.py`](../examples/quickstart.py): the pattern on a synthetic episode, runnable today
