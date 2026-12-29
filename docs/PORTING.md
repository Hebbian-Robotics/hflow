# Add existing robotics quality checks to HFlow

You already have a script that checks joint limits, or flags dark frames, or asks a VLM whether the gripper reached the towel. This page shows how to run it inside HFlow **without rewriting it**: your function stays untouched, and two or three of our lines extract the input it already expects and record what it returns.

The accessor surface exists because robotics QC scripts consume a small set of input dialects: numpy arrays, an MP4 path, JPEG frames, a metadata dict. Each section below is one dialect: your original function first, then the wrapper.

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
from hflow.asyncio_utils import run_blocking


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

A check returns `hflow.CheckResult`: **measurements** (episode summaries), **observations** (timestamped repeated evidence), **intervals** (labeled time spans), and **tags**. Every field is recorded regardless of pass or fail. Thresholds are not baked into the corpus, because quality heuristics are known to *invert* on real defects (smoothness metrics have scored an early-gripper-release defect *better* than clean demos); stored evidence lets you re-decide with a query, while a stored verdict bakes in the wrong call.

A check *may* also declare a `verdict`, a boolean you compute from your own thresholds. On a check registered with `critical=True`, a `False` verdict **quarantines** the episode: it gets a `quarantined:<check>` tag and its downstream steps are skipped, so an episode with a dead camera never runs expensive enrichment. Quarantine is a tag, never a deletion. On a non-critical check, a `False` verdict records a `failed:<check>` tag and the run proceeds. A check that *crashes* is treated as infrastructure failure, not bad data: it is reported as an error and never recorded as a quality outcome.

## The pattern

```python
import hflow
from your_existing_qc import your_function  # untouched

app = hflow.App("my-pipeline")


@app.check(version="1")
async def my_check(ep: hflow.Episode) -> hflow.CheckResult:
    inputs = await run_blocking(ep.<accessor>, ...)          # our line: extract the dialect
    result = await run_blocking(your_function, inputs, ...)  # your line: unchanged
    return hflow.CheckResult(measurements=result)  # our line: record
```

`@app.check(version="1")` takes a required `version=` plus `name=` (defaults to the function name), `critical=`, `requires={...}` (capability set, e.g. `{"gpu"}`), and `gate=` (a declarative accept policy the runner evaluates over what the check returned). The version is your compatibility promise: keep it when a refactor preserves the meaning of the results, and bump it when code, configuration, a gate, or a dependency changes that meaning. HFlow stores the value exactly as declared and never inspects the function to derive another identity. Checks that declare no resources run before checks that do, so cheap integrity checks gate expensive model calls. The deployment supplies the requested resources. HFlow does not route steps to a particular worker or GPU pool.

Every step is called with exactly one argument, an `Episode`, so `@app.check(version="1")`, `@app.enrich(version="1")`, and `@app.derive("/topic", version="1")` refuse a function the runtime could never call: one with a required parameter beyond the episode, or with no positional slot to receive it. That refusal happens at registration, not once per episode, and the error shows the wrapper form to use instead. To pass configuration, bind it in a wrapper (`return await action_rate(ep, topics=[...])`) rather than adding a parameter.

## Dialect 1: numpy arrays

Your years-old script takes an `(N, joints)` array:

```python
# your_existing_qc.py -- untouched
def check_joint_smoothness(joints: np.ndarray, rate_hz: float) -> dict[str, float]:
    velocities = np.abs(np.diff(joints, axis=0)) * rate_hz
    return {"max_velocity_rad_s": float(velocities.max())}
```

The wrapper:

```python
@app.check(version="1")
async def joint_smoothness(ep: hflow.Episode) -> hflow.CheckResult:
    channel = await run_blocking(ep.channel, "/joint_states")
    joints = await run_blocking(channel.to_numpy)
    result = await run_blocking(check_joint_smoothness, joints, rate_hz=100)
    return hflow.CheckResult(measurements=result)
```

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
the encoded payloads and their lengths, so editing only the log times
leaves the media digest unchanged.

`content_digest` processes up to 32 channels at a time in topic and
channel-ID order. It reads unloaded telemetry together to avoid repeatedly
decompressing shared chunks. Each staged channel spills to a temporary file
in the episode work directory after 1 MiB. Allow space for the uncompressed
telemetry plus 16 bytes per message. Cameras, ROS 2 JointState channels
and already loaded channels go directly into the digest. If temporary storage is unavailable,
HFlow retries the affected group one channel at a time.

`keyframe_interval` inspects the `data` field of each H.264 video message.
It counts an IDR picture only when the message contains a single, delimited
access unit. Malformed messages and other formats still count toward the
frame total but cannot contribute a keyframe.

## Dialect 2: an MP4 path

Your script takes a video file, via OpenCV or your own ffmpeg subprocess:

```python
# your_existing_qc.py -- untouched
def measure_sharpness(video_path: str) -> dict[str, float]:
    capture = cv2.VideoCapture(video_path)
    ...
```

The wrapper:

```python
@app.check(version="1")
async def sharpness(ep: hflow.Episode) -> hflow.CheckResult:
    mp4 = await run_blocking(ep.video, "wrist_cam")  # lossless remux of the in-band H.264, cached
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

There is deliberately no generic model-client abstraction. Most models behind OpenAI-compatible endpoints do not take video, so the honest unit in v1 is the frame: you declare the sampling rate, call your client, and own how per-frame answers aggregate into an episode-level answer. Any compatible endpoint works: hosted, or vLLM/Ollama you run yourself. HFlow does include named integrations for the published Build AI hand-visibility and active-manipulation methodology; see the [Build AI guide](./how-to/run-build-ai-evaluation.md).

For a complete executable pipeline using OpenAI's Responses API and a
timestamped contact sheet, use
[Call an OpenAI vision endpoint from a step](./how-to/call-openai-vision.md).
The lower-level example below uses Chat Completions because that interface is
widely implemented by locally hosted OpenAI-compatible servers.

Keep the full client configuration next to the check that consumes it. Include every result-affecting setting in the registered version contract:

```python
import base64
import os

app = hflow.App("my-pipeline")
model_base_url = os.environ.get("MODEL_BASE_URL", "http://localhost:8000/v1")


@app.check(version="1", requires=("vision-model",))
async def gripper_reached_target(ep: hflow.Episode) -> hflow.CheckResult:
    from openai import AsyncOpenAI  # your client, your dependency

    answers: list[bool] = []
    sampled_frames = await run_blocking(ep.frames, "wrist_cam", fps=0.5)
    async with AsyncOpenAI(base_url=model_base_url, api_key="not-needed-locally") as client:
        for frame in sampled_frames:  # you declare the rate
            image_b64 = base64.b64encode(await run_blocking(frame.path.read_bytes)).decode()
            response = await client.chat.completions.create(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Is the gripper touching the towel? yes/no"},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            )
            answers.append("yes" in response.choices[0].message.content.lower())

    reached_fraction = sum(answers) / len(answers)  # aggregation is yours
    return hflow.CheckResult(measurements={"gripper_reached_fraction": reached_fraction})
```

Each `ExtractedFrame` carries its `path` and its `log_time_ns`, so a per-frame answer can become an interval, not just a ratio.

When annotations name exact source frame numbers, use the index accessor rather
than approximating them with an FPS:

```python
labeled_frames = ep.frames_at_indices("wrist_cam", frame_indices=[12, 87, 143])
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

**Episode-level questions on single-image models**: composite the frames into one timestamped grid. It works even on models that accept a single image, and it cuts vision tokens from N images to one:

```python
sheet = hflow.ffmpeg.contact_sheet(
    ep.frames("wrist_cam", fps=0.5),
    ep.workdir / "sheet.jpg",
    columns=4,
    max_tiles=24,  # more frames than this are sampled evenly, reported on the result
)
# send sheet.path as ONE image; sheet.tile_log_times_ns maps tiles back to times
```

`sheet.timestamps_burned` tells you whether relative timestamps were drawn into the tiles (it requires a system font); when `False`, pass `sheet.tile_log_times_ns` in the prompt instead.

## Dialect 4: the metadata dict

Your script keys off task labels or collection outcomes:

```python
# your_existing_qc.py -- untouched
def validate_labels(meta: dict[str, str]) -> dict[str, bool]:
    return {"has_task": bool(meta.get("task")), "labeled_success": "success" in meta}
```

The wrapper:

```python
@app.check(version="1")
async def labels(ep: hflow.Episode) -> hflow.CheckResult:
    return hflow.CheckResult(measurements=validate_labels(ep.metadata))
```

`ep.metadata` is a flat `dict[str, str]`: the episode semantics record (task, operator, success, embodiment, robot_software_version, plus whatever your rig recorded) merged with the version stamps (schema_version, pipeline_version, ffmpeg_version). Values are strings: `success` is `"true"`/`"false"`. `ep.metadata_records` exposes every MCAP Metadata record in the file, keyed by record name, when you need more than the merged view.
* Use `ep.attachments` to access episode-scoped files (like URDFs and calibration data) preserved by the format.

## Dialect 5: the escape hatch

The episode is standard MCAP; the accessors are conveniences, not a lock-in layer. If your script already speaks `mcap`, hand it the path:

```python
from mcap.reader import make_reader


@app.check(version="1")
async def my_raw_check(ep: hflow.Episode) -> hflow.CheckResult:
    with ep.path.open("rb") as stream:
        reader = make_reader(stream)
        ...  # your existing reader code, untouched
    return hflow.CheckResult(measurements={...})
```

The same is true outside checks entirely: canonical episodes open in Foxglove, Rerun, and any conforming MCAP tooling.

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
the registered function directly:

```python
import hflow

from my_pipeline import camera_blackout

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

This tests the check function only. It does not apply its registered gate,
produce run status or timing, enforce quarantine and ordering, or write catalog
rows. Follow it with `app.test(...)` when you need to
verify those pipeline behaviors; there is currently no check-name selector for
`app.test()`.

When the in-process loop is stable, `app.run()` or `hflow up` executes the
same pipeline as an Airflow DAG in the local Docker Compose runtime. For an
existing Airflow 3 deployment, `hflow deploy` emits the DAG and user-venv
bundle without calling a platform API. See the [runtime guide](./RUNTIME.md) for
both paths.

## See also

- [Documentation home](./README.md): choose a tutorial, how-to guide, reference, or explanation
- [Enable the built-in quality checks](./how-to/enable-built-in-checks.md): the sixteen packaged checks, and how to gate on one
- [Query quality evidence and create a manifest](./CATALOG.md): where measurements land, and the naming rules for keys
- [Runnable examples](../examples/README.md): commands, prerequisites, and expected output
- [OpenAI vision how-to](./how-to/call-openai-vision.md): a complete Responses API check
- [How HFlow fits the robotics data stack](./INTEGRATIONS.md): which responsibilities stay in HFlow and which stay in surrounding tools
- [Frequently asked questions](./FAQ.md): direct answers about formats, infrastructure, and project scope
- [Architecture](./ARCHITECTURE.md): the full design, with per-decision provenance
- [`examples/quickstart.py`](../examples/quickstart.py): the pattern on a synthetic episode, runnable today
