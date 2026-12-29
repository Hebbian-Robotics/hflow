# HFlow architecture for Physical AI data pipelines

HFlow turns landed MCAP recordings into canonical episodes, quality
measurements and Parquet manifests. The [SDK and CLI](./RUNTIME.md) run
the pipeline in-process or submit it to Airflow. Collection systems trigger
ingest explicitly. Downstream consumers own loading and training.

Each [workspace](./HOSTING.md#the-workspace) has one data root. Pipeline
steps run in the user's Python environment and exchange references to
durable outputs. The SDK uses [MCAP Tools](https://github.com/Hebbian-Robotics/mcap-tools)
for [indexed reads, numeric decoding and writing](#language-choice).

## The data lifecycle

```
Landed MCAP (local directory or bucket)
    │
    ▼
Ingest in-process or with Airflow
    sync ──────────► meta ────► labels ───────► media
    canonical MCAP   checks     enrichments     contact sheets
    │                │          │               │
    └────────┬───────┴──────────┴───────────────┘
             ▼
       Parquet catalog ──► DuckDB SQL ──► manifest ──► downstream loader
```

### Landing and triggering

Collection lands raw recordings in a bucket or directory. With an Airflow runtime,
`hflow ingest <uri>` submits data-root-relative episode URIs to Airflow's REST API
v2 `dagRuns` endpoint. A collection rig or upload script can call that endpoint
directly. [Without a runtime](./RUNTIME.md#hflow-ingest-without-a-runtime),
the CLI runs the stages in-process.

**MCAP is the pipeline input boundary.** See the [format guide](./FORMAT.md)
for supported recordings. Other sources can enter through the
[LeRobot Dataset v3 importer](./how-to/import-lerobot-v3.md) or a
[converter](./how-to/write-a-converter.md).

## The episode container: canonical MCAP

Canonical episodes are standard [MCAP](https://mcap.dev/): video-optimizable, randomly
accessible, flexibly chunked, and natively visualizable. HFlow adds three
conventions for efficient reads and reproducible processing:

1. **H.264 with GOP length matched to the read pattern.** GOP length is a storage-vs-seek trade
   that depends on the consumer: VLA-style training samples short sparse windows (pays a keyframe
   seek per sample → short GOPs), world-model training reads long contiguous sequences (amortizes
   keyframes → long GOPs). HFlow exposes GOP as a writer preset keyed to model class because the
   best value depends on the training workload.
2. **Topic-group chunking.** The default groups separate cameras, large
   non-camera messages (`bulk`) and smaller signals (`state`). This lets
   indexed state reads skip video. `TransformConfig.topic_groups` overrides
   the assignment per topic. A time window can span several chunks in each
   group. See the [layout rules](./FORMAT.md#topic-group-chunking).
3. **Version stamps.** HFlow stamps every canonical episode with `schema_version`,
   `pipeline_version` (a content hash of the step configuration that produced it), and
   `robot_software_version` (from the source recording's metadata, when present). The corpus is
   assumed permanently mixed-version because large reprocessing jobs cannot be atomic, so
   curation filters by version and stale episodes are found and reprocessed selectively.

The remaining details are HFlow design decisions:

| Decision | Choice | Rationale |
|---|---|---|
| Camera messages | [`foxglove.CompressedVideo`](https://docs.foxglove.dev/docs/sdk/schemas/compressed-video) protobuf for transcoded images. Existing [H.264 streams](./FORMAT.md#in-band-video) retain their protobuf or ROS 2 CDR encoding. | Keeps the compressed video in the episode and preserves pass-through message fields |
| Where stamps and episode semantics live | MCAP Metadata records (task, operator, success label, embodiment, version stamps); Attachments for calibration/URDF | Keeps the episode self-contained and viewer-inspectable |
| Compression codec | zstd chunks | Uses the MCAP ecosystem default |
| Numeric parameters (GOP seconds, chunk sizes) | Configurable, with measured defaults | [The benchmark report](./BENCHMARKS.md) publishes the measurements and tradeoffs |

On-disk identifiers (metadata record names, channel naming) are neutral and format-versioned: they never embed the project name, so stored data is independent of branding.

HFlow aligns source clocks, maps topics and selects groups for each episode.
It sorts message headers by log time and output topic, preserving input
order within ties. This ordering affects the episode's content ID. HFlow
feeds the payloads in that order to the Rust writer in `hebbian-mcap`,
which serializes each group into MCAP chunks.

The shared package also owns `CompressedVideo` encoding, reading and payload
replacement for protobuf and ROS 2 CDR channels, H.264 inspection and optional
camera-to-MP4 export. Ingest inspects one picture per message and stages the
original bytes unless a missing access unit delimiter needs repair.
`hflow.mcap_video` adapts HFlow media limits to that exporter.
Codec dependencies remain behind the `video` extra.
Supported platforms install prebuilt wheels. See the
[contributor guide](../CONTRIBUTING.md) for dependency updates.

The full normative convention lives in [FORMAT.md](./FORMAT.md).

## Ingestion: the Airflow DAG

The [master ingest DAG](./RUNTIME.md#the-five-ingest-dags-a-master-and-four-stage-sub-dags)
runs four stages in order. `sync` writes or reuses the canonical episode,
`meta` runs quality checks, `labels` runs enrichments, and `media` produces
contact sheets. A run profile selects stages. Within those stages, callers
can select registered steps by name. The [catalog and completion markers](#storage-and-durability)
let later runs reuse completed work.

### Transform

The built-in transform preserves state samples at their source rates.
`TransformConfig` controls video encoding, topic groups, and chunking.
To align signals on a common grid, call `hflow.to_grid` in an `@app.derive`
function. The transform writes its result as a new, versioned channel.
Grid points are anchored to the Unix epoch. For fractional nanosecond
steps, HFlow rounds each point to the nearest nanosecond, breaking ties
toward the even timestamp. NumPy computes the grid in blocks, resetting
the fractional phase from the exact step at each boundary. Steps outside
the integer range use exact fractions directly. Linear interpolation uses
local time offsets to keep adjacent nanoseconds distinct. Quaternion interpolation
(`policy="slerp"`) aligns signs before interpolating along the shortest arc.

An `@app.transform` override supplies any derived channels itself when
calling `hflow.write_canonical_episode`.

Canonicalization needs the final payload sizes to choose topic groups
and chunk targets. Each output has a 96 MiB budget for staged payloads,
including 32 MiB reserved for messages of 1 KiB or less. Excess payloads
go to a temporary file beside the output. HFlow buffers writes in 1 MiB
blocks and flushes before reading data that may still be buffered.
Message headers still scale
with the number of messages. Reader batches, writer chunks and the encoded
H.264 output of one camera also contribute to peak memory.

Allow local space for the canonical file and the staged payloads, which
can approach the total uncompressed message size. For JPEG or PNG input,
allow additional space for one camera's compressed images. After checking
the source, HFlow feeds those images to FFmpeg from a temporary file.
Each output releases its temporary files on success or exception.
See the [canonicalization benchmark](./BENCHMARKS.md#canonicalization).

### Steps and resources

Steps without declared resources run before steps with requirements such
as `requires={"gpu"}`. The deployment supplies those resources. HFlow
does not probe GPU availability or route steps to specific worker pools.

### Batching

Airflow groups files by size using first-fit decreasing. A configurable
interval staggers batch starts deterministically to spread out worker load.

### Deployment modes

Airflow runs separately from the SDK. HFlow supports two deployment modes.

1. **Docker mode (default).** `hflow up` renders a Compose bundle: Airflow 3.x services + Postgres on LocalExecutor (apiserver, scheduler, dag-processor, triggerer; no separate worker container). The data root is a host directory mounted into the containers, or an object-store prefix (`s3://`, `gs://`, Azure) with a worker-local mirror (see [the runtime guide](./RUNTIME.md)). The SDK generates a private DAG-bundle directory (Airflow 3's `dag_bundle_config_list`) and pre-sets the configuration that traps newcomers (`dags_are_paused_at_creation=False`, examples off, object-storage-backed XCom so large accidental returns never hit the metadata DB).
2. **Bring-your-own Airflow.** `hflow deploy` emits the same DAG bundle as plain files plus a light runtime package for an existing deployment (Astronomer, MWAA, Cloud Composer, self-managed); the data root is either an absolute filesystem path visible on every worker or an object-store prefix (`s3://`, `gs://`, Azure). Bucket roots use an obstore-backed local mirror, so media processing still receives ordinary local files while durable publication stays store-native.

**Dependency isolation.** Compose builds the [task environment](./RUNTIME.md#what-up-builds-anatomy-of-the-bundle)
with uv in a shared Docker volume. Under LocalExecutor the scheduler runs
your steps in this separate Python environment so pipeline dependencies
can differ from Airflow's pins.

**Dev loop.** `await app.test(episode)` runs one episode in-process using the
same `App.process()` operation as the DAG. It leaves the catalog untouched
unless you pass `record=True`. Use `app.run()` to start the Compose runtime.

**Observability is Airflow's own UI**, exposed on localhost in Compose mode.
It shows per-step status, logs, retries, and reruns. The SDK adds plain-language
diagnostics for embedder-specific traps (`hflow status`); it does not replace
the UI.

### Data passing

Steps pass references (URIs, episode ids) and small measurements, never media bytes. Multi-gigabyte artifacts move through the data root; Airflow XCom is configured with an object-storage backend as a safety net.

## Quality checks and curation

Quality checks read the canonical episode. Their outcomes stay queryable at
curation time, so the corpus owner can filter by run status, camera
blackouts, or joint discontinuities.

HFlow's answer is a three-layer model, grounded in published curation research:

**Layer 1: checks output evidence, not verdicts.** A check returns episode measurements, timestamped observations, time intervals, and optional tags; everything lands in the catalog regardless of pass/fail. Rationale: the same stored evidence supports different policies without rerunning media processing, and quality heuristics are known to *invert* on real defects ([Voxel51's audit](https://voxel51.com/blog/robot-data-quality-scoring) found smoothness metrics scoring an early-gripper-release defect *better* than clean demos). A hardcoded verdict bakes the wrong call into the corpus; recorded evidence lets you re-decide with a query.

**Layer 2: gates are optional policy on critical checks.** A check may declare a user-owned `verdict` predicate, or a pipeline may attach a declarative `Gate` at registration (`@app.check(version="1", gate=...)`) that the runner evaluates over the measurements the check returned. HFlow ships *recommended* gates as values (`hflow.checks.RECOMMENDED_CAMERA_INTEGRITY`) so a starting threshold is documented and tunable, but nothing gates until a pipeline passes one in: a corpus is never quarantined by a number its owner did not choose. Gates are evaluated outside the check on purpose -- a threshold applied inside raises on a key that episode never produced, and the runner records that as an infrastructure error, discarding every measurement already computed. A gate composes with a check's own verdict by conjunction, so it can only ever tighten policy; and because rejecting a conjunction needs only one false conjunct while accepting needs every threshold read, a gate that cannot read a threshold *abstains* (recording a `gate-unevaluated:<pattern>` tag) rather than approving what it never inspected. A failed **critical** verdict tags the episode `quarantined:<check>` and skips its downstream steps (no enrichment spend on an episode with a dead camera); a failed non-critical verdict records a tag and the run proceeds (the critical/non-critical gate semantics described above). Quarantine is a tag, never a deletion: the field's strongest teams keep failures ([DROID](https://droid-dataset.github.io/) releases them, [1X trains on them](https://www.1x.tech/discover/redwood-ai), RoboMIND annotates their causes). A check *crashing* is infrastructure, not data: it retries and can fail the run, but is never recorded as a bad episode.

**Layer 3: curation is SQL over everything layer 1 recorded.** Measurements are catalog columns; a curation query emits `manifest.parquet`. Every measurement row carries the check's explicit, pipeline-owned version, so an author can bump a changed check, append new-version rows, and let curation pin exactly which versions are comparable. Versions are opaque identifiers, so pins use equality or set membership, never ordered ranges. `hflow stale` (`hflow.stale_episodes`) lists exactly which sources' latest runs predate the current pipeline or format versions, ready to pipe back into `hflow ingest` for selective reprocessing.

Dataset-level reporting includes **coverage denominators** (which checks ran on what fraction of episodes) because a statistic over half a delivery must not look like a statistic over all of it.

### The check library and the porting story

Porting existing QC code is the primary onboarding story:

```python
from your_existing_qc import check_joint_smoothness  # untouched


@app.check(version="1")
async def joint_smoothness(ep: hflow.Episode) -> hflow.CheckResult:
    from hflow.asyncio_utils import run_blocking

    channel = await run_blocking(ep.channel, "/joint_states")
    joints = await run_blocking(channel.to_numpy)  # extract
    result = await run_blocking(check_joint_smoothness, joints, rate_hz=100)  # unchanged
    return hflow.CheckResult(measurements=result)  # record
```

The [porting guide](./PORTING.md) covers arrays, tables, MP4 paths, JPEG
frames and metadata. Use `ep.iter_decoded_batches(topics=...)` for
incremental multi-topic decoding. Any MCAP library can read `ep.path`.

[Built-in checks](./how-to/enable-built-in-checks.md#what-each-one-measures)
record evidence under [distinct measurement keys](./CATALOG.md#naming-measurement-keys).
For example, `camera_frame_stats` measures every decoded frame. When only
automatic checks run, FFmpeg detects black frames and freezes and streams
the luma plane to NumPy. When a full default run also needs contact
sheets, the same decoder supplies the JPEG samples. Direct calls and
runs with custom steps use the full FFmpeg graph so
`camera_signal_quality` can share the decode. See
[frame statistics](./VIDEO_PRIMITIVES.md#frame-statistics) for cache and
fallback behavior. `camera_stability` uses OpenCV from the `motion` extra
to fit camera motion to tracked features.

Use [cohort statistics](./CATALOG.md#cohort-statistics) to compare
durations and action rates across episodes. Group by `content_digest`
or `media_digest` to identify duplicate recordings or camera streams.

### Model-based checks

A vision-language model check can extract frames with
`ep.frames(camera, fps=...)` or combine timestamped frames into a contact
sheet. The [OpenAI vision example](../examples/openai_vision/pipeline.py)
shows how a step supplies the endpoint, model, prompt and aggregation policy.

The [Build AI integrations](./how-to/run-build-ai-evaluation.md) measure
hand visibility and active manipulation. Each check accepts either a
caller-configured OpenAI-compatible model using Build AI's published
prompts or HFlow's separately versioned hosted implementation. The two
can return different results.

For local hand detection, [MediaPipe Hand Landmarker](./how-to/measure-hand-presence-with-mediapipe.md)
counts visible hands in sampled frames and records the model build. Keep
that measurement separate from judgments about whose hands are visible
or what they hold.

## Catalog and curation storage

HFlow appends episode, check and artifact records to a [Parquet catalog](./CATALOG.md)
under the data root. DuckDB queries these files directly. A curation query
writes a Parquet manifest that downstream consumers can load independently
of HFlow. For large manifests, see [memory-mapped loading](./how-to/load-manifest-mmap.md).

## Storage and durability

A local directory or bucket holds the durable outputs. Workers read bucket
objects through a local mirror validated by ETag and publish outputs back
to the store. Catalog appends use create-if-absent writes.

- **Canonical episodes.** Sync publishes a completion marker after writing
  the episode. To reuse it, sync checks the source bytes, pipeline and format
  versions, and FFmpeg build. Removing the marker forces a rebuild.
- **Checks and enrichments.** When callers select steps, the planner uses
  versioned catalog outcomes to identify outstanding work. A deleted
  artifact with a surviving catalog entry needs an
  [explicit rerun](./RUNTIME.md#re-ingesting-costs-only-what-is-not-already-current).
- **Failures.** A failed critical check marks an existing episode as
  quarantined and keeps its data. A source that fails to canonicalize has
  no episode ID. Its error and classification go into the
  [`ingest_failures` table](./CATALOG.md). Infrastructure errors can fail
  a run without labeling the recording as bad data.

## Language choice

Python owns pipeline policy and the public SDK. The shared Rust writer
handles MCAP serialization, NumPy handles numeric operations, and FFmpeg
handles video processing. Linux defaults to a verified FFmpeg build.
[Environment overrides](./ENVIRONMENT.md#runtime-configuration) allow
operator-managed binaries.

The [reader](../src/hflow/reader.py) streams indexed chunks through
`hebbian-mcap`. Rust selects chunks by topic, channel ID and log-time window,
orders equal timestamps by file position and returns encoded payloads in
per-channel batches. The [buffer adapter](../src/hflow/_mcap_buffers.py)
checks that unsigned MCAP timestamps fit signed NumPy nanoseconds.

Python reads summaries, metadata and attachments. For timing queries,
HFlow opens one timestamp index per reader. It uses the native
`open_timestamp_index` when available and a [NumPy reader](../src/hflow/_mcap_indexes.py)
with the pinned `hebbian-mcap` 0.2.2 wheel. Both check index framing,
counts, offsets and time bounds. Missing, oversized or inconsistent
indexes trigger a batch read. The index can supply times even when
payload bytes are damaged. CRC-validating readers always read messages.

`Episode.timestamps(topic)` returns a read-only view. It reflects edits
to a loaded channel. Video, frame alignment and the default duration check
use the recorded times independently of those edits. Duration reuses any
cached recorded times and reads the remaining indexes one channel at a
time. Channels without usable indexes share a single streaming pass.

With `validate_crcs=True`, a full indexed read checks stored chunk CRCs,
embedded schema and channel definitions, and message references. HFlow
uses a single pass when the native batch reader validates definitions.
The pinned `hebbian-mcap` 0.2.2 requires a separate integrity scan before
batching. Filtered strict reads use Python to preserve its chunk selection.
If the channel counts contradict the chunk index, the reader can check
message headers instead of relying on that index to skip channels.

If strict native reading fails, Python reads the original file handle and
skips batches already delivered on each channel. It can finish a recording
with an unsupported layout or report the MCAP library's CRC or decompression
exception. Ordinary native reads propagate `ValueError` for damaged
compressed data or a chunk size that disagrees with the index.

Before running steps, `App.process` uses the canonical content ID to
look up the integrity verdict for this path. A different ID requires a
fresh check, even if the size and modification time are unchanged.

The canonical integrity check decompresses indexed chunks in Rust and
checks stored chunk CRCs and message references. It does not decode the
payloads, verify attachments or compare each message-index entry with
its message. Timing queries trust structurally consistent index entries.
For timestamps from the message headers, use `episode.channel(key).timestamps`.
For unsupported layouts or validation errors, HFlow retries with the
strict Python reader to distinguish CRC failures from zstd errors.
Filesystem errors propagate. Sequential reads of unindexed files also
check the data section CRC when present.

[Episode](../src/hflow/episode.py) decodes general CDR, protobuf and JSON
messages on demand. Rust verifies recorded ROS 2 definitions before decoding
standard `JointState`, `Imu` and `Odometry` numeric fields. Use
`channel.to_numpy("linear_acceleration.x")` for IMU samples or
`channel.to_numpy("pose.pose.position.x")` for odometry. Dotted CDR field
paths also work through the Python decoder. Arrow uses native columns for
JointState arrays and IMU covariance arrays. For Odometry, the only
top-level field in the table besides timestamps is `child_frame_id`.
HFlow uses native UTF-8 and offset buffers when the installed decoder
provides them. With `hebbian-mcap` 0.2.2, it decodes these strings in Python.

With field selection available, the first explicit numeric read of IMU or
Odometry decodes one vector, quaternion or array. Reading X, Y and Z
reuses the same projection. A request for an unrelated numeric field
populates the remaining columns in one pass. An Odometry table can read
the frame IDs without building numeric columns. Every projection still
validates the complete CDR row.

For array and table access, call `to_numpy()` or `to_arrow()` directly.
See the [channel access guide](./PORTING.md#dialect-1-numpy-arrays) for
caching and mutation behavior and the [benchmarks](./BENCHMARKS.md#indexed-mcap-reads)
for measurements on recorded data.

## Tenancy

A workspace is single-tenant. Operators provide isolation, identity and
access controls. The [hosting guide](./HOSTING.md) describes how to submit
work using metadata and references while keeping recording bytes in the
workspace.

## References

Formats and infrastructure:

- [MCAP specification](https://mcap.dev/spec); [MCAP Python libraries](https://mcap.dev/docs/python/); [`mcap` Rust crate](https://docs.rs/mcap/latest/mcap/); [MCAP CLI](https://mcap.dev/guides/cli) (`doctor`, `recover`, `filter`)
- [foxglove.CompressedVideo schema](https://docs.foxglove.dev/docs/sdk/schemas/compressed-video); [H.264 support in Foxglove](https://foxglove.dev/blog/announcing-h264-support-in-foxglove)
- [Apache Airflow 3 architecture](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html); [dynamic task mapping](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/dynamic-task-mapping.html); [dependency-conflict guidance](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html); [object-storage XCom backend](https://airflow.apache.org/docs/apache-airflow-providers-common-io/stable/xcom_backend.html)
- [DuckDB](https://duckdb.org/); [Rerun](https://rerun.io/); [Foxglove](https://foxglove.dev/)
- [obstore](https://github.com/developmentseed/obstore); [blake3-py](https://github.com/oconnor663/blake3-py); [FFmpeg](https://ffmpeg.org/)
