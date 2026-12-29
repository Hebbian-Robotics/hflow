# HFlow storage, read, telemetry and camera benchmarks

The [benchmark scripts](../benchmarks) measure storage, chunk selection,
MCAP reads, telemetry conversion and camera checks on specific workloads.
Use the same input, settings and machine when comparing timings.

## Results at a glance

| Workload | Measured result | Why it matters |
| --- | --- | --- |
| [Canonicalization](#canonicalization) | **284 MiB** peak process memory for a 2 GB H.264 output | Stages excess payloads on local disk while HFlow determines the output layout |
| [Full local pipeline](#full-local-pipeline) | **4.66 s median** for four 396-frame camera streams | Includes transformation, default checks, contact sheets and catalog recording |
| [Indexed MCAP reads](#indexed-mcap-reads) | **0.70 CPU seconds** to read all 354,926 messages in a 2 GB canonical episode | Includes Python payloads and NumPy timestamps |
| Six-camera real footage | **48-50.5% less video payload** than the source JPEG payloads | Quantifies the storage effect without relying on synthetic test patterns |
| One-camera 1080p30 direct check | **11.15 s median** to inspect every frame of a 30 s episode | Measures a cold call to `camera_frame_stats` with the full signal-quality graph |
| Four-camera synthetic training windows | **2.42x fewer chunk fetches** than per-topic chunking | Shows how grouping topics by read pattern reduces sample assembly work |
| Six-camera real footage with 8 MB chunks | **2.81x fewer fetches and 3.21x fewer bytes fetched** than per-topic chunking | Demonstrates that chunk size and grouping policy must be tuned together |
| Joint state telemetry | **1.16 CPU ms** for 2,267 ROBOTIS timestamps | Reads the message indexes without loading the payloads |

Run the commands below from the repository root after `uv sync --locked`.
The canonicalization, telemetry and indexed read measurements use a
[local release build](../CONTRIBUTING.md#testing-an-mcap-tools-wheel)
of `hebbian-mcap` 0.2.3. Use the same wheel to reproduce those timings.
The storage, chunk layout and camera scripts accept `--quick`. See
[indexed MCAP reads](#indexed-mcap-reads) for the public reader commands.

```bash
uv run python benchmarks/storage_benchmark.py
uv run python benchmarks/read_benchmark.py
uv run python benchmarks/telemetry_benchmark.py
uv run python benchmarks/camera_frame_stats_benchmark.py
uv run python benchmarks/camera_frame_stats_benchmark.py --profile-filters
uv run python benchmarks/storage_benchmark.py --input nuscenes-mini-sample.mcap
uv run python benchmarks/read_benchmark.py --input nuscenes-mini-sample.mcap \
    --grouping read-pattern --chunk-size-bytes 8000000
```

### How to interpret the results

- The storage and layout fixtures include 320×240 synthetic FFmpeg patterns
  and a six-camera drive. Synthetic images compress unusually well.
- In the layout tables, a fetch means a distinct chunk selected from the
  index. Bytes are the sum of those chunks' compressed sizes. Timings use
  the stock Python `mcap` reader on local files. HFlow mirrors bucket
  objects locally, so these counts do not measure cloud requests or latency.
- The [reader benchmark](#indexed-mcap-reads) measures HFlow's batch and
  integrity APIs separately from the layout comparison.
- Camera-check wall time is machine- and content-dependent. Its benchmark uses
  a fresh `Episode` workdir for every repetition, so neither the remuxed MP4 nor
  the persistent FFmpeg instrument cache can turn a cold run into a cache hit.
- Storage reductions compare **video payload bytes** to isolate the codec
  effect. File sizes are shown alongside but carry
  every non-camera channel passed through byte-for-byte; on a lidar-heavy
  recording those dwarf the cameras and would swamp a file-level comparison.

## Full local pipeline

Run [the pipeline benchmark](../benchmarks/pipeline_benchmark.py) on a
local source MCAP. Each invocation runs `App.process` once in a fresh
temporary workspace, including the catalog append. HFlow removes the
workspace after printing one JSON result. Allow space for the canonical
recording, [staged payloads](./ARCHITECTURE.md#transform), MP4s and extracted frames.

```bash
uv run --locked python benchmarks/pipeline_benchmark.py --input "$EGO_SOURCE"
```

Compare the `episode_id` and `output_sha256` fields on repeated runs with
the same source path and toolchain. The digest covers check results and
contact sheet bytes, excluding temporary paths and timings. The script
computes it after timing ends. `remaining_wall_s` includes work outside
timed steps, such as canonicalization, integrity checking and catalog I/O.

These are medians of three fresh processes on a shared eight-CPU Linux host
using the [telemetry environment](#dense-ros-2-telemetry) and FFmpeg
`n8.1.2-50-g1a748fe2cd-20260831`.
Compare stage costs on the same machine under similar load. CPU time
includes child processes. The last two columns give separate peak resident
set sizes for Python and the largest child. Those peaks can occur at
different times.

| EgoDemo recording | Frames per camera | Wall s | CPU s | Frame statistics s | Contact sheets s | Python MiB | Largest child MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turn off the faucet, two cameras | 154 | 1.31 | 5.33 | 0.99 | 0.11 | 105 | 183 |
| Affix Shipping Label (on Package Surface), four cameras | 396 | 4.66 | 24.77 | 3.90 | 0.30 | 123 | 193 |

Both recordings used the [automatic camera check](./VIDEO_PRIMITIVES.md#automatic-camera-checks).
Frame statistics include JPEG sampling in this combined run. The contact
sheet step reuses those frames. FFmpeg uses one JPEG encoder thread at
the contact sheet rate of 0.5 fps. Peak memory depends on frame size and
the number of frames buffered by the decoder and encoders. Separate META
and MEDIA runs or custom checks can have different costs.

For these runs, set `EGO_SOURCE` to one of the following recordings under
[`EgoDemo-natural-100`](./how-to/run-egosuite-hand-evaluation.md).

- `EgoStand-body/mcap/Turn off the faucet/10ca5150-d15e-475e-b9d2-54e335aa17ee.mcap`
- `EgoProStandard/mcap/Affix Shipping Label (on Package Surface)/4d4b6b98-4ffb-4b4d-ab7d-7d0feb7aaf28.mcap`

## Canonicalization

Use the four-camera, 354,926-message [EgoDemo source](#indexed-mcap-reads).
Allow 4.2 GB of free space in the temporary directory.

```bash
uv run --locked python benchmarks/pipeline_benchmark.py --transform-only --input "$EGO_SOURCE"
```

This mode times `write_canonical_episode` alone. It streams the finished
file through SHA-256 after timing and memory sampling. Compare
`canonical_bytes` and `canonical_sha256` across runs with the same input
and toolchain. The [payload budget](./ARCHITECTURE.md#transform) covers
only the bytes retained while HFlow chooses the output layout.

Across three fresh processes on the shared Linux host, median wall time
was 5.90 s and peak process memory ranged from 283 to 284 MiB.
All three outputs contained 2,002,102,447 bytes with SHA-256
`ead870c33b88d3b3d1150e371b032915611a8b825d32c003e19f303eb9164ac5`.
The source already carries H.264, so these runs used no FFmpeg encoder.
The operating system's file cache and temporary disk usage are separate
from the process memory measurement.

## Dense ROS 2 telemetry

The [telemetry benchmark](../benchmarks/telemetry_benchmark.py) generates
30,000 seven-joint ROS 2 `JointState` messages at 1 kHz with no cameras.
Each run transforms a new canonical file and verifies its integrity. The
three operations below each open a fresh `Episode` and read the channel,
including decoding, through the named public API. These are independent
measurements. They exclude the transform, integrity scan and network I/O.

Times are medians over five runs after one warm-up on a shared Linux
x86-64 host (AMD EPYC 9B14) with CPython 3.12.13, `hebbian-mcap` 0.2.3,
`mcap` 1.7.0, `mcap-ros2-support` 0.7.0, NumPy 2.5.5 and PyArrow 26.0.1.

| Operation | CPU ms | Wall ms |
|---|---:|---:|
| Open through `to_arrow()` | 15.2 | 15.2 |
| Open through `to_numpy("position")` | 15.6 | 15.6 |
| Open through `to_grid()` at 100 Hz | 16.3 | 16.3 |

The script checks every result against a Python object implementation.
Decoding `.messages` alone took 377.6 ms of CPU time. From those cached
objects, generic Arrow conversion took another 276.4 ms. Building the same
table with explicit JointState columns took 32.5 ms **after decoding**.
The direct Arrow measurement includes reading and decoding the channel.

## Indexed MCAP reads

The [reader benchmark](../benchmarks/reader_benchmark.py) opens a fresh
reader per operation. The table uses the same host, packages and repetition
count as the telemetry benchmark. The filesystem cache was warm. Times
exclude network access, transformation and video decoding.

| Recording and operation | Messages | CPU ms | Wall ms |
| --- | ---: | ---: | ---: |
| EgoDemo canonical, integrity check | 354,926 | 480.58 | 481.25 |
| EgoDemo canonical, all channels | 354,926 | 695.84 | 696.64 |
| EgoDemo canonical, all channels with CRC validation | 354,926 | 755.86 | 755.99 |
| EgoDemo canonical, episode duration | 354,926 | 16.77 | 16.85 |
| EgoDemo canonical, content digest | 354,926 | 3,182.97 | 3,184.22 |
| EgoDemo canonical, head pose timestamps | 16,901 | 6.32 | 6.33 |
| EgoDemo canonical, head pose | 16,901 | 110.50 | 110.51 |
| EgoDemo canonical, head pose for one second | 30 | 1.09 | 1.10 |
| EgoDemo canonical, left head camera timestamps | 16,901 | 6.81 | 6.81 |
| EgoDemo canonical, left head camera | 16,901 | 326.69 | 326.71 |
| EgoDemo canonical, left head camera for one second | 30 | 1.34 | 1.35 |
| ROBOTIS, all channels | 8,313 | 31.01 | 31.01 |
| ROBOTIS, episode duration | 8,313 | 2.59 | 2.53 |
| ROBOTIS, content digest | 8,313 | 164.58 | 164.32 |
| ROBOTIS, joint state timestamps | 2,267 | 1.16 | 1.16 |
| ROBOTIS, joint states | 2,267 | 10.82 | 10.82 |
| ROBOTIS, joint states for one second | 197 | 0.77 | 0.78 |

The timestamp rows measure `Episode.timestamps()` with the native index
reader. The script checks every timestamp against a full channel read
outside the timed loop. For recordings with unique topic names it also
times `episode_duration` on a fresh episode and checks the span, topic
count and message count against the summary. The channel reads include
delivery of encoded payloads. The [strict full read](./ARCHITECTURE.md#language-choice)
validates CRCs and definitions in the same pass.

Use `--content-digest` to time [hashing every channel](./PORTING.md#checks-on-encoded-messages).
The script checks that the digest matches across repetitions and prints
it for comparison between runs. The four-camera file used about 128 MiB
of temporary storage for telemetry. Disk throughput can affect the result.

The four-camera EgoDemo canonical file has 23 channels, 736 checksummed
chunks and 2,002,102,447 bytes. The integrity scan reads the indexed
message stream and checks stored chunk CRCs. ROBOTIS has no chunk CRCs,
so the table omits its integrity timing. Each one-second window starts at
the recording's midpoint.

Use the [ROBOTIS sample](#robotis-reader-sample) or
follow the [EgoDemo access instructions](./how-to/run-egosuite-hand-evaluation.md).
The EgoDemo source is `EgoProStandard-body/mcap/Return Meeting Table Clutter to Place/08526909-8bd3-4f60-9765-75a0af9254d3.mcap`
with SHA-256 `fa70f8de6b50f934af1e7b7c2f313a765f500fac074dc3df621507ce0bf5d49f`.
Set `EGO_SOURCE` to the local file and allow 4.2 GB for the canonical file
and temporary payloads during the transform.
The last command uses the downloaded ROBOTIS sample.

```bash
mkdir -p data
output_dir=$(mktemp -d data/mcap-reader.XXXXXXXX)
uv run --locked python - "$EGO_SOURCE" "$output_dir/ego-canonical.mcap" <<'PYTHON'
import sys
from hflow.transform import write_canonical_episode
write_canonical_episode(sys.argv[1], sys.argv[2])
PYTHON
uv run --locked python benchmarks/reader_benchmark.py \
  --input "$output_dir/ego-canonical.mcap" \
  --topic /pose/head --topic /sensor/camera/head_left/video --content-digest
uv run --locked python benchmarks/reader_benchmark.py \
  --input robotis-button-push-107.mcap --topic /joint_states --content-digest
```

### Recorded IMU and odometry

These measurements compare two ways to read a numeric field.
The first materializes `.messages` and calls `.to_numpy(field)`. The
second calls `.to_numpy(field)` directly. Both open a fresh episode and
read the channel. The script checks that the arrays agree.

| Recorded ROS 2 field | Messages | Via objects (wall ms) | Direct (wall ms) |
| --- | ---: | ---: | ---: |
| IMU `linear_acceleration.x` | 144,706 | 2,546.85 | 102.75 |
| Odometry `pose.pose.position.x` | 72,380 | 2,145.74 | 50.32 |

Use `--arrow` with one topic to time the same comparison for `to_arrow()`.
The benchmark checks table values, schema and metadata before timing.
For Odometry, the table contains log times and child frame IDs. Use
`--field` to measure a nested numeric column.

Reading the same 72,380 Odometry messages into Arrow took **49.23 ms**
directly and **2,500.45 ms** via Python messages. An Arrow-only read
extracts the child frame IDs without building numeric columns. Reading a
single axis with `to_numpy` also decodes the other axes of the vector so
subsequent reads on that channel can reuse them.

The [campus drive](https://huggingface.co/datasets/OneLegend/av-campus-drives/tree/main/av-20261023T205524/bag)
was a ROS 2 SQLite bag with SHA-256
`6a6759be9b7fef4611b264b8a76352cfad0f6ca7cd89af95ac292c41163c1128`.
The conversion copied each topic's CDR payloads
unchanged into a separate zstd MCAP, ordered by timestamp and row ID,
using the recording timestamp for both MCAP times. The bag supplied type
names only. The numeric projection matched dynamic decoding for all 37
IMU and 85 odometry doubles per sample using the standard definitions.
Repeating with schemas from a [second recording](https://huggingface.co/datasets/OneLegend/av-campus-drives/tree/main/campus_2026-10-23_00-10/bag)
gave identical values. No recordings are distributed with HFlow.

```bash
uv run --locked python benchmarks/reader_benchmark.py \
  --input imu.mcap --topic /xsens/imu/data --field linear_acceleration.x
uv run --locked python benchmarks/reader_benchmark.py \
  --input odometry.mcap --topic /odometry/filtered --field pose.pose.position.x --arrow
```

## Camera evidence throughput

The [full local pipeline](#full-local-pipeline) measures the automatic
camera check. The benchmark below calls `camera_frame_stats` directly.
This runs the full FFmpeg graph, including frame differences, temporal
outliers and broadcast-range measurements for `camera_signal_quality`.
With matching settings both checks share a single decode per camera.

The script first transforms one deterministic synthetic episode, reports that
time separately, then runs the check three times with a new workdir each time:

```bash
uv run python benchmarks/camera_frame_stats_benchmark.py
# --quick uses a 3 s, 320x180 development fixture
```

On the same Linux host as the telemetry benchmark, FFmpeg
`n8.1.2-50-g1a748fe2cd-20260831` decoded all 900 frames in each run.
The median cold check took **11.153 seconds** for 30 seconds of 1920×1080
video at 30 fps. The transform took 8.403 seconds separately.

### Where the time goes

With `--profile-filters` the script times individual FFmpeg filters
on the same MP4. Each row is a separate run.

| Filter path | Wall time |
|---|---:|
| Decode only | 1.118 s |
| Decode + `format=yuv420p` | 1.597 s |
| Decode + `blackframe` | 1.448 s |
| Decode + `freezedetect` | 1.087 s |
| Decode + `signalstats=stat=tout+brng` | 12.605 s |
| Complete filter graph | 13.169 s |

`signalstats` accounts for most of the filter time. Its `BRNG` statistic
evaluates the Y, U and V planes. The [automatic camera check](./VIDEO_PRIMITIVES.md#automatic-camera-checks)
needs only the mean luma from this filter and can compute it from Y alone.

## Storage by GOP preset

HFlow's transform re-encodes per-frame JPEG into in-band H.264 with GOP
length matched to the read pattern.

The 30-second synthetic episode contains two 320×240 cameras at 15 Hz.
Both layouts use zstd compression. The reduction compares H.264 video
payload bytes with the sum of the source JPEG payload bytes.

| layout | file size | video payload | video reduction vs JPEG | transform time |
|---|---|---|---|---|
| per-frame JPEG payloads (baseline) | 6.11 MB | 6.11 MB | - | - |
| source MCAP (JPEG in-band, as recorded) | 4.28 MB | 6.11 MB | - | - |
| canonical MCAP, `gop_preset=vla` (1 s GOP) | 1.41 MB | 1.16 MB | **80.9%** | 0.6 s |
| canonical MCAP, `gop_preset=world_model` (6 s GOP) | 1.29 MB | 1.01 MB | **83.5%** | 0.8 s |

The synthetic images compress unusually well. Even the source MCAP
is smaller than the sum of its JPEG payloads because zstd exploits
repetition across frames. On the six-camera nuScenes recording below,
the video payload reduction ranges from 48% to 50.5%. The longer GOP
saves more space but increases the distance between seek points.

## Chunk fetches and throughput by layout

The [layout benchmark](../benchmarks/read_benchmark.py) writes the same
60 s of content (four 15 Hz cameras and 100 Hz `/joint_states`) with
800 KB chunk targets. Per-topic chunking gives each topic its own stream.
The stock Python writer interleaves all topics into one stream. HFlow
groups the cameras together and keeps state in separate chunks.

Training-style samples (200 seeded 1 s windows, each reading all 4 cameras +
state):

| layout | fetches/sample | compressed MB fetched/sample | wall-clock (local) |
|---|---|---|---|
| Per-topic | 5.04 | 0.963 | 855 ms |
| Interleaved | 1.11 | 0.538 | 305 ms |
| Topic-group | **2.08** | 0.830 | 570 ms |

The state-only workload scans the full `/joint_states` stream ten times.

| Layout | Fetches/scan | Compressed MB fetched/scan | Wall time (local) |
|---|---|---|---|
| Per-topic | 3.00 | 0.437 | 76 ms |
| Interleaved | 6.00 | 2.889 | 93 ms |
| Topic-group | **3.00** | **0.437** | 74 ms |

Grouping used **2.42× fewer chunk fetches** and made local reads 1.50×
faster than per-topic chunking on training samples. Interleaving performed
best for multi-view samples. For the state-only scan it pulled 6.6× the
bytes and twice the chunks of the grouped layout.

## Real footage: nuScenes mini scene

**Dataset**: one nuScenes v1.0-mini scene converted to MCAP by
`nuscenes2mcap`, hosted by the
[Lichtblick](https://github.com/lichtblick-suite/lichtblick) project.
19.2 s, six 1600x900 cameras at ~11.5 Hz as `foxglove.CompressedImage` JPEG
(199.94 MB of image payloads), plus lidar, five radars, `/imu` (~99 Hz),
odometry, TF, grids, and 22k ROS 1 diagnostics messages, 512 MB in all.
Not redistributed here; fetch it yourself:

```bash
curl -fLo nuscenes-mini-sample.mcap \
    https://mcap-proxy.lichtblick.workers.dev/NuScenes-v1.0-mini-scene-sample.mcap
# sha256 089b5be708d2536a8c7e341f4d2b62dc618a581525e4db8d15c93ec5ce446547
```

License CC BY-NC-SA 4.0 (non-commercial research). *Adapted from nuScenes
dataset. Copyright 2020 nuScenes.*

### Storage, real footage

| layout | file size | video payload | video reduction vs JPEG | transform time |
|---|---|---|---|---|
| per-frame JPEG payloads (baseline) | 199.94 MB | 199.94 MB | - | - |
| source MCAP (JPEG in-band, as recorded) | 512.26 MB | 199.94 MB | - | - |
| canonical MCAP, `gop_preset=vla` (1 s GOP) | 349.84 MB | 103.90 MB | **48.0%** | 18.9 s |
| canonical MCAP, `gop_preset=world_model` (6 s GOP) | 344.89 MB | 98.96 MB | **50.5%** | 22.6 s |

Real footage lands at **48-51% video reduction**. These cameras run at ~11.5 Hz
(far less temporal redundancy than a 30 Hz wrist camera), the source JPEGs
are already well compressed (~150 KB per 1600x900 frame), and the encode uses
the default `crf=23` with no per-deployment tuning. Manipulation-robot
footage (static scenes, high frame rates) sits between this and the
synthetic upper bound. Transform throughput on this box: the full 512 MB
recording (decode 1,318 JPEGs, encode six H.264 streams, pass 312 MB of
sensor data through) takes ~19-23 s per preset.

### Reads by grouping and chunk size

The [default layout](./FORMAT.md#topic-group-chunking) isolates large
non-camera topics in `bulk`. In the benchmark, `--grouping schema-default`
uses the transform's automatic grouping. `--grouping read-pattern` sets
explicit non-camera groups using mean source payload size and the same
16,384-byte cutoff.

With read-pattern grouping, training samples (200 seeded 1 s windows, all six
cameras + `/imu`):

| chunk size | layout | fetches/sample | compressed MB fetched/sample |
|---|---|---|---|
| 800 KB flat | per-topic | 12.93 | 10.14 |
| 800 KB flat | topic-group (read-pattern) | **9.18** | **6.65** |
| 8 MB flat | per-topic | 7.56 | 49.26 |
| 8 MB flat | topic-group (read-pattern) | **2.69** | **15.34** |
| 5.41 MB flat | topic-group (read-pattern) | **3.08** | **12.32** |
| **derived per group** (the default) | topic-group (read-pattern) | **3.79** | **11.21** |

### Per-group chunk targets

Each group's target is derived
from the rate *that group* is written at and the read window its workload
implies (`hflow.format.derived_chunk_size_bytes`): a read covering `W` seconds
of a group written at `R` costs about `1 + R*W/C` fetches and `C + R*W` bytes,
so with `x = C/(R*W)` their product is `R*W*(2 + x + 1/x)` -- minimized exactly
at `C = R*W`. For this recording's camera group that is 5.4 MB/s x 1 s; every
other group here falls below the 800 KB floor and takes it.

Measured against the flat targets on the product they trade off:

| chunk size | fetches x MB |
|---|---|
| 800 KB flat | 61.0 |
| 8 MB flat | 41.3 |
| **derived per group** (the default) | **42.5** |
| 5.41 MB flat | 38.0 |

The derived layout selected 3.79 chunks per sample versus 9.18 with a
flat 800 KB target, at 1.7× the bytes. A flat 5.41 MB target also increases
the state chunk size on this recording. This brought the full `/imu` scan
from 16 chunks to 3 for the same 4 MB. Use
`TransformConfig(chunk_size_bytes=...)` to pin a target for a measured
workload.

With an 8 MB target, the grouped layout fetched 2.81× fewer chunks and
3.21× fewer bytes per sample than per-topic chunking. The grouped reads
took longer on local NVMe. The Python reader decompresses whole chunks
for each read.

To reproduce the grouped rows, use `--chunk-size-bytes derived`, `800000`,
`5411000` or `8000000`.

## ROBOTIS reader sample

The [reader benchmark](#indexed-mcap-reads) uses the original 75,946,038-byte
episode 107 from `RobotisAI/evButtonPush-260615-0-MCAP`. It contains three
camera streams and ROS 2 telemetry. Use `reader_benchmark.py` on this
recording. The layout and storage scripts require a canonical transform,
which rejects this file's duplicate `rosbag2` metadata records.

```bash
curl -fLo robotis-button-push-107.mcap \
    'https://huggingface.co/datasets/RobotisAI/evButtonPush-260615-0-MCAP/resolve/93a0ba73c6b82689696d9c4909b3b48af0294cf8/107/107_0.mcap?download=true'
# sha256 51bec431162844b2bb239f65ea158ea1030bb3fce5312ad81768978dc68f82c3
```

## Provenance

The synthetic benchmarks use local storage on Linux. The nuScenes
measurements use local NVMe on Linux. Compare chunk counts and compressed bytes across machines.
Wall time depends on the host.

Transformed episodes record the FFmpeg build in `provenance/v1` when
transcoding. The scripts specify the random seeds and fixture parameters.
The recordings are external to the repository.
