# Write an input MCAP converter

A converter only needs to produce a source MCAP that the built-in transform can read. It does not need to produce a [canonical episode](../FORMAT.md): HFlow establishes that output contract during ingest.

## Required input contract

The source must be a valid MCAP file with a summary section. HFlow opens it with the stock Python `mcap` reader and reads channels from the summary; an unindexed or truncated file is rejected. Finishing the file with a conforming MCAP writer normally supplies the required summary. See [`PythonMcapEpisodeReader`](../../src/hflow/reader.py).

Non-camera channels have no HFlow-specific payload contract. Their topic, schema when present, message encoding, payload bytes, log time, and publish time pass through unchanged. A schema-less channel is allowed. Each topic must name exactly one channel: MCAP allows several channels to share a topic, and the transform refuses that file because topic-keyed reads cannot represent it. See [`write_canonical_episode`](../../src/hflow/transform.py).

Camera handling is selected by exact schema name. A custom schema name that happens to contain images is treated as an ordinary pass-through channel, so it will not appear in `Episode.cameras` and camera checks will not inspect it. The accepted camera inputs are:

- `sensor_msgs/msg/CompressedImage` or `foxglove.CompressedImage`: the message encoding and schema must be decodable by the installed ROS 2 or protobuf MCAP decoder. Every message on one channel must use the same image format, and that format string must contain `jpeg`, `jpg`, or `png`. The payloads must contain valid images of that format. For a channel with at least two messages, the median difference between consecutive log times must be positive so HFlow can infer a frame rate. HFlow accepts a one-message channel using a 1 fps fallback and keeps an empty camera channel as a `foxglove.CompressedVideo` channel with no messages, so the declared topic stays present. See [`_decode_compressed_images`](../../src/hflow/transform.py), [`_input_codec_for_image_format`](../../src/hflow/transform.py), and [`estimate_fps_from_log_times`](../../src/hflow/video.py).
- `foxglove.CompressedVideo` or `foxglove_msgs/msg/CompressedVideo`: the message encoding and schema must be decodable. Each message must declare `format="h264"` and contain one Annex B access unit. Every keyframe must include SPS and PPS, and the first message on a channel must be a keyframe. HFlow inserts a missing access-unit delimiter without re-encoding when the message can also be serialized by its protobuf or ROS 2 CDR encoder; it rejects other stream repairs. HFlow rejects pass-through streams containing B-frames. Re-encode upstream with `bframes=0` before passing the video through. See [`_resolve_decoder`, `_resolve_encoder`, and `_validate_passthrough_video_payload`](../../src/hflow/transform.py).

Raw `sensor_msgs/msg/Image` and `foxglove.RawImage` channels are not supported. Record compressed JPEG or PNG images instead. Any derived topic configured by the pipeline must also be absent from the source because HFlow refuses to create a second channel with that topic; this is normally a pipeline-author concern rather than converter logic. These refusals are in [`write_canonical_episode`](../../src/hflow/transform.py).

Those are the HFlow-specific acceptance rules. Other malformed records or payloads can still be rejected by the MCAP decoder, the selected message decoder, or ffmpeg. HFlow does not require source provenance metadata, canonical chunk layout, globally sorted messages, or canonical identifiers before ingest.

When ingest cannot create an episode, `failure_kind` in the [`ingest_failures` table](../CATALOG.md) now tells you which side of the boundary it was: `source-unsupported` means the transform read the file fine but refused on its contents (the cases named above -- an unsupported image format, mixed image formats on one channel, a passthrough video violation, a raw image channel, more than one channel on one topic, a derived-topic collision), `source-unreadable` means the file was not a readable MCAP at all, and `infrastructure` is everything else the engine did not recognize. Still inspect `error_type` and `message` alongside `failure_kind` for the specific reason -- the kind tells you where to look, not what went wrong. The classification logic is in [`classify_ingest_failure`](../../src/hflow/ingest_ledger.py).

## Select an episode from a recording session

A dataset pipeline can choose an interval from an ordinary MCAP session.
It can span several jobs, cut through one, or use a demonstration with
no jobs. Read any relevant events in the pipeline and pass its decision
directly to the existing transform. The source needs no episode labels.

```python
from hflow import write_canonical_episode

write_canonical_episode(
    "session.mcap",
    "demonstration.mcap",
    start_ns=10_000_000_000,
    end_ns=40_000_000_000,
    topics={
        "/optics": "/camera",
        "/joint_states": "/observation",
        "/sent_positions": "/action",
    },
    camera_restarts={"/optics": [25_000_000_000]},
)
```

Use absolute MCAP log times in nanoseconds. The start is inclusive and
the end is exclusive. Each bound is optional. Supply a list of source
topics to preserve their names, a mapping to rename them, or omit
`topics` to keep all streams. Renaming preserves the payload and units.
Derived samples and attachments are limited by time. Metadata stays
file-wide, so review session labels before treating them as episode labels.

If an encoder restarts on one topic, pass the first frame time after each
restart in ascending order. Omit the initial stream start. The example
produces `/camera/segments/0000` and `/camera/segments/0001`. Empty
streams in a window are omitted. Without `camera_restarts`, each input
topic stays a single stream.

An H.264 cut between keyframes includes earlier video frames back to
the keyframe needed to decode it, within the same encoder segment.
Use `episode.metadata["source_start_ns"]` (a decimal string) to exclude
those frames from training. Actions and observations start at the
requested bound. No intermediate MCAP is required.

## Combine several recordings in one episode

A single path is shorthand for a one-element list of sources.
`write_canonical_episode` delegates to `write_canonical_episodes` with
one output selection. The batch API opens each input once. Each selection
can use a different time interval and derived channels.

```python
from hflow import EpisodeSelection, McapSource, write_canonical_episodes

stamps = write_canonical_episodes(
    sources=[McapSource("robot.mcap"), McapSource("camera.mcap")],
    selections=[
        EpisodeSelection("reach.mcap", start_ns=0, end_ns=5_000_000_000),
        EpisodeSelection("lift.mcap", start_ns=4_000_000_000, end_ns=9_000_000_000),
    ],
)
```

Windows may overlap. Each output gets its own decoder preroll and provenance.
The result contains one set of stamps per selection in input order.
Duplicate output paths and paths matching inputs fail before writing.
If processing a later window fails, earlier completed episodes remain on disk.
An empty selection list produces no files.

Pass `sources` for files recorded in sequence or by separate devices.
Each `McapSource` can select topics, map them to output names, supply
local camera restart timestamps, and specify a signed clock offset.

```python
from hflow import McapSource, write_canonical_episode

write_canonical_episode(
    sources=[
        McapSource("robot-1.mcap", topics=["/left/joint_states"]),
        McapSource("robot-2.mcap", topics=["/left/joint_states"]),
        McapSource("camera.mcap", topics={"/video": "/front"}, offset_ns=2_500_000),
    ],
    output="combined.mcap",
    start_ns=10_000_000_000,
    end_ns=40_000_000_000,
)
```

The offset is added to MCAP log and publish times and attachment times.
Time selection uses the aligned clock. The example moves camera times
forward by 2.5 ms. Device timestamps inside payloads remain unchanged.
Calibrate offsets separately. This operation does no drift correction,
resampling, or gap filling.

Compatible, nonoverlapping signals with the same output name share a
channel. Give simultaneous signals distinct output names. Identical
timestamps across two sources on a shared output topic count as overlap.
Independent cameras with the same input name may overlap.
Each file's video must be independently decodable. When multiple inputs
use the same camera name, each has its own output topic ending in
`/sources/0000`, `/sources/0001`, etc. The suffix is the input list index.

For multiple inputs or a shifted clock, the output retains metadata records common to all inputs. The
`sources` field in the existing provenance record contains JSON with
each input's optional URI, offset, topic selection, camera restarts
and original metadata. Set `McapSource(..., source_uri="rig/camera.mcap")`
to supply a portable identifier. The default URI is null. Review source
metadata before sharing an episode because it may include private details.

## What HFlow adds

The transform turns supported compressed-image channels into `foxglove.CompressedVideo` H.264, or validates and minimally repairs already encoded H.264. It globally orders output messages, preserves other channels, source metadata, and attachments, and replaces any source `provenance/v1` record with its own.

HFlow also assigns topics to `cameras`, `bulk`, and `state` chunk groups, derives per-group chunk targets from the episode's byte rates unless configured otherwise, and records both decisions in `provenance/v1`. It adds the canonical schema and pipeline versions, ffmpeg and GOP facts, transform provenance, and the identifiers derived from the canonical bytes. A converter should not pre-group or pre-chunk data to imitate this layout.

The [canonical format conformance rules](../FORMAT.md#conformance) describe this output. `hflow doctor` checks those rules, so a source file can be a valid converter output even when `doctor` reports that it is not canonical yet.

## Conventions that improve the result

Use stable, descriptive topic names such as `/joint_states`, `/action`, `/imu`, and camera-specific names, and keep units consistent with the schema. HFlow does not require those spellings for ingest, but pipeline-authored checks and downstream queries need predictable names.

Use nanosecond timestamps from one clock, keep log times increasing within each channel, and align streams that describe the same event. The six checks registered by default are `episode_duration`, `timestamp_regularity`, `camera_frame_stats`, `keyframe_interval`, `content_digest`, and `media_digest`. The duration and timestamp checks can inspect any populated topic; the three camera-specific checks only produce camera evidence for the recognized schema names above. Clean timestamps and correct camera schemas therefore determine how much baseline evidence an otherwise accepted file produces. See [`DEFAULT_CHECKS`](../../src/hflow/checks.py).

Put stable episode semantics such as task, operator, success, embodiment, and robot software version in an `episode/v1` metadata record when they are available. Record converter and source-dataset details under a separate name such as `source-provenance/v1`; do not write `provenance/v1`, because the transform owns and replaces that record.

## Follow the LeRobot example

HFlow's first-party
[`hflow.importers.lerobot`](../../src/hflow/importers/lerobot.py) implementation
demonstrates the boundary: it opens a standard MCAP writer, registers schemas
and channels, writes timestamped messages and source metadata, finishes the
source file, and then calls `hflow.write_canonical_episode`. That sequence is
the reusable converter pattern. The runnable
[`examples/lerobot/prepare.py`](../../examples/lerobot/prepare.py) wrapper calls
the same `hflow import lerobot` command users install with HFlow.

Its Hugging Face download, LeRobot v3 Parquet mapping, topic names, metadata
values, and video timestamp checks belong to that source format. It also
arrives with encoded video, so the importer prepares a pass-through H.264
stream that already meets the constraints above. A converter whose source
contains JPEG or PNG frames can write `CompressedImage` messages instead and
leave H.264 encoding, GOP structure, grouping, chunk sizing, and canonical
provenance to HFlow.
