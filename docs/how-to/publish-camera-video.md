# Publish browser-playable camera video

The `camera_video` enrichment remuxes in-band H.264 into MP4 artifacts
that a browser can play. It records timing labels so you can place the
footage alongside check intervals on the episode timeline.

Use this enrichment for protobuf `foxglove.CompressedVideo` cameras.
For ROS 2 `foxglove_msgs/msg/CompressedVideo` in CDR or to preserve
irregular frame timing, use the [MCAP camera exporter](../VIDEO_PRIMITIVES.md#mcap-camera-export).
You can also [inspect the MCAP in Foxglove](./inspect-episodes-in-foxglove.md).

It is opt-in because it roughly doubles per-camera storage: the MP4 carries
the same access units the canonical file already stores.

## 1. Register the enrichment

```python
import hflow
from hflow.camera_video import CAMERA_VIDEO_VERSION, camera_video

app = hflow.App("kitchen", data_root="./data")
app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)
```

It runs in the `labels` stage like any enrichment, so it never runs on a
quarantined episode and can be selected or skipped by name (`camera_video`)
with `step_names`.

## 2. What lands in the catalog

Per camera topic, on the `camera_video` step:

| Record | Key | Meaning |
|---|---|---|
| artifact | `artifact/video:<topic>` | URI of the published MP4 |
| label | `<topic>/video_start_s` | seconds from the episode's first message (`episodes.start_ns`) to the first video frame |
| label | `<topic>/video_fps` | constant MP4 frame rate in frames per second, calculated as `1e9 / median(Δ log_time_ns)` |
| label | `<topic>/video_frame_count` | number of camera messages |

For video time `t` in seconds, estimate the MCAP log time with
`start_ns + (video_start_s + t) * 1e9`. This estimate can drift when frame
intervals vary. Use [`ep.timestamps(topic)`](../PORTING.md#dialect-1-numpy-arrays)
for exact per-frame log times.

`video_start_s` is absent when the episode file records no statistics, in
which case `Episode.time_bounds` is `None` and the catalog row carries NULL
`start_ns`/`end_ns`.

A declared camera topic with no messages has nothing to mux, so it gets only
`<topic>/video_frame_count` of 0: no artifact, no `video_fps`, and no
`video_start_s`.

A camera with one message gets a frame count of 1 and, when the episode records
time bounds, a `video_start_s` offset. A single frame has no inter-frame interval,
so it produces no MP4 or `video_fps`.

## 3. Play it next to the evidence

With a local data root, [`hflow serve`](../SERVE.md) exposes the MP4
through the media endpoint.

```text
GET /api/v1/episodes/{episode_id}/media/video:<topic>
```

For an episode with time bounds, `GET /api/v1/episodes/{episode_id}/timeline` returns
the recorded axis (`axis_source: "recorded"`) with each interval's
`start_s`/`end_s` relative to it. A seek bar drawn over that axis, with the
video offset by `video_start_s`, shows check intervals such as `freeze:<topic>`
or `gap:<topic>` as bands over the footage they describe. The MP4 plays at a
constant rate, so after a recording gap it runs ahead of the recorded axis and
later bands sit after the footage they describe.

For a bucket data root or to access the artifact directly, query the
catalog for its file path or bucket URL.

```sql
SELECT key, value_text FROM measurements_latest
WHERE episode_id = ? AND key LIKE 'artifact/video:%'
```
