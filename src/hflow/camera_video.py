"""A built-in enrichment that publishes each camera as a browser-playable MP4.

For protobuf ``foxglove.CompressedVideo`` cameras this enrichment remuxes
H.264 into an MP4 without re-encoding. For ROS 2 CDR cameras use
``hflow.mcap_video.export_mcap_camera`` with the video extra.

It is opt-in because it roughly doubles per-camera storage: the MP4 holds the
same access units the canonical file already stores. Register it like any
other enrichment::

    import hflow
    from hflow.camera_video import CAMERA_VIDEO_VERSION, camera_video

    app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)

Per camera topic it records:

- artifact ``video:<topic>``: the MP4's published URI (served by
  ``hflow-server`` for local roots under ``/api/v1/episodes/{id}/media/video:<topic>``);
- label ``<topic>/video_start_s``: seconds from the episode's first log
  timestamp (``Episode.time_bounds.start_ns``) to the first video frame, so a
  player maps video time ``t`` to log time ``start_ns + (video_start_s + t) * 1e9``.
  Absent when the file records no time bounds;
- label ``<topic>/video_fps``: the constant frame rate the MP4 was muxed at
  in frames per second, computed as 1e9 divided by the median interval in ns;
- label ``<topic>/video_frame_count``: how many access units were muxed.

A declared camera with no messages gets only ``<topic>/video_frame_count`` of
0: no MP4 artifact, no ``video_fps``, and no ``video_start_s``. A camera with
a single message gets ``<topic>/video_frame_count`` of 1: no MP4 artifact (no
inter-frame interval to mux), no ``video_fps``, but ``video_start_s`` when the
episode records time bounds.

The MP4 plays at a constant rate, so a stream with irregular stamps drifts
from log time by its jitter; the ``timestamp_regularity`` check measures that
jitter, and callers can read per-frame log times with ``Episode.timestamps(topic)``.
"""

from pathlib import Path

from hflow.episode import Episode
from hflow.format import NANOSECONDS_PER_SECOND
from hflow.steps import EnrichmentResult, MeasurementValue

# The author-owned compatibility promise for this step's outputs. Bump when the
# artifact names, label keys, or the muxed file's timing model change.
CAMERA_VIDEO_VERSION = "3"

VIDEO_ARTIFACT_PREFIX = "video:"


def video_artifact_name(camera_topic: str) -> str:
    """The artifact name this enrichment records for one camera topic."""
    return f"{VIDEO_ARTIFACT_PREFIX}{camera_topic}"


def camera_video(episode: Episode) -> EnrichmentResult:
    """Remux every camera stream to an MP4 artifact with its timing labels.

    A stream with at least two frames needs a positive median interval
    for the constant-rate MP4. A failure is recorded against this step.
    """
    labels: dict[str, MeasurementValue] = {}
    artifacts: dict[str, Path] = {}
    time_bounds = episode.time_bounds
    for camera_topic in episode.cameras:
        timestamps = episode._recorded_log_times(camera_topic)
        labels[f"{camera_topic}/video_frame_count"] = len(timestamps)
        if len(timestamps) and time_bounds is not None:
            offset_ns = int(timestamps[0]) - time_bounds.start_ns
            labels[f"{camera_topic}/video_start_s"] = offset_ns / NANOSECONDS_PER_SECOND
        if len(timestamps) >= 2:
            mp4_path, fps = episode._video_with_fps(camera_topic)
            artifacts[video_artifact_name(camera_topic)] = mp4_path
            labels[f"{camera_topic}/video_fps"] = fps
    return EnrichmentResult(labels=labels, artifacts=artifacts)
