"""The opt-in ``camera_video`` enrichment: a playable MP4 per camera, aligned
to the episode's time axis through its labels."""

import asyncio
from pathlib import Path

import pytest
from episode_test_helpers import synthesize_canonical_episode
from media_test_helpers import decoded_frame_count

import hflow
from hflow.camera_video import CAMERA_VIDEO_VERSION, camera_video, video_artifact_name
from hflow.curation import open_catalog_connection
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

TWO_CAMERAS_AT_15_HZ = SyntheticEpisodeSpec(
    duration_s=2.0, cameras=("wrist_cam", "top_cam"), image_hz=15.0
)


def test_camera_video_publishes_a_playable_mp4_per_camera_with_its_clock(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    app = hflow.App("camera-video", data_root=data_root)
    app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)
    source = synthesize_episode(tmp_path / "episode.mcap", TWO_CAMERAS_AT_15_HZ)

    report = asyncio.run(app.test(source, verbose=False, record=True))

    (video_run,) = [run for run in report.enrichments if run.enrichment.name == "camera_video"]
    assert video_run.status is hflow.CheckStatus.MEASURED, video_run.error
    assert video_run.result is not None
    camera_topics = ["/top_cam/compressed", "/wrist_cam/compressed"]
    assert sorted(video_run.artifact_uris) == [video_artifact_name(t) for t in camera_topics]

    with hflow.Episode(report.canonical_path) as canonical_episode:
        time_bounds = canonical_episode.time_bounds
        assert time_bounds is not None
        first_frame_stamps = {
            topic: int(canonical_episode.channel(topic).timestamps[0]) for topic in camera_topics
        }
        # A user's in-memory timing edits must not retime the published video.
        canonical_episode.channel(camera_topics[0]).timestamps[:] = 0
        assert camera_video(canonical_episode).labels == video_run.result.labels
    for topic in camera_topics:
        published_mp4 = Path(video_run.artifact_uris[video_artifact_name(topic)])
        # Published under durable, content-addressed storage, not scratch.
        assert published_mp4.is_relative_to(data_root)
        assert "scratch" not in published_mp4.parts
        assert "artifacts" in published_mp4.parts
        assert len(published_mp4.parent.name) == 64
        assert published_mp4.suffix == ".mp4"
        labels = video_run.result.labels
        assert labels[f"{topic}/video_fps"] == pytest.approx(15.0, rel=0.05)
        assert labels[f"{topic}/video_frame_count"] == decoded_frame_count(published_mp4)
        expected_start_s = (first_frame_stamps[topic] - time_bounds.start_ns) / 1e9
        assert labels[f"{topic}/video_start_s"] == pytest.approx(expected_start_s)
        assert 0.0 <= expected_start_s < 1.0

    connection = open_catalog_connection(data_root / "catalog")
    try:
        cataloged_artifacts = connection.execute(
            "SELECT key FROM measurements_latest "
            "WHERE check_name = 'camera_video' AND key LIKE 'artifact/%' ORDER BY key"
        ).fetchall()
    finally:
        connection.close()
    assert cataloged_artifacts == [
        (f"artifact/{video_artifact_name(topic)}",) for topic in camera_topics
    ]


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_video_frames_keep_recorded_timestamps_after_channel_edits(tmp_path: Path) -> None:
    path = synthesize_canonical_episode(
        tmp_path, SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist",), image_hz=5.0)
    )
    with hflow.Episode(path) as episode:
        (topic,) = episode.cameras
        timestamps = episode.channel(topic).timestamps
        recorded = timestamps.tolist()
        timestamps[:] = 0
        indexed = episode.frames_at_indices(topic, frame_indices=[0, 3])
        assert [frame.log_time_ns for frame in indexed] == [recorded[0], recorded[3]]
        sampled = episode.frames(topic, fps=5.0)
        assert [frame.log_time_ns for frame in sampled] == recorded


def test_camera_video_on_a_camera_less_episode_records_nothing(tmp_path: Path) -> None:
    app = hflow.App("camera-video-empty", data_root=tmp_path / "data")
    app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)
    source = synthesize_episode(
        tmp_path / "episode.mcap", SyntheticEpisodeSpec(duration_s=1.0, cameras=())
    )

    report = asyncio.run(app.test(source, verbose=False))

    (video_run,) = report.enrichments
    assert video_run.status is hflow.CheckStatus.MEASURED, video_run.error
    assert video_run.result == hflow.EnrichmentResult()


def test_camera_video_on_a_single_frame_camera_records_count_without_fps_or_mp4(
    tmp_path: Path,
) -> None:
    app = hflow.App("camera-video-single-frame", data_root=tmp_path / "data")
    app.enrich(version=CAMERA_VIDEO_VERSION)(camera_video)
    source = synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",), image_hz=1.0),
    )

    report = asyncio.run(app.test(source, verbose=False))

    (video_run,) = [run for run in report.enrichments if run.enrichment.name == "camera_video"]
    assert video_run.status is hflow.CheckStatus.MEASURED, video_run.error
    assert video_run.result is not None
    assert video_run.result.labels["/wrist_cam/compressed/video_frame_count"] == 1
    assert "/wrist_cam/compressed/video_fps" not in video_run.result.labels
    assert "/wrist_cam/compressed/video_start_s" in video_run.result.labels
    assert not video_run.result.artifacts
