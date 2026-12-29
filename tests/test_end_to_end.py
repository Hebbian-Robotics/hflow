"""The vertical slice, end to end: one episode in, measurements out, zero
infrastructure. Mirrors the README design-target example."""

import asyncio
import hashlib
import logging
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import av
import numpy as np
import pytest
from mcap_test_helpers import write_compressed_video_mcap

import hflow
from hflow.checks import camera_frame_stats
from hflow.curation import open_catalog_connection
from hflow.ffmpeg._binary import _ffmpeg_filter_script_flag
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode
from hflow.transform import TransformConfig, write_canonical_episode


def check_joint_smoothness(joints: np.ndarray, rate_hz: float) -> dict[str, float]:
    velocities = np.abs(np.diff(joints, axis=0)) * rate_hz
    return {
        "max_velocity_rad_s": float(velocities.max()),
        "mean_velocity_rad_s": float(velocities.mean()),
    }


@pytest.fixture(scope="module")
def source_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synthesize_episode(
        tmp_path_factory.mktemp("e2e-source") / "episode_0001.mcap",
        SyntheticEpisodeSpec(
            duration_s=2.0,
            black_segment=(0.5, 0.75),
            joint_jump_at_s=1.0,
            timestamp_offset_segment=(1.4, 1.7),
        ),
    )


@pytest.fixture(scope="module")
def state_only_source_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return synthesize_episode(
        tmp_path_factory.mktemp("e2e-state-only-source") / "episode_0001.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=(), joint_jump_at_s=1.0),
    )


@pytest.fixture(scope="module")
def report_and_app(
    source_episode: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[hflow.TestReport, hflow.App]:
    app = hflow.App("kitchen-pipeline", data_root=tmp_path_factory.mktemp("e2e-data"))

    @app.check(version="1")
    async def joint_smoothness(ep: hflow.Episode) -> hflow.CheckResult:
        joints = ep.channel("/joint_states").to_numpy()
        result = check_joint_smoothness(joints, rate_hz=100)
        return hflow.CheckResult(measurements=dict(result))

    @app.check(version="1")
    async def timestamps(ep: hflow.Episode) -> hflow.CheckResult:
        return await hflow.checks.timestamp_regularity(ep, tolerance_s=0.001)

    @app.check(version="1")
    async def joint_jumps(ep: hflow.Episode) -> hflow.CheckResult:
        return await hflow.checks.joint_discontinuity(ep, velocity_limit=3.0)

    @app.check(version="1", critical=True)
    async def camera_blackout(ep: hflow.Episode) -> hflow.CheckResult:
        camera_topic = next(topic for topic in ep.cameras if "wrist_cam" in topic)
        camera_evidence = await camera_frame_stats(ep, cameras=[camera_topic])
        black_frame_percent = camera_evidence.measurements[f"{camera_topic}/black_frame_pct"]
        assert isinstance(black_frame_percent, float)
        return hflow.CheckResult(
            measurements={"black_pct": black_frame_percent},
            verdict=black_frame_percent < 50.0,
        )

    report = asyncio.run(app.test(source_episode, verbose=False))
    return report, app


def test_whole_pipeline_runs_without_quarantine(
    report_and_app: tuple[hflow.TestReport, hflow.App],
) -> None:
    report, _app = report_and_app
    assert not report.quarantined
    assert report.canonical_path.is_file()
    status_by_check = {run.check.name: run.status for run in report.checks}
    assert status_by_check["joint_smoothness"] == "measured"
    assert status_by_check["timestamps"] == "measured"
    assert status_by_check["joint_jumps"] == "measured"
    assert status_by_check["camera_blackout"] == "passed"
    # The baseline nobody registered, running beside the pipeline's own steps.
    assert status_by_check["episode_duration"] == "measured"
    assert status_by_check["media_digest"] == "measured"
    # ...except where the pipeline already measures the same thing: `timestamps`
    # wraps timestamp_regularity, so the automatic copy yields rather than
    # colliding with it.
    assert status_by_check["timestamp_regularity"] == "superseded"
    summary_text = report.summary()
    assert "pipeline_version=" in summary_text
    assert "camera_blackout" in summary_text


def test_report_returns_a_named_check_and_explains_missing_names(
    report_and_app: tuple[hflow.TestReport, hflow.App],
) -> None:
    report, _application = report_and_app

    named_check_run = report.check("joint_smoothness")

    assert named_check_run.check.name == "joint_smoothness"
    assert named_check_run.result is not None
    with pytest.raises(KeyError) as missing_check_error:
        report.check("unregistered_check")
    assert "process report has no check named 'unregistered_check'" in str(
        missing_check_error.value
    )
    assert "'joint_smoothness'" in str(missing_check_error.value)


@pytest.mark.parametrize("worker_api", (False, True), ids=("test_many", "process_many"))
def test_batch_runs_distinct_episodes_and_preserves_input_order(
    tmp_path: Path, worker_api: bool
) -> None:
    source_paths = tuple(
        synthesize_episode(
            tmp_path / "sources" / f"episode_{episode_number:04d}.mcap",
            SyntheticEpisodeSpec(
                duration_s=0.1,
                cameras=(),
                task=f"task-{episode_number}",
            ),
        )
        for episode_number in range(3)
    )
    application = hflow.App(
        "batch-test",
        data_root=tmp_path / "data",
        default_checks=(),
    )

    @application.check(version="1")
    async def episode_task(episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"episode/task": str(episode.metadata["task"])})

    requested_source_paths = (source_paths[2], source_paths[0], source_paths[1])
    progress_events: list[hflow.TestManyProgress] = []
    process_batch = application.process_many if worker_api else application.test_many
    batch_report = asyncio.run(
        process_batch(
            requested_source_paths,
            max_workers=2,
            stages=(hflow.Stage.SYNC, hflow.Stage.META),
            on_progress=progress_events.append,
        )
    )
    reports = batch_report.reports

    assert [report.source_path for report in reports] == list(requested_source_paths)
    assert batch_report.has_errors is False
    assert [progress.completed_count for progress in progress_events] == [1, 2, 3]
    assert {progress.total_count for progress in progress_events} == {3}
    assert {progress.input_index for progress in progress_events} == {0, 1, 2}
    assert all(
        progress.report.source_path == requested_source_paths[progress.input_index]
        for progress in progress_events
    )
    measured_tasks: list[str] = []
    for report in reports:
        task_check_run = report.check("episode_task")
        assert task_check_run.result is not None
        measured_tasks.append(str(task_check_run.result.measurements["episode/task"]))
    assert measured_tasks == ["task-2", "task-0", "task-1"]
    output_root = (
        application.workspace.episodes_root if worker_api else application.workspace.test_runs_root
    )
    assert all(report.canonical_path.parent.parent == output_root.workspace for report in reports)
    assert all((report.catalog_entry is not None) is worker_api for report in reports)


@pytest.mark.parametrize("worker_api", (False, True), ids=("test_many", "process_many"))
def test_batch_refuses_duplicate_source_identities(tmp_path: Path, worker_api: bool) -> None:
    source_path = synthesize_episode(
        tmp_path / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=0.1, cameras=()),
    )
    application = hflow.App("batch-test", data_root=tmp_path / "data", default_checks=())
    process_batch = application.process_many if worker_api else application.test_many

    with pytest.raises(ValueError, match="duplicate episode source identity"):
        asyncio.run(process_batch((source_path, source_path), max_workers=2))


@pytest.mark.parametrize("invalid_max_workers", (0, -1, True))
@pytest.mark.parametrize("worker_api", (False, True), ids=("test_many", "process_many"))
def test_batch_refuses_invalid_concurrency_limits(
    tmp_path: Path,
    invalid_max_workers: int,
    worker_api: bool,
) -> None:
    application = hflow.App("batch-test", data_root=tmp_path / "data", default_checks=())
    process_batch = application.process_many if worker_api else application.test_many

    with pytest.raises(ValueError, match="max_workers must be a positive integer"):
        asyncio.run(process_batch((), max_workers=invalid_max_workers))


@pytest.mark.parametrize("worker_api", (False, True), ids=("test_many", "process_many"))
def test_batch_stops_scheduling_new_episodes_after_preparation_failure(
    tmp_path: Path,
    worker_api: bool,
) -> None:
    episodes_that_must_not_start = tuple(
        synthesize_episode(
            tmp_path / "sources" / f"must-not-start-{episode_number}.mcap",
            SyntheticEpisodeSpec(duration_s=0.1, cameras=()),
        )
        for episode_number in range(2)
    )
    missing_source = tmp_path / "sources" / "missing.mcap"
    application = hflow.App("batch-test", data_root=tmp_path / "data", default_checks=())
    process_batch = application.process_many if worker_api else application.test_many

    # One worker makes the order deterministic: the failure is observed before
    # any other episode is admitted. With two workers a fast sibling can finish
    # first, and admitting the next episode then is correct, not a bug.
    with pytest.raises(FileNotFoundError):
        asyncio.run(
            process_batch(
                (missing_source, *episodes_that_must_not_start),
                max_workers=1,
                stages=(hflow.Stage.SYNC,),
            )
        )

    output_root = (
        application.workspace.episodes_root if worker_api else application.workspace.test_runs_root
    )
    # Preparation can fail before any output directory exists, so an absent
    # root is also a valid outcome.
    for episode_source in episodes_that_must_not_start:
        assert not any(output_root.workspace.glob(f"{episode_source.stem}-*"))


@pytest.mark.parametrize("worker_api", (False, True), ids=("test_many", "process_many"))
def test_batch_stops_scheduling_new_episodes_after_progress_failure(
    tmp_path: Path, worker_api: bool
) -> None:
    source_paths = tuple(
        synthesize_episode(
            tmp_path / "sources" / f"episode_{episode_number}.mcap",
            SyntheticEpisodeSpec(duration_s=0.1, cameras=()),
        )
        for episode_number in range(3)
    )
    application = hflow.App("batch-test", data_root=tmp_path / "data", default_checks=())
    process_batch = application.process_many if worker_api else application.test_many

    def reject_first_progress(_progress: hflow.TestManyProgress) -> None:
        raise RuntimeError("progress consumer failed")

    with pytest.raises(RuntimeError, match="progress consumer failed"):
        asyncio.run(
            process_batch(
                source_paths,
                max_workers=2,
                stages=(hflow.Stage.SYNC,),
                on_progress=reject_first_progress,
            )
        )

    output_root = (
        application.workspace.episodes_root if worker_api else application.workspace.test_runs_root
    )
    run_directories = tuple(output_root.workspace.iterdir())
    assert not any(
        run_directory.name.startswith(f"{source_paths[2].stem}-")
        for run_directory in run_directories
    )


def test_stateless_batch_retains_error_reports_and_uses_caller_owned_workspace(
    tmp_path: Path,
) -> None:
    source_paths = tuple(
        synthesize_episode(
            tmp_path / "sources" / task_name / "episode.mcap",
            SyntheticEpisodeSpec(duration_s=0.1, cameras=(), task=task_name),
        )
        for task_name in ("unavailable", "measured")
    )
    with TemporaryDirectory(dir=tmp_path) as temporary_directory:
        workspace = Path(temporary_directory)
        output_root = workspace / "batch"
        application = hflow.App("stateless-worker", data_root=workspace, default_checks=())

        @application.check(version="1")
        async def episode_task(episode: hflow.Episode) -> hflow.CheckResult:
            task_name = str(episode.metadata["task"])
            if task_name == "unavailable":
                raise RuntimeError("measurement unavailable")
            return hflow.CheckResult(measurements={"episode/task": task_name})

        @application.check(version="1")
        async def unrelated_measurement(episode: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult(measurements={"unrelated": True})

        batch_report = asyncio.run(
            application.process_many(
                source_paths,
                output_dir=output_root,
                max_workers=2,
                record=False,
                stages=(stage for stage in (hflow.Stage.SYNC, hflow.Stage.META)),
                step_names=(step_name for step_name in ("episode_task",)),
            )
        )

        assert batch_report.has_errors
        failed_measurement = batch_report.reports[0].check("episode_task")
        assert failed_measurement.error is not None
        assert "measurement unavailable" in failed_measurement.error
        measured_result = batch_report.reports[1].check("episode_task").result
        assert measured_result is not None
        assert measured_result.measurements == {"episode/task": "measured"}
        assert len({report.canonical_path for report in batch_report.reports}) == 2
        assert all(report.canonical_path.is_file() for report in batch_report.reports)
        assert all(
            report.canonical_path.parent.parent == output_root for report in batch_report.reports
        )
        assert all(report.catalog_entry is None for report in batch_report.reports)
        assert all(len(report.checks) == 1 for report in batch_report.reports)
        assert not tuple(application.workspace.catalog_root.workspace.rglob("*.parquet"))

    assert not workspace.exists()
    assert all(source_path.is_file() for source_path in source_paths)
    assert measured_result.measurements == {"episode/task": "measured"}


def test_process_many_records_orchestrator_provenance_by_default(
    state_only_source_episode: Path, tmp_path: Path
) -> None:
    application = hflow.App("batch-worker", data_root=tmp_path / "data", default_checks=())
    batch_report = asyncio.run(
        application.process_many(
            (state_only_source_episode,),
            stages=(hflow.Stage.SYNC, hflow.Stage.META),
            orchestrator_run_id="worker-run-17",
        )
    )

    assert batch_report.reports[0].catalog_entry is not None
    connection = open_catalog_connection(application.workspace.catalog_root)
    try:
        assert connection.execute("SELECT orchestrator_run_id FROM episodes").fetchall() == [
            ("worker-run-17",)
        ]
    finally:
        connection.close()


def test_process_many_rejects_unknown_steps_before_source_io(tmp_path: Path) -> None:
    application = hflow.App("batch-worker", data_root=tmp_path / "data", default_checks=())

    with pytest.raises(ValueError, match=r"unknown step names.*not_registered"):
        asyncio.run(
            application.process_many(
                (tmp_path / "missing.mcap",),
                output_dir=tmp_path / "batch",
                step_names=("not_registered",),
            )
        )

    assert not (tmp_path / "batch").exists()


def test_ported_user_check_saw_real_joints(
    report_and_app: tuple[hflow.TestReport, hflow.App],
) -> None:
    report, _app = report_and_app
    by_name = {run.check.name: run for run in report.checks}
    smoothness = by_name["joint_smoothness"].result
    assert smoothness is not None
    max_velocity = smoothness.measurements["max_velocity_rad_s"]
    assert isinstance(max_velocity, float)
    # The fixture injects a 0.8 rad step at 100 Hz -> ~80 rad/s spike.
    assert max_velocity > 10.0


def test_builtin_checks_found_the_injected_defects(
    report_and_app: tuple[hflow.TestReport, hflow.App],
) -> None:
    report, _app = report_and_app
    by_name = {run.check.name: run for run in report.checks}

    jumps = by_name["joint_jumps"].result
    assert jumps is not None
    violation_count = jumps.measurements["/joint_states/violation_count"]
    assert isinstance(violation_count, int)
    assert violation_count >= 1
    assert jumps.intervals, "the injected joint jump must yield an interval"

    stamps_result = by_name["timestamps"].result
    assert stamps_result is not None
    median_dt = stamps_result.measurements["/joint_states/median_dt_s"]
    assert isinstance(median_dt, float)
    assert median_dt == pytest.approx(0.01, rel=1e-3)

    blackout = by_name["camera_blackout"].result
    assert blackout is not None
    black_pct = blackout.measurements["black_pct"]
    assert isinstance(black_pct, float)
    # The fixture blacks out 0.25s of the 2s wrist stream: ~12.5% of frames.
    assert 5.0 < black_pct < 25.0


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_canonical_episode_accessors(
    report_and_app: tuple[hflow.TestReport, hflow.App],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, _app = report_and_app
    with hflow.Episode(report.canonical_path) as episode:
        assert len(episode.cameras) == 2
        assert episode.metadata["task"] == "fold_napkin"
        assert len(episode.metadata["pipeline_version"]) == 12

        joints = episode.channel("/joint_states").to_numpy()
        assert joints.shape[1] == 7

        mp4 = episode.video("overhead_cam")
        assert mp4.is_file()
        assert mp4.stat().st_size > 0

        cached_channels = dict(episode._channel_data_by_id)
        frames = episode.frames("overhead_cam", fps=2.0)
        assert 3 <= len(frames) <= 5  # ~2s at 2 fps
        assert frames[0].path.read_bytes()[:2] == b"\xff\xd8"
        # Frame log times map to SOURCE messages: at t=0.5s the fps filter
        # emits the frame visible then -- source frame floor(0.5 * 15) = 7,
        # i.e. round(7e9/15) ns after the first frame.
        assert abs(frames[1].log_time_ns - frames[0].log_time_ns - 466_666_667) <= 1
        assert episode._channel_data_by_id == cached_channels

        def refuse_cached_read(*args: Any, **kwargs: Any) -> None:
            pytest.fail("repeated frame extraction must reuse cached timestamps")

        with monkeypatch.context() as cached_patch:
            cached_patch.setattr(episode._reader, "iter_batches", refuse_cached_read)
            assert episode.frames("overhead_cam", fps=2.0) == frames
            assert episode._channel_data_by_id == cached_channels

        camera_topic = next(topic for topic in episode.cameras if "overhead_cam" in topic)
        timestamps = episode.channel(camera_topic).timestamps
        assert [frame.log_time_ns for frame in frames] == [
            int(timestamps[int(index * 15 / 2)]) for index in range(len(frames))
        ]

        monkeypatch.setattr(episode._reader, "iter_batches", refuse_cached_read)
        assert episode.frames("overhead_cam", fps=2.0) == frames


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
@pytest.mark.parametrize("preload_channel", [False, True])
def test_canonical_episode_extracts_exact_source_frame_indices(
    report_and_app: tuple[hflow.TestReport, hflow.App],
    preload_channel: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, _app = report_and_app
    selected_frame_indices = [0, 1, 2, 7, 8, 29]
    with hflow.Episode(report.canonical_path) as reference:
        camera_topic = next(topic for topic in reference.cameras if "overhead_cam" in topic)
        expected_log_times = reference.channel(camera_topic).timestamps[selected_frame_indices]

    with hflow.Episode(report.canonical_path) as episode:

        def refuse_cached_read(*args: Any, **kwargs: Any) -> None:
            pytest.fail("frame extraction must reuse cached timestamps")

        if preload_channel:
            episode.channel(camera_topic)
            episode.video(camera_topic)
            monkeypatch.setattr(episode._reader, "iter_batches", refuse_cached_read)
        cached_channels = dict(episode._channel_data_by_id)

        selected_frames = episode.frames_at_indices(
            camera_topic,
            frame_indices=selected_frame_indices,
        )
        monkeypatch.setattr(episode._reader, "iter_batches", refuse_cached_read)

        numpy_frame_indices = [
            np.int32(0),
            np.int64(1),
            np.uint32(2),
            np.uint64(7),
            np.int64(8),
            np.uint32(29),
        ]
        numpy_frames = episode.frames_at_indices(
            camera_topic,
            frame_indices=numpy_frame_indices,
        )

        assert [frame.log_time_ns for frame in selected_frames] == expected_log_times.tolist()
        assert [frame.log_time_ns for frame in numpy_frames] == expected_log_times.tolist()
        assert [frame.path.read_bytes() for frame in numpy_frames] == [
            frame.path.read_bytes() for frame in selected_frames
        ]
        assert numpy_frames == selected_frames
        assert episode._channel_data_by_id == cached_channels
        assert all(frame.path.read_bytes()[:2] == b"\xff\xd8" for frame in selected_frames)
        assert (
            episode.frames_at_indices(
                camera_topic,
                frame_indices=selected_frame_indices,
            )
            == selected_frames
        )


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_frames_at_indices_pairs_pictures_by_time_when_a_keyframe_is_missing(
    tmp_path: Path,
) -> None:
    """#727: a lost keyframe must not shift the picture of every later index.

    The picture carries its own source frame number, so a returned JPEG is
    checked against the message that was asked for instead of against a count.
    """

    frame_count, frame_rate, gop_frames = 60, 30, 10
    lost_source_frame = 30
    topic = "/camera/cam0/video"
    first_log_time_ns = 1_760_000_000_000_000_000
    access_units = _encode_index_pattern_stream(
        frame_count=frame_count, frame_rate=frame_rate, gop_frames=gop_frames
    )
    assert len(access_units) == frame_count

    kept_source_frames = [index for index in range(frame_count) if index != lost_source_frame]
    raw_path = tmp_path / "raw.mcap"
    write_compressed_video_mcap(
        raw_path,
        [
            (
                topic,
                first_log_time_ns + source_frame * 1_000_000_000 // frame_rate,
                access_units[source_frame],
            )
            for source_frame in kept_source_frames
        ],
    )
    canonical_path = tmp_path / "canonical.mcap"
    write_canonical_episode(str(raw_path), str(canonical_path), TransformConfig())

    with hflow.Episode(str(canonical_path)) as episode:
        after_the_gap = [41, 50]
        extracted = episode.frames_at_indices(topic, frame_indices=after_the_gap)
        assert [_read_frame_number(frame.path) for frame in extracted] == [
            kept_source_frames[index] for index in after_the_gap
        ]

        # Messages 30..38 hold source frames 31..39, which all depend on the lost
        # keyframe 30; the decoder drops most of them and conceals the rest from
        # an unrelated reference. None may come back as that message's picture.
        next_keyframe_message = kept_source_frames.index(40)
        for unclean_index in range(lost_source_frame, next_keyframe_message):
            with pytest.raises(RuntimeError, match=rf"\[{unclean_index}\].*cannot be decoded"):
                episode.frames_at_indices(topic, frame_indices=[29, unclean_index])
        recovered = episode.frames_at_indices(topic, frame_indices=[next_keyframe_message])
        assert [_read_frame_number(frame.path) for frame in recovered] == [40]


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_frames_at_indices_re_extracts_a_cache_written_by_the_counter_selection(
    tmp_path: Path,
) -> None:
    """#727 upgrade: a workdir populated before the fix must not be reused.

    ``main`` cached its counter selection under
    ``frames_<topic>_indices_<digest>_count_<n>``, so a workdir built there
    holds the shifted pictures. Reopening it on this head has to extract again
    instead of serving them.
    """

    frame_count, frame_rate, gop_frames = 60, 30, 10
    lost_source_frame = 30
    topic = "/camera/cam0/video"
    first_log_time_ns = 1_760_000_000_000_000_000
    access_units = _encode_index_pattern_stream(
        frame_count=frame_count, frame_rate=frame_rate, gop_frames=gop_frames
    )
    kept_source_frames = [index for index in range(frame_count) if index != lost_source_frame]
    raw_path = tmp_path / "raw.mcap"
    write_compressed_video_mcap(
        raw_path,
        [
            (
                topic,
                first_log_time_ns + source_frame * 1_000_000_000 // frame_rate,
                access_units[source_frame],
            )
            for source_frame in kept_source_frames
        ],
    )
    canonical_path = tmp_path / "canonical.mcap"
    write_canonical_episode(str(raw_path), str(canonical_path), TransformConfig())

    requested = [41, 50]
    workdir = tmp_path / "workdir"
    stale_cache = workdir / _counter_selection_cache_directory(topic, requested)
    stale_cache.mkdir(parents=True)
    for output_index, shifted_source_frame in enumerate((50, 59)):
        _write_pattern_jpeg(stale_cache / f"frame_{output_index:06d}.jpg", shifted_source_frame)

    with hflow.Episode(str(canonical_path), workdir=workdir) as episode:
        extracted = episode.frames_at_indices(topic, frame_indices=requested)

    assert [_read_frame_number(frame.path) for frame in extracted] == [
        kept_source_frames[index] for index in requested
    ]
    assert not any(frame.path.parent == stale_cache for frame in extracted)


def _counter_selection_cache_directory(topic: str, frame_indices: list[int]) -> str:
    """The frame-cache directory ``main`` wrote while it selected by decoded picture."""

    serialized = ",".join(str(frame_index) for frame_index in frame_indices)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    return (
        f"frames_{hflow.episode._sanitize_topic(topic)}_indices_{digest}_count_{len(frame_indices)}"
    )


def _write_pattern_jpeg(jpeg_path: Path, source_frame: int) -> None:
    """Write one frame-number picture as a JPEG, the shape a frame cache holds."""

    with av.open(str(jpeg_path), mode="w", format="image2") as container:
        stream = container.add_stream("mjpeg", rate=1)
        stream.cctx.width, stream.cctx.height = _PATTERN_WIDTH, _PATTERN_HEIGHT
        stream.cctx.pix_fmt = "yuvj420p"
        for packet in stream.encode(
            av.VideoFrame.from_ndarray(_index_pattern_picture(source_frame), format="rgb24")
        ):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


_PATTERN_BITS = 10
_PATTERN_WIDTH = 320
_PATTERN_HEIGHT = 180
_PATTERN_BAND_ROWS = 32


def _index_pattern_picture(source_frame: int) -> np.ndarray:
    """A gray picture whose top band is the source frame number in black/white blocks."""

    picture = np.full((_PATTERN_HEIGHT, _PATTERN_WIDTH, 3), 128, np.uint8)
    block_width = _PATTERN_WIDTH // _PATTERN_BITS
    picture[:_PATTERN_BAND_ROWS] = 16
    for bit in range(_PATTERN_BITS):
        if (source_frame >> (_PATTERN_BITS - 1 - bit)) & 1:
            left = bit * block_width
            picture[:_PATTERN_BAND_ROWS, left : left + block_width] = 235
    return picture


def _encode_index_pattern_stream(
    *, frame_count: int, frame_rate: int, gop_frames: int
) -> list[bytes]:
    """Encode one access unit per frame, each carrying its own source frame number."""

    context = av.CodecContext.create("libx264", "w")
    context.width, context.height, context.pix_fmt = (
        _PATTERN_WIDTH,
        _PATTERN_HEIGHT,
        "yuv420p",
    )
    context.framerate, context.time_base = Fraction(frame_rate), Fraction(1, frame_rate)
    context.gop_size, context.max_b_frames = gop_frames, 0
    context.options = {
        "profile": "baseline",
        "tune": "zerolatency",
        "keyint_min": str(gop_frames),
        "sc_threshold": "0",
    }
    access_units: list[bytes] = []
    for source_frame in range(frame_count):
        picture = av.VideoFrame.from_ndarray(
            _index_pattern_picture(source_frame), format="rgb24"
        ).reformat(format="yuv420p")
        picture.pts = source_frame
        access_units.extend(bytes(packet) for packet in context.encode(picture))
    access_units.extend(bytes(packet) for packet in context.encode(None))
    return access_units


def _read_frame_number(jpeg_path: Path) -> int:
    """Read the source frame number back out of an extracted JPEG."""

    with av.open(str(jpeg_path)) as container:
        picture = next(container.decode(video=0)).to_ndarray(format="gray")
    band = picture[:_PATTERN_BAND_ROWS]
    block_width = _PATTERN_WIDTH // _PATTERN_BITS
    bits = "".join(
        "1" if band[:, bit * block_width : (bit + 1) * block_width].mean() > 128 else "0"
        for bit in range(_PATTERN_BITS)
    )
    return int(bits, 2)


def test_canonical_episode_sparse_selection_past_argument_limit_uses_filter_file(
    report_and_app: tuple[hflow.TestReport, hflow.App],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sparse selection of 20,000 isolated frames compiles to a 254 KB expression,

    exceeding Linux's 128 KiB MAX_ARG_STRLEN. Episode.frames_at_indices must write
    the expression to a filter script file rather than passing inline -vf on argv.
    """
    report, _app = report_and_app
    sparse_indices = list(range(0, 40000, 2))
    with hflow.Episode(report.canonical_path) as fps_source:
        fps_source.video(next(topic for topic in fps_source.cameras if "overhead_cam" in topic))
        source_fps = fps_source._video_fps[
            next(topic for topic in fps_source.cameras if "overhead_cam" in topic)
        ]
    expression = hflow.episode._frame_selection_expression(sparse_indices, fps=source_fps)
    assert len(expression) > 131072  # Exceeds Linux 128 KiB limit

    with hflow.Episode(report.canonical_path) as episode:
        camera_topic = next(topic for topic in episode.cameras if "overhead_cam" in topic)

        monkeypatch.setattr(
            episode, "_recorded_log_times", lambda topic: np.arange(40000, dtype=np.int64)
        )

        executed_command: list[str] = []

        def mock_run(
            command: list[str], *args: Any, **kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            executed_command.extend(command)
            # Verify no argument exceeds the 128 KiB system argument limit
            assert all(len(arg) < 131072 for arg in command)
            assert "-vf" not in command

            flag = _ffmpeg_filter_script_flag()
            assert flag in command
            flag_index = command.index(flag)
            script_path = Path(command[flag_index + 1])
            assert script_path.is_file()
            assert script_path.read_text(encoding="utf-8") == f"select={expression}"

            staging_dir = script_path.parent
            for idx in range(len(sparse_indices)):
                (staging_dir / f"frame_{idx:06d}.jpg").write_bytes(b"\xff\xd8fake")

            return subprocess.CompletedProcess(command, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", mock_run)

        extracted_frames = episode.frames_at_indices(camera_topic, frame_indices=sparse_indices)
        assert len(extracted_frames) == len(sparse_indices)
        assert executed_command


@pytest.mark.parametrize(
    ("invalid_frame_indices", "message"),
    [
        # ``bool`` subclasses ``int``, so the boolean guard must run first and
        # its message must stay distinguishable from the plain integer one.
        ([True], r"^frame indices must be integers, not booleans$"),
        ([np.bool_(True)], r"^frame indices must be integers, not booleans$"),
        ([3.0], r"^frame indices must be integers$"),
        ([np.float64(3.0)], r"^frame indices must be integers$"),
        ([0, 0], r"^frame indices must be unique and ascending$"),  # a duplicate index
        ([5, 3], r"^frame indices must be unique and ascending$"),  # a descending pair
        ([-1], r"^frame indices must be nonnegative$"),
        # The nonnegative guard reads only the first index, so it is correct
        # only after ascending order is established. [-1, -2] violates both
        # guards and must be reported as not-ascending; if the two guards
        # were swapped it would instead be reported as "nonnegative".
        ([-1, -2], r"^frame indices must be unique and ascending$"),
    ],
)
def test_canonical_episode_rejects_invalid_frame_indices(
    report_and_app: tuple[hflow.TestReport, hflow.App],
    invalid_frame_indices: list[Any],
    message: str,
) -> None:
    report, _app = report_and_app
    with hflow.Episode(report.canonical_path) as episode:
        camera_topic = next(topic for topic in episode.cameras if "overhead_cam" in topic)
        with pytest.raises(ValueError, match=message):
            episode.frames_at_indices(
                camera_topic,
                frame_indices=invalid_frame_indices,
            )


def test_arrow_export(report_and_app: tuple[hflow.TestReport, hflow.App]) -> None:
    report, _app = report_and_app
    with hflow.Episode(report.canonical_path) as episode:
        table: Any = episode.channel("/joint_states").to_arrow()
    assert table.num_rows == 200
    assert "log_time_ns" in table.column_names
    assert "position" in table.column_names


def test_channel_exposes_publish_times(
    report_and_app: tuple[hflow.TestReport, hflow.App],
) -> None:
    report, _app = report_and_app
    with hflow.Episode(report.canonical_path) as episode:
        channel = episode.channel("/joint_states")
        publish_times = channel.publish_times

    assert publish_times.shape == (len(channel),)
    # Same length as the log times they pair with, so the two can be
    # subtracted to get per-message recording latency.
    assert publish_times.shape == channel.timestamps.shape


def test_failed_critical_verdict_quarantines_and_skips_downstream(
    source_episode: Path, tmp_path: Path
) -> None:
    app = hflow.App("strict-pipeline", data_root=tmp_path)

    @app.check(version="1", critical=True)
    async def camera_blackout(ep: hflow.Episode) -> hflow.CheckResult:
        camera_topic = next(topic for topic in ep.cameras if "wrist_cam" in topic)
        camera_evidence = await camera_frame_stats(ep, cameras=[camera_topic])
        black_frame_percent = camera_evidence.measurements[f"{camera_topic}/black_frame_pct"]
        assert isinstance(black_frame_percent, float)
        return hflow.CheckResult(
            measurements={"black_pct": black_frame_percent},
            verdict=black_frame_percent < 1.0,  # fixture blackout exceeds this
        )

    @app.check(version="1")
    async def never_reached(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"ran": True})

    report = asyncio.run(app.test(source_episode, verbose=False))
    assert report.quarantined
    assert report.quarantine_tags == ["quarantined:camera_blackout"]
    by_name = {run.check.name: run for run in report.checks}
    assert by_name["never_reached"].status == "skipped"
    assert by_name["camera_blackout"].status == "failed"


@pytest.mark.parametrize("dev_loop", [False, True])
def test_crashing_check_is_infrastructure_not_data(
    state_only_source_episode: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    dev_loop: bool,
) -> None:
    app = hflow.App("crashy-pipeline", data_root=tmp_path)

    @app.check(version="1", critical=True)
    async def exploding(ep: hflow.Episode) -> hflow.CheckResult:
        raise RuntimeError("boom")

    @app.check(version="1")
    async def still_runs(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"ran": True})

    report = (
        asyncio.run(app.test(state_only_source_episode))
        if dev_loop
        else asyncio.run(app.process(state_only_source_episode))
    )
    assert report.has_errors
    assert not report.quarantined
    by_name = {run.check.name: run for run in report.checks}
    assert by_name["exploding"].status == "error"
    assert by_name["exploding"].error is not None
    assert "boom" in by_name["exploding"].error
    assert by_name["still_runs"].status == "measured"
    (record,) = caplog.records
    assert record.name == "hflow.app"
    assert record.levelno == logging.ERROR
    assert "exploding" in record.getMessage()
    assert str(report.canonical_path) in record.getMessage()
    assert "RuntimeError: boom" in record.getMessage()
    assert "Traceback" not in record.getMessage()
    assert capsys.readouterr().out == (report.summary() + "\n" if dev_loop else "")


def test_resource_declaring_checks_run_after_plain_ones(
    state_only_source_episode: Path, tmp_path: Path
) -> None:
    app = hflow.App("ordered-pipeline", data_root=tmp_path)
    execution_order: list[str] = []

    @app.check(version="1", requires=("vision-model",))
    async def expensive(ep: hflow.Episode) -> hflow.CheckResult:
        execution_order.append("expensive")
        return hflow.CheckResult()

    @app.check(version="1")
    async def cheap(ep: hflow.Episode) -> hflow.CheckResult:
        execution_order.append("cheap")
        return hflow.CheckResult()

    asyncio.run(app.test(state_only_source_episode, verbose=False))
    assert execution_order == ["cheap", "expensive"]


def test_check_claiming_an_episode_column_refuses_the_append(
    state_only_source_episode: Path, tmp_path: Path
) -> None:
    """The #130 repro: a check measuring ``task`` used to land as ``task_1``
    beside the real column, so SELECT task returned the metadata (here
    'fold_napkin') and never the measurement. The append now refuses."""
    app = hflow.App("reserved-key", data_root=tmp_path / "data")

    @app.check(version="1")
    async def claims_task(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"task": 99.0})

    with pytest.raises(ValueError, match=r"'claims_task'.*shadows 'task'"):
        asyncio.run(app.test(state_only_source_episode, verbose=False, record=True))
