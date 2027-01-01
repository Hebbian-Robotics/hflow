"""The baseline every episode gets without anyone registering it."""

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from mcap_test_helpers import encode_camera_frames, write_compressed_video_mcap

import hflow
from hflow._video_measurements import (
    FRAME_STATISTICS_DEFINITION_VERSION,
)
from hflow.checks import (
    DEFAULT_CHECKS,
    camera_frame_stats,
    camera_signal_quality,
    episode_duration,
)
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

DefaultChecksReportFor = Callable[[SyntheticEpisodeSpec], hflow.TestReport]


@pytest.fixture(scope="module")
def default_checks_report_for(
    tmp_path_factory: pytest.TempPathFactory,
) -> DefaultChecksReportFor:
    """One default-only ``App.test`` report per distinct episode spec.

    The value tests register no steps of their own and only read the report,
    so the same spec does not need a second synthesis and pipeline run.
    """
    reports_by_spec: dict[SyntheticEpisodeSpec, hflow.TestReport] = {}

    def report_for(spec: SyntheticEpisodeSpec) -> hflow.TestReport:
        if spec not in reports_by_spec:
            run_directory = tmp_path_factory.mktemp("default-checks-report")
            source = synthesize_episode(run_directory / "source.mcap", spec)
            reports_by_spec[spec] = asyncio.run(
                hflow.App("default-checks", data_root=run_directory / "data").test(
                    source, verbose=False
                )
            )
        return reports_by_spec[spec]

    return report_for


def test_a_pipeline_that_registers_nothing_still_records_evidence(
    one_second_camera_less_episode: Path, tmp_path: Path
) -> None:
    app = hflow.App("baseline", data_root=tmp_path / "data")

    report = asyncio.run(app.test(one_second_camera_less_episode, verbose=False))

    assert all(run.result is not None for run in report.checks)
    media = report.check("media_digest")
    assert media.result is not None
    assert media.result.measurements == {}
    assert {run.check.name: run.check.version for run in report.checks} == {
        "episode_duration": "1",
        "timestamp_regularity": "2",
        "camera_frame_stats": "4",
        "keyframe_interval": "2",
        "content_digest": "1",
        "media_digest": "2",
    }
    duration = report.check("episode_duration")
    assert duration.result is not None
    assert duration.result.measurements["duration_s"] == pytest.approx(1.0, abs=0.2)


def test_the_baseline_can_be_turned_off_entirely(
    one_second_camera_less_episode: Path, tmp_path: Path
) -> None:
    app = hflow.App("bare", data_root=tmp_path / "data", default_checks=())

    assert asyncio.run(app.test(one_second_camera_less_episode, verbose=False)).checks == []


def test_a_subset_is_expressible_because_that_is_the_real_need(tmp_path: Path) -> None:
    """The reason this is a collection and not a boolean: keeping the baseline
    while dropping the one default you configure yourself."""
    app = hflow.App(
        "subset",
        data_root=tmp_path / "data",
        default_checks=[check for check in DEFAULT_CHECKS if check is not camera_frame_stats],
    )

    registered = {registered.name for registered in app.checks}
    assert "camera_frame_stats" not in registered
    assert "episode_duration" in registered


def test_pipeline_authored_checks_require_explicit_registration_versions() -> None:
    async def pipeline_authored_check(episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"episode_path": str(episode.path)})

    with pytest.raises(
        ValueError,
        match=r"register pipeline-authored checks with app\.check\(version=\.\.\.\)",
    ):
        hflow.App("custom-default", default_checks=(pipeline_authored_check,))


def test_only_a_valid_override_replaces_a_default_check(tmp_path: Path) -> None:
    app = hflow.App("configured", data_root=tmp_path / "data", default_checks=(episode_duration,))

    with pytest.raises(ValueError, match="topics"):
        app.check(name="episode_duration", version="2")(
            cast(hflow.steps.CheckFunction, hflow.checks.required_topics)
        )
    assert [check.name for check in app.manifest().checks] == ["episode_duration"]

    app.check(version="1", critical=True)(episode_duration)

    (configured,) = app.manifest().checks
    assert configured.name == "episode_duration"
    assert configured.critical is True


def test_two_pipeline_steps_sharing_a_name_are_still_refused(tmp_path: Path) -> None:
    """Replacement applies to defaults only: between two of the pipeline's own
    steps the engine has no basis to pick a winner."""
    app = hflow.App("clash", data_root=tmp_path / "data")

    @app.check(version="1", name="mine")
    async def first(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult()

    with pytest.raises(ValueError, match="already registered"):

        @app.check(version="1", name="mine")
        async def second(ep: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult()


def test_a_default_yields_to_a_pipeline_step_measuring_the_same_thing(
    one_second_camera_less_episode: Path, tmp_path: Path
) -> None:
    """The documented way to configure a built-in is to wrap it under your own
    name, which emits the built-in's keys. That must not be a collision."""
    app = hflow.App("wrapping", data_root=tmp_path / "data")

    @app.check(version="1")
    async def timestamps(ep: hflow.Episode) -> hflow.CheckResult:
        return await hflow.checks.timestamp_regularity(ep, tolerance_s=0.001)

    report = asyncio.run(app.test(one_second_camera_less_episode, verbose=False))

    by_name = {run.check.name: run for run in report.checks}
    assert by_name["timestamps"].result is not None
    superseded = by_name["timestamp_regularity"]
    # A status of its own, not `skipped`: this default will stand down on every
    # episode forever, where a quarantine skip lifts the moment the critical
    # check is retuned, and the planner and the dataset policy have to be able
    # to tell those apart (hflow.steps.SETTLED_STATUSES).
    assert superseded.status is hflow.CheckStatus.SUPERSEDED
    assert superseded.result is None
    assert isinstance(superseded.not_run, hflow.SupersededByPipeline)
    assert "default_checks" in superseded.not_run.reason
    # The pipeline's own measurements survive intact.
    assert any(key.endswith("/median_dt_s") for key in by_name["timestamps"].result.measurements)
    # Only the overlapping default yields; the rest of the baseline stands.
    assert by_name["episode_duration"].result is not None
    assert by_name["content_digest"].result is not None


@pytest.fixture
def camera_source(tmp_path: Path) -> Path:
    """A short camera clip -- the smallest episode ``camera_frame_stats`` will
    measure, so the test only pays for the work the bug is about."""
    return synthesize_episode(
        tmp_path / "with_camera.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)),
    )


def test_configured_camera_wrapper_supersedes_default_before_decode(
    camera_source: Path, tmp_path: Path
) -> None:
    app = hflow.App("non-default-wrap", data_root=tmp_path / "data")

    @app.check(version="1")
    async def camera_health(ep: hflow.Episode) -> hflow.CheckResult:
        return await camera_frame_stats(ep, freeze_min_duration_s=5.0)

    report = asyncio.run(app.process(camera_source, stages="full", record=False))
    wrapper = report.check("camera_health")
    assert wrapper.result is not None
    key = "/wrist_cam/compressed/decoded_frame_count"
    assert wrapper.result.measurements[key] == 15
    default = report.check("camera_frame_stats")
    assert default.status is hflow.CheckStatus.SUPERSEDED
    assert default.result is None
    assert isinstance(default.not_run, hflow.SupersededByPipeline)
    assert "default_checks" in default.not_run.reason
    assert key in default.not_run.superseded_keys
    assert default.duration_s == 0.0
    assert len(list(tmp_path.rglob("*.instrument.*.txt"))) == 1


def test_a_non_overlapping_user_step_does_not_supersede(
    camera_source: Path, tmp_path: Path
) -> None:
    """The short-circuit must not be a catch-all. A user step that emits
    keys the default would not emit keeps the default running -- the
    default's measurements are not duplicates, the user's are
    complementary."""
    app = hflow.App("non-overlap", data_root=tmp_path / "data")

    @app.check(version="1")
    async def unrelated(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"my/custom/key": 1.0})

    report = asyncio.run(app.test(camera_source, verbose=False))
    by_name = {run.check.name: run for run in report.checks}
    assert by_name["camera_frame_stats"].result is not None
    assert by_name["unrelated"].result is not None


def test_partial_camera_coverage_drops_the_uncovered_camera_too(tmp_path: Path) -> None:
    two_camera_source = synthesize_episode(
        tmp_path / "two_cams.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam", "overhead_cam")),
    )
    app = hflow.App("partial", data_root=tmp_path / "data")

    wrist = "/wrist_cam/compressed"
    digest_key = f"{wrist}/media_digest"

    @app.check(version="1")
    async def only_wrist(episode: hflow.Episode) -> hflow.CheckResult:
        stats = await camera_frame_stats(episode, cameras=[wrist])
        media = await hflow.checks.media_digest(episode, cameras=[wrist])
        cadence = await hflow.checks.keyframe_interval(episode, cameras=[wrist])
        stats.measurements[digest_key] = media.measurements[digest_key]
        stats.measurements.update(cadence.measurements)
        return stats

    report = asyncio.run(app.test(two_camera_source, verbose=False))
    for name in ("camera_frame_stats", "media_digest", "keyframe_interval"):
        default = report.check(name)
        assert default.status is hflow.CheckStatus.SUPERSEDED
        assert default.result is None
    reason = report.check("media_digest").not_run
    assert isinstance(reason, hflow.SupersededByPipeline)
    assert reason.superseded_keys == (digest_key,)


def test_quarantined_episode_still_carries_default_measurements(
    camera_source: Path, tmp_path: Path
) -> None:
    app = hflow.App("quarantining", data_root=tmp_path / "data")

    @app.check(
        version="1",
        critical=True,
        gate=hflow.checks.RECOMMENDED_CAMERA_INTEGRITY,
    )
    async def blackout(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"*black_frame_pct": 99.0})

    report = asyncio.run(app.test(camera_source, verbose=False))
    by_name = {run.check.name: run for run in report.checks}
    assert report.quarantined
    assert "blackout" in report.quarantine_tags[0]
    user = by_name["blackout"]
    assert user.result is not None
    assert user.result.verdict is False
    for name in ("episode_duration", "content_digest", "media_digest", "camera_frame_stats"):
        assert by_name[name].result is not None
        assert by_name[name].status is hflow.CheckStatus.MEASURED


def _assert_measurements_match_pinned(measurements: "Mapping[str, object]", pinned: dict) -> None:
    assert set(measurements) == set(pinned), sorted(set(measurements) ^ set(pinned))
    for key, expected in pinned.items():
        actual = measurements[key]
        if callable(expected):
            assert expected(actual), f"{key}: {actual!r} failed its predicate pin"
        elif isinstance(expected, tuple):
            low, high = expected
            assert low <= actual <= high, f"{key}: {actual!r} outside [{low}, {high}]"
        else:
            assert actual == pytest.approx(expected), f"{key}: {actual!r} != {expected!r}"


def _pinned_camera_measurements(
    topic: str,
    *,
    frames: int,
    expected_frame_count: int | None = None,
    frame_deficit_pct: float | None = None,
    black_frame_pct: tuple[float, float] | float = (0.0, 50.0),
    overexposed_frame_pct: tuple[float, float] | float = (0.0, 50.0),
) -> dict[str, object]:
    pinned: dict[str, object] = {
        f"{topic}/message_count": frames,
        f"{topic}/decoded_frame_count": frames,
        f"{topic}/decode_deficit_pct": 0.0,
        f"{topic}/freeze_total_s": 0.0,
        f"{topic}/black_frame_pct": black_frame_pct,
        f"{topic}/overexposed_frame_pct": overexposed_frame_pct,
        f"{topic}/luma_avg_min": (0.0, 255.0),
        f"{topic}/luma_avg_mean": (0.0, 255.0),
        f"{topic}/luma_avg_max": (0.0, 255.0),
    }
    if expected_frame_count is not None:
        pinned[f"{topic}/expected_frame_count"] = expected_frame_count
        assert frame_deficit_pct is not None
        pinned[f"{topic}/frame_deficit_pct"] = frame_deficit_pct
    return pinned


_ONE_CAMERA_PIN = {
    "frames": 15,
    "expected_frame_count": 15,
    # 15 stamps over 1s at 15Hz, expected 15: literal 0.0, NOT the formula.
    "frame_deficit_pct": 0.0,
    "black_frame_pct": (30.0, 40.0),  # measured 33.33 in the inside-segment fixture
    "overexposed_frame_pct": 0.0,  # testsrc2 never blows highlights
}
_OTHER_CAMERA_PIN = {
    "frames": 15,
    "expected_frame_count": 15,
    "frame_deficit_pct": 0.0,
    "black_frame_pct": 0.0,  # smptebars never produces blackframes
    "overexposed_frame_pct": (0.0, 5.0),  # smptebars has luma but not blowouts
}
_TWO_STAMP_PIN = {
    "frames": 2,
    "expected_frame_count": 2,
    "frame_deficit_pct": 0.0,
    "black_frame_pct": 0.0,
    "overexposed_frame_pct": 0.0,
}


CAMERA_VALUE_FIXTURE_CASES = [
    pytest.param(SyntheticEpisodeSpec(duration_s=1.0, cameras=()), {}, id="zero-cameras"),
    pytest.param(
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",), black_segment=(0.2, 0.5)),
        {"wrist_cam": _ONE_CAMERA_PIN},
        id="one-camera",
    ),
    pytest.param(
        SyntheticEpisodeSpec(
            duration_s=1.0, cameras=("wrist_cam", "overhead_cam"), black_segment=(0.2, 0.5)
        ),
        {
            "wrist_cam": _ONE_CAMERA_PIN,
            "overhead_cam": _OTHER_CAMERA_PIN,
        },
        id="two-cameras",
    ),
    pytest.param(
        SyntheticEpisodeSpec(duration_s=2.0, image_hz=1.0, cameras=("wrist_cam",)),
        {"wrist_cam": _TWO_STAMP_PIN},
        id="two-stamp-topic",
    ),
]


@pytest.mark.parametrize(("spec", "camera_pins"), CAMERA_VALUE_FIXTURE_CASES)
def test_camera_frame_stats_emits_exactly_the_documented_measurements(
    spec: SyntheticEpisodeSpec,
    camera_pins: dict[str, dict[str, int]],
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(spec)
    run = report.check("camera_frame_stats")
    assert run.result is not None

    pinned: dict[str, object] = {}
    if camera_pins:
        pinned["camera_instrument"] = lambda value: (
            isinstance(value, str) and value.startswith("ffmpeg")
        )
        pinned["camera_measurement_definition"] = FRAME_STATISTICS_DEFINITION_VERSION

    from hflow.episode import Episode

    canonical_cameras = Episode(report.canonical_path).cameras
    topic_by_name = {
        name: next(topic for topic in canonical_cameras if name in topic) for name in camera_pins
    }
    for name, fixture in camera_pins.items():
        pinned.update(_pinned_camera_measurements(topic_by_name[name], **fixture))

    _assert_measurements_match_pinned(dict(run.result.measurements), pinned)

    if not camera_pins:
        # Zero cameras emits nothing at all, intervals included: every write,
        # even the bare instrument keys, lives inside the per-topic selection.
        assert run.result.intervals == []

    # The black run the spec injects into camera 0 comes back as one
    # black:<topic> interval on the log clock; cameras without black frames
    # contribute no such interval. Edges are frame-quantized, so one frame
    # period of slack on each side.
    expected_black_topics = {
        topic_by_name[name] for name, fixture in camera_pins.items() if fixture["black_frame_pct"]
    }
    black_intervals = [
        interval for interval in run.result.intervals if interval.label.startswith("black:")
    ]
    assert {interval.label for interval in black_intervals} == {
        f"black:{topic}" for topic in expected_black_topics
    }
    for interval in black_intervals:
        topic = interval.label.removeprefix("black:")
        stream_start_ns = int(Episode(report.canonical_path).channel(topic).timestamps[0])
        frame_period_s = 1.0 / spec.image_hz
        assert (interval.start_ns - stream_start_ns) / 1e9 == pytest.approx(0.2, abs=frame_period_s)
        assert (interval.end_ns - stream_start_ns) / 1e9 == pytest.approx(0.5, abs=frame_period_s)

    for name in camera_pins:
        topic = topic_by_name[name]
        minimum = float(run.result.measurements[f"{topic}/luma_avg_min"])
        mean = float(run.result.measurements[f"{topic}/luma_avg_mean"])
        maximum = float(run.result.measurements[f"{topic}/luma_avg_max"])
        if "wrist_cam" in topic:
            # testsrc2 changes every frame, so the statistics are strictly
            # ordered and a swapped dispatcher branch cannot satisfy this.
            assert minimum < mean < maximum
        else:
            # smptebars renders one still pattern: per-frame luma differs only
            # by encoder noise, far tighter than a field mismap could hide.
            assert maximum - minimum < 0.5


def test_a_single_stamp_camera_topic_errors_before_any_measurement(
    tmp_path: Path,
) -> None:
    source = synthesize_episode(
        tmp_path / "sparse_source.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, image_hz=1.0, cameras=("wrist_cam",)),
    )
    app = hflow.App("single-stamp", data_root=tmp_path / "data")

    @app.check(version="1")
    async def external_rate(episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={f"{episode.cameras[0]}/expected_frame_count": 1})

    report = asyncio.run(app.test(source, verbose=False))
    assert report.check("external_rate").result is not None
    run = report.check("camera_frame_stats")
    assert run.result is None
    assert "at least 2" in (run.error or "")


def test_empty_camera_default_records_only_its_message_count(tmp_path: Path) -> None:
    """A declared camera with no messages must not require a video or a denominator."""
    topic = "/empty/compressed"
    source = tmp_path / "empty-camera.mcap"
    write_compressed_video_mcap(source, [], empty_topics=[topic])

    app = hflow.App(
        "empty-camera", data_root=tmp_path / "data", default_checks=(camera_frame_stats,)
    )
    report = asyncio.run(app.test(source, verbose=False))
    run = report.check("camera_frame_stats")
    assert run.result is not None, run.error
    assert dict(run.result.measurements) == {f"{topic}/message_count": 0}
    assert run.result.intervals == []

    with hflow.Episode(report.canonical_path) as episode:
        assert episode.cameras == [topic]
        assert episode.channel(topic).timestamps.size == 0
        assert asyncio.run(camera_frame_stats(episode, cameras=[])).measurements == {}


def test_empty_camera_does_not_supersede_a_disjoint_default(tmp_path: Path) -> None:
    """The default's key fact must not claim decoder measurements for empty topics."""
    topic = "/empty/compressed"
    source = tmp_path / "empty-camera.mcap"
    write_compressed_video_mcap(source, [], empty_topics=[topic])
    app = hflow.App(
        "empty-camera-no-overlap",
        data_root=tmp_path / "data",
        default_checks=(camera_frame_stats,),
    )

    @app.check(version="1")
    async def external_decoder(episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={f"{topic}/decoded_frame_count": 0})

    report = asyncio.run(app.test(source, verbose=False))
    default = report.check("camera_frame_stats")
    assert default.result is not None, default.error
    assert dict(default.result.measurements) == {f"{topic}/message_count": 0}
    assert report.check("external_decoder").result is not None


def test_empty_camera_does_not_prevent_measuring_populated_camera(
    default_checks_report_for: DefaultChecksReportFor,
    tmp_path: Path,
) -> None:
    """The empty topic adds only a count, without losing the real decoder's results."""
    canonical = default_checks_report_for(
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",))
    ).canonical_path
    mixed_path = tmp_path / "mixed.mcap"
    empty_topic = "/empty/compressed"
    with hflow.Episode(canonical) as episode:
        (populated_topic,) = episode.cameras
        baseline = asyncio.run(camera_frame_stats(episode))
        channel = episode.channel(populated_topic)
        write_compressed_video_mcap(
            mixed_path,
            [
                (populated_topic, int(timestamp), message.data)
                for timestamp, message in zip(channel.timestamps, channel.messages, strict=True)
            ],
            empty_topics=[empty_topic],
        )
    with hflow.Episode(mixed_path) as mixed:
        result = asyncio.run(camera_frame_stats(mixed))
        expected = {**baseline.measurements, f"{empty_topic}/message_count": 0}
        assert dict(result.measurements) == expected
        assert result.intervals == baseline.intervals
        empty_only = asyncio.run(camera_frame_stats(mixed, cameras=[empty_topic]))
        assert dict(empty_only.measurements) == {f"{empty_topic}/message_count": 0}
        assert empty_only.intervals == []


def test_declared_expected_hz_wins_and_median_delta_fills_in(tmp_path: Path) -> None:
    """The precedence the intermediates copy verbatim: the parameter wins per
    topic; the median inter-message delta is the only fallback; two-way, no
    metadata step in the chain."""
    source = synthesize_episode(
        tmp_path / "hz_source.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)),
    )

    from hflow.episode import Episode

    baseline_report = asyncio.run(
        hflow.App("hz-fallback", data_root=tmp_path / "data-a").test(source, verbose=False)
    )

    # Parameters ride a wrapper -- the documented way to configure a built-in.
    # Its emitted keys overlap the default's, so the default stands down and
    # the wrapper's own run carries the declared-hz measurements.
    declared_app = hflow.App("hz-declared", data_root=tmp_path / "data-b")

    @declared_app.check(version="1")
    async def camera_health(ep: hflow.Episode) -> hflow.CheckResult:
        return await hflow.checks.camera_frame_stats(
            ep, expected_hz=dict.fromkeys(ep.cameras, 30.0)
        )

    declared_report = asyncio.run(declared_app.test(source, verbose=False))

    baseline_run = baseline_report.check("camera_frame_stats")
    declared_run = declared_report.check("camera_health")
    assert baseline_run.result is not None
    assert declared_run.result is not None

    topic = Episode(baseline_report.canonical_path).cameras[0]
    # 15 stamps at exactly one fifteenth of a second: the median delta rate
    # reproduces exactly 15 frames over the observed span, deficit zero.
    assert baseline_run.result.measurements[f"{topic}/expected_frame_count"] == 15
    assert baseline_run.result.measurements[f"{topic}/frame_deficit_pct"] == pytest.approx(0.0)
    # Declaring 30 Hz doubles the expectation over the same span:
    # round((14/15) * 30) + 1 == 29, and 15 delivered frames miss by that much.
    assert declared_run.result.measurements[f"{topic}/expected_frame_count"] == 29
    assert declared_run.result.measurements[f"{topic}/frame_deficit_pct"] == pytest.approx(
        100.0 * (29 - 15) / 29
    )


def _write_camera_at_30_hz(source: Path, topic: str, payloads: list[bytes]) -> None:
    start_time_ns = 1_000_000_000
    write_compressed_video_mcap(
        source,
        [
            (topic, start_time_ns + round(index * 1_000_000_000 / 30), payload)
            for index, payload in enumerate(payloads)
        ],
        frame_id_by_topic={topic: "camera"},
        number_messages_per_topic=True,
    )


def test_automatic_camera_stats_match_direct_measurements_and_intervals(tmp_path: Path) -> None:
    source = tmp_path / "freeze.mcap"
    topic = "/camera/compressed"
    payloads = encode_camera_frames(
        "testsrc2=size=160x120:rate=30:duration=0.3[moving];"
        "color=black:size=160x120:rate=30:duration=2.4[black];"
        "color=white:size=160x120:rate=30:duration=0.3[white];"
        "[moving][black][white]concat=n=3:v=1:a=0"
    )
    _write_camera_at_30_hz(source, topic, payloads)
    app = hflow.App("camera", data_root=tmp_path / "data", default_checks=(camera_frame_stats,))
    cold = asyncio.run(app.test(source, verbose=False))
    with hflow.Episode(cold.canonical_path) as episode:
        direct = asyncio.run(camera_frame_stats(episode))
        direct_signal = asyncio.run(camera_signal_quality(episode))
    assert direct.measurements[f"{topic}/overexposed_frame_pct"] == pytest.approx(10)
    assert {interval.label for interval in direct.intervals} == {
        f"black:{topic}",
        f"freeze:{topic}",
    }
    assert cold.check("camera_frame_stats").result == direct

    warm = asyncio.run(app.test(source, stages={hflow.Stage.META}, verbose=False))
    assert warm.check("camera_frame_stats").result == direct

    # Adding signal quality to a warm run must yield all its evidence, even
    # when earlier runs only needed frame statistics.
    app.check(version="1")(camera_signal_quality)
    combined = asyncio.run(app.test(source, stages={hflow.Stage.META}, verbose=False))
    assert combined.check("camera_signal_quality").result == direct_signal
    assert combined.check("camera_frame_stats").result == direct


def test_automatic_and_direct_checks_count_the_same_recovered_frames(tmp_path: Path) -> None:
    source = tmp_path / "damaged.mcap"
    topic = "/camera/compressed"
    payloads = encode_camera_frames("testsrc2=size=320x240:rate=30:duration=1")
    # A decoder can recover the truncated final picture. Both checks must
    # count the same frames or curation can exclude a usable recording.
    payloads[-1] = payloads[-1][: len(payloads[-1]) // 2]
    _write_camera_at_30_hz(source, topic, payloads)
    app = hflow.App("camera", data_root=tmp_path / "data", default_checks=(camera_frame_stats,))
    report = asyncio.run(app.test(source, verbose=False))
    with hflow.Episode(report.canonical_path) as episode:
        direct = asyncio.run(camera_frame_stats(episode))
    automatic = report.check("camera_frame_stats").result
    assert automatic is not None
    # FFmpeg can reconstruct different pixels on successive decodes of a
    # damaged picture. Compare the counts and deficits used for curation.
    for measurement in ("decoded_frame_count", "decode_deficit_pct", "frame_deficit_pct"):
        key = f"{topic}/{measurement}"
        assert automatic.measurements[key] == direct.measurements[key]


def test_automatic_camera_stats_keep_frames_across_resolution_changes(tmp_path: Path) -> None:
    source = tmp_path / "resize.mcap"
    topic = "/camera/compressed"
    # Reinitializing the filter graph can discard the first segment's metadata.
    dark = encode_camera_frames("color=black:size=160x120:rate=30:duration=0.1")
    bright = encode_camera_frames("color=white:size=320x240:rate=30:duration=0.1")
    _write_camera_at_30_hz(source, topic, dark + bright)
    app = hflow.App("camera", data_root=tmp_path / "data", default_checks=(camera_frame_stats,))
    report = asyncio.run(app.test(source, verbose=False))
    result = report.check("camera_frame_stats").result
    assert result is not None
    assert result.measurements[f"{topic}/decoded_frame_count"] == 6
    assert result.measurements[f"{topic}/black_frame_pct"] == 50
    assert result.measurements[f"{topic}/overexposed_frame_pct"] == 50


@pytest.mark.parametrize(
    ("combine_last_two", "expected_messages", "expected_frames", "expected_deficit_pct"),
    [
        pytest.param(False, 90, 89, 100.0 / 90, id="missing-picture"),
        pytest.param(True, 89, 90, -100.0 / 89, id="two-pictures-in-one-message"),
    ],
)
def test_camera_frame_stats_reports_signed_decode_deficit(
    tmp_path: Path,
    combine_last_two: bool,
    expected_messages: int,
    expected_frames: int,
    expected_deficit_pct: float,
) -> None:
    """An MCAP message can contain no coded picture or more than one."""
    payloads = encode_camera_frames("testsrc2=size=160x120:rate=30:duration=3,format=yuv420p")
    assert len(payloads) == 90
    if combine_last_two:
        payloads[-2:] = [payloads[-2] + payloads[-1]]
    else:
        payloads[-1] = b"\x00\x00\x00\x01\x09\xf0"  # Access unit delimiter only.

    source = tmp_path / "decode-deficit.mcap"
    topic = "/camera/compressed"
    _write_camera_at_30_hz(source, topic, payloads)
    with hflow.Episode(source) as episode:
        result = asyncio.run(camera_frame_stats(episode))

    message_count = result.measurements[f"{topic}/message_count"]
    decoded_frame_count = result.measurements[f"{topic}/decoded_frame_count"]
    assert isinstance(message_count, int)
    assert isinstance(decoded_frame_count, int)
    assert message_count == expected_messages
    assert decoded_frame_count == expected_frames
    assert result.measurements[f"{topic}/decode_deficit_pct"] == pytest.approx(expected_deficit_pct)


EPISODE_DURATION_VALUE_CASES = [
    pytest.param(
        SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
        {"duration_s": pytest.approx(1.0, abs=0.05), "message_count_total": 100},
        id="one-second-joints-only",
    ),
    pytest.param(
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)),
        {
            "duration_s": pytest.approx(1.0, abs=0.05),
            "message_count_total": 100 + 15,
        },
        id="one-second-with-camera",
    ),
]


@pytest.mark.parametrize(("spec", "expected_subset"), EPISODE_DURATION_VALUE_CASES)
def test_episode_duration_emits_exactly_the_documented_measurements(
    spec: SyntheticEpisodeSpec,
    expected_subset: dict[str, object],
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(spec)
    run = report.check("episode_duration")
    assert run.result is not None

    pinned = dict(expected_subset)
    pinned["topic_count"] = len(spec.cameras) + 1  # joints + each camera topic
    _assert_measurements_match_pinned(dict(run.result.measurements), pinned)


TIMESTAMP_REGULARITY_VALUE_CASES = [
    pytest.param(
        # No cameras, joint stream dense: per-topic period keys only.
        SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
        # Per-topic: /joint_states keys. No sync (no cameras).
        {
            "/joint_states/median_dt_s": pytest.approx(0.01, abs=0.005),
            "/joint_states/period_violation_pct": 0.0,
            "/joint_states/max_gap_s": pytest.approx(0.01, abs=0.01),
        },
        id="joints-only",
    ),
    pytest.param(
        # Camera + joint: per-topic period keys for both kinds, plus
        # sync/<cam>~<ref>/{start,end}_offset_s. The synthetic episode's
        # first message aligns across all channels, so offsets are ~0.
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)),
        {
            "/joint_states/median_dt_s": pytest.approx(0.01, abs=0.005),
            "/joint_states/period_violation_pct": 0.0,  # uniform joint stream
            "/joint_states/max_gap_s": pytest.approx(0.01, abs=0.01),
            "/wrist_cam/compressed/median_dt_s": pytest.approx(0.0667, abs=0.01),
            "/wrist_cam/compressed/period_violation_pct": 0.0,  # uniform cam stream
            "/wrist_cam/compressed/max_gap_s": pytest.approx(0.0667, abs=0.01),
            "sync//wrist_cam/compressed~/joint_states/start_offset_s": 0.0,
            "sync//wrist_cam/compressed~/joint_states/end_offset_s": pytest.approx(
                -0.056667, abs=0.001
            ),
        },
        id="camera-and-joint",
    ),
]


@pytest.mark.parametrize(("spec", "expected_subset"), TIMESTAMP_REGULARITY_VALUE_CASES)
def test_timestamp_regularity_emits_exactly_the_documented_measurements(
    spec: SyntheticEpisodeSpec,
    expected_subset: dict[str, object],
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(spec)
    run = report.check("timestamp_regularity")
    assert run.result is not None

    _assert_measurements_match_pinned(dict(run.result.measurements), expected_subset)


KEYFRAME_INTERVAL_VALUE_CASES = [
    pytest.param(
        SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
        {},
        id="no-camera",
    ),
    pytest.param(
        # The synthetic encoder places a keyframe at the head of every GOP,
        # and a 1.0 s episode fits one GOP exactly: the first frame is the
        # only keyframe. ``median_keyframe_interval_s`` therefore does not
        # appear (needs at least two keyframes), and ``max_keyframe_gap_s``
        # equals the tail from frame 0 to the last frame.
        SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)),
        {
            "/wrist_cam/compressed/scanned_frame_count": 15,
            "/wrist_cam/compressed/keyframe_count": 1,
            "/wrist_cam/compressed/first_frame_is_keyframe": 1,
            "/wrist_cam/compressed/max_keyframe_gap_s": pytest.approx(0.93, abs=0.05),
        },
        id="one-camera",
    ),
]


@pytest.mark.parametrize(("spec", "expected_subset"), KEYFRAME_INTERVAL_VALUE_CASES)
def test_keyframe_interval_emits_exactly_the_documented_measurements(
    spec: SyntheticEpisodeSpec,
    expected_subset: dict[str, object],
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(spec)
    run = report.check("keyframe_interval")
    assert run.result is not None
    _assert_measurements_match_pinned(dict(run.result.measurements), expected_subset)


@pytest.mark.parametrize(
    ("measurement_name", "superseded"),
    [("max_keyframe_gap_s", True), ("median_keyframe_interval_s", False)],
)
def test_keyframe_supersession_uses_only_keys_the_camera_would_emit(
    measurement_name: str, superseded: bool, camera_source: Path, tmp_path: Path
) -> None:
    # This one-GOP camera has a maximum gap but no median keyframe interval.
    app = hflow.App(
        "keyframe-overlap",
        data_root=tmp_path / "data",
        default_checks=(hflow.checks.keyframe_interval,),
    )
    key = f"/wrist_cam/compressed/{measurement_name}"

    @app.check(version="1")
    async def pipeline_cadence(episode: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={key: 42.0})

    report = asyncio.run(app.test(camera_source, verbose=False))
    pipeline_result = report.check("pipeline_cadence").result
    assert pipeline_result is not None
    assert pipeline_result.measurements == {key: 42.0}
    default = report.check("keyframe_interval")
    if superseded:
        assert default.status is hflow.CheckStatus.SUPERSEDED
        assert default.result is None
        assert default.duration_s == 0.0
        assert isinstance(default.not_run, hflow.SupersededByPipeline)
        assert default.not_run.superseded_keys == (key,)
    else:
        assert default.result is not None
        assert key not in default.result.measurements
        assert default.result.measurements["/wrist_cam/compressed/keyframe_count"] == 1


def test_content_digest_emits_exactly_the_documented_measurements(
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(SyntheticEpisodeSpec(duration_s=1.0, cameras=()))
    run = report.check("content_digest")
    assert run.result is not None
    measurements = dict(run.result.measurements)
    assert set(measurements) == {"content_digest"}
    digest = str(measurements["content_digest"])
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")


class TestContentDigestIsAPropertyOfTheContent:
    """Integer JSON payloads give portable expected bytes independent of libm."""

    TOPIC = "/joints"
    FIRST_LOG_TIME_NS = 1_000_000
    PAYLOADS = (b'{"v":0}', b'{"v":1}', b'{"v":2}')
    PINNED_DIGEST = "61bd180b08e0c3f00713e60c1d54e3d2f048f4c569ee86d073fa6745b467b05a"

    @classmethod
    def _write(
        cls,
        path: Path,
        *,
        payloads: Sequence[bytes] | None = None,
        chunk_size: int = 1 << 20,
        compress: bool = True,
        metadata: bool = False,
        statistics: bool = True,
    ) -> Path:
        """One episode, with the container knobs the docstring says do not count."""
        from mcap.writer import CompressionType, Writer

        with path.open("wb") as handle:
            writer = Writer(
                handle,
                chunk_size=chunk_size,
                use_statistics=statistics,
                compression=CompressionType.ZSTD if compress else CompressionType.NONE,
            )
            writer.start()
            if metadata:
                writer.add_metadata("recording", {"operator": "someone"})
            schema_id = writer.register_schema(
                name="std_msgs/msg/String", encoding="jsonschema", data=b'{"type": "object"}'
            )
            channel_id = writer.register_channel(
                topic=cls.TOPIC, message_encoding="json", schema_id=schema_id
            )
            for index, payload in enumerate(cls.PAYLOADS if payloads is None else payloads):
                log_time = cls.FIRST_LOG_TIME_NS + index
                writer.add_message(
                    channel_id=channel_id, log_time=log_time, data=payload, publish_time=log_time
                )
            writer.finish()
        return path

    @staticmethod
    def _digest(path: Path) -> str:
        from hflow.episode import Episode

        with Episode(path) as episode:
            result = asyncio.run(hflow.checks.content_digest(episode))
        return str(result.measurements["content_digest"])

    def test_the_emitted_value_is_the_digest_and_not_a_transform_of_it(
        self, tmp_path: Path
    ) -> None:
        episode = self._write(tmp_path / "pinned.mcap")

        assert self._digest(episode) == self.PINNED_DIGEST

    def test_a_changed_message_changes_the_digest(self, tmp_path: Path) -> None:
        original = self._write(tmp_path / "original.mcap")
        edited = self._write(
            tmp_path / "edited.mcap", payloads=(b'{"v":0}', b'{"v":9}', b'{"v":2}')
        )

        assert self._digest(edited) != self._digest(original)

    def test_the_container_layout_does_not_change_the_digest(self, tmp_path: Path) -> None:
        spread = self._write(
            tmp_path / "spread.mcap",
            chunk_size=1024,
            compress=False,
            metadata=False,
            statistics=False,
        )
        packed = self._write(
            tmp_path / "packed.mcap", chunk_size=1 << 20, compress=True, metadata=True
        )
        assert spread.stat().st_size != packed.stat().st_size

        assert self._digest(spread) == self._digest(packed)


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def test_media_digest_emits_exactly_the_documented_measurements(
    default_checks_report_for: DefaultChecksReportFor,
) -> None:
    report = default_checks_report_for(SyntheticEpisodeSpec(duration_s=1.0, cameras=("wrist_cam",)))
    run = report.check("media_digest")
    assert run.result is not None
    _assert_measurements_match_pinned(
        run.result.measurements,
        {
            "/wrist_cam/compressed/media_digest": _is_sha256_hex,
            "/wrist_cam/compressed/media_bytes": (1, 10_000_000),
        },
    )
