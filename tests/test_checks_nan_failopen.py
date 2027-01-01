"""State checks on missing values, irregular clocks and non-finite samples."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest
from mcap.writer import Writer
from mcap_ros2.writer import serialize_dynamic

from hflow import Episode
from hflow.checks import (
    action_integrity,
    idle_fraction,
    joint_discontinuity,
    trajectory_metrics,
    trajectory_segments,
)
from hflow.format import METADATA_RECORD_EPISODE
from hflow.steps import CheckResult
from hflow.testing import (
    _JOINT_STATE_SCHEMA_TEXT,
    JOINT_STATE_SCHEMA_NAME,
)

TOPIC = "/joint_states"
NS_PER_S = 1_000_000_000


def _joint_states_episode(
    path: Path,
    stamps_ns: list[int],
    positions: list[float],
    *,
    omit_positions: bool = False,
) -> Episode:
    encode_joint_state = serialize_dynamic(JOINT_STATE_SCHEMA_NAME, _JOINT_STATE_SCHEMA_TEXT)[
        JOINT_STATE_SCHEMA_NAME
    ]
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start(profile="ros2", library="test-546")
        schema_id = writer.register_schema(
            name=JOINT_STATE_SCHEMA_NAME,
            encoding="ros2msg",
            data=_JOINT_STATE_SCHEMA_TEXT.encode("utf-8"),
        )
        channel_id = writer.register_channel(
            topic=TOPIC, message_encoding="cdr", schema_id=schema_id
        )
        writer.add_metadata(
            METADATA_RECORD_EPISODE, {"task": "nan-failopen", "embodiment": "probe"}
        )
        for sequence, (stamp_ns, position) in enumerate(zip(stamps_ns, positions, strict=True)):
            # A message naming a joint without a position is malformed on purpose,
            # so it is built with the schema-driven encoder, which does not check it.
            payload = encode_joint_state(
                {
                    "header": {
                        "stamp": {"sec": stamp_ns // NS_PER_S, "nanosec": stamp_ns % NS_PER_S},
                        "frame_id": "probe",
                    },
                    "name": ["j0"],
                    "position": [] if omit_positions else [position],
                    "velocity": [],
                    "effort": [],
                }
            )
            writer.add_message(
                channel_id=channel_id,
                log_time=stamp_ns,
                publish_time=stamp_ns,
                data=payload,
                sequence=sequence,
            )
        writer.finish()
    return Episode(path)


def _assert_all_measurements_finite(*results: CheckResult) -> None:
    for result in results:
        for key, value in result.measurements.items():
            if isinstance(value, float):
                assert math.isfinite(value), f"{key} left the check non-finite"


@pytest.mark.parametrize("nonfinite", [float("inf"), float("-inf")])
def test_action_integrity_breaks_frozen_runs_at_repeated_infinities(
    tmp_path: Path, nonfinite: float
) -> None:
    stamps = [index * NS_PER_S for index in range(7)]
    positions = [1.0, 1.0, nonfinite, nonfinite, 2.0, 2.0, 2.0]
    with _joint_states_episode(tmp_path / "infinite.mcap", stamps, positions) as episode:
        result = asyncio.run(action_integrity(episode))

    assert result.measurements[f"{TOPIC}/inf_count"] == 2
    assert result.measurements[f"{TOPIC}/frozen_run_count"] == 2
    assert result.measurements[f"{TOPIC}/frozen_longest_run_fraction"] == pytest.approx(2 / 6)
    assert result.measurements[f"{TOPIC}/frozen_step_pct"] == pytest.approx(50.0)
    assert [
        (interval.start_ns, interval.end_ns, interval.label) for interval in result.intervals
    ] == [
        (0, NS_PER_S, f"frozen:{TOPIC}"),
        (4 * NS_PER_S, 6 * NS_PER_S, f"frozen:{TOPIC}"),
    ]


def test_duplicate_stamp_stream_refuses_instead_of_reporting_zero_violations(
    tmp_path: Path,
) -> None:
    """Stream A (all duplicate stamps, big position hops) must abstain;
    Stream B (same positions, advancing stamps) reports 100.0. Old code:
    A reported 0.0 -- a gate-wide fail-open."""
    stamps = [0, 0, 0, 0, 0]
    positions = [0.0, 5.0, 10.0, 15.0, 20.0]
    with (
        _joint_states_episode(tmp_path / "a.mcap", stamps, positions) as stream_a,
        _joint_states_episode(
            tmp_path / "b.mcap",
            [i * NS_PER_S for i in range(5)],
            positions,
        ) as stream_b,
    ):
        refused = asyncio.run(joint_discontinuity(stream_a, velocity_limit=3.0))
        measured = asyncio.run(joint_discontinuity(stream_b, velocity_limit=3.0))
        _assert_all_measurements_finite(refused, measured)
        assert f"{TOPIC}/violation_pct" not in refused.measurements
        assert refused.measurements[f"{TOPIC}/velocity_measurable_step_count"] == 0
        assert refused.measurements[f"{TOPIC}/velocity_sample_count"] == 5
        assert refused.measurements[f"{TOPIC}/nonpositive_dt_count"] == 4
        assert measured.measurements[f"{TOPIC}/violation_pct"] == pytest.approx(100.0)
        assert measured.measurements[f"{TOPIC}/nonpositive_dt_count"] == 0


def test_all_nan_channel_withholds_every_percentage(tmp_path: Path) -> None:
    """An all-NaN position channel is not a 0%-violation, 0%-idle stream;
    both checks must report counts and abstain (#546's dead-channel case).
    Note idle_nonpositive_dt_count == 0: the timestamps advanced, only the
    positions were unmeasurable."""
    stamps = [i * NS_PER_S for i in range(4)]
    with _joint_states_episode(tmp_path / "nan.mcap", stamps, [float("nan")] * 4) as episode:
        velocity = asyncio.run(joint_discontinuity(episode, velocity_limit=3.0))
        idle = asyncio.run(idle_fraction(episode, velocity_epsilon=0.05))
        _assert_all_measurements_finite(velocity, idle)
        for key in ("violation_pct", "violation_count", "max_abs_velocity"):
            assert f"{TOPIC}/{key}" not in velocity.measurements
        assert velocity.measurements[f"{TOPIC}/velocity_measurable_step_count"] == 0
        assert f"{TOPIC}/idle_fraction" not in idle.measurements
        assert idle.measurements[f"{TOPIC}/idle_sample_count"] == 4
        assert idle.measurements[f"{TOPIC}/idle_measurable_step_count"] == 0
        assert idle.measurements[f"{TOPIC}/idle_nonpositive_dt_count"] == 0


def test_unmeasurable_steps_do_not_dilate_percentage_denominators(
    tmp_path: Path,
) -> None:
    """1 violation and 2 hidden violations among 3 measurable steps must be
    33.3%, not 20% (a revert of the mask in the denominator flips this red).
    The idle case needs no NaN at all to dilute: a step with positive dt but
    NaN positions left the old denominator, under-reporting idle."""
    with (
        _joint_states_episode(
            tmp_path / "mixed_v.mcap",
            [0, 0, NS_PER_S, 2 * NS_PER_S, 2 * NS_PER_S, 3 * NS_PER_S],
            [0.0, 5.0, 10.0, 10.0, 15.0, 15.0],
        ) as velocity_episode,
        _joint_states_episode(
            tmp_path / "mixed_i.mcap",
            [0, NS_PER_S, 2 * NS_PER_S],
            [5.0, 5.0, float("nan")],
        ) as idle_episode,
    ):
        velocity = asyncio.run(joint_discontinuity(velocity_episode, velocity_limit=3.0))
        assert velocity.measurements[f"{TOPIC}/violation_pct"] == pytest.approx(100.0 / 3.0)
        assert velocity.measurements[f"{TOPIC}/velocity_measurable_step_count"] == 3
        assert velocity.measurements[f"{TOPIC}/nonpositive_dt_count"] == 2
        idle = asyncio.run(idle_fraction(idle_episode, velocity_epsilon=0.05))
        assert idle.measurements[f"{TOPIC}/idle_fraction"] == pytest.approx(1.0)
        assert idle.measurements[f"{TOPIC}/idle_measurable_step_count"] == 1
        _assert_all_measurements_finite(velocity, idle)


def test_every_percentage_names_the_time_it_could_not_measure(
    tmp_path: Path,
) -> None:
    """#546's visibility rule: wherever this profile feeds a percentage, the
    unmeasurable-step counts ride along on the same row."""
    with _joint_states_episode(
        tmp_path / "mixed.mcap",
        [0, 0, NS_PER_S],
        [0.0, 5.0, 5.0],
    ) as episode:
        velocity = asyncio.run(joint_discontinuity(episode, velocity_limit=3.0))
        idle = asyncio.run(idle_fraction(episode, velocity_epsilon=0.05))
        assert velocity.measurements[f"{TOPIC}/nonpositive_dt_count"] == 1
        assert f"{TOPIC}/violation_pct" in velocity.measurements
        assert idle.measurements[f"{TOPIC}/idle_nonpositive_dt_count"] == 1
        assert f"{TOPIC}/idle_fraction" in idle.measurements
        _assert_all_measurements_finite(velocity, idle)


@pytest.mark.parametrize(
    ("check", "sample_count_key"),
    [
        (action_integrity, "integrity_sample_count"),
        (joint_discontinuity, "velocity_sample_count"),
        (idle_fraction, "idle_sample_count"),
        (trajectory_metrics, "trajectory_sample_count"),
        (trajectory_segments, "segment_sample_count"),
    ],
)
def test_empty_position_vectors_withhold_motion_measurements(
    tmp_path: Path,
    check: Callable[..., Coroutine[Any, Any, CheckResult]],
    sample_count_key: str,
) -> None:
    with _joint_states_episode(
        tmp_path / "empty-positions.mcap",
        [i * NS_PER_S for i in range(4)],
        [0.0] * 4,
        omit_positions=True,
    ) as episode:
        result = asyncio.run(check(episode, field="position"))

    assert result.measurements == {f"{TOPIC}/{sample_count_key}": 4}
    assert result.intervals == []


def test_backward_clock_keeps_both_frozen_runs(tmp_path: Path) -> None:
    with _joint_states_episode(tmp_path / "frozen.mcap", [0, 1, 2, 3], [1, 1, 2, 2]) as episode:
        episode.channel(TOPIC).timestamps[:] = [2, 1, 3, 4]
        result = asyncio.run(action_integrity(episode))
    assert result.measurements[f"{TOPIC}/frozen_run_count"] == 2
    assert [(span.start_ns, span.end_ns, span.label) for span in result.intervals] == [
        (1, 2, f"frozen:{TOPIC}"),
        (3, 4, f"frozen:{TOPIC}"),
    ]


@pytest.mark.parametrize(
    ("times_s", "expected_threshold"),
    [
        ([0, 1, 2, 3, 4], 4.965204437),
        ([0, 10, 11, 12, 13], 1.0),
    ],
)
def test_trajectory_change_threshold_weights_curvature_by_duration(
    tmp_path: Path, times_s: list[int], expected_threshold: float
) -> None:
    # Changes in velocity are 1, 2 and 100. A longer first step puts the median at 1.
    with _joint_states_episode(
        tmp_path / "turn.mcap", [time * NS_PER_S for time in times_s], [0, 0, 1, 4, 107]
    ) as episode:
        result = asyncio.run(trajectory_segments(episode))
    assert result.measurements[f"{TOPIC}/trajectory_change_threshold"] == pytest.approx(
        expected_threshold
    )


def test_trajectories_ignore_steps_behind_the_last_accepted_time(tmp_path: Path) -> None:
    with _joint_states_episode(
        tmp_path / "backward.mcap", list(range(6)), [1, 2, 4, 30, 40, 5]
    ) as episode:
        episode.channel(TOPIC).timestamps[:] = [time * NS_PER_S for time in (1, 2, 4, 3, 4, 5)]
        segments = asyncio.run(trajectory_segments(episode))
        metrics = asyncio.run(trajectory_metrics(episode))
    assert segments.measurements[f"{TOPIC}/segment_sample_count"] == 4
    assert metrics.measurements[f"{TOPIC}/trajectory_sample_count"] == 4
    assert metrics.measurements[f"{TOPIC}/trajectory_span_s"] == 4.0
    assert metrics.measurements[f"{TOPIC}/peak_velocity"] == 1.0
    assert metrics.measurements[f"{TOPIC}/mean_velocity"] == 1.0


def test_trajectories_report_only_raw_counts_if_clock_never_recovers(tmp_path: Path) -> None:
    with _joint_states_episode(
        tmp_path / "retrograde.mcap", list(range(6)), [1, 2, 5, 1, 7, 3]
    ) as episode:
        episode.channel(TOPIC).timestamps[:] = [10, 1, 2, 3, 4, 5]
        segments = asyncio.run(trajectory_segments(episode))
        metrics = asyncio.run(trajectory_metrics(episode))
    assert segments.measurements == {f"{TOPIC}/segment_sample_count": 6}
    assert metrics.measurements == {f"{TOPIC}/trajectory_sample_count": 6}


def test_trajectory_metrics_weights_by_window_overlap(tmp_path: Path) -> None:
    # The last half-second covers 0.2, 0.2 and 0.1 seconds at speeds 1, 10 and 100.
    with _joint_states_episode(
        tmp_path / "overlap.mcap",
        [0, 1_700_000_000, 1_900_000_000, 2_000_000_000],
        [0, 1.7, 3.7, 13.7],
    ) as episode:
        result = asyncio.run(trajectory_metrics(episode, final_pose_window_s=0.5))
    assert result.measurements[f"{TOPIC}/final_pose_speed"] == pytest.approx(24.4)


def test_trajectory_metrics_omits_speed_for_unmeasurable_final_window(tmp_path: Path) -> None:
    with _joint_states_episode(
        tmp_path / "invalid-final.mcap", [0, 1_400_000_000, 2_000_000_000], [0, 1.4, float("nan")]
    ) as episode:
        result = asyncio.run(trajectory_metrics(episode, final_pose_window_s=0.5))
    assert result.measurements[f"{TOPIC}/mean_velocity"] == pytest.approx(1)
    assert f"{TOPIC}/final_pose_speed" not in result.measurements
    assert f"{TOPIC}/final_pose_unsettled_ratio" not in result.measurements
