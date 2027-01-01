"""Opt-in gates: shipped recommended thresholds that never fire uninvited."""

import asyncio
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest

import hflow
from hflow.checks import (
    RECOMMENDED_CAMERA_INTEGRITY,
    idle_fraction,
    joint_discontinuity,
    trajectory_metrics,
    trajectory_segments,
)
from hflow.steps import evaluate_gate
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode


@pytest.fixture(scope="module")
def state_only_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Read by every test here and written by none, so it is synthesized once."""
    return synthesize_episode(
        tmp_path_factory.mktemp("gates-source") / "episode.mcap",
        SyntheticEpisodeSpec(duration_s=2.0, cameras=(), joint_jump_at_s=1.0),
    )


def _gate(*thresholds: hflow.Threshold) -> hflow.Gate:
    return hflow.Gate(accept_when=thresholds)


def test_a_gate_fires_only_when_the_pipeline_opts_in(
    tmp_path: Path, state_only_episode: Path
) -> None:
    """The requirement: HFlow ships the number, the pipeline decides it gates.

    Same check, same evidence, both directions -- without a gate the episode is
    evidence only; with one it quarantines.
    """
    episode_path = state_only_episode

    ungated = hflow.App("ungated", data_root=tmp_path / "ungated", default_checks=())

    @ungated.check(version="1", critical=True)
    async def blackout(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"black_frame_pct": 99.0})

    ungated_report = asyncio.run(ungated.test(episode_path, verbose=False))
    assert ungated_report.checks[0].result is not None
    assert ungated_report.checks[0].result.verdict is None
    assert ungated_report.checks[0].status is hflow.CheckStatus.MEASURED
    assert not ungated_report.quarantined

    gated = hflow.App("gated", data_root=tmp_path / "gated", default_checks=())

    @gated.check(version="1", critical=True, gate=RECOMMENDED_CAMERA_INTEGRITY)
    async def blackout_gated(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"black_frame_pct": 99.0})

    gated_report = asyncio.run(gated.test(episode_path, verbose=False))
    assert gated_report.checks[0].status is hflow.CheckStatus.FAILED
    assert gated_report.quarantine_tags == ["quarantined:blackout_gated"]


def test_a_shipped_gate_accepts_healthy_evidence(tmp_path: Path, state_only_episode: Path) -> None:
    app = hflow.App("healthy", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1", critical=True, gate=RECOMMENDED_CAMERA_INTEGRITY)
    async def camera(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"black_frame_pct": 0.0, "freeze_total_s": 0.0})

    report = asyncio.run(app.test(state_only_episode, verbose=False))
    assert report.checks[0].status is hflow.CheckStatus.PASSED
    assert not report.quarantined


def test_no_shipped_gate_thresholds_a_motion_smoothness_key(state_only_episode: Path) -> None:
    """Smoothness metrics ship as flags only, never a default reject rule.

    Voxel51's audit found them scoring an early-gripper-release defect better
    than clean demos, so a shipped threshold on one would reject the wrong
    episodes with our name on it. This walks the keys the smoothness checks
    actually emit rather than trusting the constant to look innocent.
    """
    source = state_only_episode
    with hflow.Episode(source) as episode:
        smoothness_keys: set[str] = set()
        for smoothness_check in (
            joint_discontinuity,
            idle_fraction,
            trajectory_metrics,
            trajectory_segments,
        ):
            smoothness_keys |= set(asyncio.run(smoothness_check(episode)).measurements)
    assert smoothness_keys, "fixture produced no smoothness measurements to check against"

    shipped_gates = [
        value for value in vars(hflow.checks).values() if isinstance(value, hflow.Gate)
    ]
    assert shipped_gates, "no shipped Gate constants found to audit"
    for gate in shipped_gates:
        for key in smoothness_keys:
            decision = evaluate_gate(gate, {key: 0.0})
            assert isinstance(decision, hflow.GateAbstained), (
                f"a shipped gate thresholds the motion-smoothness key {key!r}"
            )


def test_a_clause_matching_no_key_abstains_instead_of_passing(
    tmp_path: Path, state_only_episode: Path
) -> None:
    """A typo'd threshold must not report a pass over evidence nobody read."""
    decision = evaluate_gate(
        _gate(hflow.Threshold("*/absent_key", hflow.Comparison.AT_MOST, 1.0)),
        {"/cam/black_frame_pct": 0.0},
    )
    assert decision == hflow.GateAbstained(unevaluated_patterns=("*/absent_key",))

    app = hflow.App("abstain", data_root=tmp_path / "data", default_checks=())

    @app.check(
        version="1",
        critical=True,
        gate=_gate(hflow.Threshold("*/nope", hflow.Comparison.AT_MOST, 1.0)),
    )
    async def measures(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"present": 5.0})

    report = asyncio.run(app.test(state_only_episode, verbose=False))
    run_result = report.checks[0].result
    assert run_result is not None
    assert run_result.verdict is None
    assert report.checks[0].status is hflow.CheckStatus.MEASURED
    assert not report.quarantined
    assert "gate-unevaluated:*/nope" in run_result.tags


def test_a_failing_threshold_rejects_even_while_another_is_unreadable() -> None:
    """A conjunction is settled by one false conjunct, so a blatant defect must
    not slip through because an unrelated threshold had no key to read.
    """
    decision = evaluate_gate(
        RECOMMENDED_CAMERA_INTEGRITY,
        {"black_frame_pct": 99.0},  # no freeze_total_s for the second clause
    )
    assert decision == hflow.GateDecided(verdict=False)


def test_non_numeric_and_nan_measurements_abstain_but_infinity_compares() -> None:
    threshold = hflow.Threshold("value", hflow.Comparison.AT_MOST, 50.0)
    for unusable in ("text", True, math.nan):
        decision = evaluate_gate(_gate(threshold), {"value": unusable})
        assert isinstance(decision, hflow.GateAbstained), f"{unusable!r} should not be compared"
    assert evaluate_gate(_gate(threshold), {"value": math.inf}) == hflow.GateDecided(verdict=False)


def test_numpy_scalar_measurements_compare_like_python_numbers(
    tmp_path: Path, state_only_episode: Path
) -> None:
    """The catalog stores a NumPy scalar as its Python value, so the gate must
    read it as one too, or a count from ``np.count_nonzero`` never quarantines.
    """
    threshold = hflow.Threshold("value", hflow.Comparison.AT_MOST, 50.0)
    # cast: deliberately passing NumPy scalars past the declared
    # MeasurementValue type, exactly what real check code does.
    for numpy_value in (np.int64(99), np.float32(99.0), np.longdouble(99)):
        decision = evaluate_gate(_gate(threshold), cast(dict, {"value": numpy_value}))
        assert decision == hflow.GateDecided(verdict=False), f"{numpy_value!r} was not compared"
    for not_a_number in (np.bool_(True), np.datetime64(99, "ns"), np.timedelta64(99, "ns")):
        decision = evaluate_gate(_gate(threshold), cast(dict, {"value": not_a_number}))
        assert isinstance(decision, hflow.GateAbstained), f"{not_a_number!r} was compared"

    app = hflow.App("numpy-gate", data_root=tmp_path / "data", default_checks=())

    count_limit = hflow.Threshold("value", hflow.Comparison.AT_MOST, 2**53)

    @app.check(version="1", critical=True, gate=_gate(count_limit))
    async def counts_frames(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements=cast(dict, {"value": np.int64(2**53 + 1)}))

    report = asyncio.run(app.test(state_only_episode, verbose=False))
    assert report.checks[0].status is hflow.CheckStatus.FAILED
    assert report.quarantine_tags == ["quarantined:counts_frames"]


@pytest.mark.skipif(
    np.finfo(np.longdouble).eps == np.finfo(np.float64).eps,
    reason="long double has no extra precision on this platform",
)
def test_extended_precision_measurement_over_the_limit_is_rejected() -> None:
    """``float()`` would round this back to exactly 1.0 and accept it."""
    over_the_limit = np.longdouble(1) + np.finfo(np.longdouble).eps
    assert float(over_the_limit) == 1.0
    threshold = hflow.Threshold("value", hflow.Comparison.AT_MOST, 1.0)
    decision = evaluate_gate(_gate(threshold), cast(dict, {"value": over_the_limit}))
    assert decision == hflow.GateDecided(verdict=False)
    at_the_limit = evaluate_gate(_gate(threshold), cast(dict, {"value": np.longdouble(1)}))
    assert at_the_limit == hflow.GateDecided(verdict=True)


def test_every_key_and_any_key_aggregate_over_topic_prefixed_keys() -> None:
    measurements: dict[str, hflow.MeasurementValue] = {
        "/left/black_frame_pct": 0.0,
        "/right/black_frame_pct": 99.0,
    }
    every = hflow.Threshold("*/black_frame_pct", hflow.Comparison.AT_MOST, 50.0)
    any_key = hflow.Threshold(
        "*/black_frame_pct", hflow.Comparison.AT_MOST, 50.0, hflow.Aggregation.ANY_KEY
    )
    assert evaluate_gate(_gate(every), measurements) == hflow.GateDecided(verdict=False)
    assert evaluate_gate(_gate(any_key), measurements) == hflow.GateDecided(verdict=True)


@pytest.mark.parametrize(
    "limit", [50.0, 0, 2**53, 2**1024], ids=["float", "zero", "rounding", "overflow"]
)
def test_comparisons_are_exact_and_inclusive_at_the_threshold(limit: int | float) -> None:
    at_most = _gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, limit))
    at_least = _gate(hflow.Threshold("v", hflow.Comparison.AT_LEAST, limit))
    assert evaluate_gate(at_most, {"v": limit}) == hflow.GateDecided(verdict=True)
    assert evaluate_gate(at_least, {"v": limit}) == hflow.GateDecided(verdict=True)
    assert evaluate_gate(at_most, {"v": limit + 1}) == hflow.GateDecided(verdict=False)
    assert evaluate_gate(at_least, {"v": limit - 1}) == hflow.GateDecided(verdict=False)


def test_a_gate_can_only_tighten_a_checks_own_verdict(
    tmp_path: Path, state_only_episode: Path
) -> None:
    """A gate is an additional accept condition, so it never resurrects an
    episode the check itself rejected.
    """
    app = hflow.App("compose", data_root=tmp_path / "data", default_checks=())
    permissive = _gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, 100.0))

    @app.check(version="1", critical=True, gate=permissive)
    async def rejects_itself(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"v": 1.0}, verdict=False)

    report = asyncio.run(app.test(state_only_episode, verbose=False))
    assert report.checks[0].status is hflow.CheckStatus.FAILED
    assert report.quarantine_tags == ["quarantined:rejects_itself"]


def test_a_gate_on_a_noncritical_check_tags_and_the_run_proceeds(
    tmp_path: Path, state_only_episode: Path
) -> None:
    app = hflow.App("flags-only", data_root=tmp_path / "data", default_checks=())

    @app.check(version="1", gate=_gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, 1.0)))
    async def flags(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"v": 99.0})

    @app.check(version="1")
    async def runs_after(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"ran": 1})

    report = asyncio.run(app.test(state_only_episode, verbose=False))
    flags_result = report.checks[0].result
    assert flags_result is not None
    assert "failed:flags" in flags_result.tags
    assert not report.quarantined
    assert report.checks[1].status is hflow.CheckStatus.MEASURED


def test_a_gate_uses_the_version_the_pipeline_author_declares() -> None:
    async def probe(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult()

    strict = hflow.App("strict", default_checks=())
    strict.check(
        version="quality-v2",
        gate=_gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, 30.0)),
    )(probe)
    retuned_without_a_bump = hflow.App("retuned", default_checks=())
    retuned_without_a_bump.check(
        version="quality-v2",
        gate=_gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, 50.0)),
    )(probe)
    bumped = hflow.App("bumped", default_checks=())
    bumped.check(
        version="quality-v3",
        gate=_gate(hflow.Threshold("v", hflow.Comparison.AT_MOST, 50.0)),
    )(probe)

    assert strict.checks[0].version == retuned_without_a_bump.checks[0].version
    assert bumped.checks[0].version != strict.checks[0].version


def test_a_non_gate_argument_is_refused_at_registration() -> None:
    app = hflow.App("bad-gate", data_root=Path("/tmp"), default_checks=())

    with pytest.raises(ValueError, match=re.escape("expected an hflow.Gate")):

        @app.check(version="1", gate=cast(hflow.Gate, "black_frame_pct < 50"))
        async def wrong(ep: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult()

    assert app.checks == []


@pytest.mark.parametrize(
    ("construct", "refusal_pattern"),
    [
        pytest.param(lambda: hflow.Gate(accept_when=()), "holds no thresholds", id="empty-gate"),
        pytest.param(
            lambda: hflow.Threshold("v", cast(hflow.Comparison, "below"), 1),
            "Comparison",
            id="unknown-comparison",
        ),
        pytest.param(
            lambda: hflow.Threshold(
                "v", hflow.Comparison.AT_MOST, 1, across=cast(hflow.Aggregation, "any")
            ),
            "Aggregation",
            id="unknown-aggregation",
        ),
        pytest.param(
            lambda: hflow.Threshold("v", hflow.Comparison.AT_MOST, math.nan),
            "not NaN",
            id="nan-threshold",
        ),
    ],
)
def test_a_gate_that_can_never_decide_is_refused_at_construction(
    construct: Callable[[], object], refusal_pattern: str
) -> None:
    with pytest.raises(ValueError, match=refusal_pattern):
        construct()


@pytest.mark.parametrize(
    ("comparison", "value", "outcome"),
    [
        (hflow.Comparison.AT_MOST, math.inf, "accept every finite measurement"),
        (hflow.Comparison.AT_LEAST, -math.inf, "accept every finite measurement"),
        (hflow.Comparison.AT_LEAST, math.inf, "reject every finite measurement"),
        (hflow.Comparison.AT_MOST, -math.inf, "reject every finite measurement"),
    ],
)
def test_an_infinite_threshold_is_refused_at_construction(
    comparison: hflow.Comparison, value: float, outcome: str
) -> None:
    with pytest.raises(ValueError, match=rf"threshold value.*{outcome}"):
        hflow.Threshold("v", comparison, value)


def test_a_boolean_threshold_is_refused() -> None:
    with pytest.raises(ValueError, match=r"threshold value.*not bool"):
        hflow.Threshold("v", hflow.Comparison.AT_MOST, True)


def test_changing_gate_policy_does_not_change_cached_evidence(
    tmp_path: Path, state_only_episode: Path
) -> None:
    """A cached measurement may be reused while the caller retunes policy."""
    cached = hflow.CheckResult(measurements={"quality_score": 20.0}, tags=["evidence"])

    async def measure(ep: hflow.Episode) -> hflow.CheckResult:
        return cached

    strict = hflow.App("strict", data_root=tmp_path / "strict", default_checks=())
    strict.check(
        version="1",
        critical=True,
        gate=_gate(hflow.Threshold("quality_score", hflow.Comparison.AT_MOST, 10.0)),
    )(measure)
    lenient = hflow.App("lenient", data_root=tmp_path / "lenient", default_checks=())
    lenient.check(
        version="1",
        critical=True,
        gate=_gate(hflow.Threshold("quality_score", hflow.Comparison.AT_MOST, 30.0)),
    )(measure)

    rejected = asyncio.run(strict.test(state_only_episode, verbose=False))
    accepted = asyncio.run(lenient.test(state_only_episode, verbose=False))

    assert accepted.checks[0].status is hflow.CheckStatus.PASSED
    assert not accepted.quarantined
    assert rejected.checks[0].status is hflow.CheckStatus.FAILED
    assert rejected.quarantine_tags == ["quarantined:measure"]
    assert cached.verdict is None
    assert cached.tags == ["evidence"]


def test_gate_tags_are_local_to_the_invocation(tmp_path: Path, state_only_episode: Path) -> None:
    """An unevaluated gate must not contaminate a later evidence-only report."""
    cached = hflow.CheckResult(measurements={"quality_score": 20.0}, tags=["evidence"])

    async def measure(ep: hflow.Episode) -> hflow.CheckResult:
        return cached

    gated = hflow.App("gated", data_root=tmp_path / "gated-cache", default_checks=())
    gated.check(
        version="1",
        gate=_gate(hflow.Threshold("missing", hflow.Comparison.AT_MOST, 10.0)),
    )(measure)
    ungated = hflow.App("ungated", data_root=tmp_path / "ungated-cache", default_checks=())
    ungated.check(version="1")(measure)

    gated_report = asyncio.run(gated.test(state_only_episode, verbose=False))
    ungated_report = asyncio.run(ungated.test(state_only_episode, verbose=False))

    assert gated_report.checks[0].result is not None
    assert gated_report.checks[0].result.tags == ["evidence", "gate-unevaluated:missing"]
    assert ungated_report.checks[0].result is not None
    assert ungated_report.checks[0].result.tags == ["evidence"]
    assert cached.tags == ["evidence"]
