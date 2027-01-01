"""Async checks return evidence and an optional verdict.

A failed critical check quarantines the episode and skips downstream work.
"""

import math
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, NewType

if TYPE_CHECKING:
    from hflow.episode import Episode
    from hflow.resample import DerivedSeries

# Omit unmeasured keys so they cannot be confused with stored nulls.
MeasurementValue = float | int | str | bool

StepVersion = NewType("StepVersion", str)
StepVersion.__module__ = __name__


def parse_step_version(version: str) -> StepVersion:
    """Parse the explicit version shared by every registration surface."""
    if not isinstance(version, str):
        raise TypeError(f"step version must be a string, got {type(version).__name__}")
    if not version:
        raise ValueError("step version must not be empty")
    if version != version.strip():
        raise ValueError("step version must not have leading or trailing whitespace")
    return StepVersion(version)


class Stage(StrEnum):
    """Execution order shared by direct runs and generated DAGs."""

    SYNC = "sync"
    META = "meta"
    LABELS = "labels"
    MEDIA = "media"


class IngestMode(StrEnum):
    """Scheduling modes accepted by the trigger configuration."""

    BATCH = "batch"
    ONLINE = "online"


RUN_PROFILES: dict[str, frozenset[Stage]] = {
    "full": frozenset(Stage),
    "metadata_backfill": frozenset({Stage.META}),
    "relabel": frozenset({Stage.LABELS}),
}


def stages_for_profile(name: str) -> frozenset[Stage]:
    """Resolve a run-profile name to its enabled stage set, loudly."""
    try:
        return RUN_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown run profile {name!r}; valid profiles: {sorted(RUN_PROFILES)}"
        ) from None


class CheckStatus(StrEnum):
    """Stored outcome of a single step invocation."""

    PASSED = "passed"  # verdict True
    FAILED = "failed"  # verdict False (quarantines the episode when critical)
    MEASURED = "measured"  # ran and recorded evidence; no verdict offered
    SKIPPED = "skipped"  # not run because the episode was quarantined upstream
    SUPERSEDED = "superseded"  # an auto-registered default the pipeline measures itself
    ERROR = "error"  # crashed: infrastructure, not data


# A negative verdict still provides evidence. A crash does not.
RAN_STATUSES: tuple[CheckStatus, ...] = (
    CheckStatus.PASSED,
    CheckStatus.FAILED,
    CheckStatus.MEASURED,
)

# Superseded defaults would stand down again. Quarantine skips become
# outstanding when a revised gate lets the episode through.
SETTLED_STATUSES: tuple[CheckStatus, ...] = (*RAN_STATUSES, CheckStatus.SUPERSEDED)


@dataclass(frozen=True)
class Interval:
    """A labeled time span inside an episode, in nanoseconds of log time."""

    start_ns: int
    end_ns: int
    label: str = ""


@dataclass(frozen=True)
class Observation:
    """One structured observation aligned to an episode timestamp.

    ``observation_id`` is stable within the producing check (for example a
    frame index or annotation id). ``values`` carries scalar fields such as a
    reference, prediction, validity flag, latency, or raw response. The
    catalog stores one long-format row per value, keeping repeated evidence
    queryable without turning every sample into an episode-level column.
    Observations are for sparse check outputs; use a derived channel for dense
    numeric telemetry that belongs in the episode itself.
    """

    observation_id: str
    timestamp_ns: int
    values: dict[str, MeasurementValue]


@dataclass
class CheckResult:
    """What a check returns. Everything here lands in the episode's catalog row.

    :param measurements: Named numeric/string facts (catalog columns).
    :param observations: Repeated structured evidence aligned to episode
        timestamps (for example per-frame predictions and references).
    :param intervals: Labeled time spans (e.g. detected freezes).
    :param tags: Free-form labels routed to the catalog.
    :param verdict: Optional user-owned pass/fail. ``None`` means the check
        offers evidence only. A False verdict on a ``critical`` check
        quarantines the episode.
    """

    measurements: dict[str, MeasurementValue] = field(default_factory=dict)
    observations: list[Observation] = field(default_factory=list)
    intervals: list[Interval] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    verdict: bool | None = None


CheckFunction = Callable[["Episode"], Awaitable[CheckResult]]


class Comparison(StrEnum):
    """How a threshold compares a measurement to its value. Both inclusive."""

    AT_MOST = "at_most"  # accept while measurement <= value
    AT_LEAST = "at_least"  # accept while measurement >= value


class Aggregation(StrEnum):
    """How a threshold folds the several keys one pattern matches.

    Measurement keys carry run-time topic names, so one pattern routinely
    matches once per camera. ``EVERY_KEY`` reads "no camera may be blacked
    out"; ``ANY_KEY`` reads "at least one camera is usable".
    """

    EVERY_KEY = "every_key"
    ANY_KEY = "any_key"


@dataclass(frozen=True)
class Threshold:
    """One accept condition over the measurement keys a glob matches.

    ``key_pattern`` is an :func:`fnmatch.fnmatchcase` glob over measurement
    keys. ``*`` crosses ``/``, so ``*/black_frame_pct`` matches
    ``/wrist_cam/compressed/black_frame_pct`` but NOT a bare
    ``black_frame_pct``; write ``*black_frame_pct`` to cover both.
    """

    key_pattern: str
    comparison: Comparison
    value: int | float
    across: Aggregation = Aggregation.EVERY_KEY

    def __post_init__(self) -> None:
        object.__setattr__(self, "comparison", Comparison(self.comparison))
        object.__setattr__(self, "across", Aggregation(self.across))
        if not self.key_pattern:
            raise ValueError(
                "threshold key_pattern must not be empty; it is a glob over "
                "measurement keys, e.g. '*/black_frame_pct'"
            )
        if isinstance(self.value, bool):
            raise ValueError(f"threshold value for {self.key_pattern!r} must be a number, not bool")
        value_is_integer = isinstance(self.value, int)
        if not value_is_integer and math.isnan(self.value):
            raise ValueError(
                f"threshold value for {self.key_pattern!r} must be a number, not NaN: "
                "every comparison against NaN is False, so this gate would reject "
                "every episode it evaluated"
            )
        if not value_is_integer and math.isinf(self.value):
            accepts_every_finite_measurement = (
                self.comparison is Comparison.AT_MOST and self.value > 0
            ) or (self.comparison is Comparison.AT_LEAST and self.value < 0)
            outcome = (
                "accept every finite measurement"
                if accepts_every_finite_measurement
                else "reject every finite measurement"
            )
            raise ValueError(
                f"threshold value for {self.key_pattern!r} must be finite, not "
                f"{self.value}: this comparison would {outcome}"
            )

    def holds(self, measurement: int | float) -> bool:
        match self.comparison:
            case Comparison.AT_MOST:
                return measurement <= self.value
            case Comparison.AT_LEAST:
                return measurement >= self.value


@dataclass(frozen=True)
class Gate:
    """A verdict policy a pipeline attaches to one check: ``@app.check(version="1", gate=...)``.

    Every threshold must hold for the episode to be accepted. HFlow ships
    recommended gates as values (see ``hflow.checks``) and nothing gates until
    a pipeline passes one in -- so a threshold can have a documented default
    without a corpus ever being quarantined by a number its owner never chose.

    The runner evaluates a gate over the evidence the check returned, never
    inside the check: a threshold applied inside would raise on a key that
    episode never produced, and the runner would record that as an
    infrastructure error, discarding every measurement already computed.

    A gate reads only the measurements of the check it is attached to. Policy
    spanning checks is a curation query (docs/ARCHITECTURE.md layer 3): a
    cross-check gate would depend on registration order and its version would
    lie about what it depends on.
    """

    accept_when: tuple[Threshold, ...]

    def __post_init__(self) -> None:
        if not self.accept_when:
            raise ValueError(
                "Gate(accept_when=()) holds no thresholds, so it would accept every "
                "episode without reading a measurement -- a verdict claiming a check "
                "passed when nothing was checked. Pass at least one threshold, e.g.\n\n"
                "    hflow.Gate(accept_when=(\n"
                '        hflow.Threshold("*/black_frame_pct", hflow.Comparison.AT_MOST, 50.0),\n'
                "    ))\n"
            )


@dataclass(frozen=True)
class GateDecided:
    """The gate owns this verdict."""

    verdict: bool


@dataclass(frozen=True)
class GateAbstained:
    """The gate cannot claim a pass, so it offers no verdict.

    The named patterns matched no measurement key at all (a key this episode
    never produced, or a typo), or matched values that are not real numbers.
    Silence is the honest outcome: a partial conjunction reported as a pass
    would be a quality claim about evidence nobody looked at.
    """

    unevaluated_patterns: tuple[str, ...]


GateDecision = GateDecided | GateAbstained

# Recorded when a gate could not read a threshold, so one aimed at a key that
# never exists is a query away instead of invisible.
GATE_UNEVALUATED_TAG_PREFIX = "gate-unevaluated:"


def _compare_measurement(threshold: Threshold, value: MeasurementValue) -> bool | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return threshold.holds(value)

    # Avoid importing NumPy for plain Python gates. timedelta64 is also a NumPy integer.
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(value, numpy.integer) and not isinstance(value, numpy.timedelta64):
            return threshold.holds(int(value))
        if isinstance(value, numpy.floating):
            # item() retains longdouble precision when a Python float would round.
            return None if numpy.isnan(value) else bool(threshold.holds(value.item()))
    if isinstance(value, float) and not math.isnan(value):
        return threshold.holds(value)
    return None


def evaluate_gate(gate: Gate, measurements: Mapping[str, MeasurementValue]) -> GateDecision:
    """One failed threshold rejects. Acceptance requires every threshold to be evaluable."""
    unevaluated: list[str] = []
    for threshold in gate.accept_when:
        comparisons = [
            _compare_measurement(threshold, value)
            for key, value in measurements.items()
            if fnmatchcase(key, threshold.key_pattern)
        ]
        if not comparisons or None in comparisons:
            unevaluated.append(threshold.key_pattern)
            continue
        match threshold.across:
            case Aggregation.EVERY_KEY:
                accepted = all(comparisons)
            case Aggregation.ANY_KEY:
                accepted = any(comparisons)
        if not accepted:
            return GateDecided(verdict=False)
    if unevaluated:
        return GateAbstained(unevaluated_patterns=tuple(unevaluated))
    return GateDecided(verdict=True)


@dataclass
class EnrichmentResult:
    """What an enrichment returns: derived labels and artifacts, no verdicts.

    Enrichments are the "Labels & artifacts" stage family: performance
    labels, video captions, and segmentations. They never gate anything -- gate semantics belong to critical
    checks -- and they never run on a quarantined episode (no enrichment
    spend on an episode with a dead camera).

    :param labels: Derived facts (captions, scores); recorded exactly like
        check measurements, so they are catalog columns at curation time.
    :param artifacts: Named files the enrichment wrote (masks, sheets);
        recorded as text measurements under ``artifact/<name>`` holding the
        published file's URI. The runner copies or uploads external files
        into the episode's artifact directory; ``ep.workdir`` remains scratch.
    :param tags: Free-form labels routed to the catalog.
    """

    labels: dict[str, MeasurementValue] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


EnrichmentFunction = Callable[["Episode"], EnrichmentResult]


DerivedFunction = Callable[["Episode"], "DerivedSeries"]


@dataclass(frozen=True)
class DerivedChannel:
    """A derived-signal function plus its output topic and identity.

    The function is computed over the SOURCE episode during the transform and
    its :class:`~hflow.resample.DerivedSeries` is written as a new channel
    on ``topic``. ``version`` is the pipeline author's compatibility promise,
    stamped into ``provenance/v1`` so an explicitly re-versioned derivation is
    a new pipeline and episode identity, never a silent rewrite.
    """

    topic: str
    function: DerivedFunction
    version: StepVersion


@dataclass(frozen=True)
class RegisteredEnrichment:
    """An enrichment function plus its registration configuration."""

    name: str
    function: EnrichmentFunction
    requires: frozenset[str]
    version: StepVersion


@dataclass(frozen=True)
class RegisteredCheck:
    """A check function plus its registration configuration.

    ``version`` is explicitly owned by the pipeline author. Bumping it makes a
    changed check append new-version measurement rows instead of mixing results
    that the author no longer considers comparable.
    """

    name: str
    function: CheckFunction
    critical: bool
    requires: frozenset[str]
    version: StepVersion
    gate: Gate | None = None
