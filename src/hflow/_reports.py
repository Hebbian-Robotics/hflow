"""Processing reports: what one episode run produced, and how it is displayed.

:mod:`hflow.app` builds these reports and re-exports the public classes, so
callers keep importing them from ``hflow`` or ``hflow.app``. This module must not
import :mod:`hflow.app` at runtime.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import assert_never

from hflow.catalog import AppendResult
from hflow.steps import (
    RUN_PROFILES,
    CheckResult,
    CheckStatus,
    EnrichmentResult,
    RegisteredCheck,
    RegisteredEnrichment,
    Stage,
)
from hflow.transform import EpisodeStamps

# Published artifacts are recorded as measurements under this prefix, so a
# reader can tell "here is where the file went" from an ordinary label.
ARTIFACT_MEASUREMENT_KEY_PREFIX = "artifact/"


@dataclass(frozen=True)
class SupersededByPipeline:
    """An auto-registered default that stood down: the pipeline measures this.

    Permanent, and that is the whole difference from
    :class:`SkippedByQuarantine`. The pipeline's own step emits these keys on
    every episode, so this default will stand down on every episode forever,
    and anything asking "is there work left here?" must read it as no.
    """

    superseded_keys: tuple[str, ...]

    @property
    def reason(self) -> str:
        shown = ", ".join(repr(key) for key in self.superseded_keys[:3])
        return (
            f"superseded by this pipeline's own steps, which measure {shown}"
            f"{' and more' if len(self.superseded_keys) > 3 else ''}; pass "
            "hflow.App(default_checks=...) to change the automatic set"
        )


@dataclass(frozen=True)
class SkippedByQuarantine:
    """Not run because a critical check had already quarantined the episode.

    CONDITIONAL, unlike :class:`SupersededByPipeline`: retuning the critical
    check is the ordinary way to un-quarantine an episode, and the moment that
    happens this step has real work to do again. Anything asking "is there work
    left here?" must read it as yes, or an un-quarantined episode never gets
    its labels and its contact sheets and no later pass ever notices.
    """

    quarantine_tags: tuple[str, ...]

    @property
    def reason(self) -> str:
        return f"episode quarantined ({', '.join(self.quarantine_tags)})"


# Why a registered step produced no result without failing. Two variants
# because the two answers differ on the one question that matters downstream:
# whether running it again could produce anything new.
StepNotRun = SupersededByPipeline | SkippedByQuarantine


@dataclass(frozen=True)
class Measured[ResultT]:
    """The step ran and returned a result."""

    result: ResultT


@dataclass(frozen=True)
class Errored:
    """The step raised, or returned something that is not a result."""

    error: str


@dataclass(frozen=True)
class NotRun:
    """The step was registered and deliberately not invoked."""

    not_run: StepNotRun


@dataclass(frozen=True)
class PublishFailed:
    """The enrichment returned labels, then an artifact would not publish.

    Its own state rather than a result and an error side by side: the labels
    are real and are recorded, and the run still has to report an error, which
    is the one place the old three-field shape needed two of them set at once.
    """

    result: "EnrichmentResult"
    error: str


# Exactly one variant, held in one field, so a report cannot carry two answers
# at once and cannot carry none.
CheckOutcome = Measured[CheckResult] | Errored | NotRun
EnrichmentOutcome = Measured[EnrichmentResult] | Errored | NotRun | PublishFailed


def _not_run_status(step_not_run: StepNotRun) -> CheckStatus:
    """The status a registered step that was never invoked records."""
    match step_not_run:
        case SupersededByPipeline():
            return CheckStatus.SUPERSEDED
        case SkippedByQuarantine():
            return CheckStatus.SKIPPED
        case _ as unreachable:
            assert_never(unreachable)


@dataclass
class CheckRunReport:
    """Outcome of one check invocation inside a test run."""

    check: RegisteredCheck
    outcome: CheckOutcome
    duration_s: float = 0.0

    @property
    def result(self) -> CheckResult | None:
        return self.outcome.result if isinstance(self.outcome, Measured) else None

    @property
    def error(self) -> str | None:
        return self.outcome.error if isinstance(self.outcome, Errored) else None

    @property
    def not_run(self) -> StepNotRun | None:
        return self.outcome.not_run if isinstance(self.outcome, NotRun) else None

    @property
    def status(self) -> CheckStatus:
        match self.outcome:
            case NotRun(not_run=step_not_run):
                return _not_run_status(step_not_run)
            case Errored():
                return CheckStatus.ERROR
            case Measured(result=result):
                if result.verdict is False:
                    return CheckStatus.FAILED
                if result.verdict is True:
                    return CheckStatus.PASSED
                return CheckStatus.MEASURED
            case _ as unreachable:
                assert_never(unreachable)


@dataclass
class EnrichmentRunReport:
    """Outcome of one enrichment invocation inside a test run."""

    enrichment: RegisteredEnrichment
    outcome: EnrichmentOutcome
    duration_s: float = 0.0
    artifact_uris: dict[str, str] = field(default_factory=dict)

    @property
    def result(self) -> EnrichmentResult | None:
        return self.outcome.result if isinstance(self.outcome, Measured | PublishFailed) else None

    @property
    def error(self) -> str | None:
        return self.outcome.error if isinstance(self.outcome, Errored | PublishFailed) else None

    @property
    def not_run(self) -> StepNotRun | None:
        return self.outcome.not_run if isinstance(self.outcome, NotRun) else None

    @property
    def status(self) -> CheckStatus:
        # Enrichments have no verdicts, so the verdict statuses never apply;
        # supersession does not either, since only auto-registered CHECKS have
        # an automatic copy to stand down.
        match self.outcome:
            case NotRun(not_run=step_not_run):
                return _not_run_status(step_not_run)
            case Errored() | PublishFailed():
                return CheckStatus.ERROR
            case Measured():
                return CheckStatus.MEASURED
            case _ as unreachable:
                assert_never(unreachable)


def _status_mark(status: CheckStatus) -> str:
    match status:
        case CheckStatus.PASSED:
            return "+"
        case CheckStatus.FAILED:
            return "x"
        case CheckStatus.MEASURED:
            return "*"
        case CheckStatus.SKIPPED | CheckStatus.SUPERSEDED:
            return "-"
        case CheckStatus.ERROR:
            return "!"


@dataclass
class ProcessReport:
    """Measurements, outcomes, provenance, and artifact paths for one processed episode.

    Paths refer to the caller's workspace and are not kept alive by this report.
    Check and enrichment execution errors are reported through ``has_errors``;
    a failed quality verdict instead contributes to ``quarantined`` when critical.
    """

    source_path: Path
    canonical_path: Path
    stamps: EpisodeStamps
    stages_run: frozenset[Stage] = frozenset(Stage)
    checks: list[CheckRunReport] = field(default_factory=list)
    enrichments: list[EnrichmentRunReport] = field(default_factory=list)
    quarantine_tags: list[str] = field(default_factory=list)
    catalog_entry: AppendResult | None = None
    # Whether sync kept the canonical episode it already had. Reported because
    # a reused run and a transcoded run are otherwise indistinguishable
    # without comparing file timestamps.
    sync_reused: bool = False
    # The named reason the canonical episode was refused at the check lane
    # entry, or None when it entered clean. Mirrored verbatim on the refusal
    # row's error field in the catalog, where downstream tooling filters for
    # it by equality.
    refusal_reason: str | None = None

    def check(self, name: str) -> CheckRunReport:
        """Return the run report for the uniquely named check.

        Raises :class:`KeyError` with the available names when this report does
        not contain the requested check. Check names are unique within an
        application, so callers never need to choose between multiple runs.
        """

        for check_run in self.checks:
            if check_run.check.name == name:
                return check_run

        available_check_names = ", ".join(repr(check_run.check.name) for check_run in self.checks)
        if not available_check_names:
            available_check_names = "(none)"
        raise KeyError(
            f"process report has no check named {name!r}; available checks: {available_check_names}"
        )

    @property
    def quarantined(self) -> bool:
        """Whether this run carries any quarantine tag.

        A failed critical check adds one. So does a quarantine already
        recorded in the catalog, when this run skipped the meta stage and
        read the episode's cataloged state instead.
        """
        return bool(self.quarantine_tags)

    @property
    def has_errors(self) -> bool:
        """Whether any enabled check or enrichment failed to execute correctly."""
        return (
            self.refusal_reason is not None
            or any(run.status is CheckStatus.ERROR for run in self.checks)
            or any(run.status is CheckStatus.ERROR for run in self.enrichments)
        )

    def _stages_line(self) -> str:
        # Stage members in stage-graph order (declaration order).
        ordered_stage_names = [stage.value for stage in Stage if stage in self.stages_run]
        stage_list = ", ".join(ordered_stage_names) if ordered_stage_names else "(none)"
        matching_profiles = [
            profile_name
            for profile_name, profile_stages in RUN_PROFILES.items()
            if profile_stages == self.stages_run
        ]
        if matching_profiles:
            return f"stages: {matching_profiles[0]} ({stage_list})"
        return f"stages: {stage_list}"

    def summary(self) -> str:
        lines = [
            f"episode: {self.source_path.name} -> {self.canonical_path}",
            self._stages_line(),
            f"stamps: schema_version={self.stamps.schema_version} "
            f"pipeline_version={self.stamps.pipeline_version} "
            f"ffmpeg={self.stamps.ffmpeg_version}",
        ]
        if self.sync_reused:
            lines.append("sync: reused the existing canonical episode (source unchanged)")
        if self.refusal_reason is not None:
            lines.append(
                f"REFUSED: {self.refusal_reason} -- the canonical episode failed its "
                "integrity stamp; no checks ran"
            )
        if self.catalog_entry is not None:
            record_verb = "recorded" if self.catalog_entry.written else "already recorded"
            lines.append(
                f"catalog: episode {self.catalog_entry.episode_id} {record_verb} "
                f"(run {self.catalog_entry.run_fingerprint})"
            )
        if self.quarantine_tags:
            lines.append(f"QUARANTINED: {', '.join(self.quarantine_tags)}")
        lines.append("checks:")
        for run in self.checks:
            mark = _status_mark(run.status)
            headline = f"  {mark} {run.check.name} [{run.status}] ({run.duration_s * 1000:.0f}ms)"
            if run.not_run is not None:
                lines.append(f"  {mark} {run.check.name} [{run.status}] {run.not_run.reason}")
                continue
            if run.error is not None:
                lines.append(f"{headline} {run.error}")
                continue
            lines.append(headline)
            if run.result is not None:
                for key, value in run.result.measurements.items():
                    formatted = f"{value:.6g}" if isinstance(value, float) else str(value)
                    lines.append(f"      {key} = {formatted}")
                for interval in run.result.intervals:
                    span_s = (interval.end_ns - interval.start_ns) / 1e9
                    lines.append(f"      interval {interval.label or '(unlabeled)'}: {span_s:.3f}s")
                if run.result.tags:
                    lines.append(f"      tags: {', '.join(run.result.tags)}")
        if self.enrichments:
            lines.append("enrichments:")
            for enrichment_run in self.enrichments:
                mark = _status_mark(enrichment_run.status)
                name = enrichment_run.enrichment.name
                if enrichment_run.not_run is not None:
                    lines.append(
                        f"  {mark} {name} [{enrichment_run.status}] {enrichment_run.not_run.reason}"
                    )
                    continue
                headline = (
                    f"  {mark} {name} [{enrichment_run.status}] "
                    f"({enrichment_run.duration_s * 1000:.0f}ms)"
                )
                if enrichment_run.error is not None:
                    lines.append(f"{headline} {enrichment_run.error}")
                else:
                    lines.append(headline)
                if enrichment_run.result is not None:
                    for key, value in enrichment_run.result.labels.items():
                        formatted = f"{value:.6g}" if isinstance(value, float) else str(value)
                        lines.append(f"      {key} = {formatted}")
                    for artifact_name, artifact_path in enrichment_run.result.artifacts.items():
                        # A partial publication retains its labels and the URIs that
                        # actually landed. Keep the existing local-path fallback
                        # for successful results only.
                        if (
                            isinstance(enrichment_run.outcome, PublishFailed)
                            and artifact_name not in enrichment_run.artifact_uris
                        ):
                            continue
                        artifact_location = enrichment_run.artifact_uris.get(
                            artifact_name, str(artifact_path)
                        )
                        lines.append(
                            f"      {ARTIFACT_MEASUREMENT_KEY_PREFIX}{artifact_name} = "
                            f"{artifact_location}"
                        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class ProcessManyProgress:
    """One completed episode reported from the ``process_many`` coordinator."""

    input_index: int
    completed_count: int
    total_count: int
    report: ProcessReport

    def summary(self) -> str:
        """Return a concise completion line suitable for ``on_progress=print``."""

        return f"[{self.completed_count}/{self.total_count}] {self.report.source_path.name}"

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class ProcessManyReport:
    """The input-ordered reports produced by one bounded episode batch."""

    reports: tuple[ProcessReport, ...]

    @property
    def has_errors(self) -> bool:
        """Whether any episode report contains a check or enrichment error."""

        return any(report.has_errors for report in self.reports)
