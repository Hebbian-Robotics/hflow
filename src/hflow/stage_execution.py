"""Batch planning, execution and failure budgets shared by direct runs and generated DAGs."""

import math
import os
import traceback
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from posixpath import normpath
from typing import TYPE_CHECKING, NotRequired, TypedDict

from hflow.asyncio_utils import blocking_context, run_blocking
from hflow.batching import plan_batches
from hflow.catalog import QuarantineHistory
from hflow.stage_planning import (
    EpisodeStagePlan,
    NoCanonicalEpisode,
    StageSelection,
    outstanding_steps_for_stage,
)
from hflow.step_selection import (
    ALL_REGISTERED_STEPS,
    ProcessSelection,
    RegisteredStepSelection,
    SelectedRegisteredSteps,
    selected_step_names_for_stage,
)
from hflow.steps import IngestMode, Stage
from hflow.storage import LocalStorageRoot, StorageRoot, is_bucket_url, parse_storage_root
from hflow.uri import (
    DataRootRelativeUri,
    parse_data_root_relative_uri,
    resolve_local_data_root_path,
)

if TYPE_CHECKING:
    from hflow.app import App


class PlannedStageBatch(TypedDict):
    """One mapped batch, as plain JSON-able data (it crosses XCom borders)."""

    items: list[str]
    start_delay_s: float
    step_names: NotRequired[list[str] | None]


class StageBatchCounts(TypedDict):
    """One batch's outcome tally, as plain JSON-able data (crosses XCom too)."""

    processed: int
    quarantined: int
    errors: int


USER_DIRECTORY_DEFAULT = "/opt/user"
USER_DIRECTORY_ENVIRONMENT_VARIABLE = "HFLOW_USER_DIR"

RUN_FAILURE_BUDGET_MINIMUM = 8
RUN_FAILURE_BUDGET_FRACTION = 0.01

# The default shard count for the batch lane, capped by item count.
DEFAULT_BATCH_COUNT_LIMIT = 4
DEFAULT_STAGGER_INTERVAL_S = 2.0
STAGE_PLAN_FILE_SIZE_WORKERS = 16


def run_failure_budget(total_episodes: int) -> int:
    """How many failures of one kind a run tolerates before failing loudly."""
    return max(RUN_FAILURE_BUDGET_MINIMUM, math.ceil(RUN_FAILURE_BUDGET_FRACTION * total_episodes))


def resolve_user_pipeline_path(pipeline_filename: str) -> str:
    """Resolve the pipeline under the deployment's user directory."""
    user_directory = os.environ.get(USER_DIRECTORY_ENVIRONMENT_VARIABLE) or USER_DIRECTORY_DEFAULT
    return user_directory.rstrip("/") + "/" + pipeline_filename


def load_pipeline_application(pipeline_path: str, app_variable: str) -> "App":
    """Surface pipeline loading failures as task errors."""
    from hflow._pipeline_loader import load_pipeline_application as load_application

    try:
        return load_application(pipeline_path, app_variable)
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def require_application_data_root(application: "App", expected_data_root: str) -> None:
    """Refuse to process when the App points anywhere but the runtime's root.

    Episode URIs resolve under the runtime's data root; an app pointing
    elsewhere would silently write into the task's own filesystem.
    """
    if str(application.data_root) != expected_data_root:
        raise RuntimeError(
            f"pipeline data_root must be {expected_data_root} inside the runtime; "
            f"it is {application.data_root}"
        )


def resolve_episode_reference(data_root: str, uri: DataRootRelativeUri) -> "Path | str":
    """A conf URI (relative to the data root) as a processable reference.

    A local reference is the resolved real path, refused when it leaves the
    real data root, so processing opens exactly the file accepted here.
    """
    if is_bucket_url(data_root):
        return data_root.rstrip("/") + "/" + uri
    return resolve_local_data_root_path(Path(data_root), uri)


def resolve_step_selection(
    application: "App",
    step_names: Iterable[str] | None,
    enabled_stages: Iterable[Stage],
) -> RegisteredStepSelection:
    """Parse a run's step selection against the enabled stages, before any I/O.

    Raises ``ValueError`` for an unknown step or one whose stage is disabled.
    """
    return application._resolve_registered_step_selection(step_names, enabled_stages)


def resolve_step_names_for_stage(
    application: "App",
    step_names: Iterable[str] | None,
    enabled_stage_names: Iterable[str],
    stage_name: str,
) -> frozenset[str] | None:
    """Parse a serialized run selection and return one stage's share.

    Schedulers carry one global list through their run configuration. Each
    worker calls this after loading the pipeline, which is the first boundary
    that knows both the registered names and their owning stages.
    """
    stage = Stage(stage_name)
    enabled_stages = frozenset(Stage(name) for name in enabled_stage_names)
    if stage not in enabled_stages:
        raise ValueError(
            f"stage {stage.value!r} is not enabled for this run; enabled stages: "
            f"{sorted(enabled.value for enabled in enabled_stages)}"
        )
    registered_step_selection = resolve_step_selection(application, step_names, enabled_stages)
    return selected_step_names_for_stage(
        registered_step_selection,
        stage,
        application._registered_step_stages(),
    )


_TRUE_CONF_SPELLINGS = frozenset({"1", "true", "yes", "on"})


def parse_conf_flag(value: object) -> bool:
    """Handle native booleans and form strings such as the truthy string "false"."""
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_CONF_SPELLINGS
    return bool(value)


def plan_stage_batches(
    uris: Sequence[str],
    *,
    mode: str,
    batch_count: int | None,
    data_root: str,
    step_names_by_uri: Mapping[str, Sequence[str]] | None = None,
) -> list[PlannedStageBatch]:
    """Group episodes by outstanding steps for the scheduler.

    Online groups start immediately. Batch groups split by size and stagger
    across the entire run, including the boundaries between groups.
    """
    try:
        ingest_mode = IngestMode(mode)
    except ValueError:
        raise ValueError(f"unknown mode {mode!r}; valid modes: {', '.join(IngestMode)}") from None
    validated_uris = [parse_data_root_relative_uri(str(uri)) for uri in uris]
    if not validated_uris:
        return []

    if step_names_by_uri is None:
        uris_by_steps: dict[tuple[str, ...], list[str]] = {(): [str(uri) for uri in validated_uris]}
    else:
        uris_by_steps = {}
        for uri in validated_uris:
            steps = tuple(sorted(step_names_by_uri.get(str(uri), ())))
            uris_by_steps.setdefault(steps, []).append(str(uri))

    if ingest_mode is IngestMode.ONLINE:
        return [
            {
                "items": list(group_uris),
                "start_delay_s": 0.0,
                **({"step_names": list(steps)} if steps else {}),
            }
            for steps, group_uris in uris_by_steps.items()
        ]

    data_root_storage = parse_storage_root(data_root)

    def planned_item_size(uri: DataRootRelativeUri) -> tuple[str, int]:
        # The conf keeps the URI's own spelling, so `a/../b.mcap` stays the
        # identity. A local root sizes the file processing will open; a bucket
        # key is validated for containment and would refuse the literal
        # segments, so it is sized normalized.
        if isinstance(data_root_storage, LocalStorageRoot):
            try:
                real_path = resolve_local_data_root_path(data_root_storage.path, uri)
                return str(uri), real_path.stat().st_size
            except (OSError, ValueError):
                # Leave unusable references for processing, where each counts
                # as one error and the other recordings can still run.
                return str(uri), 0
        return str(uri), data_root_storage.file_size(normpath(str(uri)))

    workers = min(STAGE_PLAN_FILE_SIZE_WORKERS, len(validated_uris))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        item_sizes = dict(executor.map(planned_item_size, validated_uris))

    all_planned: list[PlannedStageBatch] = []
    for steps, group_uris in uris_by_steps.items():
        group_item_sizes = {uri: item_sizes[uri] for uri in group_uris}
        group_batch_count = (
            int(batch_count)
            if batch_count is not None
            else min(DEFAULT_BATCH_COUNT_LIMIT, len(group_item_sizes))
        )
        planned = plan_batches(
            group_item_sizes,
            batch_count=group_batch_count,
        )
        for batch in planned:
            batch_dict: PlannedStageBatch = {
                "items": list(batch.items),
                "start_delay_s": len(all_planned) * DEFAULT_STAGGER_INTERVAL_S,
            }
            if steps:
                batch_dict["step_names"] = list(steps)
            all_planned.append(batch_dict)
    return all_planned


async def process_stage_batch(
    application: "App",
    uris: Sequence[str],
    stage_name: str,
    orchestrator_run_id: str | None = None,
    *,
    step_names: Iterable[str] | None = None,
) -> StageBatchCounts:
    """Count per-episode failures without blocking other recordings.

    The orchestrator run ID links catalog rows and failed attempts to the
    same run. A missing ID denotes an unscheduled run.
    """
    stage = Stage(stage_name)
    counts, _ = await _run_stage_batch(
        application,
        uris,
        stage,
        resolve_step_selection(application, step_names, {stage}),
        orchestrator_run_id,
    )
    return counts


async def _run_stage_batch(
    application: "App",
    uris: Sequence[str],
    stage: Stage,
    registered_step_selection: RegisteredStepSelection,
    orchestrator_run_id: str | None,
) -> tuple[StageBatchCounts, set[str]]:
    selection = ProcessSelection(frozenset({stage}), registered_step_selection)
    failed_uris: set[str] = set()
    data_root = str(application.data_root)
    counts: StageBatchCounts = {"processed": 0, "quarantined": 0, "errors": 0}
    # Bucket history synchronizes the catalog mirror once per batch.
    async with blocking_context(
        _batch_quarantine_history(application.workspace.catalog_root, selection)
    ) as quarantine_history:
        for uri in uris:
            try:
                episode_reference = resolve_episode_reference(
                    data_root, parse_data_root_relative_uri(str(uri))
                )
                report = await application._process_selected(
                    episode_reference,
                    selection,
                    quarantine_history=quarantine_history,
                    orchestrator_run_id=orchestrator_run_id,
                )
            except Exception as error:
                traceback.print_exc()
                await run_blocking(
                    _record_failure_quietly,
                    application,
                    source_uri=str(uri),
                    stage=stage,
                    error=error,
                    orchestrator_run_id=orchestrator_run_id,
                )
                counts["errors"] += 1
                failed_uris.add(str(uri))
                continue
            if report.has_errors:
                counts["errors"] += 1
                failed_uris.add(str(uri))
            elif report.quarantined:
                counts["quarantined"] += 1
            else:
                counts["processed"] += 1
    return counts, failed_uris


@dataclass(frozen=True)
class StageOutcome:
    """What one stage of a direct run did, and what it did not have to do."""

    stage: Stage
    counts: StageBatchCounts
    skipped_as_current: int = 0


async def run_stages_directly(
    application: "App",
    uris: Sequence[str],
    stages: Iterable[Stage],
    *,
    selection: StageSelection = StageSelection.OUTSTANDING,
    orchestrator_run_id: str | None = None,
    step_names: Iterable[str] | None = None,
) -> list[StageOutcome]:
    """Run stages in dependency order with a separate budget for each stage.

    Plan only after sync establishes the current episode identities. Backfills
    without sync run as requested. Only attempted episodes count toward the
    failure budget, so even a small outstanding batch can fail a large run.
    """
    enabled_stages = set(stages)
    ordered_stages = [stage for stage in Stage if stage in enabled_stages]
    registered_step_selection = resolve_step_selection(application, step_names, enabled_stages)
    stage_by_step_name = application._registered_step_stages()

    plan_against_catalog = selection is StageSelection.OUTSTANDING and Stage.SYNC in enabled_stages

    outcomes: list[StageOutcome] = []
    plans: dict[str, EpisodeStagePlan] | None = None
    sync_failed_uris: set[str] = set()
    for stage in ordered_stages:
        skipped_as_current = 0
        stage_step_names = selected_step_names_for_stage(
            registered_step_selection, stage, stage_by_step_name
        )
        uris_by_selection: dict[RegisteredStepSelection, list[str]] = {}
        if stage is not Stage.SYNC and stage_step_names == frozenset():
            # Explicitly unselected steps are not counted as already current.
            pass
        elif stage is Stage.SYNC or not plan_against_catalog:
            if uris:
                requested = (
                    ALL_REGISTERED_STEPS
                    if stage_step_names is None
                    else SelectedRegisteredSteps(stage_step_names)
                )
                uris_by_selection[requested] = list(uris)
        else:
            if plans is None:
                plans = await run_blocking(
                    _plan_after_sync,
                    application,
                    uris,
                    [later for later in ordered_stages if later is not Stage.SYNC],
                    registered_step_selection,
                    failed_sync_uris=sync_failed_uris,
                )
            for uri in uris:
                plan = plans[str(uri)]
                if isinstance(plan, NoCanonicalEpisode):
                    continue
                if stage not in plan.stages:
                    skipped_as_current += 1
                    continue
                steps = outstanding_steps_for_stage(plan, stage, stage_by_step_name)
                pending = SelectedRegisteredSteps(frozenset(steps))
                uris_by_selection.setdefault(pending, []).append(str(uri))

        counts: StageBatchCounts = {"processed": 0, "quarantined": 0, "errors": 0}
        for batch_selection, batch_uris in uris_by_selection.items():
            batch_counts, failed_uris = await _run_stage_batch(
                application, batch_uris, stage, batch_selection, orchestrator_run_id
            )
            if stage is Stage.SYNC:
                sync_failed_uris.update(failed_uris)
            counts["processed"] += batch_counts["processed"]
            counts["quarantined"] += batch_counts["quarantined"]
            counts["errors"] += batch_counts["errors"]
        outcomes.append(
            StageOutcome(stage=stage, counts=counts, skipped_as_current=skipped_as_current)
        )
        if stage is Stage.META:
            summarize_quarantine_budget([counts])
        else:
            summarize_error_budget([counts])
    return outcomes


def _plan_after_sync(
    application: "App",
    uris: Sequence[str],
    later_stages: Sequence[Stage],
    registered_step_selection: RegisteredStepSelection,
    *,
    failed_sync_uris: Iterable[str] = (),
) -> "dict[str, EpisodeStagePlan]":
    """The post-sync plan, keyed by the caller's own uri spelling.

    Two vocabularies meet here. The caller names episodes by data-root-relative
    uri; the catalog files them under the App's ``source_uri``, which is what
    ``App.process`` recorded. Resolving each uri through the same two functions
    the processing path used -- ``resolve_episode_reference`` then
    ``App.source_identity`` -- is what keeps the planner asking about the rows
    that were actually written, and re-keying the answer back to the uri is
    what keeps the caller from having to know any of that.
    """
    from hflow.stage_planning import _plan_selected_stages

    failed_sync_uri_set = {str(uri) for uri in failed_sync_uris}
    data_root = str(application.data_root)

    def source_identity_for(uri: str) -> str:
        try:
            return application.source_identity(
                resolve_episode_reference(data_root, parse_data_root_relative_uri(uri))
            )
        except ValueError:
            # Sync already refused this reference and counted it; only its plan
            # is needed, and that is NoCanonicalEpisode whatever it is called.
            if uri in failed_sync_uri_set:
                return uri
            raise

    identity_by_uri = {str(uri): source_identity_for(str(uri)) for uri in uris}
    successful_identities = sorted(
        {identity for uri, identity in identity_by_uri.items() if uri not in failed_sync_uri_set}
    )
    plans = _plan_selected_stages(
        application,
        successful_identities,
        ProcessSelection(frozenset(later_stages), registered_step_selection),
    )
    return {
        uri: (
            NoCanonicalEpisode(source_identity=identity)
            if uri in failed_sync_uri_set
            else plans.get(identity, NoCanonicalEpisode(source_identity=identity))
        )
        for uri, identity in identity_by_uri.items()
    }


def _record_failure_quietly(
    application: "App",
    *,
    source_uri: str,
    stage: Stage,
    error: Exception,
    orchestrator_run_id: str | None,
) -> None:
    """Write one ledger row, and never let that write fail the run.

    The ledger exists to explain a failure, so it must not be able to cause
    one: an episode that failed has already been counted, and losing the
    explanation is strictly better than turning one bad recording into a dead
    batch.
    """
    from hflow.ingest_ledger import record_ingest_failure

    try:
        record_ingest_failure(
            application.workspace.catalog_root,
            source_uri=source_uri,
            stage=stage.value,
            pipeline_version=application.pipeline_version,
            error=error,
            orchestrator_run_id=orchestrator_run_id,
        )
    except Exception:  # pragma: no cover - defensive
        traceback.print_exc()


@contextmanager
def _batch_quarantine_history(
    catalog_root: StorageRoot,
    selection: ProcessSelection,
) -> Generator[QuarantineHistory | None, None, None]:
    if selection.partial_meta_run:
        with QuarantineHistory(catalog_root) as history:
            yield history
    else:
        yield None


def _tally_batch_counts(batch_counts: Sequence[StageBatchCounts]) -> tuple[int, int, int]:
    """(total, quarantined, errors) across every batch's counts."""
    total = sum(
        counts["processed"] + counts["quarantined"] + counts["errors"] for counts in batch_counts
    )
    quarantined = sum(counts["quarantined"] for counts in batch_counts)
    errors = sum(counts["errors"] for counts in batch_counts)
    return total, quarantined, errors


def _raise_if_error_budget_exceeded(total: int, errors: int, budget: int) -> None:
    """The error gate both summaries share: over budget, or every episode errored."""
    if errors > budget or (errors and errors == total):
        raise RuntimeError(
            f"{errors} of {total} episodes had processing errors "
            f"(budget {budget}); each is recorded in the ingest_failures table "
            "with its classification"
        )


def summarize_error_budget(batch_counts: Sequence[StageBatchCounts]) -> dict[str, int]:
    """Fail loudly when processing errors exceed the run budget.

    Quarantine budgets live only in the meta stage (checks decide
    quarantine); here quarantined episodes just count toward the total, and
    a run where every episode errors always fails.
    """
    total, _quarantined, errors = _tally_batch_counts(batch_counts)
    budget = run_failure_budget(total)
    _raise_if_error_budget_exceeded(total, errors, budget)
    return {"total": total, "errors": errors, "budget": budget}


def summarize_quarantine_budget(batch_counts: Sequence[StageBatchCounts]) -> dict[str, int]:
    """Fail the run loudly on mass failure of either kind (the meta gate).

    Checks decide quarantine, so the quarantine budget lives only in the
    meta stage. The same budget also applies to per-episode exceptions and
    step errors, and a run where every episode errored always fails
    regardless of budget. (All-quarantined is deliberately NOT an automatic
    failure: quarantine is data policy, not infrastructure trouble, and the
    quarantine budget alone decides when it is loud.)
    """
    total, quarantined, errors = _tally_batch_counts(batch_counts)
    budget = run_failure_budget(total)
    if quarantined > budget:
        raise RuntimeError(
            f"quarantined {quarantined} of {total} episodes, over the budget "
            f"of {budget} -- quarantine is a tag, never a deletion; inspect "
            "the catalog's quarantine tags"
        )
    _raise_if_error_budget_exceeded(total, errors, budget)
    return {
        "total": total,
        "quarantined": quarantined,
        "errors": errors,
        "budget": budget,
    }
