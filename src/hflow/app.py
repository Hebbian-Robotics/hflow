"""Register pipeline steps and process episodes in the caller's event loop."""

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from collections.abc import Awaitable, Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NewType, TypeVar, assert_never

if TYPE_CHECKING:
    from hflow.runtime import BundlePaths

from hflow._artifact_publication import (
    ArtifactPublication,
    ArtifactPublicationFailed,
    ArtifactPublished,
    publish_enrichment_artifacts,
)
from hflow._file_digest import sha256_hex_of_file
from hflow._pipeline_loader import DEFAULT_APP_VARIABLE as DEFAULT_APP_VARIABLE
from hflow._pipeline_loader import ApplicationDiscovery as ApplicationDiscovery
from hflow._pipeline_loader import NoApplicationDefined as NoApplicationDefined
from hflow._pipeline_loader import SeveralApplicationsDefined as SeveralApplicationsDefined
from hflow._pipeline_loader import SoleApplicationFound as SoleApplicationFound
from hflow._pipeline_loader import (
    application_variables_in_source as application_variables_in_source,
)
from hflow._pipeline_loader import discover_pipeline_application as discover_pipeline_application
from hflow._pipeline_loader import import_pipeline_application as import_pipeline_application
from hflow._pipeline_loader import load_pipeline_application as load_pipeline_application
from hflow._pipeline_loader import parse_pipeline_address as parse_pipeline_address
from hflow._pipeline_loader import parse_pipeline_spec as parse_pipeline_spec
from hflow._pipeline_loader import (
    resolve_pipeline_spec_for_rendering as resolve_pipeline_spec_for_rendering,
)
from hflow._quarantine import (
    apply_check_decision,
    needs_prior_quarantine_tags,
    reconcile_quarantine_tags,
)
from hflow._reports import ARTIFACT_MEASUREMENT_KEY_PREFIX as ARTIFACT_MEASUREMENT_KEY_PREFIX
from hflow._reports import CheckOutcome as CheckOutcome
from hflow._reports import CheckRunReport as CheckRunReport
from hflow._reports import EnrichmentOutcome as EnrichmentOutcome
from hflow._reports import EnrichmentRunReport as EnrichmentRunReport
from hflow._reports import Errored as Errored
from hflow._reports import Measured as Measured
from hflow._reports import NotRun as NotRun
from hflow._reports import ProcessManyProgress as ProcessManyProgress
from hflow._reports import ProcessManyReport as ProcessManyReport
from hflow._reports import ProcessReport as ProcessReport
from hflow._reports import PublishFailed as PublishFailed
from hflow._reports import SkippedByQuarantine as SkippedByQuarantine
from hflow._reports import StepNotRun as StepNotRun
from hflow._reports import SupersededByPipeline as SupersededByPipeline
from hflow.asyncio_utils import run_blocking
from hflow.catalog import (
    Catalog,
    CheckRunRow,
    QuarantineHistory,
    _raise_if_measurement_keys_case_collide,
    content_episode_id,
)
from hflow.episode import Episode, _sanitize_topic
from hflow.ffmpeg import contact_sheet
from hflow.format import (
    EPISODE_FORMAT_VERSION,
    FFMPEG_VERSION_NOT_USED,
    METADATA_RECORD_PROVENANCE,
)
from hflow.manifest import (
    DerivedChannelManifest,
    PipelineManifest,
    StepManifest,
)
from hflow.reader import open_reader, verify_canonical_integrity
from hflow.resample import DerivedSeries
from hflow.step_selection import (
    ALL_REGISTERED_STEPS,
    ProcessSelection,
    RegisteredStepSelection,
    SelectedRegisteredSteps,
)
from hflow.steps import (
    RUN_PROFILES,
    CheckFunction,
    CheckResult,
    CheckStatus,
    DerivedChannel,
    DerivedFunction,
    EnrichmentFunction,
    EnrichmentResult,
    Gate,
    RegisteredCheck,
    RegisteredEnrichment,
    Stage,
    StepVersion,
    parse_step_version,
    stages_for_profile,
)
from hflow.storage import (
    BucketStorageRoot,
    LocalStorageRoot,
    StorageRoot,
    fetch_uri,
    is_bucket_url,
    parse_storage_root,
)
from hflow.transform import (
    EpisodeStamps,
    TransformConfig,
    compute_pipeline_version,
    stamps_from_provenance,
    write_canonical_episode,
)
from hflow.uri import resolve_local_data_root_path
from hflow.workspace import RUNTIME_BUNDLE_DIRECTORY_NAME, Workspace

logger = logging.getLogger(__name__)

TransformFunction = Callable[[Path, Path, TransformConfig], EpisodeStamps]


class SourceNotFound(FileNotFoundError):
    """The recording an ingest names is not where it was named.

    A ``FileNotFoundError`` subclass so every existing handler keeps catching
    it; the distinct type exists so the ingest ledger can tell "the file is
    not there" (a fact about the request) from "this machine could not read
    it" (a fact about the machine) without matching on message text.
    """


def _local_source_candidate_paths(
    source_reference: Path | str, root_path: Path
) -> tuple[Path, Path | None]:
    """The cwd and data-root interpretations of one local reference.

    The data-root interpretation is ``None`` when resolving it leaves the
    real data root: a data-root key never names a file outside the root.
    """
    source_path = Path(source_reference)
    if source_path.is_absolute():
        resolved_path = source_path.resolve()
        return resolved_path, resolved_path
    try:
        root_candidate: Path | None = resolve_local_data_root_path(root_path, source_path)
    except ValueError:
        root_candidate = None
    return source_path.resolve(), root_candidate


def _resolve_local_source_reference(source_reference: Path | str, root_path: Path) -> Path:
    """Resolve one local reference without choosing between two recordings.

    A relative reference can name either the historical cwd-relative source
    or a key under the data root.  Existence distinguishes those forms unless
    both files exist; choosing silently in that case could make identity and
    input refer to different recordings, so the caller must disambiguate.
    """
    cwd_candidate, root_candidate = _local_source_candidate_paths(source_reference, root_path)
    if cwd_candidate == root_candidate:
        return cwd_candidate
    cwd_candidate_exists = cwd_candidate.is_file()
    if root_candidate is None:
        if cwd_candidate_exists:
            return cwd_candidate
        raise ValueError(
            f"relative source reference {str(source_reference)!r} resolves outside "
            f"the data root {root_path.resolve()}"
        )
    root_candidate_exists = root_candidate.is_file()

    if cwd_candidate_exists and root_candidate_exists:
        raise ValueError(
            f"relative source reference {str(source_reference)!r} is ambiguous: "
            f"it names both the working-directory file {cwd_candidate} and the "
            f"data-root file {root_candidate}; pass an absolute path or prefix "
            "the data root explicitly"
        )
    if root_candidate_exists:
        return root_candidate
    return cwd_candidate


def _local_source_identity(resolved_source_path: Path, root_path: Path) -> str:
    """Root-relative identity inside a local root, absolute identity outside."""
    try:
        return resolved_source_path.relative_to(root_path.resolve()).as_posix()
    except ValueError:
        return str(resolved_source_path)


DATA_ROOT_ENVIRONMENT_VARIABLE = "HFLOW_DATA_ROOT"
DEFAULT_DATA_ROOT = "./data"


def default_data_root() -> "Path | str | StorageRoot":
    """Resolve the CLI and App default. Environment overrides the committed project file."""
    environment_data_root = os.environ.get(DATA_ROOT_ENVIRONMENT_VARIABLE)
    if environment_data_root:
        return environment_data_root
    from hflow.project import ProjectConfig, find_project_config

    match find_project_config():
        case ProjectConfig(storage_root=configured_root) if configured_root is not None:
            return configured_root
        case _:
            return DEFAULT_DATA_ROOT


def _resolve_data_root(data_root: "Path | str | StorageRoot | None") -> "Path | str | StorageRoot":
    """Resolve the App's data root at the construction boundary.

    An explicit argument always wins; ``None`` means "resolve it the way every
    other hflow entry point does" (:func:`default_data_root`).
    """
    if data_root is not None:
        return data_root
    return default_data_root()


MEDIA_CONTACT_SHEET_STEP_NAME = "media/contact_sheet"
MEDIA_CONTACT_SHEET_STEP_VERSION = parse_step_version("2")
CANONICAL_INTEGRITY_STEP_NAME = "integrity/canonical"
CANONICAL_INTEGRITY_STEP_VERSION = parse_step_version("1")
_MEDIA_CONTACT_SHEET_FPS = 0.5
_SYNC_COMPLETION_MARKER_NAME = ".sync-complete.json"


class _TransformKind(StrEnum):
    """Transform implementations recorded in sync-reuse witnesses."""

    DEFAULT = "default"
    OVERRIDE = "override"


@dataclass(frozen=True)
class _SyncReuseWitness:
    """A partial witness cannot prove that a canonical episode is reusable."""

    source_digest: str
    # Different encoders can produce different bytes under one pipeline version.
    ffmpeg_version: str
    # An override can stamp the same pipeline version as the default transform.
    transform_kind: _TransformKind


@dataclass(frozen=True)
class _SyncCompletion:
    """Legacy markers without a witness still authorize non-sync stages."""

    source_path: str
    schema_version: str
    pipeline_version: str
    reuse_witness: _SyncReuseWitness | None = None

    def matches_provenance(self, stamps: EpisodeStamps) -> bool:
        return (
            self.schema_version == stamps.schema_version
            and self.pipeline_version == stamps.pipeline_version
        )


def _source_identity(source_reference: Path | str, storage_root: StorageRoot) -> str:
    """Stable identity for one source episode reference.

    References under the data root identify by their ROOT-RELATIVE key, so
    the same episode named from different vantage points -- host path vs
    container mount of one directory, full ``gs://`` URL vs bucket key --
    always yields one identity (and therefore one run directory and one
    sync-completion lineage). Only sources outside any root fall back to the
    resolved absolute path or full URL, which are inherently
    vantage-specific.
    """
    if isinstance(source_reference, str) and is_bucket_url(source_reference):
        normalized_url = source_reference.rstrip("/")
        if isinstance(storage_root, BucketStorageRoot) and normalized_url.startswith(
            storage_root.url + "/"
        ):
            return normalized_url[len(storage_root.url) + 1 :]
        return normalized_url
    source_path = Path(source_reference)
    match storage_root:
        case BucketStorageRoot():
            if not source_path.is_absolute() and not source_path.is_file():
                return source_path.as_posix()  # a key under the bucket root
            return str(source_path.resolve())
        case LocalStorageRoot(path=root_path):
            resolved_source_path = _resolve_local_source_reference(source_path, root_path)
            return _local_source_identity(resolved_source_path, root_path)


def _source_artifact_directory_name(
    source_reference: Path | str,
    storage_root: StorageRoot,
    *,
    source_identifier: str | None = None,
) -> str:
    """A readable, collision-resistant directory name for one source.

    Source basenames are not identities: independent robots commonly produce
    files named ``run.mcap``. The source identity (root-relative key, or the
    absolute path/URL for sources outside the root) keeps their durable
    outputs disjoint without leaking the entire source hierarchy into the
    data root.
    """
    if source_identifier is None:
        source_identifier = _source_identity(source_reference, storage_root)
    source_path_digest = hashlib.sha256(source_identifier.encode()).hexdigest()[:12]
    source_stem = Path(str(source_reference).rstrip("/")).stem
    return f"{source_stem}-{source_path_digest}"


def _write_sync_completion_marker(marker_path: Path, completion: _SyncCompletion) -> None:
    """Atomically publish proof that the canonical episode passed validation."""
    marker_payload = {
        "source_path": completion.source_path,
        "schema_version": completion.schema_version,
        "pipeline_version": completion.pipeline_version,
    }
    if completion.reuse_witness is not None:
        marker_payload.update(
            {
                "source_digest": completion.reuse_witness.source_digest,
                "ffmpeg_version": completion.reuse_witness.ffmpeg_version,
                "transform_kind": completion.reuse_witness.transform_kind,
            }
        )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=marker_path.parent,
        prefix=f".{marker_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_marker_stream:
        json.dump(marker_payload, temporary_marker_stream, sort_keys=True)
        temporary_marker_stream.write("\n")
        temporary_marker_path = Path(temporary_marker_stream.name)
    try:
        temporary_marker_path.replace(marker_path)
    finally:
        temporary_marker_path.unlink(missing_ok=True)


def _read_sync_completion_marker(marker_path: Path) -> _SyncCompletion:
    """Parse a sync completion marker into its refined internal shape."""
    if not marker_path.is_file():
        raise FileNotFoundError(
            f"canonical episode has no sync completion marker at {marker_path}; "
            "the previous sync may have failed -- run the sync or full profile again"
        )
    try:
        marker_payload = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid sync completion marker {marker_path}: {error}") from error
    if not isinstance(marker_payload, dict):
        raise ValueError(f"invalid sync completion marker {marker_path}: expected a JSON object")
    required_values: dict[str, str] = {}
    for field_name in ("source_path", "schema_version", "pipeline_version"):
        field_value = marker_payload.get(field_name)
        if not isinstance(field_value, str) or not field_value:
            raise ValueError(
                f"invalid sync completion marker {marker_path}: "
                f"{field_name!r} must be a non-empty string"
            )
        required_values[field_name] = field_value
    return _SyncCompletion(
        source_path=required_values["source_path"],
        schema_version=required_values["schema_version"],
        pipeline_version=required_values["pipeline_version"],
        reuse_witness=_parse_sync_reuse_witness(marker_payload),
    )


def _parse_sync_reuse_witness(marker: dict[str, object]) -> _SyncReuseWitness | None:
    match marker:
        case {
            "source_digest": str(source_digest),
            "ffmpeg_version": str(ffmpeg_version),
            "transform_kind": str(kind),
        } if source_digest and ffmpeg_version:
            try:
                transform_kind = _TransformKind(kind)
            except ValueError:
                return None
            return _SyncReuseWitness(source_digest, ffmpeg_version, transform_kind)
        case _:
            return None


def _render_contact_sheets(canonical_episode: Episode, media_directory: Path) -> EnrichmentResult:
    """The built-in derived-media step: a contact sheet per camera topic.

    Each sheet lands at ``<media_directory>/<sanitized_topic>.jpg`` and is
    recorded as an ``artifact/<topic>`` measurement on the
    ``media/contact_sheet`` step. A camera with no messages gets no sheet.
    """
    sheet_artifacts: dict[str, Path] = {}
    for camera_topic in canonical_episode.cameras:
        if not any(
            info.message_count > 0
            for info in canonical_episode.channels.values()
            if info.topic == camera_topic
        ):
            continue
        frames = canonical_episode.frames(camera_topic, fps=_MEDIA_CONTACT_SHEET_FPS)
        sheet_path = media_directory / f"{_sanitize_topic(camera_topic)}.jpg"
        contact_sheet(frames, sheet_path)
        sheet_artifacts[camera_topic] = sheet_path
    return EnrichmentResult(artifacts=sheet_artifacts)


def media_contact_sheet_step_version() -> StepVersion:
    return MEDIA_CONTACT_SHEET_STEP_VERSION


def _resolve_stages(stages: Iterable[Stage] | str | None) -> frozenset[Stage]:
    """Parse the ``stages=`` boundary: profile name, explicit set, or default."""
    if stages is None:
        return RUN_PROFILES["full"]
    if isinstance(stages, str):
        return stages_for_profile(stages)
    return frozenset(Stage(stage) for stage in stages)


_ConcurrentEpisodeLimit = NewType("_ConcurrentEpisodeLimit", int)
_ConcurrentEpisodeLimit.__module__ = __name__
_CheckFunctionT = TypeVar("_CheckFunctionT", bound=CheckFunction)


def _parse_concurrent_episode_limit(max_workers: int) -> _ConcurrentEpisodeLimit:
    """Refine the public integer before the scheduler can consume it."""

    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers <= 0:
        raise ValueError("max_workers must be a positive integer")
    return _ConcurrentEpisodeLimit(max_workers)


async def _run_with_bounded_concurrency[ConcurrentInputT, ConcurrentResultT](
    inputs: Sequence[ConcurrentInputT],
    operation: Callable[[ConcurrentInputT], Awaitable[ConcurrentResultT]],
    *,
    concurrency_limit: _ConcurrentEpisodeLimit,
    on_completion: Callable[[int, ConcurrentResultT, int, int], None] | None = None,
) -> list[ConcurrentResultT]:
    """Bound admission, preserve input order, and drain cancelled siblings on failure."""
    results_by_input_index: dict[int, ConcurrentResultT] = {}
    next_input_index = 0
    input_index_by_task: dict[asyncio.Task[ConcurrentResultT], int] = {}

    async def execute_input(value: ConcurrentInputT) -> ConcurrentResultT:
        return await operation(value)

    def submit_next_input() -> None:
        nonlocal next_input_index
        if next_input_index < len(inputs):
            input_index_by_task[asyncio.create_task(execute_input(inputs[next_input_index]))] = (
                next_input_index
            )
            next_input_index += 1

    for _ in range(min(int(concurrency_limit), len(inputs))):
        submit_next_input()
    try:
        while input_index_by_task:
            completed_tasks, _ = await asyncio.wait(
                input_index_by_task, return_when=asyncio.FIRST_COMPLETED
            )
            completed_results = [
                (input_index_by_task[task], task.result())
                for task in sorted(completed_tasks, key=input_index_by_task.__getitem__)
            ]
            for task in completed_tasks:
                del input_index_by_task[task]
            for input_index, result in completed_results:
                results_by_input_index[input_index] = result
                if on_completion is not None:
                    on_completion(input_index, result, len(results_by_input_index), len(inputs))
            for _ in completed_results:
                submit_next_input()
    finally:
        for task in input_index_by_task:
            task.cancel()
        if input_index_by_task:
            drain_task = asyncio.gather(*input_index_by_task, return_exceptions=True)
            while not drain_task.done():
                try:
                    await asyncio.shield(drain_task)
                except asyncio.CancelledError:
                    continue
    return [results_by_input_index[index] for index in range(len(inputs))]


def _canonical_file_state(path: Path) -> tuple[int, int, int, int, int]:
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


@dataclass(frozen=True)
class _PreparedCanonicalEpisode:
    """Prepared canonical episode artifact, stamps, and reuse outcome."""

    source_identifier: str
    source_path: Path
    run_storage_root: StorageRoot
    canonical_path: Path
    canonical_uri: str
    stamps: EpisodeStamps
    episode_id: str
    file_state: tuple[int, int, int, int, int]
    scratch_dir: Path
    sync_reused: bool

    def unchanged_episode_id(self) -> str | None:
        """Reuse the scratch ID only while the same file remains unchanged."""
        # POSIX ctime catches rewrites that restore mtime. Windows ctime can be creation time.
        if os.name == "posix" and _canonical_file_state(self.canonical_path) == self.file_state:
            return self.episode_id
        return None


def _unsatisfiable_check_parameters(
    function: Callable[..., object],
) -> tuple[list[str], bool]:
    """Return required extras and whether a positional Episode can be supplied."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return [], True
    seen_episode = False
    sees_varargs = False
    unsatisfiable: list[str] = []
    for parameter in parameters:
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if not seen_episode:
                seen_episode = True
                continue
            if parameter.default is not inspect.Parameter.empty:
                continue
            unsatisfiable.append(parameter.name)
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            sees_varargs = True
        elif (
            parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and parameter.default is inspect.Parameter.empty
        ):
            unsatisfiable.append(parameter.name)
    return unsatisfiable, seen_episode or sees_varargs


class _RegistrationStepKind(StrEnum):
    """Registration diagnostics vocabulary, separate from manifest step kinds.

    Derived channels appear here but are not manifest steps. Keep this private
    type distinct from ``manifest.StepKind`` even though two values overlap.
    """

    CHECK = "check"
    ENRICHMENT = "enrichment"
    DERIVED_CHANNEL = "derived channel"


_STEP_EXAMPLE_BY_KIND: dict[_RegistrationStepKind, tuple[str, str]] = {
    _RegistrationStepKind.CHECK: ("hflow.CheckResult", "check"),
    _RegistrationStepKind.ENRICHMENT: ("hflow.EnrichmentResult", "enrichment"),
    _RegistrationStepKind.DERIVED_CHANNEL: ("hflow.DerivedSeries", "series"),
}


def _raise_if_step_cannot_take_only_an_episode(
    function: Callable[..., object],
    *,
    step_kind: _RegistrationStepKind,
    step_name: str,
) -> None:
    unsatisfiable, accepts_episode = _unsatisfiable_check_parameters(function)
    if accepts_episode and not unsatisfiable:
        return
    match step_kind:
        case _RegistrationStepKind.CHECK:
            decorator = '@app.check(version="1")'
        case _RegistrationStepKind.ENRICHMENT:
            decorator = '@app.enrich(version="1")'
        case _RegistrationStepKind.DERIVED_CHANNEL:
            decorator = f'@app.derive("{step_name}", version="1")'
    return_type, wrapper_suffix = _STEP_EXAMPLE_BY_KIND[step_kind]
    identifier_stem = re.sub(r"\W+", "_", step_name).strip("_")
    wrapper_name = f"{identifier_stem}_{wrapper_suffix}"
    definition_prefix = "async " if step_kind is _RegistrationStepKind.CHECK else ""
    await_prefix = "await " if step_kind is _RegistrationStepKind.CHECK else ""
    if unsatisfiable:
        sorted_names = sorted(unsatisfiable)
        bindings = ", ".join(f"{parameter_name}=..." for parameter_name in sorted_names)
        raise ValueError(
            f"{step_kind.value} {step_name!r} cannot be called with only an episode: "
            f"required parameter(s) without defaults: {', '.join(sorted_names)}. "
            "Wrap it in a function that binds them, e.g.\n\n"
            f"    {decorator}\n"
            f"    {definition_prefix}def {wrapper_name}(ep: hflow.Episode) -> {return_type}:\n"
            f"        return {await_prefix}{getattr(function, '__name__', step_name)}(ep, {bindings})\n"
        )
    if not accepts_episode:
        raise ValueError(
            f"{step_kind.value} {step_name!r} cannot accept the episode: it must take "
            "the episode as its first positional parameter, e.g.\n\n"
            f"    {decorator}\n"
            f"    {definition_prefix}def {wrapper_name}(ep: hflow.Episode) -> {return_type}:\n"
            "        ...\n"
        )


def _execute_enrichment(
    registered_enrichment: RegisteredEnrichment,
    canonical_episode: Episode,
    not_run: StepNotRun | None,
) -> EnrichmentRunReport:
    """Run one enrichment-shaped step (user enrichment or the built-in media
    step) with the shared timing/boundary/error mechanics."""
    if not_run is not None:
        return EnrichmentRunReport(enrichment=registered_enrichment, outcome=NotRun(not_run))
    outcome: EnrichmentOutcome
    started = time.perf_counter()
    try:
        returned_enrichment = registered_enrichment.function(canonical_episode)
        if isinstance(returned_enrichment, EnrichmentResult):
            outcome = Measured(returned_enrichment)
        else:
            outcome = Errored(
                f"enrichment returned {type(returned_enrichment).__name__}, "
                "expected hflow.EnrichmentResult -- wrap it: return "
                "hflow.EnrichmentResult(labels=...)"
            )
            logger.error(
                "Enrichment %s errored on episode %s: %s",
                registered_enrichment.name,
                canonical_episode.path,
                outcome.error,
            )
    except Exception as error:
        outcome = Errored(traceback.format_exc(limit=8))
        logger.error(
            "Enrichment %s errored on episode %s: %s: %s",
            registered_enrichment.name,
            canonical_episode.path,
            type(error).__name__,
            error,
        )
    duration_s = time.perf_counter() - started
    return EnrichmentRunReport(
        enrichment=registered_enrichment, outcome=outcome, duration_s=duration_s
    )


def _record_artifact_publications(
    enrichment_run: EnrichmentRunReport,
    enrichment_result: EnrichmentResult,
    publications: Sequence[ArtifactPublication],
    canonical_path: Path,
) -> None:
    """Fold one step's artifact publications into its run report.

    Published URIs are kept even when a sibling artifact fails, and a failure
    turns the step into ``PublishFailed`` so its labels are still recorded.
    """
    publication_errors: list[str] = []
    for publication in publications:
        match publication:
            case ArtifactPublished(artifact_name=artifact_name, uri=uri):
                enrichment_run.artifact_uris[artifact_name] = uri
            case ArtifactPublicationFailed():
                publication_errors.append(publication.error)
                logger.error(
                    "Enrichment %s errored on episode %s: artifact %r at %s "
                    "could not be published: %s",
                    enrichment_run.enrichment.name,
                    canonical_path,
                    publication.artifact_name,
                    publication.artifact_path,
                    publication.exception_summary,
                )
            case _ as unreachable:
                assert_never(unreachable)
    if publication_errors:
        enrichment_run.outcome = PublishFailed(
            result=enrichment_result, error="\n".join(publication_errors)
        )


def _check_run_rows(report: "ProcessReport") -> list[CheckRunRow]:
    """The catalog rows one processed episode records: every check, then every
    enrichment's labels and published artifact keys.

    One owner, so the collision guard below and the catalog append can never
    disagree about what would be written. A refused episode contributes one
    framework-owned row naming the refusal (its ``critical`` flag is what
    makes the curation views read the episode as unverified rather than ok).
    Artifact keys come from ``artifact_uris`` rather than the result's
    declared artifacts: a step whose artifact failed to publish contributes
    no key.
    """
    check_rows: list[CheckRunRow] = []
    if report.refusal_reason is not None:
        check_rows.append(
            CheckRunRow(
                check_name=CANONICAL_INTEGRITY_STEP_NAME,
                check_version=CANONICAL_INTEGRITY_STEP_VERSION,
                critical=True,
                status=CheckStatus.ERROR,
                duration_s=0.0,
                error=report.refusal_reason,
            )
        )
    check_rows.extend(
        CheckRunRow.from_result(
            check_name=run.check.name,
            check_version=run.check.version,
            critical=run.check.critical,
            status=run.status,
            duration_s=run.duration_s,
            error=run.error,
            result=run.result,
        )
        for run in report.checks
    )
    _raise_if_measurement_keys_claim_artifact_namespace(
        (row.check_name, key) for row in check_rows for key in row.measurements
    )
    for enrichment_run in report.enrichments:
        enrichment_result = enrichment_run.result
        labels: dict[str, float | int | str | bool] = (
            dict(enrichment_result.labels) if enrichment_result is not None else {}
        )
        if enrichment_result is not None:
            _raise_if_measurement_keys_claim_artifact_namespace(
                (enrichment_run.enrichment.name, key) for key in labels
            )
            labels.update(
                {
                    f"{ARTIFACT_MEASUREMENT_KEY_PREFIX}{artifact_name}": artifact_uri
                    for artifact_name, artifact_uri in enrichment_run.artifact_uris.items()
                }
            )
        check_rows.append(
            CheckRunRow(
                check_name=enrichment_run.enrichment.name,
                check_version=enrichment_run.enrichment.version,
                critical=False,
                status=enrichment_run.status,
                duration_s=enrichment_run.duration_s,
                error=enrichment_run.error,
                measurements=labels,
                tags=list(enrichment_result.tags) if enrichment_result is not None else [],
            )
        )
    return check_rows


def _raise_if_measurement_keys_claim_artifact_namespace(
    claimed: Iterable[tuple[str, str]],
) -> None:
    """Refuse a key that claims the framework's ``artifact/`` namespace.

    ``ARTIFACT_MEASUREMENT_KEY_PREFIX`` is reserved for URIs the framework
    itself publishes: this module packs them into the same measurements dict
    under that prefix, and snapshot.py exports every key under it as media.
    A user label reaching that dict under the prefix is indistinguishable
    from a real published artifact, and the ``labels.update`` merge below
    would let a real artifact of the same name silently overwrite the label.
    The enrichment call site runs before that merge, while the two are still
    told apart; the check call site runs on rows whose measurements never
    carry framework keys at all.
    """
    claimed_names = [
        f"{key!r} from {check_name!r}"
        for check_name, key in claimed
        if key.startswith(ARTIFACT_MEASUREMENT_KEY_PREFIX)
    ]
    if not claimed_names:
        return
    raise ValueError(
        f"measurement keys claim the framework's artifact/ namespace: "
        f"{'; '.join(claimed_names)}. Keys under artifact/ are reserved for the "
        "URIs the framework publishes (snapshot.py exports every such key as "
        "media), so a real artifact of the same name would silently overwrite "
        "the label. Rename the key."
    )


def _raise_if_measurement_keys_collide(check_rows: Sequence[CheckRunRow]) -> None:
    """Refuse a run in which two steps recorded the same measurement key.

    Curation ranks measurement rows per ``(episode_id, key)`` ordered by the
    owning episode's ``recorded_at`` then ``run_fingerprint``, and every step of
    ONE run shares both -- so two steps emitting one key on one episode is a
    total tie, and one row is dropped arbitrarily from ``measurements_latest``
    and therefore from the wide ``episodes`` view whose columns are enumerated
    from it. The surviving value is then attributed to whichever step the reader
    assumes.

    Keys are built from run-time topic names, so registration cannot know them;
    this is the one place a single episode's checks, enrichment labels, and
    published artifact keys are all visible together. Tags and intervals are
    deliberately unguarded: those tables carry ``check_name`` and have no
    per-key latest ranking, so two steps sharing one loses nothing.
    """
    _raise_if_measurement_keys_case_collide(key for row in check_rows for key in row.measurements)
    steps_by_key: dict[str, list[str]] = {}
    for row in check_rows:
        for key in row.measurements:
            steps_by_key.setdefault(key, []).append(row.check_name)
    collisions = {key: names for key, names in steps_by_key.items() if len(names) > 1}
    if not collisions:
        return
    described = "; ".join(
        f"{key!r} from {', '.join(repr(name) for name in names)}"
        for key, names in sorted(collisions.items())
    )
    # The caller cannot rename the built-in media step.
    producers = collisions[sorted(collisions)[0]]
    example_step = next(
        (name for name in reversed(producers) if name != MEDIA_CONTACT_SHEET_STEP_NAME),
        producers[-1],
    )
    example_function = re.sub(r"\W+", "_", example_step).strip("_") or "renamed_step"
    raise ValueError(
        f"steps recorded the same measurement key on one episode: {described}. "
        "Every step of one run shares its run_fingerprint and recorded_at, so the "
        "catalog ranks these rows as a tie and one of them silently disappears from "
        "measurements_latest and from the wide episodes view. If both steps are "
        "meant to run, give one its own key namespace; if one is a duplicate "
        "registration, drop it. Namespacing looks like:\n\n"
        f'@app.check(version="1", name={example_step!r})\n'
        f"def {example_function}(ep: hflow.Episode) -> hflow.CheckResult:\n"
        f"    result = ...  # what {example_step!r} computes today\n"
        "    return hflow.CheckResult(\n"
        f'        measurements={{f"{example_step}/{{key}}": value\n'
        "                      for key, value in result.measurements.items()},\n"
        "        observations=result.observations,\n"
        "        intervals=result.intervals,\n"
        "        tags=result.tags,\n"
        "    )\n"
    )


TestReport = ProcessReport
TestManyProgress = ProcessManyProgress
TestManyReport = ProcessManyReport


@dataclass(frozen=True)
class _PendingCheck:
    function: CheckFunction
    episode: Episode


@dataclass(frozen=True)
class _CompletedProcessing:
    report: ProcessReport


def _advance_processing(
    processing: Generator[_PendingCheck, CheckResult | None, ProcessReport],
    outcome: CheckResult | Exception | None,
) -> _PendingCheck | _CompletedProcessing:
    # Keep the episode context open across checks on the caller's event loop.
    try:
        return (
            processing.throw(outcome)
            if isinstance(outcome, Exception)
            else processing.send(outcome)
        )
    except StopIteration as completed:
        if not isinstance(completed.value, ProcessReport):
            raise TypeError("episode processing did not produce a report") from None
        return _CompletedProcessing(completed.value)


class App:
    """A named pipeline: registered checks plus transform configuration.

    :param name: Pipeline name (display and DAG identity).
    :param data_root: Local directory or supported object-store prefix where
        runs write outputs (test runs land under ``<data_root>/test-runs/``).
        ``None`` (the default) resolves from the ``HFLOW_DATA_ROOT``
        environment variable when set, else ``./data`` -- so one pipeline
        file runs unedited on a laptop, inside the runtime containers, and
        in a hosted workspace whose root the deployment injects.
    :param transform: Canonical-transform configuration.
    :param default_checks: Optional subset of ``hflow.checks.DEFAULT_CHECKS``.
        ``None`` enables the whole automatic baseline; an empty iterable
        disables it. Register pipeline-authored checks with
        ``app.check(version=...)`` instead.
    """

    def __init__(
        self,
        name: str,
        data_root: Path | str | StorageRoot | None = None,
        *,
        transform: TransformConfig | None = None,
        default_checks: Iterable[CheckFunction] | None = None,
    ) -> None:
        self.name = name
        self.storage_root = parse_storage_root(_resolve_data_root(data_root))
        self.workspace = Workspace(self.storage_root)
        self.data_root: Path | str = (
            self.storage_root.path
            if isinstance(self.storage_root, LocalStorageRoot)
            else self.storage_root.url
        )
        self.transform_config = transform if transform is not None else TransformConfig()
        self.checks: list[RegisteredCheck] = []
        self.enrichments: list[RegisteredEnrichment] = []
        self.derived: list[DerivedChannel] = []
        self.transform_override: TransformFunction | None = None
        self._canonical_integrity_cache: dict[Path, tuple[str, tuple[bool, str | None]]] = {}
        self._default_check_names: set[str] = set()
        self._register_default_checks(default_checks)

    def _yield_defaults_superseded_by_the_pipeline(self, report: "ProcessReport") -> None:
        """Filter overlapping measurements from completed defaults, retaining other evidence."""
        if not self._default_check_names:
            return
        pipeline_measurement_keys: set[str] = set()
        for run in report.checks:
            if run.check.name not in self._default_check_names and run.result is not None:
                pipeline_measurement_keys.update(run.result.measurements)
        for enrichment_run in report.enrichments:
            if enrichment_run.result is not None:
                pipeline_measurement_keys.update(enrichment_run.result.labels)
        if not pipeline_measurement_keys:
            return
        for run in report.checks:
            if run.check.name not in self._default_check_names or run.result is None:
                continue
            superseded_keys = run.result.measurements.keys() & pipeline_measurement_keys
            if not superseded_keys:
                continue
            run.result.measurements = {
                key: value
                for key, value in run.result.measurements.items()
                if key not in superseded_keys
            }
            run.result.tags.extend(f"superseded:{key}" for key in sorted(superseded_keys))

    def _canonical_integrity_verdict(
        self, canonical: _PreparedCanonicalEpisode
    ) -> tuple[bool, str | None]:
        """Reuse a verdict across retries only for the same canonical bytes."""
        path = canonical.canonical_path
        cached = self._canonical_integrity_cache.get(path)
        if cached is not None and cached[0] == canonical.unchanged_episode_id():
            return cached[1]
        verdict = verify_canonical_integrity(path)
        if canonical.unchanged_episode_id() is not None:
            self._canonical_integrity_cache[path] = canonical.episode_id, verdict
        return verdict

    def _reusable_canonical_episode(
        self,
        run_storage_root: StorageRoot,
        canonical_file_name: str,
        source_identifier: str,
        source_digest: str,
    ) -> "tuple[_SyncCompletion, Path] | None":
        """Fetch from the store because a worker mirror can outlive failed publication.

        Sync can regenerate a canonical when its marker or provenance is invalid.
        Stages that omit sync must reject the same mismatch.
        """
        if self.transform_override is not None:
            # Overrides have no version that can prove they are unchanged.
            return None
        try:
            marker_path = run_storage_root.fetch(_SYNC_COMPLETION_MARKER_NAME)
            completion = _read_sync_completion_marker(marker_path)
        except (FileNotFoundError, ValueError, OSError):
            return None
        witness = completion.reuse_witness
        if witness is None or witness.transform_kind is not _TransformKind.DEFAULT:
            return None
        if completion.source_path != source_identifier:
            return None
        if witness.source_digest != source_digest:
            return None
        if completion.schema_version != EPISODE_FORMAT_VERSION:
            return None
        if completion.pipeline_version != self.pipeline_version:
            return None
        try:
            canonical_path = run_storage_root.fetch(canonical_file_name)
        except (FileNotFoundError, OSError):
            return None
        canonical_reader = None
        try:
            canonical_reader = open_reader(canonical_path)
            canonical_stamps = stamps_from_provenance(
                dict(canonical_reader.metadata().get(METADATA_RECORD_PROVENANCE, {}))
            )
        except Exception:
            return None
        finally:
            if canonical_reader is not None:
                canonical_reader.close()
        if not completion.matches_provenance(canonical_stamps):
            return None
        if canonical_stamps.ffmpeg_version != witness.ffmpeg_version:
            return None
        if canonical_stamps.ffmpeg_version != FFMPEG_VERSION_NOT_USED:
            # Avoid downloading FFmpeg for sources that never used it.
            from hflow.ffmpeg import ffmpeg_version

            try:
                if canonical_stamps.ffmpeg_version != ffmpeg_version():
                    return None
            except Exception:
                return None
        return completion, canonical_path

    def _register_default_checks(self, default_checks: "Iterable[CheckFunction] | None") -> None:
        from hflow.checks import DEFAULT_CHECKS, _default_check_version_for_automatic_registration

        for check_function in DEFAULT_CHECKS if default_checks is None else default_checks:
            version = _default_check_version_for_automatic_registration(check_function)
            check_name = getattr(check_function, "__name__", "")
            self.check(name=check_name, version=version)(check_function)
            self._default_check_names.add(check_name)

    def _register_step(self, step: RegisteredCheck | RegisteredEnrichment) -> None:
        if not step.name:
            raise ValueError("pass name=... when registering a callable without __name__")
        is_check = isinstance(step, RegisteredCheck)
        replaces_default = is_check and step.name in self._default_check_names
        if not replaces_default and step.name in self._registered_step_stages():
            raise ValueError(f"a step named {step.name!r} is already registered")
        _raise_if_step_cannot_take_only_an_episode(
            step.function,
            step_kind=_RegistrationStepKind.CHECK if is_check else _RegistrationStepKind.ENRICHMENT,
            step_name=step.name,
        )
        if isinstance(step, RegisteredEnrichment):
            self.enrichments.append(step)
            return
        if replaces_default:
            self.checks = [check for check in self.checks if check.name != step.name]
            self._default_check_names.remove(step.name)
        self.checks.append(step)

    def _registered_step_stages(self) -> dict[str, Stage]:
        # All three share the catalog's check_name column.
        return {
            MEDIA_CONTACT_SHEET_STEP_NAME: Stage.MEDIA,
            **{registered.name: Stage.META for registered in self.checks},
            **{registered.name: Stage.LABELS for registered in self.enrichments},
        }

    def _resolve_registered_step_selection(
        self,
        step_names: Iterable[str] | None,
        enabled_stages: Iterable[Stage],
    ) -> RegisteredStepSelection:
        """Parse a registered-step request before any episode I/O.

        The returned variant preserves what was learned here, so planning and
        execution do not reinterpret ``None`` or revalidate raw names.
        """
        if step_names is None:
            return ALL_REGISTERED_STEPS
        if isinstance(step_names, str):
            raise TypeError("step_names must be an iterable of names, not one string")
        selected_step_names = frozenset(step_names)
        non_string_step_names = sorted(
            repr(step_name) for step_name in selected_step_names if not isinstance(step_name, str)
        )
        if non_string_step_names:
            raise TypeError(f"step names must be strings, got {non_string_step_names}")
        stage_by_step_name = self._registered_step_stages()
        unknown_step_names = sorted(selected_step_names - stage_by_step_name.keys())
        if unknown_step_names:
            raise ValueError(
                f"unknown step names {unknown_step_names}; registered steps: "
                f"{sorted(stage_by_step_name)}"
            )
        enabled_stage_set = frozenset(enabled_stages)
        disabled_selections = sorted(
            f"{step_name} ({stage_by_step_name[step_name].value})"
            for step_name in selected_step_names
            if stage_by_step_name[step_name] not in enabled_stage_set
        )
        if disabled_selections:
            raise ValueError(
                "selected steps belong to stages that are not enabled: "
                f"{disabled_selections}; enabled stages: "
                f"{sorted(stage.value for stage in enabled_stage_set)}"
            )
        return SelectedRegisteredSteps(selected_step_names)

    @property
    def pipeline_version(self) -> str:
        """The ``pipeline_version`` this App stamps onto episodes it processes.

        A content hash of the transform configuration plus the registered
        derived channels -- compare it against the catalog to find stale
        episodes (``hflow.stale_episodes`` / ``hflow stale``). A
        ``@app.transform`` override that computes its own derived channels
        owns its stamps; compare against a freshly stamped episode instead.
        """
        return compute_pipeline_version(
            self.transform_config,
            {channel.topic: channel.version for channel in self.derived},
        )

    def _persisted_local_source_identity(
        self,
        episode: Path | str,
        candidate_identities: tuple[str, ...],
        output_dir: Path | str | StorageRoot | None,
    ) -> str | None:
        """Recover the identity already stored in a sync-completion marker."""
        if output_dir is not None:
            candidate_run_roots = (parse_storage_root(output_dir),)
        else:
            candidate_run_roots = tuple(
                self.workspace.episodes_root.child(
                    _source_artifact_directory_name(
                        episode,
                        self.storage_root,
                        source_identifier=candidate_identity,
                    )
                )
                for candidate_identity in candidate_identities
            )

        for candidate_run_root in candidate_run_roots:
            try:
                marker_path = candidate_run_root.fetch(_SYNC_COMPLETION_MARKER_NAME)
                completion = _read_sync_completion_marker(marker_path)
            except (FileNotFoundError, ValueError, OSError):
                continue
            if completion.source_path in candidate_identities:
                return completion.source_path
        return None

    def _resolve_source_identity(
        self,
        episode: Path | str,
        *,
        output_dir: Path | str | StorageRoot | None = None,
    ) -> str:
        """Resolve identity, retaining it after a relative local source vanishes."""
        resolved_identity = _source_identity(episode, self.storage_root)
        if (
            not isinstance(self.storage_root, LocalStorageRoot)
            or Path(episode).is_absolute()
            or (isinstance(episode, str) and is_bucket_url(episode))
        ):
            return resolved_identity

        cwd_candidate, root_candidate = _local_source_candidate_paths(
            episode, self.storage_root.path
        )
        if root_candidate is None or cwd_candidate.is_file() or root_candidate.is_file():
            return resolved_identity

        root_identity = _local_source_identity(root_candidate, self.storage_root.path)
        cwd_identity = _local_source_identity(cwd_candidate, self.storage_root.path)
        candidate_identities = tuple(dict.fromkeys((root_identity, cwd_identity)))
        persisted_identity = self._persisted_local_source_identity(
            episode, candidate_identities, output_dir
        )
        # A missing relative source with no prior sync is an ingest key under the data root.
        return persisted_identity or root_identity

    def source_identity(self, episode: "Path | str") -> str:
        """The ``source_uri`` this App would record for one episode reference.

        The catalog's key for a source RECORDING, as opposed to a canonical
        episode's content-addressed ``episode_id``. References under the data
        root reduce to their root-relative key, so the same recording named
        from a host path, a container mount, or a full bucket URL yields one
        identity and therefore one run directory, one sync-completion lineage,
        and one row in ``episodes_latest``.

        For a local data root, a relative reference keeps the historical
        working-directory meaning when only that file exists, and means a
        root-relative key when only the data-root file exists. If both
        candidates exist and resolve to different files, the reference is
        ambiguous and raises :class:`ValueError` rather than silently naming
        one recording while processing the other. Once processed, its durable
        sync marker preserves that choice even if the raw file later
        disappears; without either a file or a prior marker, a relative
        reference is treated as a data-root key.

        Public because asking "what will this be called in the catalog?"
        without processing anything is exactly what a planner does
        (:mod:`hflow.stage_planning`), and computing it a second way is how a
        planner ends up querying for rows that were filed under another name.
        """
        return self._resolve_source_identity(episode)

    def manifest(self) -> PipelineManifest:
        """This pipeline's JSON-able description: step names, explicit
        versions, gate flags, resource requirements, and version stamps.

        The metadata a pipeline crosses a control boundary as (`hflow
        manifest` on the CLI): a service can display, diff, and validate
        pipelines from it without holding the code. Producing it still imports
        the executable pipeline declarations, so generate it in the pipeline
        author's own environment and treat the result as the author's claims.
        """
        from hflow import __version__
        from hflow.format import EPISODE_FORMAT_VERSION

        return PipelineManifest(
            pipeline_name=self.name,
            hflow_version=__version__,
            schema_version=EPISODE_FORMAT_VERSION,
            pipeline_version=self.pipeline_version,
            checks=tuple(
                StepManifest.from_registered_check(registered) for registered in self.checks
            ),
            enrichments=tuple(
                StepManifest.from_registered_enrichment(registered)
                for registered in self.enrichments
            ),
            derived_channels=tuple(
                DerivedChannelManifest(topic=channel.topic, version=channel.version)
                for channel in self.derived
            ),
            has_transform_override=self.transform_override is not None,
        )

    def check(
        self,
        *,
        version: str,
        name: str | None = None,
        critical: bool = False,
        requires: Iterable[str] | None = None,
        gate: Gate | None = None,
    ) -> Callable[[_CheckFunctionT], _CheckFunctionT]:
        """Register a check returning an awaitable ``hflow.steps.CheckResult``.

        Use ``async def`` and await I/O. HFlow awaits checks on the caller's
        event loop; blocking work must be explicitly offloaded with
        ``hflow.asyncio_utils.run_blocking``.

        ``gate`` attaches a pass/fail policy the runner evaluates over the
        measurements this check returns, so a built-in that records evidence
        only can gate without being rewritten. HFlow ships recommended gates
        as values (``hflow.checks.RECOMMENDED_CAMERA_INTEGRITY``); pass one, or
        a copy with your own numbers. Combined with ``critical=True`` a failing
        gate quarantines; without it, the run proceeds with a ``failed:`` tag.
        The runner attaches verdict and policy tags to its invocation result,
        without changing the check's returned verdict or tags.

        ``version`` is the author's compatibility promise for the check's
        behavior. Bump it whenever code or configuration changes in a way that
        makes old and new results no longer comparable.
        """
        step_version = parse_step_version(version)

        def register(function: _CheckFunctionT) -> _CheckFunctionT:
            check_name = name if name is not None else getattr(function, "__name__", "")
            if gate is not None and not isinstance(gate, Gate):
                raise ValueError(
                    f"check {check_name!r} was registered with gate="
                    f"{type(gate).__name__}, expected an hflow.Gate -- a gate is a value "
                    "you build once and pass in, e.g.\n\n"
                    '    @app.check(version="1", critical=True, '
                    "gate=hflow.checks.RECOMMENDED_CAMERA_INTEGRITY)\n"
                    f"    async def {check_name}(ep: hflow.Episode) -> hflow.CheckResult:\n"
                    "        return await hflow.checks.camera_frame_stats(ep)\n"
                )
            self._register_step(
                RegisteredCheck(
                    name=check_name,
                    function=function,
                    critical=critical,
                    requires=frozenset(requires) if requires is not None else frozenset(),
                    version=step_version,
                    gate=gate,
                )
            )
            return function

        return register

    def enrich(
        self,
        *,
        version: str,
        name: str | None = None,
        requires: Iterable[str] | None = None,
    ) -> Callable[[EnrichmentFunction], EnrichmentFunction]:
        """Register an enrichment. See ``hflow.steps.EnrichmentResult``.

        Enrichments run after every check and never on a quarantined episode
        (the gate semantics: no enrichment spend on bad data). ``version`` is
        the author's compatibility promise for the enrichment's outputs.
        """
        step_version = parse_step_version(version)

        def register(function: EnrichmentFunction) -> EnrichmentFunction:
            self._register_step(
                RegisteredEnrichment(
                    name=name if name is not None else getattr(function, "__name__", ""),
                    function=function,
                    requires=frozenset(requires) if requires is not None else frozenset(),
                    version=step_version,
                )
            )
            return function

        return register

    def derive(self, topic: str, *, version: str) -> Callable[[DerivedFunction], DerivedFunction]:
        """Register a derived-signal function: ``(Episode) -> DerivedSeries``.

        The function is computed over the SOURCE episode during
        :meth:`process` (before the canonical transform; ``Episode`` works on
        pre-canonical files for state channels) and its series is written as a
        new JSON channel on ``topic`` in the canonical file. Build series with
        ``hflow.to_grid`` or construct a ``DerivedSeries`` directly. Bump the
        explicit ``version`` when old and new derived samples are no longer
        compatible.
        """
        if not topic:
            raise ValueError(f"derived channel topic must not be empty, got {topic!r}")
        step_version = parse_step_version(version)

        def register(function: DerivedFunction) -> DerivedFunction:
            if any(registered.topic == topic for registered in self.derived):
                raise ValueError(f"a derived channel for topic {topic!r} is already registered")
            _raise_if_step_cannot_take_only_an_episode(
                function,
                step_kind=_RegistrationStepKind.DERIVED_CHANNEL,
                step_name=topic,
            )
            self.derived.append(
                DerivedChannel(
                    topic=topic,
                    function=function,
                    version=step_version,
                )
            )
            return function

        return register

    def transform(self, function: TransformFunction) -> TransformFunction:
        """Replace the default canonical transform (at most one override).

        The override is called as ``function(source, output, config)`` and
        must return the :class:`EpisodeStamps` it wrote. Contract: it must
        still end by calling :func:`write_canonical_episode` so every
        downstream contract (canonical video, chunk groups, ``provenance/v1``)
        holds. The override receives no derived plumbing -- :meth:`process`
        auto-computes and passes ``derived=`` only for the DEFAULT transform;
        an override that wants derived channels calls
        ``write_canonical_episode(derived=...)`` itself.
        """
        if self.transform_override is not None:
            raise ValueError("a transform override is already registered (at most one)")
        self.transform_override = function
        return function

    def _fetch_source(self, episode: Path | str) -> Path:
        """Resolve a source reference to a readable local file.

        Accepted forms: a full bucket URL (fetched through the data root's
        mirror when it lives under the root), an absolute local path, and a
        relative reference resolved across the working directory and data
        root. Two distinct local files at that relative reference are
        ambiguous and refused. For bucket roots, a non-local relative
        reference is a key under the bucket prefix.
        """
        if isinstance(episode, str) and is_bucket_url(episode):
            normalized_url = episode.rstrip("/")
            if isinstance(self.storage_root, BucketStorageRoot) and normalized_url.startswith(
                self.storage_root.url + "/"
            ):
                return self.storage_root.fetch(normalized_url[len(self.storage_root.url) + 1 :])
            return fetch_uri(normalized_url)
        episode_path = Path(episode)
        match self.storage_root:
            case LocalStorageRoot(path=root_path):
                candidate = _resolve_local_source_reference(episode_path, root_path)
                if candidate.is_file():
                    return candidate
            case BucketStorageRoot() as bucket_root:
                if episode_path.is_file():
                    return episode_path
                if not episode_path.is_absolute():
                    return bucket_root.fetch(episode_path.as_posix())
        raise SourceNotFound(
            f"episode {str(episode)!r} not found: not an existing local file, and not "
            f"a key under the data root {self.storage_root}"
        )

    def _resolve_process_selection(
        self,
        stages: Iterable[Stage] | str | None,
        step_names: Iterable[str] | None,
    ) -> ProcessSelection:
        enabled_stages = _resolve_stages(stages)
        return ProcessSelection(
            enabled_stages, self._resolve_registered_step_selection(step_names, enabled_stages)
        )

    def _ordered_checks(self) -> list[RegisteredCheck]:
        # Run user checks before equally costly defaults so they can supersede duplicate work.
        return sorted(
            self.checks,
            key=lambda registered: (
                bool(registered.requires),
                registered.name in self._default_check_names,
            ),
        )

    def _ordered_enrichments(self) -> list[RegisteredEnrichment]:
        return sorted(
            self.enrichments,
            key=lambda registered: bool(registered.requires),
        )

    async def test(
        self,
        episode: Path | str,
        *,
        output_dir: Path | str | StorageRoot | None = None,
        verbose: bool = True,
        record: bool = False,
        stages: Iterable[Stage] | str | None = None,
        step_names: Iterable[str] | None = None,
    ) -> TestReport:
        """The dev loop: run the whole pipeline on one episode, in-process.

        A thin wrapper over :meth:`process` that defaults to
        ``<data_root>/test-runs/<stem>-<source-identity-hash>/``, prints the
        summary, and does NOT
        record to the catalog -- iterating on a check should not pollute it.
        Pass ``record=True`` to append the run (idempotent per episode
        content and step versions). ``stages`` selects a run profile or an
        explicit stage set, exactly as in :meth:`process`. ``step_names``
        optionally limits execution to named registered steps within those
        stages.
        """
        return await self.process(
            episode,
            output_dir=(
                output_dir
                if output_dir is not None
                else self.workspace.test_runs_root.child(
                    await run_blocking(_source_artifact_directory_name, episode, self.storage_root)
                )
            ),
            verbose=verbose,
            record=record,
            stages=stages,
            step_names=step_names,
        )

    async def test_many(
        self,
        episodes: Iterable[Path | str],
        *,
        max_workers: int = 1,
        verbose: bool = False,
        record: bool = False,
        stages: Iterable[Stage] | str | None = None,
        step_names: Iterable[str] | None = None,
        on_progress: Callable[[TestManyProgress], None] | None = None,
    ) -> TestManyReport:
        """Run the in-process dev loop over distinct episodes with bounded concurrency.

        A thin adapter over :meth:`process_many` with :meth:`test` defaults:
        outputs land under ``<data_root>/test-runs/`` and catalog recording is
        disabled unless requested. Ordering, concurrency, progress, and failure
        semantics are those of :meth:`process_many`. Use that production-facing
        API for embedded workers and batch jobs.
        """
        return await self.process_many(
            episodes,
            output_dir=self.workspace.test_runs_root,
            max_workers=max_workers,
            verbose=verbose,
            record=record,
            stages=stages,
            step_names=step_names,
            on_progress=on_progress,
        )

    async def process_many(
        self,
        episodes: Iterable[Path | str],
        *,
        output_dir: Path | str | StorageRoot | None = None,
        max_workers: int = 1,
        verbose: bool = False,
        record: bool = True,
        stages: Iterable[Stage] | str | None = None,
        step_names: Iterable[str] | None = None,
        orchestrator_run_id: str | None = None,
        on_progress: Callable[[ProcessManyProgress], None] | None = None,
    ) -> ProcessManyReport:
        """Process distinct episodes in-process, with bounded async concurrency.

        Each episode uses :meth:`process`, including catalog recording by
        default. ``output_dir`` is a batch root: every source gets its own
        ``<stem>-<source-identity-hash>/`` subdirectory. Omit it to use
        ``<data_root>/episodes/``. Duplicate source identities are refused.
        Stage and step selection is resolved once before processing begins.

        For a stateless worker, use a caller-owned temporary local ``data_root``
        and ``record=False``. Disabling recording only suppresses catalog appends:
        canonical files, scratch files, artifacts, and existing catalog reads
        retain :meth:`process` semantics. No files are automatically removed;
        collect results and required artifacts before cleaning up the workspace.

        Reports preserve input order. At most ``max_workers`` episodes are
        submitted at once, sharing this application's registered functions and
        their state; check callbacks must offload blocking work explicitly. Do not change registrations during a batch.
        ``on_progress`` runs on the caller's event loop after each
        completion, with the original input index. ``verbose=False`` avoids
        interleaved summaries from concurrent episodes.

        Check and enrichment errors remain in each :class:`ProcessReport` and
        do not abort the batch; inspect ``has_errors`` as well as quality
        verdicts. Exceptions outside those per-step outcomes, such as source
        preparation, transform, or callback failures, stop new submissions,
        cancel active checks, drain started blocking work, and raise to the caller. Completed
        files and catalog appends are not rolled back.
        This method provides no automatic retries, scheduling, or durable job
        state; the caller owns those policies and any partial results it keeps
        through ``on_progress``. ``orchestrator_run_id`` is passed to each
        episode's catalog append when recording is enabled.
        """

        if isinstance(episodes, Path | str):
            raise TypeError("episodes must be an iterable of episode paths, not one path")
        concurrency_limit = _parse_concurrent_episode_limit(max_workers)
        if isinstance(step_names, str):
            raise TypeError("step_names must be an iterable of names, not one string")
        if on_progress is not None and not callable(on_progress):
            raise TypeError("on_progress must be callable")

        episode_references = tuple(episodes)
        if not episode_references:
            return ProcessManyReport(reports=())

        selection = self._resolve_process_selection(stages, step_names)

        def validate_source_identities() -> None:
            source_reference_by_identity: dict[str, Path | str] = {}
            for episode_reference in episode_references:
                source_identity = self.source_identity(episode_reference)
                previous_reference = source_reference_by_identity.get(source_identity)
                if previous_reference is not None:
                    raise ValueError(
                        f"duplicate episode source identity {source_identity!r}: "
                        f"{str(previous_reference)!r} and {str(episode_reference)!r}"
                    )
                source_reference_by_identity[source_identity] = episode_reference

        await run_blocking(validate_source_identities)

        batch_storage_root = parse_storage_root(output_dir) if output_dir is not None else None

        async def process_episode(episode_reference: Path | str) -> ProcessReport:
            return await self._process_selected(
                episode_reference,
                selection,
                output_dir=(
                    batch_storage_root.child(
                        await run_blocking(
                            _source_artifact_directory_name, episode_reference, self.storage_root
                        )
                    )
                    if batch_storage_root is not None
                    else None
                ),
                verbose=verbose,
                record=record,
                orchestrator_run_id=orchestrator_run_id,
            )

        def report_completion(
            input_index: int,
            report: ProcessReport,
            completed_count: int,
            total_count: int,
        ) -> None:
            if on_progress is not None:
                on_progress(
                    ProcessManyProgress(
                        input_index=input_index,
                        completed_count=completed_count,
                        total_count=total_count,
                        report=report,
                    )
                )

        if concurrency_limit == 1:
            sequential_reports: list[ProcessReport] = []
            for input_index, episode_reference in enumerate(episode_references):
                report = await process_episode(episode_reference)
                sequential_reports.append(report)
                report_completion(
                    input_index,
                    report,
                    len(sequential_reports),
                    len(episode_references),
                )
            return ProcessManyReport(reports=tuple(sequential_reports))
        reports = await _run_with_bounded_concurrency(
            episode_references,
            process_episode,
            concurrency_limit=concurrency_limit,
            on_completion=report_completion,
        )
        return ProcessManyReport(reports=tuple(reports))

    def run(
        self,
        pipeline_file: Path | str | None = None,
        *,
        bundle_dir: Path | str | None = None,
        hflow_source: Path | str | None = None,
        requirements_file: Path | str | None = None,
        wait_timeout_s: float = 300.0,
    ) -> "BundlePaths":
        """Provision the Compose runtime for this pipeline (Docker mode).

        Renders the runtime bundle into ``<data_root>/runtime`` (or
        ``bundle_dir``), starts it with ``docker compose up -d``, waits until
        Airflow reports healthy, and prints the UI URL, credentials, and
        ingest DAG id. The first start pulls images and builds the user venv
        (minutes); later starts reuse both.

        ``pipeline_file`` defaults to the executing script (the file that
        defines this App): call ``app.run()`` under an ``if __name__ ==
        "__main__":`` guard, because the runtime re-imports the same file to
        load the App -- an unguarded ``run()`` would start the runtime from
        inside its own worker. In notebooks/REPLs there is no script file, so
        pass ``pipeline_file=`` explicitly.
        """
        from hflow.runtime import RuntimeConfig, infer_hflow_source
        from hflow.runtime._lifecycle import start_runtime, started_summary

        app_variable = "app"
        if pipeline_file is None:
            main_module = sys.modules.get("__main__")
            main_file = getattr(main_module, "__file__", None)
            if main_file is None:
                raise RuntimeError(
                    "app.run() cannot infer the pipeline file: __main__ has no __file__ "
                    "(interactive or notebook session). Save the pipeline as a .py file "
                    "and pass app.run(pipeline_file='path/to/pipeline.py')."
                )
            pipeline_file = Path(main_file)
            for module_variable, value in vars(main_module).items():
                if value is self:
                    app_variable = module_variable
                    break

        resolved_source = Path(hflow_source) if hflow_source is not None else infer_hflow_source()
        config = RuntimeConfig(
            pipeline_file=Path(pipeline_file),
            data_root=(
                self.storage_root.path
                if isinstance(self.storage_root, LocalStorageRoot)
                else self.storage_root.url
            ),
            app_variable=app_variable,
            requirements_file=Path(requirements_file) if requirements_file is not None else None,
            hflow_source=resolved_source,
        )
        default_bundle_dir = (
            self.storage_root.path / RUNTIME_BUNDLE_DIRECTORY_NAME
            if isinstance(self.storage_root, LocalStorageRoot)
            else Path(RUNTIME_BUNDLE_DIRECTORY_NAME)
        )
        resolved_bundle_dir = Path(bundle_dir) if bundle_dir is not None else default_bundle_dir
        paths, _ = start_runtime(
            config,
            resolved_bundle_dir,
            wait_timeout_s=wait_timeout_s,
            on_progress=lambda event: print(event, file=sys.stderr),
        )
        print(started_summary(paths))
        return paths

    async def process(
        self,
        episode: Path | str,
        *,
        output_dir: Path | str | StorageRoot | None = None,
        verbose: bool = False,
        record: bool = True,
        stages: Iterable[Stage] | str | None = None,
        step_names: Iterable[str] | None = None,
        quarantine_history: QuarantineHistory | None = None,
        orchestrator_run_id: str | None = None,
        execution_id: str | None = None,
    ) -> ProcessReport:
        """Process one episode through the enabled stages of the stage
        graph: transform to canonical (``sync``), run checks with gate
        semantics (``meta``), run enrichments (``labels``), render derived
        media (``media``), and record whatever the enabled stages produced
        to the catalog.

        This is the operation the ingest DAG maps over episodes;
        :meth:`test` wraps it for the dev loop. Outputs land under
        ``<data_root>/episodes/<stem>-<source-identity-hash>/`` unless
        ``output_dir`` is given.

        Check and enrichment execution errors, including artifact publication
        failures, are logged at ERROR level independently of ``verbose``.
        They remain in the returned report without raising or quarantining
        the episode. ``verbose=True`` additionally prints the full summary.

        ``stages`` is a run-profile name (see ``hflow.RUN_PROFILES``), an
        explicit stage set, or ``None`` for the full profile. Without
        ``sync``, the canonical file must already exist in the run dir and
        stamps are reconstructed from its own provenance record. Without
        ``meta``, the quarantine gate for ``labels``/``media`` comes from the
        episode's latest cataloged state (no catalog = no known quarantine).

        ``step_names`` optionally selects registered checks, enrichments, or
        the built-in ``media/contact_sheet`` step within the enabled stages.
        ``None`` preserves the complete stage behavior; an empty iterable runs
        no registered steps. Unknown names and names belonging to disabled
        stages are refused before source or canonical episode I/O. Unselected
        steps produce no run rows, so they remain eligible for a later pass.

        ``quarantine_history`` is that gate's catalog reader, open across a
        whole batch so a stage does not re-sync and re-open the catalog once
        per episode; omit it and this call opens one for itself.

        ``sync`` reuses the canonical episode it already produced when the
        source bytes, the pipeline version, the format version and the ffmpeg
        build all match what the last completed sync recorded -- transcoding
        the same recording twice cannot produce different output, and it is
        the most expensive thing here. Any doubt transcodes again. Deleting
        the run directory's ``.sync-complete.json`` forces that, and is the
        supported way to ask for it.

        ``orchestrator_run_id`` records which orchestrated run produced the
        row, so "which run wrote this" is answerable from the catalog alone.
        Named for the role rather than for a scheduler: the generated Airflow
        DAGs pass their stage sub-DAG's own run id, which is the id the runs
        API reports for that stage, and another backend would pass its own
        equivalent. The dev loop passes nothing and records NULL. Provenance
        only, never part of any identity hash (see
        :meth:`hflow.catalog.Catalog.append_episode`).

        ``execution_id`` optionally identifies a catalog append across delayed
        retries, independently of intervening runs. Persist it before the first
        attempt and reuse it only for retries of that execution. Without it,
        consecutive identical outcomes deduplicate and a recurring outcome
        after another append becomes current again.

        Check callbacks must return awaitable results. Transform, enrichment,
        media, and catalog phases run off the event loop. Cancellation stops
        checks and drains started blocking work before closing the episode;
        completed files and catalog appends are not rolled back.
        """
        return await self._process_selected(
            episode,
            self._resolve_process_selection(stages, step_names),
            output_dir=output_dir,
            verbose=verbose,
            record=record,
            quarantine_history=quarantine_history,
            orchestrator_run_id=orchestrator_run_id,
            execution_id=execution_id,
        )

    async def _process_selected(
        self,
        episode: Path | str,
        selection: ProcessSelection,
        *,
        output_dir: Path | str | StorageRoot | None = None,
        verbose: bool = False,
        record: bool = True,
        quarantine_history: QuarantineHistory | None = None,
        orchestrator_run_id: str | None = None,
        execution_id: str | None = None,
    ) -> ProcessReport:
        processing = self._process_steps(
            episode,
            selection,
            output_dir=output_dir,
            verbose=verbose,
            record=record,
            quarantine_history=quarantine_history,
            orchestrator_run_id=orchestrator_run_id,
            execution_id=execution_id,
        )
        check_outcome: CheckResult | Exception | None = None
        try:
            while True:
                step = await run_blocking(_advance_processing, processing, check_outcome)
                if isinstance(step, _CompletedProcessing):
                    return step.report
                try:
                    check_outcome = await step.function(step.episode)
                except Exception as error:
                    check_outcome = error
        finally:
            await run_blocking(processing.close)

    @contextmanager
    def _prepare_canonical_episode(
        self,
        episode: Path | str,
        *,
        output_dir: Path | str | StorageRoot | None,
        enabled_stages: frozenset[Stage],
    ) -> Generator[tuple[_PreparedCanonicalEpisode, Episode]]:
        """Prepare, reuse, or fetch the canonical episode and keep its reader open."""
        source_identifier = self._resolve_source_identity(episode, output_dir=output_dir)
        if Stage.SYNC in enabled_stages:
            source_path = self._fetch_source(episode)  # the transform reads it
        else:
            # Relabeling on a fresh worker must work after the raw source has been removed.
            source_path = Path(str(episode).rstrip("/"))

        run_storage_root = (
            parse_storage_root(output_dir)
            if output_dir is not None
            else self.workspace.episodes_root.child(
                _source_artifact_directory_name(
                    episode,
                    self.storage_root,
                    source_identifier=source_identifier,
                )
            )
        )
        run_dir = run_storage_root.workspace
        run_dir.mkdir(parents=True, exist_ok=True)
        canonical_file_name = f"{source_path.stem}.canonical.mcap"
        canonical_path = run_dir / canonical_file_name
        scratch_root = run_dir / "scratch"
        sync_completion_marker_path = run_dir / _SYNC_COMPLETION_MARKER_NAME

        stamps: EpisodeStamps | None = None
        sync_completion: _SyncCompletion | None = None
        source_digest: str | None = None
        reused_canonical = False
        if Stage.SYNC in enabled_stages:
            source_digest = f"sha256:{sha256_hex_of_file(source_path)}"
            reusable = self._reusable_canonical_episode(
                run_storage_root, canonical_file_name, source_identifier, source_digest
            )
            if reusable is not None:
                sync_completion, canonical_path = reusable
                reused_canonical = True
        if Stage.SYNC in enabled_stages and not reused_canonical:
            # A failed rewrite must leave no proof that the previous canonical belongs to this run.
            run_storage_root.delete(_SYNC_COMPLETION_MARKER_NAME)
            if self.transform_override is not None:
                stamps = self.transform_override(source_path, canonical_path, self.transform_config)
                if not isinstance(stamps, EpisodeStamps):
                    raise TypeError(
                        f"transform override returned {type(stamps).__name__}, expected "
                        "hflow.EpisodeStamps -- return the stamps from write_canonical_episode"
                    )
            else:
                derived_series: list[tuple[str, DerivedSeries, str]] = []
                if self.derived:
                    with Episode(source_path) as source_episode:
                        for derived_channel in self.derived:
                            returned_series = derived_channel.function(source_episode)
                            if not isinstance(returned_series, DerivedSeries):
                                raise TypeError(
                                    f"derived function for topic {derived_channel.topic!r} "
                                    f"returned {type(returned_series).__name__}, expected "
                                    "hflow.DerivedSeries -- build one with hflow.to_grid(...)"
                                )
                            derived_series.append(
                                (derived_channel.topic, returned_series, derived_channel.version)
                            )
                stamps = write_canonical_episode(
                    source_path,
                    canonical_path,
                    self.transform_config,
                    source_uri=source_identifier,
                    derived=derived_series or None,
                )
            if scratch_root.exists():
                shutil.rmtree(scratch_root)
            self._canonical_integrity_cache.pop(canonical_path, None)
        elif not reused_canonical:
            try:
                canonical_path = run_storage_root.fetch(canonical_file_name)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"stage set {sorted(stage.value for stage in enabled_stages)} omits "
                    f"'{Stage.SYNC}' but no canonical episode exists at {canonical_path} -- "
                    "run the full or sync profile first"
                ) from error
            try:
                sync_completion_marker_path = run_storage_root.fetch(_SYNC_COMPLETION_MARKER_NAME)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    "canonical episode has no sync completion marker at "
                    f"{run_storage_root.uri_for(_SYNC_COMPLETION_MARKER_NAME)}; "
                    "the previous sync may have failed -- run the sync or full profile again"
                ) from error
            sync_completion = _read_sync_completion_marker(sync_completion_marker_path)
            if sync_completion.source_path != source_identifier:
                raise ValueError(
                    f"sync completion marker {sync_completion_marker_path} belongs to "
                    f"{sync_completion.source_path!r}, not {source_identifier!r}; "
                    "run the sync or full profile again"
                )

        # A fresh bucket fetch can change canonical bytes within the same run directory.
        file_state = _canonical_file_state(canonical_path)
        episode_id = content_episode_id(canonical_path)
        scratch_dir = scratch_root / episode_id

        with Episode._for_canonical(canonical_path, workdir=scratch_dir) as canonical_episode:
            canonical_stamps = stamps_from_provenance(canonical_episode.metadata)
            if stamps is None:
                stamps = canonical_stamps
                assert sync_completion is not None
                if not sync_completion.matches_provenance(stamps):
                    raise ValueError(
                        f"sync completion marker {sync_completion_marker_path} does not "
                        "match the canonical episode's provenance; run the sync or full "
                        "profile again"
                    )
            elif stamps != canonical_stamps:
                raise ValueError(
                    "transform returned stamps that do not match the canonical episode's "
                    "provenance record"
                )

            # Publishing an unchanged canonical would re-upload the entire file.
            if Stage.SYNC in enabled_stages and not reused_canonical:
                assert source_digest is not None
                canonical_uri = run_storage_root.publish(canonical_path, canonical_file_name)
                _write_sync_completion_marker(
                    sync_completion_marker_path,
                    _SyncCompletion(
                        source_path=source_identifier,
                        schema_version=stamps.schema_version,
                        pipeline_version=stamps.pipeline_version,
                        reuse_witness=_SyncReuseWitness(
                            source_digest=source_digest,
                            ffmpeg_version=stamps.ffmpeg_version,
                            transform_kind=(
                                _TransformKind.OVERRIDE
                                if self.transform_override is not None
                                else _TransformKind.DEFAULT
                            ),
                        ),
                    ),
                )
                run_storage_root.publish(sync_completion_marker_path, _SYNC_COMPLETION_MARKER_NAME)
            else:
                canonical_uri = run_storage_root.uri_for(canonical_file_name)

            yield (
                _PreparedCanonicalEpisode(
                    source_identifier=source_identifier,
                    source_path=source_path,
                    run_storage_root=run_storage_root,
                    canonical_path=canonical_path,
                    canonical_uri=canonical_uri,
                    stamps=stamps,
                    episode_id=episode_id,
                    file_state=file_state,
                    scratch_dir=scratch_dir,
                    sync_reused=reused_canonical,
                ),
                canonical_episode,
            )

    def _process_steps(
        self,
        episode: Path | str,
        selection: ProcessSelection,
        *,
        output_dir: Path | str | StorageRoot | None,
        verbose: bool,
        record: bool,
        quarantine_history: QuarantineHistory | None,
        orchestrator_run_id: str | None,
        execution_id: str | None,
    ) -> Generator[_PendingCheck, CheckResult | None, ProcessReport]:
        """Yield checks while retaining one blocking engine for all pipeline phases."""
        enabled_stages = selection.stages
        with self._prepare_canonical_episode(
            episode,
            output_dir=output_dir,
            enabled_stages=enabled_stages,
        ) as (prepared_canonical, canonical_episode):
            source_identifier = prepared_canonical.source_identifier
            source_path = prepared_canonical.source_path
            run_storage_root = prepared_canonical.run_storage_root
            run_dir = run_storage_root.workspace
            canonical_path = prepared_canonical.canonical_path
            canonical_uri = prepared_canonical.canonical_uri
            stamps = prepared_canonical.stamps
            episode_id = prepared_canonical.episode_id
            scratch_dir = prepared_canonical.scratch_dir

            report = ProcessReport(
                source_path=source_path,
                canonical_path=canonical_path,
                stamps=stamps,
                stages_run=enabled_stages,
                sync_reused=prepared_canonical.sync_reused,
            )

            checks_to_run = [
                check
                for check in self._ordered_checks()
                if selection.includes(Stage.META, check.name)
            ]
            enrichments_to_run = [
                enrichment
                for enrichment in self._ordered_enrichments()
                if selection.includes(Stage.LABELS, enrichment.name)
            ]
            media_will_run = selection.includes(
                Stage.MEDIA, MEDIA_CONTACT_SHEET_STEP_NAME
            ) and bool(canonical_episode.cameras)
            if checks_to_run or enrichments_to_run or media_will_run:
                # Verify once before the first consumer. A sync-only run needs no second read.
                is_intact, refusal_reason = self._canonical_integrity_verdict(prepared_canonical)
                if not is_intact:
                    assert refusal_reason is not None
                    report.refusal_reason = refusal_reason
                    checks_to_run = []
                    enrichments_to_run = []
                    media_will_run = False
            pipeline_emitted_keys: set[str] = set()
            from hflow.checks import (
                _DEFAULT_KEY_FACTS,
                _automatic_camera_frame_stats,
                camera_frame_stats,
            )

            partial_meta_run = selection.partial_meta_run
            # Custom steps can share the complete camera signal instrument.
            defaults_only = not enrichments_to_run and all(
                check.name in self._default_check_names for check in checks_to_run
            )

            for registered in checks_to_run:
                # Keep diagnostic measurements from defaults even on quarantined episodes.
                if report.quarantined and registered.name not in self._default_check_names:
                    report.checks.append(
                        CheckRunReport(
                            check=registered,
                            outcome=NotRun(SkippedByQuarantine(tuple(report.quarantine_tags))),
                        )
                    )
                    continue
                # Skip predictable duplicate work before paying for video decoding.
                if registered.name in self._default_check_names and pipeline_emitted_keys:
                    pattern = _DEFAULT_KEY_FACTS.get(registered.function)
                    if pattern is not None:
                        predicted = pattern(canonical_episode)
                        superseded_keys = sorted(predicted & pipeline_emitted_keys)
                        if superseded_keys:
                            report.checks.append(
                                CheckRunReport(
                                    check=registered,
                                    outcome=NotRun(
                                        SupersededByPipeline(superseded_keys=tuple(superseded_keys))
                                    ),
                                )
                            )
                            continue
                outcome: CheckOutcome
                started = time.perf_counter()
                try:
                    function = registered.function
                    if defaults_only and function is camera_frame_stats:
                        # Partial runs can inherit quarantine, so eager rendering would be unsafe.
                        prepare_media = (
                            media_will_run
                            and not partial_meta_run
                            and not any(check.critical for check in checks_to_run)
                        )
                        function = partial(
                            _automatic_camera_frame_stats,
                            sample_fps=_MEDIA_CONTACT_SHEET_FPS if prepare_media else None,
                        )
                    returned = yield _PendingCheck(function, canonical_episode)
                    if isinstance(returned, CheckResult):
                        # Gates and tags belong to this invocation even if the check reuses its result.
                        outcome = Measured(replace(returned, tags=list(returned.tags)))
                    else:
                        outcome = Errored(
                            f"check returned {type(returned).__name__}, expected "
                            "hflow.CheckResult -- wrap it: return hflow.CheckResult("
                            "measurements=...)"
                        )
                        logger.error(
                            "Check %s errored on episode %s: %s",
                            registered.name,
                            canonical_episode.path,
                            outcome.error,
                        )
                except Exception as error:
                    outcome = Errored(traceback.format_exc(limit=8))
                    logger.error(
                        "Check %s errored on episode %s: %s: %s",
                        registered.name,
                        canonical_episode.path,
                        type(error).__name__,
                        error,
                    )
                duration_s = time.perf_counter() - started
                run = CheckRunReport(check=registered, outcome=outcome, duration_s=duration_s)
                report.checks.append(run)
                quarantine_tag = apply_check_decision(run)
                if quarantine_tag is not None:
                    report.quarantine_tags.append(quarantine_tag)
                if run.result is not None and registered.name not in self._default_check_names:
                    pipeline_emitted_keys.update(run.result.measurements)

            if needs_prior_quarantine_tags(report.checks, partial_meta_run=partial_meta_run):
                if quarantine_history is not None:
                    carried_tags = quarantine_history.quarantine_tags(episode_id)
                else:
                    with QuarantineHistory(self.workspace.catalog_root) as history:
                        carried_tags = history.quarantine_tags(episode_id)
                report.quarantine_tags = reconcile_quarantine_tags(
                    carried_tags,
                    report.quarantine_tags,
                    report.checks,
                    partial_meta_run=partial_meta_run,
                )
            quarantine_skip = (
                SkippedByQuarantine(tuple(report.quarantine_tags)) if report.quarantined else None
            )

            for registered_enrichment in enrichments_to_run:
                report.enrichments.append(
                    _execute_enrichment(registered_enrichment, canonical_episode, quarantine_skip)
                )

            if media_will_run:
                media_directory = run_dir / "media"

                def render_contact_sheets(media_episode: Episode) -> EnrichmentResult:
                    return _render_contact_sheets(media_episode, media_directory)

                media_step = RegisteredEnrichment(
                    name=MEDIA_CONTACT_SHEET_STEP_NAME,
                    function=render_contact_sheets,
                    requires=frozenset(),
                    version=media_contact_sheet_step_version(),
                )
                report.enrichments.append(
                    _execute_enrichment(media_step, canonical_episode, quarantine_skip)
                )

            episode_metadata = dict(canonical_episode.metadata)
            episode_time_bounds = canonical_episode.time_bounds

        for enrichment_run in report.enrichments:
            enrichment_result = enrichment_run.result
            if enrichment_result is None:
                continue
            _record_artifact_publications(
                enrichment_run,
                enrichment_result,
                publish_enrichment_artifacts(
                    step_name=enrichment_run.enrichment.name,
                    step_version=enrichment_run.enrichment.version,
                    artifacts=enrichment_result.artifacts,
                    storage_root=run_storage_root,
                    scratch_dir=scratch_dir,
                    run_dir=run_dir,
                ),
                canonical_path,
            )

        # Report collisions in the dev loop even when recording is disabled.
        self._yield_defaults_superseded_by_the_pipeline(report)
        check_rows = _check_run_rows(report)
        _raise_if_measurement_keys_collide(check_rows)
        if record:
            report.catalog_entry = Catalog(self.workspace.catalog_root)._append_episode(
                canonical_path=canonical_path,
                known_episode_id=prepared_canonical.unchanged_episode_id(),
                uri=canonical_uri,
                stamps=stamps,
                episode_metadata=episode_metadata,
                check_rows=check_rows,
                quarantine_tags=report.quarantine_tags,
                source_uri=source_identifier,
                orchestrator_run_id=orchestrator_run_id,
                execution_id=execution_id,
                time_bounds=episode_time_bounds,
            )

        if verbose:
            print(report.summary())
        return report
