"""Import the configured pipeline once at startup and report its catalog history."""

import sys
from dataclasses import dataclass

from fastapi import APIRouter, HTTPException

from hflow import App, import_pipeline_application
from hflow.curation import stale_episodes
from hflow.format import EPISODE_FORMAT_VERSION
from hflow.workspace import Workspace
from hflow_server import _catalog, _connections
from hflow_server._contract import (
    ObservedCheckVersion,
    PipelineResponse,
    StaleSummary,
)
from hflow_server._settings import ServerSettings


@dataclass(frozen=True)
class PipelineLoaded:
    """The one startup import produced a live App."""

    application: App


@dataclass(frozen=True)
class PipelineUnavailable:
    """No App for this launch, and exactly why."""

    detail: str


PipelineState = PipelineLoaded | PipelineUnavailable


def load_pipeline_state(pipeline_spec: str | None) -> PipelineState:
    """Warn on a failed import while keeping the rest of the workspace available."""
    if pipeline_spec is None:
        return PipelineUnavailable(
            detail=(
                "no --pipeline configured: relaunch `hflow serve` with "
                "--pipeline path/to/pipeline.py[:app] to serve the pipeline page"
            )
        )
    try:
        return PipelineLoaded(application=import_pipeline_application(pipeline_spec))
    except ValueError as error:
        print(
            f"hflow serve: --pipeline {pipeline_spec} could not be imported: {error}",
            file=sys.stderr,
            flush=True,
        )
        return PipelineUnavailable(detail=str(error))


def _observed_versions_and_stale(
    data_root: str, application: App
) -> tuple[list[ObservedCheckVersion], StaleSummary | None]:
    """What the catalog has SEEN of this pipeline: per-(check, version)
    first/last-seen aggregates, plus the stale count against the App's
    current versions. A workspace with no catalog yet has observed nothing
    and its staleness is unknowable -- ([], None), not an error."""
    with _connections.opened_workspace_connection_or_none(data_root) as connection:
        if connection is None:
            return [], None
        observed = [
            ObservedCheckVersion.model_validate(row)
            for row in _catalog.fetched_json_safe_rows(
                connection.execute(
                    "SELECT check_name, check_version, "
                    f"{_catalog.utc_iso_text('min(recorded_at)', 'first_seen')}, "
                    f"{_catalog.utc_iso_text('max(recorded_at)', 'last_seen')}, "
                    "count(*) AS run_count "
                    "FROM check_runs GROUP BY check_name, check_version "
                    "ORDER BY check_name, check_version"
                )
            )
        ]
    current_pipeline_version = application.pipeline_version
    try:
        # A pipeline defines the whole current target, format version
        # included -- the same pairing the CLI's `hflow stale --pipeline` uses.
        stale = stale_episodes(
            Workspace.parse(data_root).catalog_root,
            pipeline_version=current_pipeline_version,
            schema_version=EPISODE_FORMAT_VERSION,
        )
    except (FileNotFoundError, ValueError):
        return observed, None
    return observed, StaleSummary(pipeline_version=current_pipeline_version, count=len(stale))


def create_pipeline_router(settings: ServerSettings, state: PipelineState) -> APIRouter:
    """The pipeline route, closed over the one startup import's outcome."""
    router = APIRouter(prefix="/api/v1")

    @router.get("/pipeline")
    def read_pipeline() -> PipelineResponse:
        if isinstance(state, PipelineUnavailable):
            raise HTTPException(status_code=409, detail=state.detail)
        manifest = state.application.manifest()
        observed, stale = _observed_versions_and_stale(settings.data_root, state.application)
        return PipelineResponse(
            manifest=manifest.to_json_dict(),
            observed=observed,
            stale=stale,
        )

    return router
