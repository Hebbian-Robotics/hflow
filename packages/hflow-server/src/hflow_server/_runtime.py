"""The runs monitor API: address the workspace's ingest runtime, proxy Airflow.

Addressing mirrors the CLI's ``_resolve_bundle_dir``: a local Compose bundle
at ``<data_root>/runtime`` (skipped for bucket data roots), then the
``./runtime`` fallback, else a remote endpoint resolved from the
``HFLOW_AIRFLOW_*`` environment via :func:`hflow.runtime.resolve_remote_endpoint`.
Resolution happens lazily per request -- the stack may come up (or go away)
after the server started -- and is cached briefly per launch.

Two rules hold at this boundary:

- The browser NEVER receives credentials: the bundle's admin password and any
  remote token stay inside :class:`hflow.runtime.AirflowClient`; this server
  proxies every Airflow call. The only URL it exposes is the deep-link base
  the operator already knows (the bundle's own recorded api-server address).
- A missing or unreachable runtime is an ANSWER, never a traceback:
  ``/runtime/status`` reports ``available: false`` with the reason, and the
  other endpoints refuse with a clear 4xx/502 detail.
"""

import ipaddress
import logging
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from hflow.runtime import (
    AirflowClient,
    AirflowClientError,
    AirflowDagRun,
    client_for_bundle,
    client_for_endpoint,
    find_bundle_directory,
    load_bundle,
    parse_data_root_relative_uri,
    resolve_remote_endpoint,
    sub_dag_id_for_stage,
)
from hflow.steps import RUN_PROFILES, IngestMode, Stage
from hflow.workspace import RUNTIME_BUNDLE_DIRECTORY_NAME
from hflow_server._contract import (
    IngestTriggerResponse,
    RuntimeHealthComponents,
    RuntimeRunsResponse,
    RuntimeRunSummary,
    RuntimeSource,
    RuntimeStatusResponse,
    StageRecentRuns,
    StageRunSummary,
)
from hflow_server._settings import ServerSettings, refuse_when_read_only

# Mirrors hflow.runtime._endpoint's variable name (a documented public
# contract); restated here rather than imported from that private module.
AIRFLOW_URL_ENVIRONMENT_VARIABLE = "HFLOW_AIRFLOW_URL"

# How long one resolution (bundle files read, client built) is reused before
# the next request re-probes -- long enough to spare a busy Runs page the
# filesystem walk, short enough that `hflow up` shows up within seconds.
RESOLUTION_CACHE_TTL_S = 5.0

# The health components /runtime/status reports, owned by the response model
# so the served keys and the components actually read can never diverge.
_HEALTH_COMPONENT_NAMES = tuple(RuntimeHealthComponents.model_fields)

_RECENT_STAGE_RUN_LIMIT = 5

_LOGGER = logging.getLogger("hflow_server.runtime")


def _client_error_reason(error: AirflowClientError) -> str:
    """A stable machine-readable classification of an Airflow call failure."""
    if error.status in (401, 403):
        return "unauthorized"
    if error.status is not None:
        return "http_error"
    return "unreachable"


def is_loopback_web_url(web_url: str | None) -> bool:
    """Whether this address resolves only on the machine running this server.

    A rendered bundle records ``http://127.0.0.1:<api port>`` because that is
    where its api-server binds by default. Handed to a browser on another
    machine, that URL points at the VIEWER's own loopback -- their laptop, not
    the workspace -- so the Runs page must present it as a fact about the host
    rather than as a link to follow.
    """
    if web_url is None:
        return False
    host = urllib.parse.urlparse(web_url).hostname
    if host is None:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def client_error_detail(error: AirflowClientError, *, source: RuntimeSource) -> str:
    """Withhold remote URLs and upstream response bodies from browsers."""
    if source == "bundle":
        return f"the workspace host could not reach its own ingest runtime: {error}"
    reason = _client_error_reason(error)
    _LOGGER.warning("remote Airflow call failed (reason=%s): %s", reason, error)
    if error.status is not None:
        return (
            f"the remote ingest runtime returned an error (reason: {reason}, status {error.status})"
        )
    return f"the remote ingest runtime is not reachable (reason: {reason})"


@dataclass(frozen=True)
class ResolvedRuntime:
    """One addressable ingest runtime: the client, its DAG, and its shape."""

    client: AirflowClient
    dag_id: str
    source: RuntimeSource
    airflow_web_url: str | None
    # (stage, sub-DAG id) in stage-graph order; None for remote runtimes
    # (only the bundle manifest records the stage sub-DAG ids).
    stage_dag_ids: tuple[tuple[Stage, str], ...] | None


@dataclass(frozen=True)
class RuntimeUnavailable:
    """No usable runtime, and exactly why.

    ``addressed`` separates the two reasons: a bundle or a
    ``HFLOW_AIRFLOW_URL`` IS pointed at a runtime but the addressing is
    half-formed (a bundle mid-render, a URL with no dag id), versus nothing
    pointed anywhere at all. /api/v1/config's ``runtime`` capability is that
    flag, so "is a runtime addressed?" has one owner -- :func:`resolve_runtime`
    -- rather than a second env-var probe beside it.
    """

    detail: str
    addressed: bool


RuntimeResolution = ResolvedRuntime | RuntimeUnavailable


def _close_resolution(resolution: RuntimeResolution | None) -> None:
    if isinstance(resolution, ResolvedRuntime):
        resolution.client.close()


class IngestRequest(BaseModel):
    uris: list[str] = Field(min_length=1)
    profile: str = "full"
    mode: str = IngestMode.BATCH.value
    batch_count: int | None = Field(default=None, ge=1)


def runtime_addressed(resolution: RuntimeResolution) -> bool:
    """A partial configuration still enables the status page for diagnostics."""
    return isinstance(resolution, ResolvedRuntime) or resolution.addressed


def _stage_dag_ids(master_dag_id: str) -> tuple[tuple[Stage, str], ...]:
    return tuple((stage, sub_dag_id_for_stage(master_dag_id, stage)) for stage in Stage)


def resolve_runtime(data_root: str) -> RuntimeResolution:
    """One resolution pass: local bundle first, else the remote environment.

    Every failure mode (no bundle anywhere and no URL exported; a half-formed
    bundle; a URL exported without dag id or credentials) becomes a
    :class:`RuntimeUnavailable` whose detail names the fix -- never an
    exception that would surface as a 500.
    """
    bundle_directory = find_bundle_directory(data_root)
    if bundle_directory is not None:
        try:
            bundle_paths = load_bundle(bundle_directory)
        except (FileNotFoundError, ValueError) as error:
            # A bundle directory IS an address, half-formed or not.
            return RuntimeUnavailable(detail=str(error), addressed=True)
        return ResolvedRuntime(
            client=client_for_bundle(bundle_paths),
            dag_id=bundle_paths.dag_id,
            source="bundle",
            airflow_web_url=bundle_paths.api_base_url,
            stage_dag_ids=_stage_dag_ids(bundle_paths.dag_id),
        )
    try:
        endpoint = resolve_remote_endpoint()
    except ValueError as error:
        # A URL is exported but the resolution is incomplete; the message
        # names exactly which HFLOW_AIRFLOW_* variable to set.
        return RuntimeUnavailable(detail=str(error), addressed=True)
    if endpoint is None:
        return RuntimeUnavailable(
            detail=(
                "no ingest runtime addressed: no rendered bundle at "
                f"{Path(data_root) / RUNTIME_BUNDLE_DIRECTORY_NAME} or ./runtime "
                f"(run `hflow up`), and {AIRFLOW_URL_ENVIRONMENT_VARIABLE} is not set"
            ),
            addressed=False,
        )
    return ResolvedRuntime(
        client=client_for_endpoint(endpoint),
        dag_id=endpoint.dag_id,
        source="remote",
        # Only a bundle records its own web address; guessing that a remote
        # API base URL also serves the web UI would not be honest.
        airflow_web_url=None,
        stage_dag_ids=None,
    )


class RuntimeResolver:
    """Per-launch cache around :func:`resolve_runtime` (see the TTL note)."""

    def __init__(self, data_root: str) -> None:
        self._data_root = data_root
        self._cached_resolution: RuntimeResolution | None = None
        self._expires_at_monotonic = 0.0

    def resolve(self) -> RuntimeResolution:
        now_monotonic = time.monotonic()
        if self._cached_resolution is None or now_monotonic >= self._expires_at_monotonic:
            previous_resolution = self._cached_resolution
            try:
                self._cached_resolution = resolve_runtime(self._data_root)
            except BaseException:
                self._cached_resolution = None
                self._expires_at_monotonic = 0.0
                _close_resolution(previous_resolution)
                raise
            if previous_resolution is not self._cached_resolution:
                _close_resolution(previous_resolution)
            self._expires_at_monotonic = now_monotonic + RESOLUTION_CACHE_TTL_S
        return self._cached_resolution

    def close(self) -> None:
        previous_resolution = self._cached_resolution
        self._cached_resolution = None
        self._expires_at_monotonic = 0.0
        _close_resolution(previous_resolution)

    def __enter__(self) -> "RuntimeResolver":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _run_summary(run: AirflowDagRun) -> RuntimeRunSummary:
    return RuntimeRunSummary(
        dag_run_id=run.dag_run_id,
        state=run.state,
        logical_date=run.logical_date,
        start_date=run.start_date,
        end_date=run.end_date,
        conf=run.conf,
    )


def _stage_run_summary(run: AirflowDagRun) -> StageRunSummary:
    return StageRunSummary(
        dag_run_id=run.dag_run_id,
        state=run.state,
        start_date=run.start_date,
        end_date=run.end_date,
    )


def resolved_runtime_or_refuse(resolver: RuntimeResolver) -> ResolvedRuntime:
    resolution = resolver.resolve()
    if isinstance(resolution, RuntimeUnavailable):
        raise HTTPException(status_code=409, detail=resolution.detail)
    return resolution


def airflow_failure_refusal(error: AirflowClientError, *, source: RuntimeSource) -> HTTPException:
    return HTTPException(status_code=502, detail=client_error_detail(error, source=source))


def create_runtime_router(settings: ServerSettings, resolver: RuntimeResolver) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/runtime/status")
    def read_runtime_status() -> RuntimeStatusResponse:
        resolution = resolver.resolve()
        if isinstance(resolution, RuntimeUnavailable):
            return RuntimeStatusResponse(available=False, detail=resolution.detail)
        try:
            health = resolution.client.health()
        except AirflowClientError as error:
            # Addressed but not answering (typical between `hflow up` runs):
            # still an available:false ANSWER, with the addressing facts.
            return RuntimeStatusResponse(
                available=False,
                detail=client_error_detail(error, source=resolution.source),
                source=resolution.source,
                airflow_web_url=resolution.airflow_web_url,
                airflow_web_url_host_only=is_loopback_web_url(resolution.airflow_web_url),
                dag_id=resolution.dag_id,
            )
        registered: bool | None
        try:
            resolution.client.dag(resolution.dag_id)
            registered = True
        except AirflowClientError as error:
            # 404 is the definitive "not registered (yet)"; anything else
            # (auth, transient) leaves registration unknown, not false.
            registered = False if error.status == 404 else None
        return RuntimeStatusResponse(
            available=True,
            source=resolution.source,
            airflow_web_url=resolution.airflow_web_url,
            airflow_web_url_host_only=is_loopback_web_url(resolution.airflow_web_url),
            dag_id=resolution.dag_id,
            registered=registered,
            health=RuntimeHealthComponents.model_validate(
                {
                    component_name: health.components.get(component_name)
                    for component_name in _HEALTH_COMPONENT_NAMES
                }
            ),
        )

    @router.get("/runtime/runs")
    def list_runtime_runs(
        limit: int = Query(default=25, ge=1, le=100),
    ) -> RuntimeRunsResponse:
        runtime = resolved_runtime_or_refuse(resolver)
        try:
            # order_by="-id": Airflow truncates to `limit` in id order, so
            # newest-first is the only ordering that shows recent activity.
            master_runs = runtime.client.dag_runs(runtime.dag_id, limit=limit, order_by="-id")
        except AirflowClientError as error:
            raise airflow_failure_refusal(error, source=runtime.source) from error
        stages: list[StageRecentRuns] | None = None
        if runtime.stage_dag_ids is not None:
            stages = []
            for stage_name, stage_dag_id in runtime.stage_dag_ids:
                try:
                    recent_runs = runtime.client.dag_runs(
                        stage_dag_id, limit=_RECENT_STAGE_RUN_LIMIT, order_by="-id"
                    )
                except AirflowClientError as error:
                    # A stage sub-DAG that has not registered is an empty
                    # strip; other upstream failures use the route's shared
                    # browser-safe 502 response.
                    if error.status == 404:
                        recent_runs = []
                    else:
                        raise airflow_failure_refusal(error, source=runtime.source) from error
                stages.append(
                    StageRecentRuns(
                        stage=stage_name,
                        dag_id=stage_dag_id,
                        recent=[_stage_run_summary(run) for run in recent_runs],
                    )
                )
        return RuntimeRunsResponse(runs=[_run_summary(run) for run in master_runs], stages=stages)

    @router.post("/runtime/ingest")
    def trigger_ingest(request: IngestRequest) -> IngestTriggerResponse:
        refuse_when_read_only(settings, disabled_actions="triggering ingest runs is")
        try:
            uris = [str(parse_data_root_relative_uri(uri)) for uri in request.uris]
        except ValueError as error:
            detail = (
                f"{error} -- URIs are resolved against the runtime's configured data root "
                "(e.g. episodes-in/run_0001.mcap)"
            )
            raise HTTPException(status_code=400, detail=detail) from error
        if request.profile not in RUN_PROFILES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown run profile {request.profile!r}; "
                f"valid profiles: {sorted(RUN_PROFILES)}",
            )
        try:
            mode = IngestMode(request.mode)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=f"unknown ingest mode {request.mode!r}; "
                f"valid modes: {[known_mode.value for known_mode in IngestMode]}",
            ) from error
        runtime = resolved_runtime_or_refuse(resolver)
        try:
            trigger_response = runtime.client.ingest(
                runtime.dag_id,
                uris,
                profile=request.profile,
                online=mode is IngestMode.ONLINE,
                batch_count=request.batch_count,
            )
        except AirflowClientError as error:
            raise airflow_failure_refusal(error, source=runtime.source) from error
        return IngestTriggerResponse(
            dag_run_id=trigger_response.dag_run_id,
            state=trigger_response.state,
        )

    return router
