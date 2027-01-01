"""Plan against the episode identities established by sync.

Sync owns canonical file reuse. Planning before it could pair a newly
transformed recording with measurements from the previous source bytes.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from hflow._sql_quoting import quote_sql_string
from hflow.step_selection import ProcessSelection
from hflow.steps import RAN_STATUSES, SETTLED_STATUSES, Stage
from hflow.uri import DataRootRelativeUri, parse_data_root_relative_uri

if TYPE_CHECKING:
    import duckdb

    from hflow.app import App


class StageSelection(StrEnum):
    """Direct runs can force replay when recorded artifacts have been removed."""

    OUTSTANDING = "outstanding"
    EVERY_STAGE = "every-stage"


@dataclass(frozen=True)
class OutstandingStages:
    """A recording with a canonical episode, and which stages still owe work on it.

    ``stages`` empty means every candidate stage's steps are settled -- the
    recording is up to date, which is a different fact from having nothing to
    run it against.
    """

    source_identity: str
    stages: frozenset[Stage]
    outstanding_steps: tuple[str, ...]


@dataclass(frozen=True)
class NoCanonicalEpisode:
    """A missing episode is distinct from one with no outstanding work."""

    source_identity: str


EpisodeStagePlan = OutstandingStages | NoCanonicalEpisode


def _required_steps_by_stage(
    application: "App",
    selection: ProcessSelection,
) -> dict[Stage, tuple[tuple[str, str], ...]]:
    """The ``(name, version)`` pairs each stage is responsible for recording.

    ``sync`` records no step rows -- it produces the canonical episode, and
    that is what its own reuse gate covers -- so it never appears here and is
    never planned away.
    """
    from hflow.app import MEDIA_CONTACT_SHEET_STEP_NAME, media_contact_sheet_step_version

    by_stage: dict[Stage, tuple[tuple[str, str], ...]] = {
        Stage.META: tuple(
            sorted(
                (registered.name, registered.version)
                for registered in application.checks
                if selection.includes(Stage.META, registered.name)
            )
        ),
        Stage.LABELS: tuple(
            sorted(
                (registered.name, registered.version)
                for registered in application.enrichments
                if selection.includes(Stage.LABELS, registered.name)
            )
        ),
        Stage.MEDIA: (
            ((MEDIA_CONTACT_SHEET_STEP_NAME, media_contact_sheet_step_version()),)
            if selection.includes(Stage.MEDIA, MEDIA_CONTACT_SHEET_STEP_NAME)
            else ()
        ),
    }
    return {stage: steps for stage, steps in by_stage.items() if steps}


def _settled_step_names(
    connection: "duckdb.DuckDBPyConnection",
    episode_ids: Sequence[str],
    identity_pairs: Sequence[tuple[str, str]],
) -> dict[str, set[str]]:
    """Match the latest step by episode, name and version across partial runs.

    Restricting this to one run fingerprint would discard earlier stages.
    """
    if not episode_ids or not identity_pairs:
        return {}
    episode_placeholders = ", ".join("?" for _ in episode_ids)
    identity_clauses = " OR ".join("(check_name = ? AND check_version = ?)" for _ in identity_pairs)
    statuses = ", ".join(quote_sql_string(status.value) for status in SETTLED_STATUSES)
    parameters: list[str] = list(episode_ids)
    for name, version in identity_pairs:
        parameters.extend((name, version))
    rows = connection.execute(
        f"""
        SELECT episode_id, check_name FROM check_runs_latest
        WHERE status IN ({statuses})
          AND episode_id IN ({episode_placeholders})
          AND ({identity_clauses})
        GROUP BY episode_id, check_name
        """,
        parameters,
    ).fetchall()
    settled: dict[str, set[str]] = {}
    for episode_id, check_name in rows:
        settled.setdefault(str(episode_id), set()).add(str(check_name))
    return settled


def _camera_presence_by_episode(
    connection: "duckdb.DuckDBPyConnection",
    application: "App",
    episode_ids: Sequence[str],
) -> dict[str, bool]:
    """Whether the default camera check measured at least one camera."""
    from hflow.checks import (
        _default_check_version_for_automatic_registration,
        camera_frame_stats,
    )

    check_name = camera_frame_stats.__name__
    check_version = _default_check_version_for_automatic_registration(camera_frame_stats)
    if not episode_ids or not any(
        registered.function is camera_frame_stats
        and registered.name == check_name
        and registered.version == check_version
        for registered in application.checks
    ):
        return {}

    episode_placeholders = ", ".join("?" for _ in episode_ids)
    statuses = ", ".join(quote_sql_string(status.value) for status in RAN_STATUSES)
    rows = connection.execute(
        f"""
        SELECT runs.episode_id, count(measurements.key) > 0
        FROM check_runs AS runs
        LEFT JOIN measurements
          ON measurements.episode_id = runs.episode_id
         AND measurements.run_fingerprint = runs.run_fingerprint
         AND measurements.check_name = runs.check_name
         AND measurements.check_version = runs.check_version
         AND ends_with(measurements.key, '/message_count')
        WHERE runs.status IN ({statuses})
          AND runs.episode_id IN ({episode_placeholders})
          AND runs.check_name = ?
          AND runs.check_version = ?
        GROUP BY runs.episode_id
        """,
        [*episode_ids, check_name, check_version],
    ).fetchall()
    return {str(episode_id): bool(has_camera) for episode_id, has_camera in rows}


def plan_outstanding_stages(
    application: "App",
    source_identities: Sequence[str],
    candidate_stages: Iterable[Stage],
    *,
    step_names: Iterable[str] | None = None,
) -> dict[str, EpisodeStagePlan]:
    """Return outstanding work per catalog source identity after sync.

    Unknown recordings have no canonical episode. Schedule media unless a
    current camera check positively establishes that the episode has no cameras.
    """
    return _plan_selected_stages(
        application,
        source_identities,
        application._resolve_process_selection(candidate_stages, step_names),
    )


def _plan_selected_stages(
    application: "App", source_identities: Sequence[str], selection: ProcessSelection
) -> dict[str, EpisodeStagePlan]:
    from hflow.curation import open_catalog_connection

    required_by_stage = _required_steps_by_stage(application, selection)
    if not source_identities or not required_by_stage:
        # No stage among the candidates records anything, so every recording is
        # trivially up to date rather than un-runnable.
        return {
            source: OutstandingStages(
                source_identity=source, stages=frozenset(), outstanding_steps=()
            )
            for source in source_identities
        }

    try:
        connection = open_catalog_connection(application.workspace.catalog_root)
    except FileNotFoundError:
        return {source: NoCanonicalEpisode(source_identity=source) for source in source_identities}
    try:
        source_placeholders = ", ".join("?" for _ in source_identities)
        episode_rows = connection.execute(
            f"SELECT source_uri, episode_id, quarantined, quarantine_tags_json FROM episodes_latest "
            f"WHERE source_uri IN ({source_placeholders})",
            list(source_identities),
        ).fetchall()
        episode_by_source = {str(row[0]): str(row[1]) for row in episode_rows}
        quarantine_info_by_episode: dict[str, tuple[bool, list[str]]] = {}
        for row in episode_rows:
            ep_id = str(row[1])
            is_quarantined = bool(row[2])
            raw_tags = row[3]
            tags = [str(tag) for tag in json.loads(str(raw_tags))] if raw_tags else []
            quarantine_info_by_episode[ep_id] = (is_quarantined, tags)

        episode_ids = sorted(set(episode_by_source.values()))
        critical_pairs = sorted(
            {(check.name, check.version) for check in application.checks if check.critical}
        )
        identity_pairs = sorted(
            {pair for pairs in required_by_stage.values() for pair in pairs} | set(critical_pairs)
        )
        settled_by_episode = _settled_step_names(connection, episode_ids, identity_pairs)
        camera_presence_by_episode = (
            _camera_presence_by_episode(connection, application, episode_ids)
            if Stage.MEDIA in required_by_stage
            else {}
        )
    finally:
        connection.close()

    critical_check_names = {name for name, _version in critical_pairs}

    plans: dict[str, EpisodeStagePlan] = {}
    for source in source_identities:
        episode_id = episode_by_source.get(source)
        if episode_id is None:
            plans[source] = NoCanonicalEpisode(source_identity=source)
            continue
        settled = settled_by_episode.get(episode_id, set())
        is_quarantined, quarantine_tags = quarantine_info_by_episode.get(episode_id, (False, []))
        quarantine_gates = critical_check_names.intersection(
            tag.removeprefix("quarantined:")
            for tag in quarantine_tags
            if tag.startswith("quarantined:")
        )
        quarantined_by_settled_gate = (
            is_quarantined and bool(quarantine_gates) and quarantine_gates <= settled
        )

        outstanding_stages: set[Stage] = set()
        outstanding_steps: list[str] = []
        if not quarantined_by_settled_gate:
            for stage, pairs in required_by_stage.items():
                if stage is Stage.MEDIA and camera_presence_by_episode.get(episode_id) is False:
                    continue
                missing = [name for name, _version in pairs if name not in settled]
                if missing:
                    outstanding_stages.add(stage)
                    outstanding_steps.extend(missing)
        plans[source] = OutstandingStages(
            source_identity=source,
            stages=frozenset(outstanding_stages),
            outstanding_steps=tuple(sorted(outstanding_steps)),
        )
    return plans


def outstanding_steps_for_stage(
    plan: OutstandingStages,
    stage: Stage,
    stage_by_step_name: Mapping[str, Stage],
) -> tuple[str, ...]:
    """Derive the sorted tuple of outstanding step names that belong to stage."""
    return tuple(
        sorted(step for step in plan.outstanding_steps if stage_by_step_name.get(step) is stage)
    )


def outstanding_stage_uris(
    application: "App",
    uris: Sequence[str],
    stage: Stage,
    *,
    data_root: str,
    step_names: Iterable[str] | None = None,
    _stage_steps_by_uri: dict[str, tuple[str, ...]] | None = None,
) -> list[str]:
    """Filter scheduler URIs after sync while retaining order and unknown sources.

    Direct runs know which recordings failed sync. A scheduled stage may have
    been triggered independently, so a missing episode must reach processing
    where the failure will be reported.
    """
    if stage is Stage.SYNC:
        message = "sync records no steps and is never planned away; it cannot be filtered"
        raise ValueError(message)
    if not uris:
        return []
    from hflow.stage_execution import resolve_episode_reference

    validated_uris = [parse_data_root_relative_uri(str(uri)) for uri in uris]
    identity_by_uri: dict[DataRootRelativeUri, str | None] = {}
    for uri in validated_uris:
        try:
            identity_by_uri[uri] = application.source_identity(
                resolve_episode_reference(data_root, uri)
            )
        except ValueError:
            # A reference that resolves outside the data root has no catalog
            # row either; it is handed on and refused again by processing.
            identity_by_uri[uri] = None
    plans = plan_outstanding_stages(
        application,
        [identity for identity in identity_by_uri.values() if identity is not None],
        (stage,),
        step_names=step_names,
    )
    stage_by_step_name = application._registered_step_stages()
    outstanding: list[str] = []
    for uri in validated_uris:
        identity = identity_by_uri[uri]
        plan = None if identity is None else plans.get(identity)
        if not isinstance(plan, OutstandingStages):
            outstanding.append(str(uri))
            if _stage_steps_by_uri is not None:
                _stage_steps_by_uri[str(uri)] = ()
        elif stage in plan.stages:
            outstanding.append(str(uri))
            if _stage_steps_by_uri is not None:
                _stage_steps_by_uri[str(uri)] = outstanding_steps_for_stage(
                    plan, stage, stage_by_step_name
                )
    return outstanding
