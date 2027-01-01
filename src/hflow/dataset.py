"""Create immutable Parquet selections and record their SQL and pipeline provenance."""

import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from hflow._sql_quoting import quote_sql_string
from hflow.catalog import EPISODE_STATUS_OK, EPISODES_VIEW_STATUS_COLUMN
from hflow.curation import CheckCoverage, CurationReport, curate
from hflow.format import EPISODE_FORMAT_VERSION
from hflow.steps import SETTLED_STATUSES
from hflow.workspace import MANIFESTS_DIRECTORY_NAME, Workspace

if TYPE_CHECKING:
    from hflow.app import App

DATASET_MANIFEST_VERSION = 1

_FALLBACK_DATASET_SLUG = "dataset"


class ManifestAlreadyExistsError(FileExistsError):
    """A manifest or its provenance already occupies the requested key."""


@dataclass(frozen=True)
class WrittenManifest:
    """One manifest published into a workspace's ``manifests/``."""

    relative_key: str
    uri: str
    file_stem: str
    report: CurationReport


@dataclass(frozen=True)
class DatasetManifest:
    """One created dataset: where it landed and what it selected."""

    manifest_path: Path | str
    sidecar_path: Path | str
    name: str
    sql: str
    row_count: int
    total_episodes: int
    coverage: list[CheckCoverage]
    created_at: str

    def summary(self) -> str:
        return (
            f"dataset {self.name!r}: {self.row_count} of {self.total_episodes} episodes\n"
            f"  manifest: {self.manifest_path}\n"
            f"  provenance: {self.sidecar_path}"
        )

    def __str__(self) -> str:
        return self.summary()


def dataset_slug(raw_name: str, *, fallback: str = _FALLBACK_DATASET_SLUG) -> str:
    """Use the fallback when a name contains no ASCII alphanumerics."""
    slug = "".join(
        character if character.isalnum() and character.isascii() else "-"
        for character in raw_name.lower()
    )
    slug = "-".join(part for part in slug.split("-") if part)
    return slug or fallback


def manifest_file_stem(raw_name: str, *, fallback: str = _FALLBACK_DATASET_SLUG) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{dataset_slug(raw_name, fallback=fallback)}-{stamp}"


def write_dataset_manifest(
    workspace: Workspace,
    *,
    name: str,
    sql: str,
    constrained: bool = False,
    file_stem: str | None = None,
    fallback_slug: str = _FALLBACK_DATASET_SLUG,
) -> WrittenManifest:
    """Publish a selection for dataset creation or a constrained server pin."""
    manifests_root = workspace.manifests_root
    stem = file_stem if file_stem is not None else manifest_file_stem(name, fallback=fallback_slug)
    manifest_key = f"{stem}.parquet"
    collision_message = (
        f"a manifest already exists at {manifests_root.uri_for(manifest_key)}; "
        "manifests are immutable and never overwritten"
    )
    if manifests_root.exists(manifest_key):
        raise ManifestAlreadyExistsError(collision_message)
    with tempfile.TemporaryDirectory(prefix="hflow-manifest-") as staging_directory:
        staged_manifest = Path(staging_directory) / manifest_key
        report = curate(
            workspace.catalog_root, sql, output=staged_manifest, constrained=constrained
        )
        if not manifests_root.store_file_if_absent(staged_manifest, manifest_key):
            raise ManifestAlreadyExistsError(collision_message)
    return WrittenManifest(
        relative_key=f"{MANIFESTS_DIRECTORY_NAME}/{manifest_key}",
        uri=manifests_root.uri_for(manifest_key),
        file_stem=stem,
        report=report,
    )


def default_dataset_sql(application: "App") -> str:
    """Select the current generation of each healthy source with complete step coverage.

    Critical rejections settle but disqualify the episode. Noncritical errors
    leave the episode healthy but invalidate the step's earlier result.
    """
    settled_statuses = ", ".join(quote_sql_string(status.value) for status in SETTLED_STATUSES)
    predicates = [
        f"{EPISODES_VIEW_STATUS_COLUMN} = '{EPISODE_STATUS_OK}'",
        f"pipeline_version = {quote_sql_string(application.pipeline_version)}",
        f"schema_version = {quote_sql_string(EPISODE_FORMAT_VERSION)}",
    ]
    required_steps = sorted(
        {(registered.name, registered.version) for registered in application.checks}
        | {(registered.name, registered.version) for registered in application.enrichments}
    )
    if required_steps:
        identity_clauses = " OR ".join(
            f"(check_name = {quote_sql_string(name)} "
            f"AND check_version = {quote_sql_string(version)})"
            for name, version in required_steps
        )
        predicates.append(
            "episode_id IN (\n"
            "        SELECT episode_id FROM check_runs_latest\n"
            f"        WHERE status IN ({settled_statuses})\n"
            f"          AND ({identity_clauses})\n"
            "        GROUP BY episode_id\n"
            f"        HAVING count(DISTINCT check_name) = {len(required_steps)}\n"
            "    )"
        )
    joined_predicates = "\n  AND ".join(predicates)
    return f"SELECT *\nFROM episodes\nWHERE {joined_predicates}\nORDER BY episode_id"


def create_dataset(
    application: "App",
    name: str,
    *,
    sql: str | None = None,
    created_at: str | None = None,
) -> DatasetManifest:
    """Write one immutable dataset manifest and its provenance sidecar.

    ``sql`` overrides the default policy for callers that want the artifact
    and the provenance record without the opinion; whatever runs is what the
    sidecar records, so the two can never disagree.
    """
    workspace = Workspace(application.storage_root)
    stamped_at = created_at if created_at is not None else datetime.now(UTC).isoformat()
    effective_sql = sql if sql is not None else default_dataset_sql(application)

    written = write_dataset_manifest(workspace, name=name, sql=effective_sql)
    sidecar_name = f"{written.file_stem}.json"
    sidecar_payload = _sidecar_payload(
        application=application,
        name=name,
        sql=effective_sql,
        report=written.report,
        created_at=stamped_at,
        workspace=workspace,
    )
    # The two conditional writes are independent. Report both keys on a partial publish.
    if not workspace.manifests_root.write_bytes_if_absent(
        sidecar_name, (json.dumps(sidecar_payload, indent=2, sort_keys=True) + "\n").encode()
    ):
        raise ManifestAlreadyExistsError(
            f"the manifest {written.uri} was written, but its provenance record "
            f"{workspace.manifests_root.uri_for(sidecar_name)} already existed, so "
            "the pair is incomplete; the manifest is still valid and readable, and "
            "`hflow dataset create` under another name will produce a complete pair"
        )
    return DatasetManifest(
        manifest_path=written.uri,
        sidecar_path=workspace.manifests_root.uri_for(sidecar_name),
        name=name,
        sql=effective_sql,
        row_count=written.report.row_count,
        total_episodes=written.report.total_episodes,
        coverage=written.report.coverage,
        created_at=stamped_at,
    )


def _sidecar_payload(
    *,
    application: "App",
    name: str,
    sql: str,
    report: CurationReport,
    created_at: str,
    workspace: Workspace,
) -> dict[str, object]:
    """Everything needed to explain this dataset without the pipeline in hand."""
    manifest = application.manifest()
    workspace_identity = workspace.identity()
    return {
        "dataset_manifest_version": DATASET_MANIFEST_VERSION,
        "name": name,
        "created_at": created_at,
        "sql": sql,
        "row_count": report.row_count,
        "total_episodes": report.total_episodes,
        "coverage": [
            {
                "check_name": entry.check_name,
                "episodes_ran": entry.episodes_ran,
                "total_episodes": entry.total_episodes,
            }
            for entry in sorted(report.coverage, key=lambda entry: entry.check_name)
        ],
        "pipeline": json.loads(manifest.to_json()),
        "workspace_id": workspace_identity.workspace_id if workspace_identity else None,
    }
