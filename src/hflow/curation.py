"""Curate a manifest or preview its row count over the catalog views.

The latest episode is chosen per source because a new canonical generation
changes episode_id. Check results update independently within an episode.
"""

import re
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import duckdb

from hflow._sql_quoting import exact_path_pattern, quote_sql_string
from hflow.catalog import (
    EPISODES_VIEW_STATUS_COLUMN,
    TABLE_COLUMN_DDL,
    _raise_if_measurement_keys_case_collide,
    episode_status_case_sql,
)
from hflow.format import CATALOG_FORMAT_VERSION
from hflow.ingest_ledger import INGEST_FAILURES_COLUMN_DDL, INGEST_FAILURES_TABLE_NAME
from hflow.steps import RAN_STATUSES, CheckStatus
from hflow.storage import (
    BucketStorageRoot,
    LocalStorageRoot,
    StorageRoot,
    parse_storage_root,
)

_STATUS_CASE_ALIASED = episode_status_case_sql(quarantined_column="e.quarantined")
_TABLE_DIRECTORIES = {
    "episodes_raw" if name == "episodes" else name: name for name in TABLE_COLUMN_DDL
}
_TABLE_DIRECTORIES[INGEST_FAILURES_TABLE_NAME] = INGEST_FAILURES_TABLE_NAME
_RAN_STATUSES = tuple(status.value for status in RAN_STATUSES)

# DuckDB classifies some introspection commands as SELECT statements.
_SUBQUERY_FORBIDDEN_LEADING_KEYWORDS = frozenset({"pragma", "describe", "show", "summarize"})
# The first SQL identifier after any leading whitespace or comments.
_LEADING_IDENTIFIER_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*")


def _column_ddl_for(directory_name: str) -> str:
    if directory_name == INGEST_FAILURES_TABLE_NAME:
        return INGEST_FAILURES_COLUMN_DDL
    return TABLE_COLUMN_DDL[directory_name]


@dataclass(frozen=True)
class CheckCoverage:
    """Coverage denominator for one check across cataloged episodes."""

    check_name: str
    episodes_ran: int
    total_episodes: int

    @property
    def fraction(self) -> float:
        """Fraction of total cataloged episodes this check ran on (0.0 to 1.0)."""
        return self.episodes_ran / self.total_episodes if self.total_episodes else 0.0


@dataclass(frozen=True)
class CurationReport:
    """Outcome of a curation SQL query and manifest generation.

    ``manifest_path`` is a Path for local manifests, a str object URL for
    bucket manifests, and None when ``curate()`` ran with ``output=None``,
    which reports row count and coverage without writing anything.
    """

    manifest_path: Path | str | None
    row_count: int
    total_episodes: int
    coverage: list[CheckCoverage]

    def summary(self) -> str:
        if self.manifest_path is None:
            manifest = "manifest: (not written; dry run)"
        else:
            manifest = f"manifest: {self.manifest_path}"
        lines = [
            f"{manifest} ({self.row_count} rows, from {self.total_episodes} cataloged episodes)"
        ]
        lines.append("coverage (episodes each check ran on):")
        for entry in sorted(self.coverage, key=lambda item: item.check_name):
            lines.append(
                f"  {entry.check_name}: {entry.episodes_ran}/{entry.total_episodes} "
                f"({entry.fraction * 100:.0f}%)"
            )
        if not self.coverage:
            lines.append("  (no check runs recorded)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class _BucketManifestDestination:
    """A manifest headed for an object store, staged locally first."""

    parent_url: str
    object_name: str
    staging_dir: Path


@dataclass(frozen=True)
class _LocalManifestDestination:
    """A manifest headed for a local path, staged in a private sibling dir."""

    final_path: Path
    staging_dir: Path


# None: curate() ran report-only, nothing written.
_ManifestDestination = _BucketManifestDestination | _LocalManifestDestination | None


@dataclass(frozen=True)
class StaleEpisode:
    """One episode whose latest cataloged run predates the current versions."""

    episode_id: str
    uri: str
    source_uri: str | None
    pipeline_version: str
    schema_version: str


def _verify_catalog_format(location: StorageRoot) -> None:
    try:
        found_version = location.read_bytes("format_version").decode().strip()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{location} is not a catalog root (no format_version marker); "
            "expected the location a Catalog was created with, e.g. <data_root>/catalog"
        ) from None
    if found_version != CATALOG_FORMAT_VERSION:
        raise ValueError(
            f"catalog at {location} has format version {found_version!r}; "
            f"this build reads version {CATALOG_FORMAT_VERSION!r}"
        )


def _local_query_root(location: StorageRoot) -> Path:
    """A local directory DuckDB can glob: the root itself, or the synced mirror.

    Bucket catalogs download only the table files their mirror lacks (table
    files are append-only and content-named, so an existing local file is
    final) -- DuckDB then queries plain local Parquet and needs no
    object-store credentials of its own.
    """
    match location:
        case LocalStorageRoot(path=local_root):
            return local_root
        case BucketStorageRoot():
            return location.sync_into_mirror(tuple(_TABLE_DIRECTORIES.values()))


def _apply_connection_constraints(
    connection: duckdb.DuckDBPyConnection, allowed_directories: Sequence[Path]
) -> None:
    """Confine one connection to ``allowed_directories``, then lock it.

    DuckDB's file functions can otherwise read or write any path the process
    reaches, auto-install extensions, and open network resources -- fine when
    the user owns the machine, unacceptable when the SQL is tenant-supplied
    (a hosted, self-serve curation surface). ``allowed_directories`` is a
    read AND write allowlist, so callers must pass only directories the SQL
    may also write into -- never the catalog root itself. Locking the
    configuration last means the SQL cannot lift the restriction.
    """
    if allowed_directories:
        quoted_directories = ", ".join(
            quote_sql_string(str(Path(directory).resolve())) for directory in allowed_directories
        )
        connection.execute(f"SET allowed_directories = [{quoted_directories}]")
    connection.execute("SET enable_external_access = false")
    connection.execute("SET autoinstall_known_extensions = false")
    connection.execute("SET autoload_known_extensions = false")
    connection.execute("SET lock_configuration = true")


def open_catalog_connection(
    catalog_root: "Path | str | StorageRoot", *, constrained: bool = False
) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with all catalog views registered.

    Public on purpose: ``curate()`` is a convenience, not a gate -- take the
    connection and explore. ``catalog_root`` may be a local directory or a
    bucket prefix (``gs://.../catalog``).

    ``constrained=True`` is the service posture for running SQL that is not
    the operator's own (a hosted curation endpoint): the catalog is
    materialized into the connection once at open (so the SQL touches data,
    never the catalog's files -- DuckDB's directory allowlist permits writes
    too, and the append-only catalog must not be writable by tenant SQL),
    extension auto-install/auto-load is off, all other file access is
    refused, and the configuration is locked. The default stays unrestricted
    for local exploration.
    """
    location = parse_storage_root(catalog_root)
    _verify_catalog_format(location)
    root = _local_query_root(location)
    return _open_connection_over_root(root, constrained=constrained, writable_directories=())


def _open_connection_over_root(
    root: Path, *, constrained: bool, writable_directories: Sequence[Path]
) -> duckdb.DuckDBPyConnection:
    """Register the catalog views over one local query root.

    Constrained connections materialize the long tables in memory BEFORE the
    constraints land, so the locked allowlist holds only
    ``writable_directories`` (``curate``'s private manifest staging) -- the
    catalog's own files stay unreachable for reads and, crucially, writes.
    """
    connection = duckdb.connect()
    try:
        _register_catalog_relations(
            connection,
            root,
            constrained=constrained,
            writable_directories=writable_directories,
        )
    except Exception:
        connection.close()
        raise
    return connection


def _register_catalog_relations(
    connection: duckdb.DuckDBPyConnection,
    root: Path,
    *,
    constrained: bool,
    writable_directories: Sequence[Path],
) -> None:
    """Register every HFlow catalog relation on an existing connection."""

    for view_name, directory_name in _TABLE_DIRECTORIES.items():
        table_directory = root / directory_name
        if any(table_directory.glob("*.parquet")):
            pattern = quote_sql_string(f"{exact_path_pattern(table_directory)}/*.parquet")
            # Directories like task=stack must not override stored columns or
            # add synthetic ones via DuckDB's Hive partition inference.
            source = f"read_parquet({pattern}, union_by_name=true, hive_partitioning=false)"
            if constrained:
                # A real table, not a view: reads happen here, once, while
                # file access is still allowed; tenant SQL later queries the
                # in-memory copy and never touches the catalog's files.
                connection.execute(f"CREATE TABLE {view_name} AS SELECT * FROM {source}")
            else:
                connection.execute(f"CREATE VIEW {view_name} AS SELECT * FROM {source}")
        else:
            # An empty catalog table: an empty relation with the real schema
            # keeps every downstream view and query definable.
            connection.execute(f"CREATE TABLE {view_name} ({_column_ddl_for(directory_name)})")

    if constrained:
        _apply_connection_constraints(connection, list(writable_directories))

    connection.execute(
        """
        CREATE VIEW episodes_latest AS
        SELECT * EXCLUDE (row_rank) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY coalesce(source_uri, episode_id)
                ORDER BY recorded_at DESC, run_fingerprint DESC
            ) AS row_rank FROM episodes_raw
        ) WHERE row_rank = 1
        """
    )
    connection.execute(
        """
        CREATE VIEW check_runs_latest AS
        SELECT * EXCLUDE (row_rank) FROM (
            SELECT
                c.* EXCLUDE (recorded_at),
                -- Only the episode file commits an append. Its timestamp
                -- remains authoritative during a dependent-table repair.
                e.recorded_at,
                row_number() OVER (
                    PARTITION BY c.episode_id, c.check_name
                    ORDER BY e.recorded_at DESC, c.run_fingerprint DESC
                ) AS row_rank
            FROM check_runs c
            JOIN episodes_raw e USING (episode_id, run_fingerprint)
        ) WHERE row_rank = 1
        """
    )
    connection.execute(
        """
        CREATE VIEW measurements_latest AS
        SELECT * EXCLUDE (row_rank) FROM (
            SELECT
                m.* EXCLUDE (recorded_at),
                latest_check_run.recorded_at,
                row_number() OVER (
                    PARTITION BY m.episode_id, m.key
                    ORDER BY latest_check_run.recorded_at DESC, m.run_fingerprint DESC
                ) AS row_rank
            FROM measurements m
            -- Only the latest run of each check speaks for it, as in
            -- observations_latest: ranking every row per key alone would let
            -- a key a newer version stopped emitting keep its old value.
            -- The per-key rank then still yields one row per key when a key
            -- moved between checks.
            JOIN check_runs_latest latest_check_run
              USING (episode_id, run_fingerprint, check_name, check_version)
        ) WHERE row_rank = 1
        """
    )
    connection.execute(
        """
        CREATE VIEW observations_latest AS
        SELECT observations.* REPLACE (latest_check_run.recorded_at AS recorded_at)
        FROM observations
        JOIN check_runs_latest latest_check_run
          USING (episode_id, run_fingerprint, check_name, check_version)
        """
    )
    connection.execute(
        """
        CREATE VIEW tags_latest AS
        SELECT tags.* REPLACE (latest_check_run.recorded_at AS recorded_at)
        FROM tags
        JOIN check_runs_latest latest_check_run
          USING (episode_id, run_fingerprint, check_name)
        """
    )
    connection.execute(
        """
        CREATE VIEW intervals_latest AS
        SELECT intervals.* REPLACE (latest_check_run.recorded_at AS recorded_at)
        FROM intervals
        JOIN check_runs_latest latest_check_run
          USING (episode_id, run_fingerprint, check_name)
        """
    )
    # Every key any completed run recorded, not only the current ones: a key
    # withdrawn by a newer check version stays a (NULL) column so queries
    # naming it still bind, and the case-collision guard keeps covering every
    # append, as docs/CATALOG.md promises.
    measurement_keys = [
        str(row[0])
        for row in connection.execute(
            """
            SELECT DISTINCT m.key
            FROM measurements m
            JOIN episodes_raw e USING (episode_id, run_fingerprint)
            ORDER BY m.key
            """
        ).fetchall()
    ]
    _raise_if_measurement_keys_case_collide(measurement_keys)
    if measurement_keys:
        # A PIVOT inside a view needs its values enumerated, so the wide view
        # is bound to the keys present when this connection was opened; a key
        # recorded later appears on the next open (curate() always reopens).
        quoted_keys = ", ".join(quote_sql_string(key) for key in measurement_keys)
        connection.execute(
            f"""
            CREATE VIEW episodes AS
            SELECT
                e.* EXCLUDE (quarantined),
                {_STATUS_CASE_ALIASED} AS {EPISODES_VIEW_STATUS_COLUMN},
                m.* EXCLUDE (episode_id)
            FROM episodes_latest e
            LEFT JOIN (
                PIVOT (
                    SELECT
                        episode_id,
                        key,
                        coalesce(
                            value_double,
                            CASE
                                WHEN value_bool THEN 1.0
                                WHEN value_bool IS NOT NULL THEN 0.0
                            END
                        ) AS value
                    FROM measurements_latest
                ) ON key IN ({quoted_keys}) USING first(value) GROUP BY episode_id
            ) m USING (episode_id)
            """
        )
    else:
        connection.execute(
            f"""
            CREATE VIEW episodes AS
            SELECT
                e.* EXCLUDE (quarantined),
                {_STATUS_CASE_ALIASED} AS {EPISODES_VIEW_STATUS_COLUMN}
            FROM episodes_latest e
            """
        )


def _empty_table_relations_have_landed_parquet(
    connection: duckdb.DuckDBPyConnection,
    catalog_root: "Path | str | StorageRoot",
) -> bool:
    """Whether any in-memory empty catalog table now has Parquet on disk.

    Empty catalogs register ``CREATE TABLE`` shells because DuckDB refuses a
    Parquet glob with no matches. Those shells stay sticky on a long-lived
    connection until relations are re-registered. Episode appends are one
    trigger; ``ingest_failures`` (and any other long table that gains files
    later) is another. Syncs a bucket mirror first so remote files are visible
    under the local query root.
    """
    location = parse_storage_root(catalog_root)
    query_root = _local_query_root(location)
    # An append stores its dependents before its episodes file, so dependent
    # Parquet with no episodes Parquet is an append still in flight (or crash
    # debris). Rebinding on it would show the empty episodes shell as final.
    episodes_directory = query_root / _TABLE_DIRECTORIES["episodes_raw"]
    append_committed = episodes_directory.is_dir() and any(episodes_directory.glob("*.parquet"))
    for relation_name in _TABLE_DIRECTORIES:
        if not append_committed and _TABLE_DIRECTORIES[relation_name] in TABLE_COLUMN_DDL:
            continue
        relation_type_row = connection.execute(
            """
            SELECT table_type
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [relation_name],
        ).fetchone()
        if relation_type_row is None or str(relation_type_row[0]) != "BASE TABLE":
            continue
        table_directory = query_root / _TABLE_DIRECTORIES[relation_name]
        if table_directory.is_dir() and any(table_directory.glob("*.parquet")):
            return True
    return False


def _refresh_local_catalog_connection(
    connection: duckdb.DuckDBPyConnection, catalog_root: "Path | str | StorageRoot"
) -> None:
    """Re-register catalog relations after empty in-memory shells gain Parquet.

    An empty catalog has real in-memory tables because DuckDB cannot define a
    ``read_parquet`` view over a glob with no matches. Replacing those tables
    with the normal Parquet-backed views in one transaction lets a long-running
    explorer see newly landed files without replacing its DuckDB connection.

    ``Catalog.append_episode`` writes the episodes file last, so the first
    episodes Parquet is enough to rebind every table that append wrote.
    Tables outside that write set — notably ``ingest_failures`` — can land
    Parquet later and need the same rebind when their directory gains files.

    For bucket catalogs the query root is the synced mirror directory; this
    re-syncs before re-registering views so remote files are visible.
    Constrained connections have locked their configuration and materialized
    their data and must not call this.
    """
    location = parse_storage_root(catalog_root)
    _verify_catalog_format(location)
    query_root = _local_query_root(location)

    derived_view_names = (
        "episodes",
        "observations_latest",
        "tags_latest",
        "intervals_latest",
        "measurements_latest",
        "check_runs_latest",
        "episodes_latest",
    )
    try:
        connection.execute("BEGIN TRANSACTION")
        for view_name in derived_view_names:
            connection.execute(f"DROP VIEW {view_name}")

        for relation_name in _TABLE_DIRECTORIES:
            relation_type_row = connection.execute(
                """
                SELECT table_type
                FROM information_schema.tables
                WHERE table_schema = 'main' AND table_name = ?
                """,
                [relation_name],
            ).fetchone()
            if relation_type_row is None:
                raise RuntimeError(f"catalog relation {relation_name!r} is missing")
            relation_type = str(relation_type_row[0])
            drop_kind = "VIEW" if relation_type == "VIEW" else "TABLE"
            connection.execute(f"DROP {drop_kind} {relation_name}")

        _register_catalog_relations(
            connection,
            query_root,
            constrained=False,
            writable_directories=(),
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise


class NonSingleSelectQueryError(ValueError):
    """SQL that parsed cleanly but is not exactly one SELECT statement.

    The single-SELECT rule's failure modes stay distinct so a caller can face
    them differently: a syntactically invalid string raises the parser's
    ``duckdb.Error`` with DuckDB's own diagnostic, while this exception is a
    WELL-FORMED input that just is not the one allowed shape — a lone
    ``CREATE TABLE``, a multi-statement string, or no statements at all.
    """


def _leading_keyword(sql: str) -> str:
    """Read the first identifier, skipping comments and respecting UTF-8 offsets."""
    encoded_sql = sql.encode()
    for offset, token_type in duckdb.tokenize(sql):
        if token_type is not duckdb.token_type.comment:
            match = _LEADING_IDENTIFIER_RE.match(encoded_sql, offset)
            return match.group(0).decode("ascii").lower() if match else ""
    return ""


def reject_non_single_select(sql: str) -> None:
    """Reject disallowed statements before execution, preserving raw parser errors."""
    parser_connection = duckdb.connect()
    try:
        statements = parser_connection.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise NonSingleSelectQueryError("sql must be exactly one SELECT statement")
        # Parsed text strips empty statements and byte-order marks before tokenization.
        if _leading_keyword(statements[0].query) in _SUBQUERY_FORBIDDEN_LEADING_KEYWORDS:
            raise NonSingleSelectQueryError("sql must be exactly one read-only SELECT statement")
    finally:
        parser_connection.close()


def _reject_tenant_sql(sql: str) -> None:
    """Refuse non-single-SELECT tenant SQL before any connection execute.

    Shared by manifest materialization and the ``output=None`` / dry-run
    count path so both surfaces share one gate. A parser ``duckdb.Error``
    becomes ``ValueError`` for library callers; ``NonSingleSelectQueryError``
    (already a ``ValueError``) propagates unchanged so the service can still
    tell rule rejection from a raw parse failure on
    :func:`reject_non_single_select` itself.
    """
    try:
        reject_non_single_select(sql)
    except duckdb.Error as exc:
        raise ValueError("sql must be exactly one SELECT statement") from exc


def _tenant_relation_sql(sql: str) -> str:
    """Validate a query and remove its optional trailing statement terminator."""
    _reject_tenant_sql(sql)
    tokens = duckdb.tokenize(sql)
    non_comment_tokens = [token for token in tokens if token[1] != duckdb.token_type.comment]
    if non_comment_tokens:
        position, _token_type = non_comment_tokens[-1]
        sql_bytes = sql.encode("utf-8")
        if sql_bytes[position : position + 1] == b";":
            return (sql_bytes[:position] + sql_bytes[position + 1 :]).decode("utf-8")
    return sql


def _stage_manifest_and_count(
    connection: duckdb.DuckDBPyConnection, sql: str, staged_manifest: Path
) -> int:
    """Stage a single validated query and return the persisted row count."""
    connection.sql(_tenant_relation_sql(sql)).write_parquet(str(staged_manifest))

    (row_count,) = connection.execute(
        f"SELECT count(*) FROM read_parquet({quote_sql_string(str(staged_manifest))})"
    ).fetchone() or (0,)
    return int(row_count)


def _collect_coverage(connection: duckdb.DuckDBPyConnection) -> tuple[int, list[CheckCoverage]]:
    (total_episodes,) = connection.execute("SELECT count(*) FROM episodes_latest").fetchall()[0]
    if total_episodes == 0:
        return 0, []
    status_list = ", ".join(quote_sql_string(status) for status in _RAN_STATUSES)
    # Partial reruns leave earlier checks current under different fingerprints.
    # Filter the count so checks with no successful runs still appear as 0/N.
    coverage_rows = connection.execute(
        f"""
        SELECT check_name,
          count(DISTINCT episode_id) FILTER (WHERE status IN ({status_list})) AS episodes_ran
        FROM check_runs_latest
        WHERE status <> {quote_sql_string(CheckStatus.SUPERSEDED.value)}
          AND episode_id IN (SELECT episode_id FROM episodes_latest)
        GROUP BY check_name ORDER BY check_name
        """
    ).fetchall()
    return int(total_episodes), [
        CheckCoverage(
            check_name=str(check_name),
            episodes_ran=int(episodes_ran),
            total_episodes=int(total_episodes),
        )
        for check_name, episodes_ran in coverage_rows
    ]


def stale_episodes(
    catalog_root: "Path | str | StorageRoot",
    *,
    pipeline_version: str,
    schema_version: str | None = None,
) -> list[StaleEpisode]:
    """List sources whose current episode has a different pipeline or schema version."""
    if not pipeline_version.strip():
        # A blank version differs from every cataloged one, so it would
        # report the whole corpus as stale and queue all of it for re-ingest.
        raise ValueError("pipeline_version must not be blank")
    connection = open_catalog_connection(catalog_root)
    try:
        predicate = "pipeline_version IS DISTINCT FROM ?"
        parameters: list[str] = [pipeline_version]
        if schema_version is not None:
            predicate += " OR schema_version IS DISTINCT FROM ?"
            parameters.append(schema_version)
        rows = connection.execute(
            f"""
            SELECT episode_id, uri, source_uri, pipeline_version, schema_version
            FROM episodes_latest WHERE {predicate} ORDER BY episode_id
            """,
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return [
        StaleEpisode(
            episode_id=str(episode_id),
            uri=str(uri),
            source_uri=str(source_uri) if source_uri is not None else None,
            pipeline_version=str(stale_pipeline_version),
            schema_version=str(stale_schema_version),
        )
        for episode_id, uri, source_uri, stale_pipeline_version, stale_schema_version in rows
    ]


def curate(
    catalog_root: "Path | str | StorageRoot",
    sql: str,
    *,
    output: Path | str | None = None,
    constrained: bool = False,
) -> CurationReport:
    """Run ``sql`` over the catalog views; write the result as a manifest.

    ``sql`` is any SELECT (the ``episodes`` wide view covers everyday cuts).
    The manifest is written manifest-last: to a temp file, renamed (or
    uploaded) into place only after the query completed -- a partial manifest
    is unreachable. ``catalog_root`` and ``output`` each accept a local path
    or a bucket URL (``gs://.../manifest.parquet`` uploads the manifest).
    With ``output=None`` the query still runs (row count + coverage
    reporting) but nothing is written. Both paths accept a trailing statement
    terminator or line comment. Every path that executes ``sql`` —
    including ``output=None`` — runs :func:`reject_non_single_select` first
    so dry-run cannot accept DESCRIBE/SHOW/PIVOT (or other non-single-SELECT
    shapes) that the manifest-write path already refuses.

    ``constrained=True`` runs the SQL on a locked-down connection (see
    :func:`open_catalog_connection`) whose only file access is the
    manifest's own private staging directory -- the posture a hosted service
    uses for tenant-supplied SQL. File locking alone does not replace the
    statement gate.
    """
    output_location = None if output is None else parse_storage_root(output)

    location = parse_storage_root(catalog_root)
    _verify_catalog_format(location)
    query_root = _local_query_root(location)

    with ExitStack() as cleanup:
        # A constrained connection locks its staging allowlist when it opens.
        destination: _ManifestDestination = None
        if isinstance(output_location, BucketStorageRoot):
            manifest_parent_url, _, manifest_name = str(output).rpartition("/")
            if not manifest_name:
                raise ValueError(f"manifest output URL {output!r} names no object")
            destination = _BucketManifestDestination(
                parent_url=manifest_parent_url,
                object_name=manifest_name,
                staging_dir=Path(
                    cleanup.enter_context(tempfile.TemporaryDirectory(prefix="hflow-manifest-"))
                ),
            )
        elif isinstance(output_location, LocalStorageRoot):
            local_manifest = output_location.path
            local_manifest.parent.mkdir(parents=True, exist_ok=True)
            # A PRIVATE staging subdirectory, never the output's parent: the
            # constrained allowlist is recursive and covers reads too, so
            # allowlisting the parent would hand tenant SQL everything beside
            # the manifest (a bare filename would expose the whole working
            # directory). Same filesystem, so the final replace stays atomic.
            destination = _LocalManifestDestination(
                final_path=local_manifest,
                staging_dir=Path(
                    cleanup.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix=".hflow-manifest-", dir=local_manifest.parent
                        )
                    )
                ),
            )
        writable_directories = () if destination is None else (destination.staging_dir,)

        connection = _open_connection_over_root(
            query_root, constrained=constrained, writable_directories=writable_directories
        )
        cleanup.callback(connection.close)

        total_episodes, coverage = _collect_coverage(connection)

        manifest_path: Path | str | None
        match destination:
            case _BucketManifestDestination(
                parent_url=parent_url, object_name=object_name, staging_dir=staging_dir
            ):
                staged_manifest = staging_dir / object_name
                row_count = _stage_manifest_and_count(connection, sql, staged_manifest)
                manifest_path = BucketStorageRoot(parent_url).publish(staged_manifest, object_name)
            case _LocalManifestDestination(final_path=final_path, staging_dir=staging_dir):
                staged_manifest = staging_dir / final_path.name
                row_count = _stage_manifest_and_count(connection, sql, staged_manifest)
                staged_manifest.replace(final_path)
                manifest_path = final_path
            case None:
                (row_count,) = (
                    connection.sql(_tenant_relation_sql(sql)).aggregate("count(*)").fetchall()[0]
                )
                manifest_path = None

        return CurationReport(
            manifest_path=manifest_path,
            row_count=int(row_count),
            total_episodes=total_episodes,
            coverage=coverage,
        )
