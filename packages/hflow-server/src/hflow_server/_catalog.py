"""The query layer: per-request DuckDB connections over one workspace catalog.

Every request opens (and closes) a FRESH connection: the wide ``episodes``
view binds one column per measurement key present at open time (see
``hflow.curation``), so a held connection would never show keys recorded
after startup. Opening is cheap -- the views read local Parquet directly.

Two boundary rules hold everywhere here:

- Filter VALUES travel as DuckDB bind parameters, never string-interpolated.
  The only identifiers ever interpolated are validated against the live
  view's DESCRIBE output (``order_by``) or are literal constants (facet
  columns), then double-quoted.
- ``recorded_at`` leaves DuckDB as ISO-8601 TEXT: materializing a
  TIMESTAMPTZ into Python requires pytz, which hflow deliberately does not
  depend on. The connection is pinned to UTC so the rendering is stable
  across host timezones.
"""

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Literal
from urllib.parse import quote

import duckdb
from pydantic import BaseModel

from hflow.app import ARTIFACT_MEASUREMENT_KEY_PREFIX
from hflow.catalog import episode_status_case_sql
from hflow.curation import open_catalog_connection
from hflow.format import NANOSECONDS_PER_SECOND
from hflow.workspace import Workspace
from hflow_server._contract import (
    CategoricalColumnStats,
    ColumnDescriptor,
    DossierEpisode,
    EpisodeCheckRunRecord,
    EpisodeColumnStats,
    EpisodeDossierResponse,
    EpisodeFacetsResponse,
    EpisodeIntervalRecord,
    EpisodeMeasurementRecord,
    EpisodeMediaArtifact,
    EpisodePageResponse,
    EpisodeStatsResponse,
    EpisodeStatus,
    EpisodeTagRecord,
    EpisodeTimelineResponse,
    NumericColumnStats,
    NumericHistogramBucket,
    SuccessFilterValue,
    TimelineAxisSource,
    TimelineInterval,
    TimelineMeasurement,
    ValueCount,
)
from hflow_server._media import is_uri_servable

# The faceted columns, owned by the response model itself so the served keys
# and the columns actually counted can never diverge.
_FACET_COLUMN_NAMES = tuple(EpisodeFacetsResponse.model_fields)
_SEARCHED_COLUMN_NAMES = ("episode_id", "task", "operator")

# DuckDB's %z emits "+00". The connection uses UTC and JS Date.parse requires "+00:00".
_ISO_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S.%f+00:00"


class UnknownOrderColumnError(ValueError):
    """``order_by`` named a column the live episodes view does not have."""


def open_workspace_connection(data_root: str) -> duckdb.DuckDBPyConnection:
    """One fresh connection over ``<data_root>/catalog`` (see the module note)."""
    connection = open_catalog_connection(Workspace.parse(data_root).catalog_root)
    connection.execute("SET TimeZone = 'UTC'")
    return connection


def utc_iso_text(timestamp_expression: str, alias: str) -> str:
    """SQL rendering a (UTC-pinned) timestamp expression as ISO-8601 text.

    ``timestamp_expression`` and ``alias`` are code-owned constants, never
    user input.
    """
    return f"strftime({timestamp_expression}, '{_ISO_TIMESTAMP_FORMAT}') AS {alias}"


def _recorded_at_as_iso_text(qualified_column: str = "recorded_at") -> str:
    return utc_iso_text(qualified_column, "recorded_at")


def json_safe_value(value: object) -> object:
    """One DuckDB cell as a JSON-legal value.

    Datetimes become ISO-8601 strings (a safety net -- timestamp columns are
    already rendered to TEXT in SQL) and NaN/inf doubles become null: both
    are illegal in JSON and would otherwise poison the whole payload. The
    remaining branches exist for the curation studio, where arbitrary user
    SELECTs can materialize types JSON cannot carry (DECIMAL literals,
    BLOBs, INTERVALs, nested LISTs/STRUCTs): containers are converted
    element-wise and anything else is rendered as text -- a legal query must
    never 500 over its result types.
    """
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    if isinstance(value, Decimal):
        return json_safe_value(float(value))
    if isinstance(value, list | tuple):
        return [json_safe_value(element) for element in value]
    if isinstance(value, dict):
        return {str(key): json_safe_value(element) for key, element in value.items()}
    if isinstance(value, bytes | bytearray):
        return value.decode("utf-8", errors="replace")
    return str(value)


def fetched_json_safe_rows(executed_query: duckdb.DuckDBPyConnection) -> list[dict[str, object]]:
    column_names = [str(column[0]) for column in executed_query.description or []]
    return [
        {name: json_safe_value(cell) for name, cell in zip(column_names, row, strict=True)}
        for row in executed_query.fetchall()
    ]


def _validated_records[ContractRecord: BaseModel](
    record_model: type[ContractRecord], executed_query: duckdb.DuckDBPyConnection
) -> list[ContractRecord]:
    """A fixed-column query's rows as contract records.

    Rows pass through :func:`json_safe_value` first, so a NaN double is
    already null by the time the model sees it.
    """
    return [record_model.model_validate(row) for row in fetched_json_safe_rows(executed_query)]


@dataclass(frozen=True)
class EpisodeListFilters:
    """Parsed /api/v1/episodes filter params -- values only, never SQL.

    ``status`` and ``success`` keep the refined types the HTTP boundary
    already parsed them into: this layer never re-checks them, and a caller
    cannot hand it a spelling the SQL below would silently match nothing for.
    """

    tasks: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()
    embodiments: tuple[str, ...] = ()
    orchestrator_run_ids: tuple[str, ...] = ()
    status: EpisodeStatus | None = None
    success: SuccessFilterValue | None = None
    search: str | None = None


def quoted_identifier(column_name: str) -> str:
    return '"' + column_name.replace('"', '""') + '"'


def _escaped_like_fragment(raw_value: str) -> str:
    """User text made literal inside a LIKE pattern (backslash-escaped)."""
    return raw_value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _quoted_sql_literal(value: str) -> str:
    """One string value as a single-quoted SQL literal (internal quotes doubled)."""
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class _CompiledFilters:
    """The WHERE conditions in two parallel forms plus the bind values.

    ``executed_conditions`` carry ``?`` placeholders bound by ``parameters``;
    ``display_conditions`` inline the same values as quoted literals. Building
    the display form here (rather than by splitting rendered SQL on '?') means
    an order_by identifier that itself contains '?' can never be miscounted as
    a placeholder.
    """

    executed_conditions: list[str]
    display_conditions: list[str]
    parameters: list[str]

    def executed_where(self) -> str:
        return (
            (" WHERE " + " AND ".join(self.executed_conditions)) if self.executed_conditions else ""
        )

    def display_where(self) -> str:
        return (
            (" WHERE " + " AND ".join(self.display_conditions)) if self.display_conditions else ""
        )


def _compiled_conditions(filters: EpisodeListFilters) -> _CompiledFilters:
    executed_conditions: list[str] = []
    display_conditions: list[str] = []
    parameters: list[str] = []
    exact_match_columns = (
        ("task", filters.tasks),
        ("operator", filters.operators),
        ("embodiment", filters.embodiments),
        ("orchestrator_run_id", filters.orchestrator_run_ids),
    )
    for column_name, values in exact_match_columns:
        if values:
            quoted_column = quoted_identifier(column_name)
            placeholders = ", ".join("?" for _ in values)
            executed_conditions.append(f"{quoted_column} IN ({placeholders})")
            inlined = ", ".join(_quoted_sql_literal(value) for value in values)
            display_conditions.append(f"{quoted_column} IN ({inlined})")
            parameters.extend(values)
    if filters.status is not None:
        executed_conditions.append('"status" = ?')
        display_conditions.append(f'"status" = {_quoted_sql_literal(filters.status)}')
        parameters.append(filters.status)
    if filters.success is not None:
        # Stored success is a stringified boolean whose casing varies by the
        # recording producer; the filter accepts "true"/"false" regardless.
        executed_conditions.append('lower("success") = ?')
        display_conditions.append(f'lower("success") = {_quoted_sql_literal(filters.success)}')
        parameters.append(filters.success)
    if filters.search:
        like_pattern = "%" + _escaped_like_fragment(filters.search) + "%"
        pattern_literal = _quoted_sql_literal(like_pattern)
        executed_disjuncts = " OR ".join(
            f"{quoted_identifier(name)} ILIKE ? ESCAPE '\\'" for name in _SEARCHED_COLUMN_NAMES
        )
        display_disjuncts = " OR ".join(
            f"{quoted_identifier(name)} ILIKE {pattern_literal} ESCAPE '\\'"
            for name in _SEARCHED_COLUMN_NAMES
        )
        executed_conditions.append("(" + executed_disjuncts + ")")
        display_conditions.append("(" + display_disjuncts + ")")
        parameters.extend([like_pattern] * len(_SEARCHED_COLUMN_NAMES))
    return _CompiledFilters(
        executed_conditions=executed_conditions,
        display_conditions=display_conditions,
        parameters=parameters,
    )


def described_episode_columns(connection: duckdb.DuckDBPyConnection) -> list[ColumnDescriptor]:
    """The wide view's live columns."""
    return [
        ColumnDescriptor(name=str(row[0]), type=str(row[1]))
        for row in connection.execute("DESCRIBE episodes").fetchall()
    ]


def query_episode_page(
    connection: duckdb.DuckDBPyConnection,
    filters: EpisodeListFilters,
    *,
    order_by: str,
    descending: bool,
    limit: int,
    offset: int,
) -> EpisodePageResponse:
    """One filtered, ordered page plus the total over the SAME filters."""
    columns = described_episode_columns(connection)
    live_column_names = {column.name for column in columns}
    if order_by not in live_column_names:
        raise UnknownOrderColumnError(
            f"unknown order_by column {order_by!r}; order by one of the episodes view's "
            "columns (the 'columns' field of this endpoint lists them)"
        )
    compiled = _compiled_conditions(filters)
    direction = "DESC" if descending else "ASC"
    # Stable ties keep pages disjoint across independent DuckDB queries.
    order_clause = f'ORDER BY {quoted_identifier(order_by)} {direction}, "episode_id" ASC'
    executed_tail = (
        f"FROM episodes{compiled.executed_where()} {order_clause} LIMIT {limit} OFFSET {offset}"
    )
    display_tail = (
        f"FROM episodes{compiled.display_where()} {order_clause} LIMIT {limit} OFFSET {offset}"
    )
    # The executed form renders recorded_at to ISO text in SQL (see the module
    # note); the displayed form stays the logical query a user would write.
    executed_sql = f"SELECT * REPLACE ({_recorded_at_as_iso_text()}) {executed_tail}"
    display_sql = f"SELECT * {display_tail}"
    rows = fetched_json_safe_rows(connection.execute(executed_sql, compiled.parameters))
    count_row = connection.execute(
        f"SELECT count(*) FROM episodes{compiled.executed_where()}", compiled.parameters
    ).fetchone()
    total = int(count_row[0]) if count_row is not None else 0
    return EpisodePageResponse(rows=rows, total=total, columns=columns, sql=display_sql)


def query_episode_facets(connection: duckdb.DuckDBPyConnection) -> EpisodeFacetsResponse:
    """Facet value counts over the wide episodes view; NULL buckets skipped."""
    facets: dict[str, list[ValueCount]] = {}
    for facet_column_name in _FACET_COLUMN_NAMES:
        quoted_column = quoted_identifier(facet_column_name)
        value_counts = connection.execute(
            f"SELECT {quoted_column} AS value, count(*) AS value_count FROM episodes "
            f"WHERE {quoted_column} IS NOT NULL "
            "GROUP BY 1 ORDER BY value_count DESC, value ASC"
        ).fetchall()
        facets[facet_column_name] = [
            ValueCount(value=str(value), count=int(count)) for value, count in value_counts
        ]
    return EpisodeFacetsResponse.model_validate(facets)


HISTOGRAM_BUCKET_COUNT = 12
TOP_VALUE_LIMIT = 8
LOW_CARDINALITY_LIMIT = 32

_NUMERIC_STAT_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "FLOAT",
        "DOUBLE",
    }
)
_CATEGORICAL_STAT_TYPES = frozenset({"VARCHAR", "BOOLEAN"})

_StatKind = Literal["numeric", "categorical"]


def _stat_kind(duckdb_type: str) -> _StatKind | None:
    """ "numeric"/"categorical" for distributable column types, else ``None``
    (timestamps, JSON blobs, and nested types have no mini-distribution)."""
    normalized_type = duckdb_type.upper()
    if normalized_type in _NUMERIC_STAT_TYPES or normalized_type.startswith("DECIMAL"):
        return "numeric"
    if normalized_type in _CATEGORICAL_STAT_TYPES:
        return "categorical"
    return None


@dataclass(frozen=True)
class _NumericColumnPlan:
    """One numeric column that earned a histogram, with its bucket geometry."""

    name: str
    minimum: float
    maximum: float

    @property
    def bucket_width(self) -> float:
        return (self.maximum - self.minimum) / HISTOGRAM_BUCKET_COUNT


@dataclass(frozen=True)
class _CategoricalColumnPlan:
    """One low-cardinality column that earned a top-values breakdown."""

    name: str
    non_null_count: int


def query_episode_stats(
    connection: duckdb.DuckDBPyConnection, filters: EpisodeListFilters
) -> EpisodeStatsResponse:
    """Per-column mini-distributions over the CURRENT filter set.

    Reuses the episode list's filter compilation (one source of truth), so
    the sparkbars always describe exactly the rows the table shows. Two
    scans total: one aggregate pass classifying every candidate column
    (skipping degenerate ones -- all NULL, a single value, NaN/inf-poisoned
    numerics, id-like all-unique or over-the-cap categoricals), then one
    UNION ALL query computing every surviving column's histogram buckets or
    top values against a shared filtered CTE.
    """
    compiled = _compiled_conditions(filters)
    parameters = compiled.parameters
    where_sql = compiled.executed_where()
    candidate_columns = [
        (column.name, kind)
        for column in described_episode_columns(connection)
        if (kind := _stat_kind(column.type)) is not None
    ]
    if not candidate_columns:
        return EpisodeStatsResponse(columns=[])

    aggregate_expressions: list[str] = []
    for column_name, kind in candidate_columns:
        quoted_column = quoted_identifier(column_name)
        if kind == "numeric":
            aggregate_expressions.extend(
                (
                    f"count({quoted_column})",
                    f"min(CAST({quoted_column} AS DOUBLE))",
                    f"max(CAST({quoted_column} AS DOUBLE))",
                )
            )
        else:
            aggregate_expressions.extend(
                (f"count({quoted_column})", f"count(DISTINCT {quoted_column})")
            )
    aggregate_row = connection.execute(
        f"SELECT {', '.join(aggregate_expressions)} FROM episodes{where_sql}", parameters
    ).fetchone()
    if aggregate_row is None:
        return EpisodeStatsResponse(columns=[])

    plans: list[_NumericColumnPlan | _CategoricalColumnPlan] = []
    value_index = 0
    for column_name, kind in candidate_columns:
        if kind == "numeric":
            non_null_count, minimum, maximum = aggregate_row[value_index : value_index + 3]
            value_index += 3
            if int(non_null_count or 0) == 0 or minimum is None or maximum is None:
                continue
            minimum, maximum = float(minimum), float(maximum)
            # Even finite bounds can overflow when subtracted.
            if (
                not (math.isfinite(minimum) and math.isfinite(maximum))
                or not math.isfinite(maximum - minimum)
                or minimum >= maximum
            ):
                continue
            plans.append(_NumericColumnPlan(name=column_name, minimum=minimum, maximum=maximum))
        else:
            non_null_count, distinct_count = aggregate_row[value_index : value_index + 2]
            value_index += 2
            non_null_count, distinct_count = int(non_null_count or 0), int(distinct_count or 0)
            if distinct_count < 2 or distinct_count > LOW_CARDINALITY_LIMIT:
                continue
            if distinct_count == non_null_count and distinct_count > 2:
                # Every value unique: an identifier, not a distribution.
                continue
            plans.append(_CategoricalColumnPlan(name=column_name, non_null_count=non_null_count))
    if not plans:
        return EpisodeStatsResponse(columns=[])

    union_branches: list[str] = []
    for plan in plans:
        quoted_column = quoted_identifier(plan.name)
        name_literal = _quoted_sql_literal(plan.name)
        if isinstance(plan, _NumericColumnPlan):
            # Bounds are data-derived finite floats (never user input), so
            # their repr()s are safe SQL literals.
            union_branches.append(
                f"SELECT {name_literal} AS column_name, "
                f"least(CAST(floor((CAST({quoted_column} AS DOUBLE) - {plan.minimum!r}) "
                f"/ {plan.bucket_width!r}) AS BIGINT), {HISTOGRAM_BUCKET_COUNT - 1}) "
                "AS bucket_index, "
                "CAST(NULL AS VARCHAR) AS value, count(*) AS bucket_count "
                f"FROM filtered WHERE {quoted_column} IS NOT NULL GROUP BY 2"
            )
        else:
            union_branches.append(
                "SELECT * FROM ("
                f"SELECT {name_literal} AS column_name, CAST(NULL AS BIGINT) AS bucket_index, "
                f"CAST({quoted_column} AS VARCHAR) AS value, count(*) AS bucket_count "
                f"FROM filtered WHERE {quoted_column} IS NOT NULL "
                f"GROUP BY 3 ORDER BY bucket_count DESC, value ASC LIMIT {TOP_VALUE_LIMIT})"
            )
    # One query for every column: the shared CTE binds the filter parameters
    # exactly once and each branch aggregates the same filtered rows.
    distribution_rows = connection.execute(
        f"WITH filtered AS (SELECT * FROM episodes{where_sql})\n"
        + "\nUNION ALL\n".join(union_branches),
        parameters,
    ).fetchall()

    bucket_counts_by_column: dict[str, dict[int, int]] = {}
    value_counts_by_column: dict[str, list[tuple[str, int]]] = {}
    for column_name, bucket_index, value, count in distribution_rows:
        if bucket_index is not None:
            bucket_counts_by_column.setdefault(str(column_name), {})[int(bucket_index)] = int(count)
        else:
            value_counts_by_column.setdefault(str(column_name), []).append((str(value), int(count)))

    stat_columns: list[EpisodeColumnStats] = []
    for plan in plans:
        if isinstance(plan, _NumericColumnPlan):
            bucket_counts = bucket_counts_by_column.get(plan.name, {})
            stat_columns.append(
                NumericColumnStats(
                    name=plan.name,
                    buckets=[
                        NumericHistogramBucket(
                            lo=plan.minimum + index * plan.bucket_width,
                            hi=(
                                plan.maximum
                                if index == HISTOGRAM_BUCKET_COUNT - 1
                                else plan.minimum + (index + 1) * plan.bucket_width
                            ),
                            count=bucket_counts.get(index, 0),
                        )
                        for index in range(HISTOGRAM_BUCKET_COUNT)
                    ],
                )
            )
        else:
            # UNION ALL guarantees no cross-branch order; re-rank here.
            top_values = sorted(
                value_counts_by_column.get(plan.name, ()),
                key=lambda entry: (-entry[1], entry[0]),
            )
            stat_columns.append(
                CategoricalColumnStats(
                    name=plan.name,
                    values=[ValueCount(value=value, count=count) for value, count in top_values],
                    other_count=plan.non_null_count - sum(count for _value, count in top_values),
                )
            )
    return EpisodeStatsResponse(columns=stat_columns)


def find_media_uri(
    connection: duckdb.DuckDBPyConnection, episode_id: str, artifact_name: str
) -> str | None:
    """The cataloged URI behind one (episode, artifact name), if recorded.

    Any step's artifact qualifies: the ``artifact/`` key prefix is reserved
    for URIs the framework itself published (``hflow.app``), so a user
    enrichment's mask or the ``camera_video`` MP4 is as servable as the
    built-in contact sheet. ``measurements_latest`` holds one row per
    (episode, key), so two steps cannot both own one name.
    """
    row = connection.execute(
        "SELECT value_text FROM measurements_latest "
        "WHERE episode_id = ? AND key = ? AND value_text IS NOT NULL",
        [episode_id, ARTIFACT_MEASUREMENT_KEY_PREFIX + artifact_name],
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


def find_canonical_uri(connection: duckdb.DuckDBPyConnection, episode_id: str) -> str | None:
    """The latest cataloged canonical-file URI for one episode, if known."""
    row = connection.execute(
        "SELECT uri FROM episodes_latest WHERE episode_id = ?", [episode_id]
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


def query_latest_run_intervals(
    connection: duckdb.DuckDBPyConnection, episode_id: str
) -> list[EpisodeIntervalRecord]:
    """One episode's intervals from each check's LATEST run -- the current evidence.

    ``check_version`` rides in from that run's ``check_runs_latest`` row because the
    intervals table does not carry one itself. One owner for this join: the
    dossier and the timeline must never disagree about which run's intervals
    an episode "has", and an earlier stage's intervals remain visible after
    subsequent stages append.
    """
    return _validated_records(
        EpisodeIntervalRecord,
        connection.execute(
            """
            SELECT i.label, i.start_ns, i.end_ns, i.check_name, r.check_version
            FROM intervals AS i
            JOIN check_runs_latest AS r
              USING (episode_id, run_fingerprint, check_name)
            WHERE i.episode_id = ?
            ORDER BY i.start_ns, i.label
            """,
            [episode_id],
        ),
    )


def query_episode_dossier(
    connection: duckdb.DuckDBPyConnection, episode_id: str, *, data_root: str
) -> EpisodeDossierResponse | None:
    """Everything the episode page shows, or ``None`` when the id is unknown."""
    status_sql = episode_status_case_sql(quarantined_column="episode.quarantined")
    episode_rows = fetched_json_safe_rows(
        connection.execute(
            f"SELECT * REPLACE ({_recorded_at_as_iso_text()}), {status_sql} AS status "
            "FROM episodes_latest AS episode WHERE episode_id = ?",
            [episode_id],
        )
    )
    if not episode_rows:
        return None
    episode_row = episode_rows[0]
    raw_quarantine_tags = episode_row.get("quarantine_tags_json")
    quarantine_tags = (
        [str(tag) for tag in json.loads(str(raw_quarantine_tags))] if raw_quarantine_tags else []
    )
    episode = DossierEpisode.model_validate({**episode_row, "quarantine_tags": quarantine_tags})

    measurements = _validated_records(
        EpisodeMeasurementRecord,
        connection.execute(
            "SELECT key, value_double, value_text, value_bool, check_name, check_version, "
            f"{_recorded_at_as_iso_text()} "
            "FROM measurements_latest WHERE episode_id = ? ORDER BY key",
            [episode_id],
        ),
    )
    check_runs = _validated_records(
        EpisodeCheckRunRecord,
        connection.execute(
            "SELECT check_name, check_version, critical, status, duration_s, error, "
            f"{_recorded_at_as_iso_text()}, run_fingerprint "
            "FROM check_runs WHERE episode_id = ? ORDER BY recorded_at DESC, check_name ASC",
            [episode_id],
        ),
    )
    intervals = query_latest_run_intervals(connection, episode_id)
    tags = _validated_records(
        EpisodeTagRecord,
        connection.execute(
            f"SELECT t.tag, t.check_name, {_recorded_at_as_iso_text('r.recorded_at')} "
            "FROM tags AS t "
            "JOIN check_runs_latest AS r "
            "  USING (episode_id, run_fingerprint, check_name) "
            "WHERE t.episode_id = ? ORDER BY t.tag",
            [episode_id],
        ),
    )
    history = fetched_json_safe_rows(
        connection.execute(
            f"SELECT * REPLACE ({_recorded_at_as_iso_text()}) "
            "FROM episodes_raw WHERE episode_id = ? "
            "ORDER BY recorded_at DESC, run_fingerprint DESC",
            [episode_id],
        )
    )

    media_rows = connection.execute(
        "SELECT key, value_text FROM measurements_latest "
        "WHERE episode_id = ? AND key LIKE ? AND value_text IS NOT NULL "
        "ORDER BY key",
        [episode_id, ARTIFACT_MEASUREMENT_KEY_PREFIX + "%"],
    ).fetchall()
    quoted_episode_id = quote(episode_id, safe="")
    media: list[EpisodeMediaArtifact] = []
    for key, artifact_uri in media_rows:
        artifact_name = str(key).removeprefix(ARTIFACT_MEASUREMENT_KEY_PREFIX)
        served_url = (
            f"/api/v1/episodes/{quoted_episode_id}/media/{quote(artifact_name, safe='/')}"
            if is_uri_servable(str(artifact_uri), data_root=data_root)
            else None
        )
        media.append(
            EpisodeMediaArtifact(name=artifact_name, uri=str(artifact_uri), url=served_url)
        )

    canonical_uri = episode_row.get("uri")
    canonical_url = (
        f"/api/v1/episodes/{quoted_episode_id}/canonical"
        if isinstance(canonical_uri, str) and is_uri_servable(canonical_uri, data_root=data_root)
        else None
    )
    return EpisodeDossierResponse(
        episode=episode,
        measurements=measurements,
        check_runs=check_runs,
        intervals=intervals,
        tags=tags,
        history=history,
        media=media,
        canonical_url=canonical_url,
    )


_NANOSECONDS_PER_DURATION_UNIT = {
    "ns": 1,
    "us": 1_000,
    "ms": 1_000_000,
    "s": NANOSECONDS_PER_SECOND,
    "min": 60 * NANOSECONDS_PER_SECOND,
}

_UNIT_BY_KEY_SUFFIX: dict[str, str] = {
    **{unit: unit for unit in _NANOSECONDS_PER_DURATION_UNIT},
    **dict.fromkeys(("sec", "secs", "second", "seconds"), "s"),
    **dict.fromkeys(("mins", "minute", "minutes"), "min"),
    "hz": "Hz",
    # Angular rate. Spelled as one token deliberately: a key ending
    # ``_deg_per_s`` would have ``s`` as its tail and be labelled seconds.
    "dps": "deg/s",
    "pct": "%",
    "percent": "%",
    "ratio": "ratio",
    "count": "count",
    "bytes": "bytes",
    "mb": "MB",
    "gb": "GB",
    "m": "m",
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "deg": "deg",
    "rad": "rad",
    "kg": "kg",
    "n": "N",
}


def _measurement_unit(key: str) -> str | None:
    _, separator, suffix = key.rpartition("_")
    # ``min`` is also short for "minimum", as in ``luma_avg_min``.
    if suffix.lower() == "min" and "duration" not in key.lower():
        return None
    return _UNIT_BY_KEY_SUFFIX.get(suffix.lower()) if separator else None


def _duration_nanoseconds(measurement: TimelineMeasurement) -> float | None:
    if "duration" not in measurement.key.lower() or measurement.value <= 0:
        return None
    # Unknown duration units default to seconds. A known non-time unit rules out a duration.
    scale = _NANOSECONDS_PER_DURATION_UNIT.get(measurement.unit or "s")
    return measurement.value * scale if scale is not None else None


def _interval_kind(label: str | None, check_name: str | None) -> str:
    """The colour group for one interval label.

    Labels are conventionally ``<kind>:<topic>`` (``gap:/imu``,
    ``joint_discontinuity:/joint_states``), so the prefix is the group. A
    label with no prefix groups by itself; an empty label falls back to the
    check that produced it, which is the only honest grouping left.
    """
    text = label.strip() if label is not None else ""
    if not text:
        return check_name if check_name else "interval"
    prefix = text.split(":", 1)[0].strip()
    return prefix or text


def _relative_seconds(absolute_ns: int | None, span_start_ns: int | None) -> float | None:
    if span_start_ns is None or absolute_ns is None:
        return None
    return (absolute_ns - span_start_ns) / NANOSECONDS_PER_SECOND


def _recorded_time_bounds(
    connection: duckdb.DuckDBPyConnection, episode_id: str
) -> tuple[int, int] | None:
    """The episode's cataloged ``start_ns``/``end_ns``, or ``None``.

    A catalog written entirely by an older hflow has no such columns at all
    (the views are ``SELECT *`` over its Parquet files), so their presence is
    checked before they are named; a row that has the columns but NULL in
    them (an episode file without statistics) reads the same as no columns.
    """
    column_names = {
        str(row[0]) for row in connection.execute("DESCRIBE episodes_latest").fetchall()
    }
    if not {"start_ns", "end_ns"} <= column_names:
        return None
    row = connection.execute(
        "SELECT start_ns, end_ns FROM episodes_latest WHERE episode_id = ?", [episode_id]
    ).fetchone()
    if row is None or row[0] is None or row[1] is None:
        return None
    return int(row[0]), int(row[1])


def query_episode_timeline(
    connection: duckdb.DuckDBPyConnection, episode_id: str
) -> EpisodeTimelineResponse | None:
    """One episode's time axis, computed server-side (``None`` when unknown).

    The axis is the episode's recorded time bounds when the catalog holds them
    (``episodes.start_ns``/``end_ns``, the first and last message log time),
    widened only if an interval falls outside them. A row an older hflow
    wrote has no bounds, so the span then falls back to the latest run's
    intervals, extended by any duration measurement that claims a longer
    episode; an episode with no intervals but a duration measurement gets a
    zero-based axis; an episode with neither gets nulls, and a client says
    the span is unknown rather than drawing a fabricated axis.
    ``axis_source`` names which of those produced the axis, because only the
    recorded one places video frames and intervals on a shared clock.
    """
    if (
        connection.execute(
            "SELECT 1 FROM episodes_latest WHERE episode_id = ?", [episode_id]
        ).fetchone()
        is None
    ):
        return None
    recorded_bounds = _recorded_time_bounds(connection, episode_id)

    interval_rows = query_latest_run_intervals(connection, episode_id)
    measurement_rows = connection.execute(
        "SELECT key, value_double FROM measurements_latest "
        "WHERE episode_id = ? AND value_double IS NOT NULL ORDER BY key",
        [episode_id],
    ).fetchall()
    numeric_measurements = [
        TimelineMeasurement(key=str(key), value=float(value), unit=_measurement_unit(str(key)))
        for key, value in measurement_rows
        # NaN/inf poison a bar chart exactly as they poison JSON: drop them.
        if isinstance(value, int | float) and math.isfinite(float(value))
    ]

    interval_starts = [row.start_ns for row in interval_rows if row.start_ns is not None]
    interval_ends = [row.end_ns for row in interval_rows if row.end_ns is not None]
    longest_claimed_duration_ns = max(
        (
            duration
            for measurement in numeric_measurements
            if (duration := _duration_nanoseconds(measurement)) is not None
        ),
        default=None,
    )

    start_ns: int | None = None
    end_ns: int | None = None
    axis_source: TimelineAxisSource | None = None
    if recorded_bounds is not None:
        recorded_start_ns, recorded_end_ns = recorded_bounds
        # The file's own clock wins; an interval outside it (a check stamping
        # past the last message) still has to land on the axis, so widen.
        start_ns = min([recorded_start_ns, *interval_starts])
        end_ns = max([recorded_end_ns, *interval_ends])
        axis_source = "recorded"
    elif interval_starts:
        start_ns = min(interval_starts)
        end_ns = max([*interval_ends, start_ns])
        if longest_claimed_duration_ns is not None:
            end_ns = max(end_ns, start_ns + int(longest_claimed_duration_ns))
        axis_source = "intervals"
    elif longest_claimed_duration_ns is not None:
        start_ns, end_ns = 0, int(longest_claimed_duration_ns)
        axis_source = "duration_measurement"

    duration_s = (
        (end_ns - start_ns) / NANOSECONDS_PER_SECOND
        if start_ns is not None and end_ns is not None
        else None
    )
    return EpisodeTimelineResponse(
        start_ns=start_ns,
        end_ns=end_ns,
        duration_s=duration_s,
        axis_source=axis_source,
        intervals=[
            TimelineInterval(
                label=row.label,
                start_ns=row.start_ns,
                end_ns=row.end_ns,
                start_s=_relative_seconds(row.start_ns, start_ns),
                end_s=_relative_seconds(row.end_ns, start_ns),
                check_name=row.check_name,
                kind=_interval_kind(row.label, row.check_name),
            )
            for row in interval_rows
        ],
        measurements=numeric_measurements,
    )
