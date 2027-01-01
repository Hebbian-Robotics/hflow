"""POST /api/v1/curation/preview: wrapped user SQL on a constrained connection."""

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def _preview(api: TestClient, **body: object) -> dict:
    response = api.post("/api/v1/curation/preview", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_preview_returns_rows_columns_count_and_sql(api: TestClient) -> None:
    payload = _preview(api, sql="SELECT episode_id, task, status FROM episodes;")
    assert payload["row_count"] == 4
    assert len(payload["rows"]) == 4
    assert payload["truncated"] is False
    assert payload["column_stats"] is None
    assert [column["name"] for column in payload["columns"]] == ["episode_id", "task", "status"]
    assert all(set(column) == {"name", "type"} for column in payload["columns"])
    assert "SELECT episode_id, task, status FROM episodes" in payload["sql"]


def test_preview_truncation_flag_reflects_the_full_count(api: TestClient) -> None:
    payload = _preview(api, sql="SELECT episode_id FROM episodes", limit=2)
    assert len(payload["rows"]) == 2
    assert payload["row_count"] == 4
    assert payload["truncated"] is True
    assert _preview(api, sql=payload["sql"])["row_count"] == 2


def test_preview_null_timestamps_stay_null(api: TestClient) -> None:
    payload = _preview(api, sql="SELECT NULL::TIMESTAMPTZ AS ts")
    assert payload["rows"] == [{"ts": None}]


@pytest.fixture()
def _non_utc_host_timezone() -> object:
    """Run the body with the process pinned to a non-UTC timezone.

    The constrained connection cannot ``SET TimeZone`` (locked at open), so it
    inherits the host's -- this fixture makes that host non-UTC so a
    timezone-leaking render is observable.
    """
    previous_tz = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    try:
        yield
    finally:
        if previous_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous_tz
        time.tzset()


def test_preview_stats_render_timestamps_in_utc_on_a_non_utc_host(
    api: TestClient, _non_utc_host_timezone: object
) -> None:
    payload = _preview(api, sql="SELECT recorded_at, task, max_velocity FROM episodes", stats=True)
    for row in payload["rows"]:
        assert row["recorded_at"].endswith("+00:00")
    stats_by_column = {entry["column_name"]: entry for entry in payload["column_stats"]}
    assert set(stats_by_column) == {"recorded_at", "task", "max_velocity"}
    recorded_at_stats = stats_by_column["recorded_at"]
    row_timestamps = sorted(datetime.fromisoformat(row["recorded_at"]) for row in payload["rows"])
    expected_bounds = {"min": row_timestamps[0], "max": row_timestamps[-1]}
    for bound_key in ("min", "max"):
        bound_value = recorded_at_stats[bound_key]
        assert bound_value.endswith("+00:00"), bound_value
        parsed_bound = datetime.fromisoformat(bound_value)
        assert parsed_bound.utcoffset() == timedelta(0), bound_value
        assert parsed_bound == expected_bounds[bound_key], bound_value
    # The fixture stamps recorded_at as it appends, so a correct render lands
    # near now. Rows and stats pass through the same projection and would shift
    # together, so agreement alone cannot catch a clock moved into the host zone
    # and then stamped +00:00; the host offset here is whole hours away from UTC.
    assert abs(datetime.now(UTC) - expected_bounds["max"]) < timedelta(hours=1)


def test_preview_handles_json_hostile_result_types(api: TestClient) -> None:
    # DECIMAL literals and nested lists come back JSON-legal, never a 500.
    payload = _preview(api, sql="SELECT 1.5 AS a_decimal, [1, 2] AS a_list")
    assert payload["rows"] == [{"a_decimal": 1.5, "a_list": [1, 2]}]


def test_preview_refuses_sql_that_is_not_a_single_select(api: TestClient) -> None:
    # The parser accepts these; the gate refuses them because they are not
    # exactly one read-only SELECT, with the same sentence pin uses.
    hostile_sql = ["SELECT 1; DROP TABLE episodes", "DELETE FROM episodes"]
    for sql in hostile_sql:
        response = api.post("/api/v1/curation/preview", json={"sql": sql})
        assert response.status_code == 400
        assert response.json()["detail"] == "sql must be exactly one read-only SELECT statement"


def test_preview_preserves_the_duckdb_parser_error(api: TestClient) -> None:
    response = api.post("/api/v1/curation/preview", json={"sql": "SELEC 1"})
    assert response.status_code == 400
    assert "Parser Error" in response.json()["detail"]


def test_preview_binder_and_catalog_errors_never_quote_the_wrapper(api: TestClient) -> None:
    """DuckDB's diagnostic survives, but the location block does not: binder
    and catalog errors are found while executing the preview's own DESCRIBE
    rewrite, so their ``LINE n:`` echo and caret point into text the caller
    never sent (#482). The two errors take different paths through DuckDB, so
    both are pinned."""
    binder = api.post("/api/v1/curation/preview", json={"sql": "SELECT nope FROM episodes"})
    assert binder.status_code == 400
    assert "Binder Error" in binder.json()["detail"]
    assert "nope" in binder.json()["detail"]

    catalog = api.post("/api/v1/curation/preview", json={"sql": "SELECT * FROM no_such_table"})
    assert catalog.status_code == 400
    assert "Catalog Error" in catalog.json()["detail"]
    assert "no_such_table" in catalog.json()["detail"]

    for response in (binder, catalog):
        detail = response.json()["detail"]
        assert "DESCRIBE SELECT * FROM" not in detail
        assert "LINE 1:" not in detail
        assert "^" not in detail


def test_preview_refuses_a_paren_closing_smuggle_as_400_not_500(api: TestClient) -> None:
    # This shape closes the subquery wrapper's paren and smuggles a second
    # statement; it used to 500 (an unhandled IndexError), and its CREATE
    # would run. It must be a clean 400 with nothing executed.
    response = api.post(
        "/api/v1/curation/preview",
        json={
            "sql": "SELECT 1 AS a); CREATE TABLE pwned AS SELECT 1; "
            "SELECT count(*) FROM (SELECT 1 AS a"
        },
    )
    assert response.status_code == 400
    # A DROP smuggle in the same shape is likewise refused, not run.
    drop_smuggle = api.post(
        "/api/v1/curation/preview",
        json={"sql": "SELECT 1 AS a); DROP VIEW episodes; SELECT 1 AS a FROM (SELECT 1 AS a"},
    )
    assert drop_smuggle.status_code == 400
    # ...and episodes is still queryable afterward.
    assert (
        api.post("/api/v1/curation/preview", json={"sql": "SELECT * FROM episodes"}).status_code
        == 200
    )


def test_preview_refuses_an_oversized_sql_body(api: TestClient) -> None:
    # The per-field max_length rejects a multi-megabyte SQL body (422) before
    # it can be executed or persisted.
    huge_sql = "SELECT 1 -- " + "A" * 2_000_000
    response = api.post("/api/v1/curation/preview", json={"sql": huge_sql})
    assert response.status_code == 422


def test_preview_cannot_touch_the_filesystem(api: TestClient, tmp_path: Path) -> None:
    private_csv = tmp_path / "private.csv"
    private_csv.write_text("recording\nprivate\n")
    escaped_path = str(private_csv).replace("'", "''")
    response = api.post(
        "/api/v1/curation/preview", json={"sql": f"SELECT * FROM read_csv('{escaped_path}')"}
    )
    assert response.status_code == 400


def test_preview_limit_bounds_are_enforced(api: TestClient) -> None:
    assert (
        api.post("/api/v1/curation/preview", json={"sql": "SELECT 1", "limit": 0}).status_code
        == 422
    )
    assert (
        api.post("/api/v1/curation/preview", json={"sql": "SELECT 1", "limit": 1001}).status_code
        == 422
    )


def test_preview_blank_sql_is_400(api: TestClient) -> None:
    response = api.post("/api/v1/curation/preview", json={"sql": "  ;  "})
    assert response.status_code == 400
    assert "non-empty" in response.json()["detail"]


def test_preview_still_works_when_read_only(read_only_api: TestClient) -> None:
    response = read_only_api.post(
        "/api/v1/curation/preview", json={"sql": "SELECT count(*) AS n FROM episodes"}
    )
    assert response.status_code == 200
    assert response.json()["rows"] == [{"n": 4}]


def test_preview_without_a_catalog_is_404(empty_workspace_api: TestClient) -> None:
    response = empty_workspace_api.post("/api/v1/curation/preview", json={"sql": "SELECT 1"})
    assert response.status_code == 404
    assert "catalog" in response.json()["detail"]


def test_preview_over_an_empty_catalog_returns_zero_rows(empty_catalog_api: TestClient) -> None:
    payload = _preview(empty_catalog_api, sql="SELECT * FROM episodes")
    assert payload["rows"] == []
    assert payload["row_count"] == 0
    assert payload["truncated"] is False


def test_preview_accepts_select_with_leading_comments_and_cte(api: TestClient) -> None:
    for sql in (
        "-- comment\nSELECT episode_id FROM episodes",
        "/* block */ SELECT episode_id FROM episodes",
        "WITH c AS (SELECT 1 AS one) SELECT * FROM c",
    ):
        assert api.post("/api/v1/curation/preview", json={"sql": sql}).status_code == 200


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 AS value -- end",
        "SELECT 1 AS value; -- end",
        "SELECT 1 AS value; /* end */",
        "SELECT 1 AS value -- end\n",
    ],
)
@pytest.mark.parametrize("stats", [False, True])
def test_preview_accepts_sql_ending_in_a_comment(api: TestClient, sql: str, stats: bool) -> None:
    payload = _preview(api, sql=sql, stats=stats)
    assert payload["rows"] == [{"value": 1}]
    assert payload["row_count"] == 1
    assert (payload["column_stats"] is None) is (not stats)


def test_preview_keeps_semicolons_and_comment_markers_inside_strings(api: TestClient) -> None:
    text = "a; -- not a comment /* nor this */ tiếng Việt;"
    payload = _preview(api, sql=f"SELECT '{text}' AS value; -- end")
    assert payload["rows"] == [{"value": text}]


def test_preview_still_refuses_two_statements_hidden_behind_a_comment(api: TestClient) -> None:
    response = api.post(
        "/api/v1/curation/preview", json={"sql": "SELECT 1 AS value; SELECT 2 -- end"}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "sql must be exactly one read-only SELECT statement"
