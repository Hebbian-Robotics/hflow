"""POST /api/v1/curation/pin and /api/v1/manifests: immutable pinned cuts."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import patch

import duckdb
import pytest
from fastapi.testclient import TestClient
from hflow_server import _curation
from ui_test_fixtures import PopulatedWorkspace

OK_CUT_SQL = "SELECT episode_id FROM episodes WHERE status = 'ok'"


def _pin(api: TestClient, name: str, sql: str = OK_CUT_SQL, description: str = "") -> dict:
    response = api.post(
        "/api/v1/curation/pin", json={"sql": sql, "name": name, "description": description}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_pin_writes_the_manifest_and_a_registry_entry(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    entry = _pin(writable_api, "Clean Fold Cut!", description="ok episodes only")
    assert entry["name"] == "Clean Fold Cut!"
    assert entry["description"] == "ok episodes only"
    assert entry["sql"] == OK_CUT_SQL
    assert entry["row_count"] == 3
    assert entry["total_episodes"] == 4
    assert len(entry["id"]) == 32  # uuid hex
    assert datetime.fromisoformat(entry["created_at"]).tzinfo is not None
    assert entry["manifest_path"].startswith("manifests/clean-fold-cut-")
    assert entry["manifest_path"].endswith(".parquet")
    assert {coverage["check_name"] for coverage in entry["coverage"]} == {
        "joint_check",
        "media/contact_sheet",
        "camera_blackout",
    }

    manifest_file = writable_workspace.data_root / entry["manifest_path"]
    assert manifest_file.is_file()
    # The pinned Parquet really is the cut: readable, with the cut's rows.
    (row_count,) = duckdb.connect().execute(
        "SELECT count(*) FROM read_parquet(?)", [str(manifest_file)]
    ).fetchone() or (0,)
    assert int(row_count) == 3

    listed = writable_api.get("/api/v1/manifests").json()["manifests"]
    assert [manifest["id"] for manifest in listed] == [entry["id"]]


def test_second_pin_with_the_same_name_gets_a_distinct_file(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    first_entry = _pin(writable_api, "nightly cut")
    second_entry = _pin(writable_api, "nightly cut")
    assert first_entry["manifest_path"] != second_entry["manifest_path"]
    assert (writable_workspace.data_root / first_entry["manifest_path"]).is_file()
    assert (writable_workspace.data_root / second_entry["manifest_path"]).is_file()
    # The registry lists newest first.
    listed_ids = [
        manifest["id"] for manifest in writable_api.get("/api/v1/manifests").json()["manifests"]
    ]
    assert listed_ids == [second_entry["id"], first_entry["id"]]


def test_pinned_manifest_registry_cap_refuses_the_first_entry_past_the_limit(
    writable_api: TestClient,
    writable_workspace: PopulatedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = 1
    monkeypatch.setattr(_curation, "_MAX_PINNED_MANIFESTS", cap)

    first = _pin(writable_api, "first")
    over_cap = writable_api.post("/api/v1/curation/pin", json={"sql": OK_CUT_SQL, "name": "second"})
    assert over_cap.status_code == 409
    assert over_cap.json()["detail"] == (
        f"this workspace already has {cap} pinned manifests "
        "(the registry cap); remove some before pinning more"
    )
    assert writable_api.get("/api/v1/manifests").json()["manifests"] == [first]
    assert list((writable_workspace.data_root / "manifests").glob("*.parquet")) == [
        writable_workspace.data_root / first["manifest_path"]
    ]


def test_a_filename_collision_is_refused_never_overwritten(
    writable_api: TestClient,
    writable_workspace: PopulatedWorkspace,
) -> None:
    with patch("hflow.dataset.datetime") as clock:
        clock.now.return_value = datetime(2026, 8, 21, tzinfo=UTC)
        entry = _pin(writable_api, "pinned once")
        manifest_file = writable_workspace.data_root / entry["manifest_path"]
        original_bytes = manifest_file.read_bytes()
        collision = writable_api.post(
            "/api/v1/curation/pin", json={"sql": "SELECT 1", "name": "pinned once"}
        )
    assert collision.status_code == 409
    assert "never overwritten" in collision.json()["detail"]
    assert list(manifest_file.parent.glob("*.parquet")) == [manifest_file]
    assert manifest_file.read_bytes() == original_bytes
    assert writable_api.get("/api/v1/manifests").json()["manifests"] == [entry]


def test_pin_requires_a_nonempty_name(writable_api: TestClient) -> None:
    assert (
        writable_api.post("/api/v1/curation/pin", json={"sql": OK_CUT_SQL, "name": ""}).status_code
        == 422
    )


def test_pin_names_without_ascii_alphanumerics_fall_back_to_a_slug(
    writable_api: TestClient,
) -> None:
    # Symbols-only and non-Latin-script names are valid: the full Unicode name
    # is stored, and the on-disk filename uses the fallback slug (the
    # timestamp suffix keeps it unique) rather than being refused.
    symbols_only = _pin(writable_api, "!!!")
    assert symbols_only["name"] == "!!!"
    assert symbols_only["manifest_path"].startswith("manifests/manifest-")

    non_latin = _pin(writable_api, "数据集")
    assert non_latin["name"] == "数据集"
    assert non_latin["manifest_path"].startswith("manifests/manifest-")


def test_concurrent_pins_all_land_in_the_registry(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    names = [f"cut-{index}" for index in range(6)]
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        responses = list(
            pool.map(
                lambda name: writable_api.post(
                    "/api/v1/curation/pin", json={"sql": OK_CUT_SQL, "name": name}
                ),
                names,
            )
        )
    for response in responses:
        assert response.status_code == 200, response.text
    acknowledged = {
        response.json()["id"]: response.json()["manifest_path"] for response in responses
    }
    assert len(acknowledged) == len(names)
    registered = writable_api.get("/api/v1/manifests").json()["manifests"]
    assert {entry["id"]: entry["manifest_path"] for entry in registered} == acknowledged
    manifests = writable_workspace.data_root / "manifests"
    assert {
        path.relative_to(writable_workspace.data_root).as_posix()
        for path in manifests.glob("*.parquet")
    } == set(acknowledged.values())
    assert len(set(acknowledged.values())) == len(names)


def test_pin_refuses_sql_that_is_not_a_single_select(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    # Well-formed SQL that is not exactly one read-only SELECT is refused
    # with the fixed sentence, and nothing is registered or written.
    hostile_sql = [
        "SELECT 1; DROP TABLE episodes",
        "COPY (SELECT 1) TO '/tmp/hflow-nope.csv'",
        "CREATE TABLE should_not_exist AS SELECT 1",
        "DELETE FROM episodes",
    ]
    for sql in hostile_sql:
        response = writable_api.post("/api/v1/curation/pin", json={"sql": sql, "name": "hostile"})
        assert response.status_code == 400
        assert response.json()["detail"] == "sql must be exactly one read-only SELECT statement"
    manifests_directory = writable_workspace.data_root / "manifests"
    if manifests_directory.exists():
        assert list(manifests_directory.glob("*.parquet")) == []
    assert writable_api.get("/api/v1/manifests").json()["manifests"] == []


def test_pin_reports_binder_and_catalog_errors_without_publishing(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    binder = writable_api.post(
        "/api/v1/curation/pin", json={"sql": "SELECT nope FROM episodes", "name": "never lands"}
    )
    assert binder.status_code == 400
    assert "Binder Error" in binder.json()["detail"]
    assert "nope" in binder.json()["detail"]

    catalog = writable_api.post(
        "/api/v1/curation/pin", json={"sql": "SELECT * FROM no_such_table", "name": "never lands"}
    )
    assert catalog.status_code == 400
    assert "Catalog Error" in catalog.json()["detail"]
    assert "no_such_table" in catalog.json()["detail"]
    assert list((writable_workspace.data_root / "manifests").glob("*.parquet")) == []
    assert writable_api.get("/api/v1/manifests").json()["manifests"] == []


def test_pin_is_403_when_read_only(read_only_api: TestClient) -> None:
    response = read_only_api.post(
        "/api/v1/curation/pin", json={"sql": OK_CUT_SQL, "name": "should not land"}
    )
    assert response.status_code == 403
    assert "read-only" in response.json()["detail"]


def test_manifest_download_streams_the_parquet_as_an_attachment(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    entry = _pin(writable_api, "download me")
    response = writable_api.get(f"/api/v1/manifests/{entry['id']}/download")
    assert response.status_code == 200
    manifest_file = writable_workspace.data_root / entry["manifest_path"]
    assert response.content == manifest_file.read_bytes()
    content_disposition = response.headers["content-disposition"]
    assert "attachment" in content_disposition
    assert manifest_file.name in content_disposition


def test_manifest_download_of_an_unknown_id_is_404(writable_api: TestClient) -> None:
    assert writable_api.get("/api/v1/manifests/no-such-id/download").status_code == 404


def test_manifest_download_refuses_a_registry_path_outside_the_root(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    # A hand-edited registry pointing outside the data root is contained
    # exactly like hostile media URIs -- refused, path never echoed.
    outside_file = writable_workspace.outside_media_file
    state_file = writable_workspace.data_root / "curation" / "state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    escaping_relative_path = f"../{outside_file.parent.name}/{outside_file.name}"
    state_file.write_text(
        json.dumps(
            {
                "state_version": 1,
                "saved_queries": [],
                "manifests": [
                    {
                        "id": "0" * 32,
                        "name": "escape",
                        "description": "",
                        "sql": "SELECT 1",
                        "manifest_path": escaping_relative_path,
                        "row_count": 1,
                        "total_episodes": 1,
                        "coverage": [],
                        "created_at": "2026-08-21T00:00:00+00:00",
                    }
                ],
            }
        )
    )
    response = writable_api.get(f"/api/v1/manifests/{'0' * 32}/download")
    assert response.status_code == 403
    assert str(outside_file) not in response.text


def test_manifest_download_whose_file_vanished_is_404(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    entry = _pin(writable_api, "soon gone")
    (writable_workspace.data_root / entry["manifest_path"]).unlink()
    assert writable_api.get(f"/api/v1/manifests/{entry['id']}/download").status_code == 404


def test_pin_and_preview_reject_introspection_with_the_same_message(
    writable_api: TestClient, api: TestClient
) -> None:
    # Mirrors preview's gate: PRAGMA/DESCRIBE/SHOW are StatementType.SELECT
    # but the endpoints advertise one read-only SELECT, so both must agree
    # on refusing them (issue #450).
    for sql in (
        "PRAGMA database_list",
        "PRAGMA show_tables",
        "PRAGMA version",
        "DESCRIBE SELECT 1",
        "SHOW TABLES",
        "SUMMARIZE SELECT 1",
        "; SHOW TABLES",
    ):
        pin_response = writable_api.post("/api/v1/curation/pin", json={"sql": sql, "name": "test"})
        preview_response = api.post("/api/v1/curation/preview", json={"sql": sql})
        assert pin_response.status_code == 400, pin_response.text
        assert preview_response.status_code == 400, preview_response.text
        assert pin_response.json()["detail"] == "sql must be exactly one read-only SELECT statement"
        assert preview_response.json()["detail"] == pin_response.json()["detail"]


@pytest.mark.parametrize(
    "sql",
    [
        "; SELECT episode_id FROM episodes",
        ";;SELECT episode_id FROM episodes;",
        "/* lead */ ; -- line\nSELECT episode_id FROM episodes",
        "\ufeff; SELECT episode_id FROM episodes",
    ],
)
def test_pin_and_preview_agree_on_empty_statements_before_the_query(
    writable_api: TestClient, api: TestClient, sql: str
) -> None:
    # The gate's parser skips an empty statement ahead of the query and so
    # does pin; preview's subquery wrapper must skip it too, not fail to parse.
    pin_response = writable_api.post("/api/v1/curation/pin", json={"sql": sql, "name": "leading"})
    preview_response = api.post("/api/v1/curation/preview", json={"sql": sql})
    assert pin_response.status_code == 200, pin_response.text
    assert preview_response.status_code == 200, preview_response.text
    assert pin_response.json()["row_count"] == preview_response.json()["row_count"] == 4


def test_pin_and_preview_accept_alternate_select_forms(writable_api: TestClient) -> None:
    for sql, expected_rows in (
        ("FROM episodes WHERE status = 'ok'", 3),
        ("(SELECT episode_id FROM episodes)", 4),
        ("VALUES (1, 'a'), (2, 'b')", 2),
    ):
        preview = writable_api.post("/api/v1/curation/preview", json={"sql": sql})
        assert preview.status_code == 200, preview.text
        pinned = _pin(writable_api, name=f"accepts {sql[:10]}", sql=sql)
        assert preview.json()["row_count"] == pinned["row_count"] == expected_rows
