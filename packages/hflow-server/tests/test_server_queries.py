"""/api/v1/queries: saved-query CRUD over the sidecar state."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from hflow_server import ServerSettings, _curation, create_app
from ui_test_fixtures import PopulatedWorkspace


def _created_query(api: TestClient, name: str, sql: str) -> dict:
    response = api.post("/api/v1/queries", json={"name": name, "sql": sql})
    assert response.status_code == 200, response.text
    return response.json()


def test_saved_query_registry_cap_refuses_the_first_entry_past_the_limit(
    writable_api: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    cap = 1
    monkeypatch.setattr(_curation, "_MAX_SAVED_QUERIES", cap)

    first = writable_api.post("/api/v1/queries", json={"name": "first", "sql": "SELECT 1"})
    assert first.status_code == 200

    over_cap = writable_api.post("/api/v1/queries", json={"name": "second", "sql": "SELECT 2"})
    assert over_cap.status_code == 409
    assert over_cap.json()["detail"] == (
        f"this workspace already has {cap} saved queries "
        "(the sidecar cap); remove some before saving more"
    )
    assert writable_api.get("/api/v1/queries").json()["queries"] == [first.json()]


def test_create_list_update_delete_roundtrip(writable_api: TestClient) -> None:
    assert writable_api.get("/api/v1/queries").json() == {"queries": []}
    created = _created_query(writable_api, "ok cut", "SELECT * FROM episodes")
    assert set(created) == {"id", "name", "sql", "updated_at"}
    assert created["name"] == "ok cut"

    listed = writable_api.get("/api/v1/queries").json()["queries"]
    assert listed == [created]

    renamed = writable_api.put(f"/api/v1/queries/{created['id']}", json={"name": "great cut"})
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "great cut"
    assert renamed.json()["sql"] == created["sql"]  # untouched fields survive

    new_sql = "SELECT episode_id FROM episodes WHERE status = 'ok'"
    edited = writable_api.put(f"/api/v1/queries/{created['id']}", json={"sql": new_sql})
    assert edited.status_code == 200
    assert edited.json()["sql"] == new_sql
    assert edited.json()["name"] == "great cut"
    assert edited.json()["updated_at"] >= created["updated_at"]

    deleted = writable_api.delete(f"/api/v1/queries/{created['id']}")
    assert deleted.status_code == 204
    assert writable_api.get("/api/v1/queries").json() == {"queries": []}


def test_unknown_query_ids_are_404(writable_api: TestClient) -> None:
    assert writable_api.put("/api/v1/queries/missing", json={"name": "x"}).status_code == 404
    assert writable_api.delete("/api/v1/queries/missing").status_code == 404


def test_create_requires_nonempty_name_and_sql(writable_api: TestClient) -> None:
    assert (
        writable_api.post("/api/v1/queries", json={"name": "", "sql": "SELECT 1"}).status_code
        == 422
    )
    assert (
        writable_api.post("/api/v1/queries", json={"name": "   ", "sql": "SELECT 1"}).status_code
        == 400
    )
    assert writable_api.post("/api/v1/queries", json={"name": "q", "sql": " ; "}).status_code == 400


def test_update_to_a_blank_name_or_sql_is_refused(writable_api: TestClient) -> None:
    created = _created_query(writable_api, "keep me", "SELECT 1")
    assert (
        writable_api.put(f"/api/v1/queries/{created['id']}", json={"name": " "}).status_code == 400
    )
    assert (
        writable_api.put(f"/api/v1/queries/{created['id']}", json={"sql": ";"}).status_code == 400
    )


def test_create_refuses_oversized_name_and_sql(writable_api: TestClient) -> None:
    over_long_name = writable_api.post(
        "/api/v1/queries", json={"name": "n" * 201, "sql": "SELECT 1"}
    )
    assert over_long_name.status_code == 422
    over_long_sql = writable_api.post(
        "/api/v1/queries", json={"name": "ok", "sql": "SELECT 1 -- " + "A" * 100_001}
    )
    assert over_long_sql.status_code == 422


def _oversized_query_body() -> dict[str, str]:
    """A body far larger than the request cap, and than any per-field cap."""
    return {"name": "ok", "sql": "SELECT 1 -- " + "A" * (5 * 1024 * 1024)}


def test_oversized_request_body_is_refused_at_the_boundary(writable_api: TestClient) -> None:
    # Refused before the body is parsed or persisted, not by a per-field cap.
    response = writable_api.post("/api/v1/queries", json=_oversized_query_body())
    assert response.status_code == 413


def test_the_body_cap_holds_without_a_declared_content_length(writable_api: TestClient) -> None:
    """A streamed request declares no length; the cap cannot trust the claim.

    A chunked POST sends no Content-Length at all, so a cap that reads only
    the header lets the whole body be buffered and parsed -- and a 422 over
    an oversized SQL string echoes every byte of it back.
    """

    def streamed_oversized_body() -> Iterator[bytes]:
        yield b'{"name": "ok", "sql": "SELECT 1 -- '
        for _ in range(6):
            yield b"A" * (1024 * 1024)
        yield b'"}'

    response = writable_api.post(
        "/api/v1/queries",
        content=streamed_oversized_body(),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert "content-length" not in response.request.headers


def test_query_writes_are_403_when_read_only(read_only_api: TestClient) -> None:
    assert read_only_api.get("/api/v1/config").json()["read_only"] is True
    assert read_only_api.get("/api/v1/queries").status_code == 200  # reading stays open
    refusals = [
        read_only_api.post("/api/v1/queries", json={"name": "x", "sql": "SELECT 1"}),
        read_only_api.put("/api/v1/queries/some-id", json={"name": "x"}),
        read_only_api.delete("/api/v1/queries/some-id"),
    ]
    for refusal in refusals:
        assert refusal.status_code == 403
        assert "read-only" in refusal.json()["detail"]


def test_saved_queries_persist_across_server_restarts(
    writable_api: TestClient, writable_workspace: PopulatedWorkspace
) -> None:
    created = _created_query(writable_api, "durable", "SELECT 1")
    restarted_api = TestClient(
        create_app(ServerSettings(data_root=str(writable_workspace.data_root)))
    )
    assert restarted_api.get("/api/v1/queries").json()["queries"] == [created]
