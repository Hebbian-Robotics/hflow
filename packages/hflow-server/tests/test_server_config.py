"""GET /api/v1/config and /api/v1/health."""

from importlib.metadata import version
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hflow_server import ServerSettings, create_app
from ui_test_fixtures import PopulatedWorkspace

from hflow.workspace import Workspace


def test_health_reports_ok(api: TestClient) -> None:
    response = api.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_config_reports_local_mode_and_capabilities(
    api: TestClient, populated_workspace: PopulatedWorkspace, runtime_free_cwd: Path
) -> None:
    payload = api.get("/api/v1/config").json()
    assert payload["mode"] == "local"
    assert payload["read_only"] is False  # the default server accepts writes
    assert payload["hflow_version"] == version("hflow")
    assert payload["hflow_server_version"] == version("hflow-server")
    assert payload["data_root"] == str(populated_workspace.data_root)
    assert payload["capabilities"] == {
        "catalog": True,
        "media": True,
        "curation": True,  # a local data root: the studio's writes can land
        "runtime": False,  # no bundle rendered and no HFLOW_AIRFLOW_URL exported
        "pipeline": False,  # no --pipeline configured
    }
    # The trigger form's vocabularies come from the server, never hardcoded.
    assert "full" in payload["run_profiles"]
    assert payload["ingest_modes"] == ["batch", "online"]


def test_config_does_not_restate_the_airflow_deep_link_base(
    bundle_api: TestClient, runtime_free_cwd: Path
) -> None:
    payload = bundle_api.get("/api/v1/config").json()
    assert payload["capabilities"]["runtime"] is True
    assert "airflow_web_url" not in payload


def test_config_runtime_capability_from_the_remote_environment(
    tmp_path: Path,
    unbuilt_assets_dir: Path,
    runtime_free_cwd: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HFLOW_AIRFLOW_URL", "https://workspace.example.com")
    data_root = tmp_path / "bare-root"
    data_root.mkdir()
    settings = ServerSettings(data_root=str(data_root), assets_dir=unbuilt_assets_dir)
    payload = TestClient(create_app(settings)).get("/api/v1/config").json()
    assert payload["capabilities"]["runtime"] is True


def test_config_never_mints_workspace_identity(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    assert api.get("/api/v1/config").json()["workspace_id"] is None
    assert not (populated_workspace.data_root / "workspace.json").exists()


def test_config_reports_a_minted_workspace_identity(tmp_path: Path) -> None:
    # The TEST mints the identity; the server itself never does.
    minted_identity = Workspace.parse(tmp_path).ensure_identity()
    client = TestClient(create_app(ServerSettings(data_root=str(tmp_path))))
    payload = client.get("/api/v1/config").json()
    assert payload["workspace_id"] == minted_identity.workspace_id
