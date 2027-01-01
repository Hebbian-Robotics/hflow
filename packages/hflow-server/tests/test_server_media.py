"""Media and canonical byte-serving: content and containment."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hflow_server import ServerSettings, create_app
from ui_test_fixtures import STAMPS, PopulatedWorkspace

import hflow
from hflow.catalog import Catalog, CheckRunRow


def test_media_bytes_are_served_with_content_type(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(f"/api/v1/episodes/{populated_workspace.ok_episode_id}/media/wrist_cam")
    assert response.status_code == 200
    assert response.content == populated_workspace.contact_sheet_file.read_bytes()
    assert response.headers["content-type"] == "image/jpeg"
    # An inert image renders inline, but every media response is still hardened.
    assert "attachment" not in response.headers.get("content-disposition", "")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_any_steps_artifact_is_served_not_only_the_contact_sheet(tmp_path: Path) -> None:
    """The ``artifact/`` key prefix is the qualifier: a user enrichment's MP4
    (here named the way ``hflow.camera_video`` names one) is served inline
    with its media type, and the dossier lists it beside the contact sheet."""
    data_root = tmp_path / "data"
    episodes_dir = data_root / "episodes"
    episodes_dir.mkdir(parents=True)
    media_dir = data_root / "media"
    media_dir.mkdir()
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42 fake mp4 payload"
    (media_dir / "wrist_cam.mp4").write_bytes(mp4_bytes)
    (media_dir / "wrist_cam.jpg").write_bytes(b"\xff\xd8\xff\xe0 jpeg \xff\xd9")
    catalog = Catalog(data_root / "catalog")
    canonical = episodes_dir / "a.canonical.mcap"
    canonical.write_bytes(b"canonical a")
    result = catalog.append_episode(
        canonical_path=canonical,
        stamps=STAMPS,
        episode_metadata={"task": "fold"},
        check_rows=[
            CheckRunRow(
                check_name="media/contact_sheet",
                check_version="v1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.01,
                measurements={"artifact//wrist_cam/compressed": str(media_dir / "wrist_cam.jpg")},
            ),
            CheckRunRow(
                check_name="camera_video",
                check_version="1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.5,
                measurements={
                    "artifact/video:/wrist_cam/compressed": str(media_dir / "wrist_cam.mp4"),
                    "/wrist_cam/compressed/video_start_s": 0.0,
                },
            ),
        ],
    )
    client = TestClient(create_app(ServerSettings(data_root=str(data_root))))

    response = client.get(f"/api/v1/episodes/{result.episode_id}/media/video:/wrist_cam/compressed")
    assert response.status_code == 200
    assert response.content == mp4_bytes
    assert response.headers["content-type"] == "video/mp4"
    assert "attachment" not in response.headers.get("content-disposition", "")

    dossier = client.get(f"/api/v1/episodes/{result.episode_id}").json()
    assert [entry["name"] for entry in dossier["media"]] == [
        "/wrist_cam/compressed",
        "video:/wrist_cam/compressed",
    ]


@pytest.fixture()
def active_media_workspace(tmp_path: Path) -> tuple[TestClient, str]:
    data_root = tmp_path / "data"
    episodes_dir = data_root / "episodes"
    episodes_dir.mkdir(parents=True)
    media_dir = data_root / "media"
    media_dir.mkdir()
    # The payload names the real risk of rendering this inline: script from
    # the UI's own origin can drive every endpoint the API exposes.
    (media_dir / "report.html").write_text("<script>fetch('/api/v1/episodes')</script>")
    (media_dir / "sheet.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"
    )
    catalog = Catalog(data_root / "catalog")
    canonical = episodes_dir / "a.canonical.mcap"
    canonical.write_bytes(b"canonical a")
    result = catalog.append_episode(
        canonical_path=canonical,
        stamps=STAMPS,
        episode_metadata={"task": "fold", "operator": "alice", "embodiment": "arm-1"},
        check_rows=[
            CheckRunRow(
                check_name="media/contact_sheet",
                check_version="v1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.01,
                measurements={
                    "artifact/report": str(media_dir / "report.html"),
                    "artifact/sheet": str(media_dir / "sheet.svg"),
                },
            )
        ],
    )
    client = TestClient(create_app(ServerSettings(data_root=str(data_root))))
    return client, result.episode_id


@pytest.mark.parametrize("artifact", ["report", "sheet"], ids=["html", "svg"])
def test_active_artifact_is_forced_to_download(
    active_media_workspace: tuple[TestClient, str], artifact: str
) -> None:
    client, episode_id = active_media_workspace
    response = client.get(f"/api/v1/episodes/{episode_id}/media/{artifact}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_media_outside_the_data_root_is_403_without_the_path(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(f"/api/v1/episodes/{populated_workspace.escaping_episode_id}/media/outside")
    assert response.status_code == 403
    assert str(populated_workspace.outside_media_file) not in response.text
    assert str(populated_workspace.outside_media_file.parent) not in response.text


def test_media_whose_file_vanished_is_404(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(f"/api/v1/episodes/{populated_workspace.escaping_episode_id}/media/missing")
    assert response.status_code == 404


def test_unknown_artifact_name_is_404(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(
        f"/api/v1/episodes/{populated_workspace.ok_episode_id}/media/no_such_artifact"
    )
    assert response.status_code == 404


def test_media_of_an_unknown_episode_is_404(api: TestClient) -> None:
    assert api.get("/api/v1/episodes/not-an-id/media/wrist_cam").status_code == 404


def test_canonical_bytes_are_served(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(f"/api/v1/episodes/{populated_workspace.ok_episode_id}/canonical")
    assert response.status_code == 200
    assert response.content == populated_workspace.canonical_file.read_bytes()


def test_canonical_outside_the_data_root_is_403(
    api: TestClient, populated_workspace: PopulatedWorkspace
) -> None:
    response = api.get(f"/api/v1/episodes/{populated_workspace.escaping_episode_id}/canonical")
    assert response.status_code == 403


def test_canonical_of_an_unknown_episode_is_404(api: TestClient) -> None:
    assert api.get("/api/v1/episodes/not-an-id/canonical").status_code == 404


def test_container_artifacts_are_rebased_within_the_workspace(tmp_path: Path) -> None:
    data_root = tmp_path / "workspace"
    episode_directory = data_root / "episodes" / "run-0001"
    episode_directory.mkdir(parents=True)
    canonical = episode_directory / "sample.mcap"
    canonical.write_bytes(b"canonical")
    host_media = episode_directory / "wrist_cam.jpg"
    host_media.write_bytes(b"jpeg bytes")
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"private")

    appended = Catalog(data_root / "catalog").append_episode(
        canonical_path=canonical,
        stamps=STAMPS,
        episode_metadata={"task": "fold"},
        check_rows=[
            CheckRunRow(
                check_name="media/contact_sheet",
                check_version="v1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.01,
                measurements={
                    "artifact/wrist_cam": "/opt/airflow/data/episodes/run-0001/wrist_cam.jpg",
                    "artifact/missing": "/opt/airflow/data/episodes/never-synced.jpg",
                    "artifact/escape": "/opt/airflow/data/episodes/../../outside.jpg",
                },
            )
        ],
    )
    client = TestClient(create_app(ServerSettings(data_root=str(data_root))))
    media_url = f"/api/v1/episodes/{appended.episode_id}/media"
    assert client.get(f"{media_url}/wrist_cam").content == host_media.read_bytes()
    assert client.get(f"{media_url}/missing").status_code == 404
    assert client.get(f"{media_url}/escape").status_code in (403, 404)
