"""Keep the workspace usable offline, including the published OpenAPI schema."""

import re

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    ("path", "expected_status"),
    [
        ("/", 200),
        ("/episodes/some-episode-id", 200),
        ("/api/docs", 404),
        ("/api/redoc", 404),
        ("/api/openapi.json", 200),
        ("/api/v1/health", 200),
        ("/api/v1/config", 200),
    ],
)
def test_no_served_surface_references_an_external_host(
    api: TestClient, path: str, expected_status: int
) -> None:
    response = api.get(path)
    assert response.status_code == expected_status
    assert not re.search(r"https?://|cdn\.jsdelivr", response.text, re.IGNORECASE)


def test_the_openapi_schema_is_the_published_contract(api: TestClient) -> None:
    schema = api.get("/api/openapi.json").json()
    assert schema["info"]["title"] == "HFlow workspace API"
    assert "/api/v1/episodes" in schema["paths"]
