"""AirflowClient against a stub HTTP server (no Docker, no Airflow)."""

import contextlib
import copy
import json
import threading
import time
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
from runtime_test_helpers import InstantlyAdvancingClock, unused_local_port

from hflow.cli import main
from hflow.runtime import (
    AirflowClient,
    AirflowClientError,
    AirflowDagRun,
    AirflowTaskInstance,
    BearerToken,
    PasswordCredentials,
    RemoteRuntimeEndpoint,
    RuntimeConfig,
    describe_remote_status,
    render_bundle,
    resolve_remote_endpoint,
)


class _StubAirflowHandler(BaseHTTPRequestHandler):
    """Just enough of Airflow's surface: token, health, dagRuns."""

    issued_tokens: ClassVar[list[str]] = []
    requests_seen: ClassVar[list[tuple[str, str, dict[str, Any] | None, str | None]]] = []
    request_headers_seen: ClassVar[list[dict[str, str]]] = []
    healthy: ClassVar[bool] = True
    expire_first_token: ClassVar[bool] = False
    health_response_body: ClassVar[bytes | None] = None
    health_delay_s: ClassVar[float] = 0.0
    dag_run_response_body: ClassVar[dict[str, Any] | bytes | None] = None
    task_instances_response_body: ClassVar[dict[str, Any] | bytes | None] = None
    mapped_instance_count: ClassVar[int] = 0
    task_instance_pages_served: ClassVar[list[tuple[int, int]]] = []
    fail_task_instances_on_page: ClassVar[int | None] = None
    task_instance_page_overlap: ClassVar[int] = 0
    task_instance_max_page_limit: ClassVar[int | None] = None
    task_instance_omit_total: ClassVar[bool] = False
    task_instance_ignores_offset: ClassVar[bool] = False
    dag_run_redirect_status: ClassVar[int | None] = None
    dag_run_redirect_location: ClassVar[str | None] = None
    dag_run_failure_status: ClassVar[int | None] = None
    patch_redirect_status: ClassVar[int | None] = None
    patch_redirect_location: ClassVar[str | None] = None
    health_redirect_location: ClassVar[str | None] = None
    health_redirect_served: ClassVar[bool] = False
    missing_dag_response_body: ClassVar[bytes | None] = None

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return None
        return json.loads(self.rfile.read(length))

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        self._respond_bytes(status, json.dumps(payload).encode())

    def _respond_bytes(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def _redirect(self, status: int, location: str, body: bytes = b"") -> None:
        self.send_response(status)
        self.send_header("Location", location)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _record(self, payload: dict[str, Any] | None) -> str | None:
        authorization = self.headers.get("Authorization")
        type(self).requests_seen.append((self.command, self.path, payload, authorization))
        type(self).request_headers_seen.append(dict(self.headers.items()))
        return authorization

    def do_POST(self) -> None:
        payload = self._read_json()
        authorization = self._record(payload)
        if self.path == "/auth/token":
            assert payload is not None
            if payload.get("password") != "right-password":
                self._respond(401, {"detail": "bad credentials"})
                return
            token = f"token-{len(type(self).issued_tokens)}"
            type(self).issued_tokens.append(token)
            self._respond(201, {"access_token": token})
            return
        if self.path.startswith("/api/v2/dags/") and self.path.endswith("/dagRuns"):
            if not self._require_bearer(authorization):
                return
            redirect_status = type(self).dag_run_redirect_status
            if redirect_status is not None:
                self._redirect(
                    redirect_status,
                    type(self).dag_run_redirect_location or "/redirected",
                    b'{"detail":"reverse proxy redirect"}',
                )
                return
            failure_status = type(self).dag_run_failure_status
            if failure_status is not None:
                self._respond(
                    failure_status,
                    {"detail": "scheduler accepted nothing"},
                )
                return
            if self._respond_with_body_override(type(self).dag_run_response_body):
                return
            requested_run_id = (payload or {}).get("dag_run_id")
            if requested_run_id == "already-exists" or (payload or {}).get("conf", {}).get(
                "force_conflict"
            ):
                self._respond(409, {"detail": "dag run already exists"})
                return
            self._respond(200, {"dag_run_id": requested_run_id or "manual__1", "state": "queued"})
            return
        self._respond(404, {"detail": self.path})

    def _task_instance_page(self, request_query: str) -> dict[str, Any] | None:
        """One page of the run's task instances, sliced the way Airflow's is."""
        query = urllib.parse.parse_qs(request_query)
        limit = int(query.get("limit", ["50"])[0])
        offset = int(query.get("offset", ["0"])[0])
        # Airflow clamps limit to api.maximum_page_limit and does not error.
        ceiling = type(self).task_instance_max_page_limit
        if ceiling is not None:
            limit = min(limit, ceiling)
        type(self).task_instance_pages_served.append((limit, offset))
        if len(type(self).task_instance_pages_served) == type(self).fail_task_instances_on_page:
            return None
        every_instance = [{"task_id": "plan", "map_index": -1}] + [
            {"task_id": "process_batch", "map_index": index}
            for index in range(type(self).mapped_instance_count)
        ]
        start = max(0, offset - type(self).task_instance_page_overlap)
        if type(self).task_instance_ignores_offset:
            # Serves the first page whatever the offset, while total_entries
            # still claims there is more. Nothing new ever arrives and the
            # response is never empty, so the offset and the total both fail as
            # stopping conditions. Bounded at six pages so a client that cannot
            # stop fails its test rather than hanging the suite.
            start = 0
            if len(type(self).task_instance_pages_served) > 6:
                return {"task_instances": [], "total_entries": len(every_instance)}
        page: dict[str, Any] = {"task_instances": every_instance[start : start + limit]}
        if not type(self).task_instance_omit_total:
            page["total_entries"] = len(every_instance)
        return page

    def do_GET(self) -> None:
        authorization = self._record(None)
        request_path, _, request_query = self.path.partition("?")
        if request_path == "/api/v2/monitor/health-redirected":
            self._respond(
                200,
                {
                    "metadatabase": {"status": "healthy"},
                    "scheduler": {"status": "healthy"},
                    "dag_processor": {"status": "healthy"},
                },
            )
            return
        if request_path.endswith("/taskInstances"):
            if not self._require_bearer(authorization):
                return
            if self._respond_with_body_override(type(self).task_instances_response_body):
                return
            page = self._task_instance_page(request_query)
            if page is None:
                self._respond(500, {"detail": "scheduler unavailable"})
                return
            self._respond(200, page)
            return
        if "/dagRuns/" in self.path:
            if not self._require_bearer(authorization):
                return
            if self._respond_with_body_override(type(self).dag_run_response_body):
                return
            existing_run_id = self.path.rsplit("/", 1)[-1]
            self._respond(200, {"dag_run_id": existing_run_id, "state": "running"})
            return
        if "/dagRuns" in self.path:  # the run LIST (with or without ?limit=)
            if not self._require_bearer(authorization):
                return
            if self._respond_with_body_override(type(self).dag_run_response_body):
                return
            self._respond(200, {"dag_runs": [{"dag_run_id": "manual__1", "state": "success"}]})
            return
        if self.path.startswith("/api/v2/dags/"):
            if not self._require_bearer(authorization):
                return
            requested_dag_id = self.path.rsplit("/", 1)[-1]
            if requested_dag_id == "missing_dag":
                missing_dag_response_body = type(self).missing_dag_response_body
                if missing_dag_response_body is not None:
                    self._respond_bytes(404, missing_dag_response_body)
                    return
                self._respond(404, {"detail": "DAG not found"})
                return
            self._respond(200, {"dag_id": requested_dag_id})
            return
        if self.path == "/api/v2/monitor/health":
            if type(self).health_delay_s > 0:
                time.sleep(type(self).health_delay_s)
            health_redirect_location = type(self).health_redirect_location
            if health_redirect_location is not None and not type(self).health_redirect_served:
                type(self).health_redirect_served = True
                self._redirect(307, health_redirect_location)
                return
            health_response_body = type(self).health_response_body
            if health_response_body is not None:
                self._respond_bytes(200, health_response_body)
                return
            status = "healthy" if type(self).healthy else "unhealthy"
            self._respond(
                200,  # always 200: the body is the signal
                {
                    "metadatabase": {"status": status},
                    "scheduler": {"status": status, "latest_scheduler_heartbeat": "now"},
                    "triggerer": {"status": None},
                    "dag_processor": {"status": status},
                },
            )
            return
        self._respond(404, {"detail": self.path})

    def do_PATCH(self) -> None:
        payload = self._read_json()
        authorization = self._record(payload)
        if self.path.startswith("/api/v2/dags/"):
            if not self._require_bearer(authorization):
                return
            patch_redirect_status = type(self).patch_redirect_status
            if patch_redirect_status is not None:
                self._redirect(
                    patch_redirect_status,
                    type(self).patch_redirect_location or "/redirected",
                    b'{"detail":"trailing slash redirect"}',
                )
                return
            requested_dag_id = self.path.rsplit("/", 1)[-1]
            self._respond(200, {"dag_id": requested_dag_id, "is_paused": False})
            return
        self._respond(404, {"detail": self.path})

    def _require_bearer(self, authorization: str | None) -> bool:
        """Answer 401 and return False unless ``authorization`` is a live token."""
        if self._bearer_ok(authorization):
            return True
        self._respond(401, {"detail": "expired"})
        return False

    def _respond_with_body_override(self, body: dict[str, Any] | bytes | None) -> bool:
        """Serve a test-supplied body verbatim, returning whether one was set."""
        if body is None:
            return False
        if isinstance(body, bytes):
            self._respond_bytes(200, body)
        else:
            self._respond(200, body)
        return True

    def _bearer_ok(self, authorization: str | None) -> bool:
        if authorization is None or not authorization.startswith("Bearer "):
            return False
        token = authorization.removeprefix("Bearer ")
        if type(self).expire_first_token and token == type(self).issued_tokens[0]:
            return False  # simulate an expired first token
        return token in type(self).issued_tokens

    def log_message(self, format: str, *args: Any) -> None:
        pass


# Every knob a test can set on the stub, captured at its class default. A knob
# added to the class is reset without also being listed here.
_STUB_AIRFLOW_DEFAULTS = {
    attribute_name: copy.copy(default_value)
    for attribute_name, default_value in vars(_StubAirflowHandler).items()
    if not attribute_name.startswith("_") and not callable(default_value)
}


def _reset_stub_airflow_state() -> None:
    for attribute_name, default_value in _STUB_AIRFLOW_DEFAULTS.items():
        setattr(_StubAirflowHandler, attribute_name, copy.copy(default_value))


def _requests_to(path_suffix: str) -> list[tuple[str, str, dict[str, Any] | None, str | None]]:
    """Recorded requests whose path ends with ``path_suffix``, in arrival order."""
    return [entry for entry in _StubAirflowHandler.requests_seen if entry[1].endswith(path_suffix)]


@pytest.fixture(scope="module")
def stub_server_base_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubAirflowHandler)
    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    server_thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


@pytest.fixture()
def stub_server(stub_server_base_url: str) -> str:
    _reset_stub_airflow_state()
    return stub_server_base_url


def test_trigger_fetches_token_once_and_sends_bearer(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")
    first = client.trigger_dag_run("pipeline_ingest", conf={"uris": ["a.mcap"]})
    second = client.ingest("pipeline_ingest", ["b.mcap"])
    assert first.state == "queued"
    assert second.state == "queued"
    assert len(_StubAirflowHandler.issued_tokens) == 1  # token cached across calls

    trigger_index = next(
        index
        for index, entry in enumerate(_StubAirflowHandler.requests_seen)
        if entry[1].endswith("/dagRuns")
    )
    method, path, payload, authorization = _StubAirflowHandler.requests_seen[trigger_index]
    assert (method, path) == ("POST", "/api/v2/dags/pipeline_ingest/dagRuns")
    assert payload == {"logical_date": None, "conf": {"uris": ["a.mcap"]}}
    assert authorization == "Bearer token-0"
    headers = _StubAirflowHandler.request_headers_seen[trigger_index]
    assert headers["Accept"] == "application/json"
    assert headers["Content-Type"] == "application/json"


def test_dag_get_request(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    assert client.dag("pipeline_ingest") == {"dag_id": "pipeline_ingest"}

    dag_requests = [
        entry
        for entry in _StubAirflowHandler.requests_seen
        if entry[0] == "GET" and entry[1] == "/api/v2/dags/pipeline_ingest"
    ]
    assert len(dag_requests) == 1
    assert dag_requests[0][3] == "Bearer token-0"


def test_unpause_dag_patch_request(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    assert client.unpause_dag("pipeline_ingest") == {
        "dag_id": "pipeline_ingest",
        "is_paused": False,
    }

    patch_requests = [
        entry
        for entry in _StubAirflowHandler.requests_seen
        if entry[0] == "PATCH" and entry[1] == "/api/v2/dags/pipeline_ingest"
    ]
    assert len(patch_requests) == 1
    assert patch_requests[0][2] == {"is_paused": False}
    assert patch_requests[0][3] == "Bearer token-0"


def test_connection_error_maps_to_typed_client_error() -> None:
    client = AirflowClient(f"http://127.0.0.1:{unused_local_port()}", "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.health()

    assert error_info.value.status is None
    assert error_info.value.body == ""
    assert "unreachable" in str(error_info.value)


def test_request_timeout_expiry_maps_to_typed_client_error(stub_server: str) -> None:
    _StubAirflowHandler.health_delay_s = 0.2
    with (
        AirflowClient(stub_server, "airflow", "right-password", request_timeout_s=0.01) as client,
        pytest.raises(AirflowClientError) as error_info,
    ):
        client.health()

    assert error_info.value.status is None
    assert error_info.value.body == ""
    assert "unreachable" in str(error_info.value)
    assert "timed out" in str(error_info.value)


def test_expired_token_is_refreshed_once(stub_server: str) -> None:
    _StubAirflowHandler.expire_first_token = True
    client = AirflowClient(stub_server, "airflow", "right-password")
    result = client.trigger_dag_run("pipeline_ingest")
    assert result.state == "queued"
    assert len(_StubAirflowHandler.issued_tokens) == 2  # refreshed exactly once


def test_caller_supplied_dag_run_id_makes_retries_idempotent(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")
    created = client.ingest("pipeline_ingest", ["a.mcap"], dag_run_id="my-run-1")
    assert created == AirflowDagRun(
        dag_run_id="my-run-1",
        state="queued",
        logical_date=None,
        start_date=None,
        end_date=None,
        conf={},
    )

    # A retry whose id already exists gets the EXISTING run back, not a 409.
    existing = client.trigger_dag_run("pipeline_ingest", dag_run_id="already-exists")
    assert existing == AirflowDagRun(
        dag_run_id="already-exists",
        state="running",
        logical_date=None,
        start_date=None,
        end_date=None,
        conf={},
    )


def test_dag_run_response_is_parsed_into_typed_model(stub_server: str) -> None:
    _StubAirflowHandler.dag_run_response_body = {
        "dag_run_id": "run-1",
        "state": "running",
        "logical_date": "2026-08-22T03:06:55+00:00",
        "start_date": "2026-08-22T03:07:00+00:00",
        "end_date": None,
        "conf": {"uris": ["a.mcap"]},
    }
    client = AirflowClient(stub_server, "airflow", "right-password")

    run = client.dag_run("pipeline_ingest", "run-1")

    assert run == AirflowDagRun(
        dag_run_id="run-1",
        state="running",
        logical_date="2026-08-22T03:06:55+00:00",
        start_date="2026-08-22T03:07:00+00:00",
        end_date=None,
        conf={"uris": ["a.mcap"]},
    )


def test_task_instance_response_is_parsed_into_typed_model(stub_server: str) -> None:
    _StubAirflowHandler.task_instances_response_body = {
        "task_instances": [
            {
                "task_id": "process_batch",
                "state": "success",
                "start_date": "2026-08-22T03:07:00+00:00",
                "end_date": "2026-08-22T03:07:05+00:00",
                "queued_when": "2026-08-22T03:06:59+00:00",
                "try_number": 2,
                "map_index": 3,
                "duration": 5.0,
            }
        ]
    }
    client = AirflowClient(stub_server, "airflow", "right-password")

    instances = client.task_instances("pipeline_ingest", "run-1")

    assert instances == [
        AirflowTaskInstance(
            task_id="process_batch",
            state="success",
            start_date="2026-08-22T03:07:00+00:00",
            end_date="2026-08-22T03:07:05+00:00",
            queued_at="2026-08-22T03:06:59+00:00",
            try_number=2,
            map_index=3,
            duration=5.0,
        )
    ]


def test_malformed_dag_run_item_raises_typed_client_error(stub_server: str) -> None:
    _StubAirflowHandler.dag_run_response_body = {"dag_runs": ["not-an-object"]}
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError, match="returned a DAG run that is not a JSON object"):
        client.dag_runs("pipeline_ingest")


def test_malformed_task_instance_item_raises_typed_client_error(stub_server: str) -> None:
    _StubAirflowHandler.task_instances_response_body = {"task_instances": ["not-an-object"]}
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(
        AirflowClientError, match="returned a task instance that is not a JSON object"
    ):
        client.task_instances("pipeline_ingest", "run-1")


def test_per_run_endpoints_address_the_same_run(stub_server: str) -> None:
    """One run id, one URL rule -- whichever per-run endpoint asks for it.

    Airflow's own ids carry ':' and '+', and a caller-supplied idempotency id
    may carry '#', which urllib reads as a fragment and drops from the path.
    Left raw, the run detail and its task instances would describe two
    different runs (and the 409 retry in trigger_dag_run would 404).
    """
    client = AirflowClient(stub_server, "airflow", "right-password")
    dag_run_id = "manual__2026-08-22T03:06:55+00:00#retry-1"
    client.dag_run("pipeline_ingest", dag_run_id)
    client.task_instances("pipeline_ingest", dag_run_id)

    encoded_run = "manual__2026-08-22T03%3A06%3A55%2B00%3A00%23retry-1"
    per_run_paths = [
        path
        for method, path, _payload, _authorization in _StubAirflowHandler.requests_seen
        if method == "GET" and "/dagRuns/" in path
    ]
    assert [path.partition("?")[0] for path in per_run_paths] == [
        f"/api/v2/dags/pipeline_ingest/dagRuns/{encoded_run}",
        f"/api/v2/dags/pipeline_ingest/dagRuns/{encoded_run}/taskInstances",
    ]


def test_conflict_without_a_dag_run_id_still_raises(stub_server: str) -> None:
    # Without a caller id there is nothing to idempotently return; the 409
    # must surface.
    client = AirflowClient(stub_server, "airflow", "right-password")
    with pytest.raises(AirflowClientError) as error_info:
        client.trigger_dag_run("pipeline_ingest", conf={"force_conflict": True})
    assert error_info.value.status == 409


def test_http_status_body_and_excerpt_are_preserved(stub_server: str) -> None:
    _StubAirflowHandler.missing_dag_response_body = (
        b'{"detail":"DAG not found ' + b"x" * 250 + b' end-of-response"}'
    )
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.dag("missing_dag")

    message = str(error_info.value)
    assert error_info.value.status == 404
    assert error_info.value.body.endswith(' end-of-response"}')
    assert message.startswith(f"GET {stub_server}/api/v2/dags/missing_dag failed with HTTP 404")
    assert "DAG not found" in message
    assert "end-of-response" not in message
    assert "\n" not in message


def test_ingest_refuses_a_batch_count_the_run_could_not_honour(stub_server: str) -> None:
    """The conf's owner refuses it here, before a run exists to fail.

    ``plan_batches`` enforces ``>= 1`` inside the sync sub-DAG's plan task, so
    without this the SDK reports a triggered run and the operator's history
    collects a failure for a value the client could have named.
    """
    client = AirflowClient(stub_server, "airflow", "right-password")
    with pytest.raises(ValueError, match="batch_count must be >= 1, got 0"):
        client.ingest("pipeline_ingest", ["a.mcap"], batch_count=0)
    assert _StubAirflowHandler.requests_seen == []


@pytest.mark.parametrize(
    "uri",
    [
        "   ",
        ".",
        "./",
        "a/..",
        "a/b/../..",
        "/etc/passwd",
        "../outside.mcap",
        r"\episodes-in\a.mcap",
        r"episodes-in\a.mcap",
        r"a\..\..\outside.mcap",
        # Windows anchors with forward slashes: no backslash to catch them, so
        # these reach the anchor check rather than the separator check. Main
        # accepted all three at every entry point.
        "C:/windows/system32/a.mcap",
        "C:a.mcap",
        "//server/share/a.mcap",
    ],
)
def test_ingest_rejects_invalid_uri_before_making_http_requests(stub_server: str, uri: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(ValueError, match=r"non-empty string|separator|relative to the data root"):
        client.ingest("pipeline_ingest", [uri])

    assert _StubAirflowHandler.requests_seen == []


@pytest.mark.parametrize(
    ("uri", "uri_in_trigger_conf"),
    [
        ("episodes-in/run_0001.mcap", "episodes-in/run_0001.mcap"),
        # Not a drive: two letters before the colon. A coarser "contains a
        # colon" or "second character is a colon" rule would refuse these,
        # and they are legal relative paths on a POSIX data root.
        ("CC:/notadrive/a.mcap", "CC:/notadrive/a.mcap"),
        ("file:with:colons.mcap", "file:with:colons.mcap"),
        # A safe internal segment: refused would be wrong, and rewriting it to
        # 'b.mcap' would change the persisted identity (#314 non-goal).
        ("a/../b.mcap", "a/../b.mcap"),
        # Surrounding whitespace is the one rewrite: it is trimmed.
        pytest.param("  a.mcap  ", "a.mcap", id="surrounding-whitespace-trimmed"),
    ],
)
def test_ingest_sends_safe_uris_in_trigger_conf(
    stub_server: str, uri: str, uri_in_trigger_conf: str
) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    client.ingest("pipeline_ingest", [uri])

    trigger_request = _requests_to("/dagRuns")[0]
    assert trigger_request[2] == {
        "logical_date": None,
        "conf": {"uris": [uri_in_trigger_conf], "profile": "full", "mode": "batch"},
    }


def test_ingest_serializes_selected_step_names(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    client.ingest(
        "pipeline_ingest",
        ["a.mcap"],
        step_names=("camera_integrity", "hand_activity"),
    )

    trigger_request = _requests_to("/dagRuns")[0]
    assert trigger_request[2] == {
        "logical_date": None,
        "conf": {
            "uris": ["a.mcap"],
            "profile": "full",
            "mode": "batch",
            "step_names": ["camera_integrity", "hand_activity"],
        },
    }


def test_bad_credentials_surface_clearly(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "wrong-password")
    with pytest.raises(AirflowClientError) as error_info:
        client.trigger_dag_run("pipeline_ingest")
    assert error_info.value.status == 401


def test_health_parses_body_not_status(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")
    assert client.health().healthy

    _StubAirflowHandler.healthy = False
    unhealthy = client.health()  # still HTTP 200: the body is the signal
    assert not unhealthy.healthy
    assert "scheduler=unhealthy" in unhealthy.summary()


def test_get_redirect_is_followed(stub_server: str) -> None:
    _StubAirflowHandler.health_redirect_location = "/api/v2/monitor/health-redirected"
    client = AirflowClient(stub_server, "airflow", "right-password")

    assert client.health().healthy

    health_paths = [
        path
        for method, path, _payload, _authorization in _StubAirflowHandler.requests_seen
        if method == "GET" and path.startswith("/api/v2/monitor/health")
    ]
    assert health_paths == [
        "/api/v2/monitor/health",
        "/api/v2/monitor/health-redirected",
    ]


def test_post_redirect_is_refused_without_rewrite_to_get(stub_server: str) -> None:
    _StubAirflowHandler.dag_run_redirect_status = 307
    _StubAirflowHandler.dag_run_redirect_location = "/api/v2/redirected"
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.trigger_dag_run("pipeline_ingest")

    assert error_info.value.status == 307
    trigger_requests = _requests_to("/dagRuns")
    redirected_requests = _requests_to("/api/v2/redirected")
    assert len(trigger_requests) == 1
    assert redirected_requests == []


def test_post_redirect_error_includes_location_header(stub_server: str) -> None:
    _StubAirflowHandler.dag_run_redirect_status = 301
    _StubAirflowHandler.dag_run_redirect_location = "https://airflow.example/api/v2/dags/x/dagRuns"
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.trigger_dag_run("pipeline_ingest")

    message = str(error_info.value)
    assert error_info.value.status == 301
    assert error_info.value.body == '{"detail":"reverse proxy redirect"}'
    assert "failed with HTTP 301: redirect location: https://airflow.example" in message
    assert "reverse proxy redirect" in message


def test_post_redirect_location_diagnostic_is_bounded(stub_server: str) -> None:
    long_location = "https://airflow.example/" + ("redirect/" * 100)
    _StubAirflowHandler.dag_run_redirect_status = 301
    _StubAirflowHandler.dag_run_redirect_location = long_location
    with (
        AirflowClient(stub_server, "airflow", "right-password") as client,
        pytest.raises(AirflowClientError) as error_info,
    ):
        client.trigger_dag_run("pipeline_ingest")

    message = str(error_info.value)
    excerpt = message.split("failed with HTTP 301: ", 1)[1]
    assert error_info.value.status == 301
    assert error_info.value.body == '{"detail":"reverse proxy redirect"}'
    assert excerpt.startswith("redirect location: https://airflow.example/redirect/")
    assert len(excerpt) == 200


def test_patch_redirect_is_refused(stub_server: str) -> None:
    _StubAirflowHandler.patch_redirect_status = 308
    _StubAirflowHandler.patch_redirect_location = (
        "https://airflow.example/api/v2/dags/pipeline_ingest"
    )
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.unpause_dag("pipeline_ingest")

    message = str(error_info.value)
    assert error_info.value.status == 308
    assert error_info.value.body == '{"detail":"trailing slash redirect"}'
    assert "redirect location: https://airflow.example/api/v2/dags/pipeline_ingest" in message


def test_post_is_sent_once_on_server_failure(stub_server: str) -> None:
    _StubAirflowHandler.dag_run_failure_status = 503
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.trigger_dag_run("pipeline_ingest")

    assert error_info.value.status == 503
    trigger_requests = _requests_to("/dagRuns")
    assert len(trigger_requests) == 1


def test_cli_bundle_uses_local_credentials_and_defaults_even_with_remote_environment(
    stub_server: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pipeline = tmp_path / "demo_pipeline.py"
    pipeline.write_text("import hflow\napp = hflow.App('demo')\n")
    bundle = tmp_path / "bundle"
    render_bundle(
        RuntimeConfig(
            pipeline_file=pipeline,
            data_root=tmp_path / "data",
            admin_password="right-password",
            api_port=int(stub_server.rsplit(":", 1)[1]),
        ),
        bundle,
    )
    monkeypatch.setenv("HFLOW_AIRFLOW_URL", "http://127.0.0.1:1")
    assert main(["ingest", "  a.mcap  ", "sub/b.mcap", "--bundle-dir", str(bundle)]) == 0
    (login,) = _requests_to("/auth/token")
    assert login[2] == {"username": "airflow", "password": "right-password"}
    (trigger,) = _requests_to("/api/v2/dags/demo_pipeline_ingest/dagRuns")
    assert trigger[2] == {
        "logical_date": None,
        "conf": {"uris": ["a.mcap", "sub/b.mcap"], "mode": "batch", "profile": "full"},
    }
    output = capsys.readouterr().out
    assert "manual__1" in output
    assert "profile full, batch lane" in output


def test_cli_remote_ingest_triggers_selected_steps_without_a_bundle(
    stub_server: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _StubAirflowHandler.issued_tokens.append("minted-token")
    monkeypatch.setenv("HFLOW_AIRFLOW_TOKEN", "minted-token")
    assert (
        main(
            [
                "ingest",
                "a.mcap",
                "--airflow-url",
                stub_server,
                "--dag-id",
                "kitchen_ingest",
                "--profile",
                "relabel",
                "--online",
                "--step",
                "caption",
                "--step",
                "embedding",
            ]
        )
        == 0
    )
    (trigger,) = _requests_to("/api/v2/dags/kitchen_ingest/dagRuns")
    assert trigger[2] == {
        "logical_date": None,
        "conf": {
            "uris": ["a.mcap"],
            "profile": "relabel",
            "mode": "online",
            "step_names": ["caption", "embedding"],
        },
    }
    assert trigger[3] == "Bearer minted-token"
    output = capsys.readouterr().out
    assert "manual__1" in output
    assert "profile relabel, online lane" in output
    assert f"watch it at {stub_server}" in output


def test_cli_ingest_reports_scheduler_failure(
    stub_server: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _StubAirflowHandler.issued_tokens.append("minted-token")
    _StubAirflowHandler.dag_run_failure_status = 503
    monkeypatch.setenv("HFLOW_AIRFLOW_TOKEN", "minted-token")
    assert main(["ingest", "a.mcap", "--airflow-url", stub_server, "--dag-id", "kitchen"]) == 1
    assert "scheduler accepted nothing" in capsys.readouterr().err


def test_context_manager_releases_the_airflow_client(stub_server: str) -> None:
    with AirflowClient(stub_server, "airflow", "right-password") as client:
        assert client.health().healthy
    with pytest.raises(RuntimeError) as closed_client:
        client.health()
    assert not isinstance(closed_client.value, AirflowClientError)


def test_malformed_success_response_raises_typed_client_error(stub_server: str) -> None:
    _StubAirflowHandler.health_response_body = (
        b"<html>\n  <body>proxy returned an invalid API response "
        + b"x" * 250
        + b" end-of-response</body>\n</html>"
    )
    url = f"{stub_server}/api/v2/monitor/health"
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.health()

    message = str(error_info.value)
    assert message.startswith(f"GET {url} returned malformed JSON: <html> <body>")
    assert "proxy returned an invalid API response" in message
    assert "end-of-response" not in message
    assert "\n" not in message


def test_invalid_utf8_success_response_raises_typed_client_error(stub_server: str) -> None:
    _StubAirflowHandler.health_response_body = (
        b'{"detail":"upstream returned invalid bytes \xff' + b"x" * 250 + b'end-of-response"}'
    )
    url = f"{stub_server}/api/v2/monitor/health"
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.health()

    message = str(error_info.value)
    assert message.startswith(f"GET {url} returned invalid UTF-8: ")
    assert "upstream returned invalid bytes" in message
    assert "end-of-response" not in message


def test_empty_success_response_still_returns_an_empty_object(stub_server: str) -> None:
    _StubAirflowHandler.health_response_body = b""
    client = AirflowClient(stub_server, "airflow", "right-password")

    assert client.health().components == {}


def test_non_object_success_response_is_still_refused(stub_server: str) -> None:
    _StubAirflowHandler.health_response_body = b'["healthy"]'
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError, match="returned non-object JSON"):
        client.health()


def test_bearer_token_auth_never_calls_the_token_endpoint(stub_server: str) -> None:
    """A pre-issued token (control-plane-minted) is used as-is: no username,
    no password, and no POST /auth/token."""
    _StubAirflowHandler.issued_tokens.append("pre-issued-token")
    client = AirflowClient(stub_server, auth=BearerToken("pre-issued-token"))
    result = client.trigger_dag_run("pipeline_ingest")
    assert result.state == "queued"
    token_endpoint_requests = _requests_to("/auth/token")
    assert token_endpoint_requests == []


def test_rejected_bearer_token_fails_without_a_refresh_loop(stub_server: str) -> None:
    client = AirflowClient(stub_server, auth=BearerToken("never-issued"))
    with pytest.raises(AirflowClientError, match="expired or invalid"):
        client.trigger_dag_run("pipeline_ingest")
    # Exactly one request went out: retrying the same token bytes is useless.
    trigger_requests = _requests_to("/dagRuns")
    assert len(trigger_requests) == 1


def test_client_requires_exactly_one_credential_form() -> None:
    with pytest.raises(ValueError, match="not both"):
        AirflowClient("http://x", "user", "password", auth=BearerToken("token"))
    with pytest.raises(ValueError, match="needs credentials"):
        AirflowClient("http://x")


class TestResolveRemoteEndpoint:
    def test_no_url_anywhere_means_local(self) -> None:
        assert resolve_remote_endpoint(environ={}) is None

    def test_flags_win_and_token_beats_password(self) -> None:
        endpoint = resolve_remote_endpoint(
            airflow_url="https://workspace.example.com",
            dag_id="kitchen_ingest",
            environ={
                "HFLOW_AIRFLOW_URL": "https://ignored.example.com",
                "HFLOW_AIRFLOW_TOKEN": "minted-token",
                "HFLOW_AIRFLOW_USERNAME": "also-ignored",
                "HFLOW_AIRFLOW_PASSWORD": "also-ignored",
            },
        )
        assert endpoint == RemoteRuntimeEndpoint(
            base_url="https://workspace.example.com",
            dag_id="kitchen_ingest",
            auth=BearerToken("minted-token"),
        )

    def test_environment_only_resolution_with_password_credentials(self) -> None:
        endpoint = resolve_remote_endpoint(
            environ={
                "HFLOW_AIRFLOW_URL": "https://workspace.example.com",
                "HFLOW_AIRFLOW_DAG_ID": "kitchen_ingest",
                "HFLOW_AIRFLOW_USERNAME": "svc",
                "HFLOW_AIRFLOW_PASSWORD": "secret",
            }
        )
        assert endpoint is not None
        assert endpoint.auth == PasswordCredentials(username="svc", password="secret")

    def test_missing_dag_id_and_missing_credentials_name_the_fix(self) -> None:
        with pytest.raises(ValueError, match="HFLOW_AIRFLOW_DAG_ID"):
            resolve_remote_endpoint(
                airflow_url="https://workspace.example.com",
                environ={"HFLOW_AIRFLOW_TOKEN": "minted-token"},
            )
        with pytest.raises(ValueError, match="HFLOW_AIRFLOW_TOKEN"):
            resolve_remote_endpoint(
                airflow_url="https://workspace.example.com",
                dag_id="kitchen_ingest",
                environ={},
            )

    def test_scheme_less_url_is_refused_at_the_boundary(self) -> None:
        # urllib would otherwise crash with a raw ValueError deep inside the
        # first request; the resolution boundary names the fix instead.
        with pytest.raises(ValueError, match="http:// or https://"):
            resolve_remote_endpoint(
                airflow_url="workspace.example.com:8080",
                dag_id="kitchen_ingest",
                environ={"HFLOW_AIRFLOW_TOKEN": "minted-token"},
            )

    @pytest.mark.parametrize(
        "hostless_url",
        [
            "http://",
            "https://",
            "https:///path",
            # A port or userinfo alone still names no host, and these are the
            # shapes that separate `hostname` from the truthy `netloc`.
            "http://:8080",
            "http://user@",
        ],
    )
    def test_hostless_url_is_refused_at_the_boundary(self, hostless_url: str) -> None:
        with pytest.raises(ValueError, match="needs a host"):
            resolve_remote_endpoint(
                airflow_url=hostless_url,
                dag_id="kitchen_ingest",
                environ={"HFLOW_AIRFLOW_TOKEN": "minted-token"},
            )

    def test_hostless_url_from_environment_is_refused(self) -> None:
        with pytest.raises(ValueError, match="needs a host"):
            resolve_remote_endpoint(
                dag_id="kitchen_ingest",
                environ={
                    "HFLOW_AIRFLOW_URL": "https://",
                    "HFLOW_AIRFLOW_TOKEN": "minted-token",
                },
            )

    @pytest.mark.parametrize(
        "hosted_url",
        [
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080/airflow",
            "https://workspace.example.com:8443/prefix/path",
            "http://[::1]:8080",
        ],
    )
    def test_explicit_port_and_path_prefix_stay_accepted(self, hosted_url: str) -> None:
        # The host requirement must not narrow the shapes a real deployment
        # uses: loopback addresses, explicit ports, and path-prefixed bases.
        endpoint = resolve_remote_endpoint(
            airflow_url=hosted_url,
            dag_id="kitchen_ingest",
            environ={"HFLOW_AIRFLOW_TOKEN": "minted-token"},
        )
        assert endpoint is not None
        assert endpoint.base_url == hosted_url


def test_cli_remote_status_reports_health_dag_and_recent_runs(
    stub_server: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _StubAirflowHandler.issued_tokens.append("pre-issued-token")
    monkeypatch.setenv("HFLOW_AIRFLOW_URL", stub_server)
    monkeypatch.setenv("HFLOW_AIRFLOW_DAG_ID", "pipeline_ingest")
    monkeypatch.setenv("HFLOW_AIRFLOW_TOKEN", "pre-issued-token")
    assert main(["status"]) == 0
    status_text = capsys.readouterr().out
    assert f"endpoint: {stub_server}" in status_text
    assert "healthy" in status_text
    assert "pipeline_ingest" in status_text
    assert "manual__1 [success]" in status_text
    # The server truncates the run list to `limit` in id-ASCENDING order by
    # default, which would show a busy DAG's OLDEST history; the request must
    # ask for the newest runs explicitly.
    run_list_requests = [
        entry
        for entry in _StubAirflowHandler.requests_seen
        if "/dagRuns?" in entry[1] and entry[0] == "GET"
    ]
    assert run_list_requests, "no dag-run list request was made"
    assert "order_by=-id" in run_list_requests[-1][1]


def test_describe_remote_status_reports_an_unreachable_endpoint() -> None:
    """The primary operator-facing failure: the workspace is down or the URL
    is wrong. Status must report it, never raise."""
    endpoint = RemoteRuntimeEndpoint(
        base_url=f"http://127.0.0.1:{unused_local_port()}",
        dag_id="pipeline_ingest",
        auth=BearerToken("irrelevant"),
    )
    status_text = describe_remote_status(endpoint)
    assert "unreachable" in status_text


def test_describe_remote_status_reports_an_unavailable_dag(stub_server: str) -> None:
    """A healthy endpoint whose DAG id is wrong (or not yet registered) must
    be reported as such, with the health still shown."""
    _StubAirflowHandler.issued_tokens.append("pre-issued-token")
    endpoint = RemoteRuntimeEndpoint(
        base_url=stub_server,
        dag_id="missing_dag",
        auth=BearerToken("pre-issued-token"),
    )
    status_text = describe_remote_status(endpoint)
    assert "healthy" in status_text
    assert "unavailable" in status_text


def test_wait_until_healthy_times_out_with_last_status(stub_server: str) -> None:
    _StubAirflowHandler.healthy = False
    client = AirflowClient(stub_server, "airflow", "right-password")
    instantly_advancing_clock = InstantlyAdvancingClock()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("hflow.runtime._client.time", instantly_advancing_clock)
        with pytest.raises(TimeoutError, match="scheduler=unhealthy"):
            client.wait_until_healthy(timeout_s=0.3, poll_interval_s=10.0)
    assert instantly_advancing_clock.current_time_s == pytest.approx(0.3)


def _assert_plan_and_batches(instances: list[AirflowTaskInstance], batch_count: int) -> None:
    expected_batches = {("process_batch", index) for index in range(batch_count)}
    assert len(instances) == batch_count + 1
    assert {(entry.task_id, entry.map_index) for entry in instances} == expected_batches | {
        ("plan", -1)
    }


@pytest.mark.parametrize("server_page_limit", [None, 25], ids=["normal", "clamped"])
def test_task_instances_returns_every_page_of_a_wide_fan_out(
    stub_server: str,
    server_page_limit: int | None,
) -> None:
    # Airflow can clamp every page below the requested size. With a reported
    # total, a short page alone is insufficient evidence of exhaustion.
    _StubAirflowHandler.mapped_instance_count = 250
    _StubAirflowHandler.task_instance_max_page_limit = server_page_limit
    client = AirflowClient(stub_server, "airflow", "right-password")

    instances = client.task_instances("pipeline_ingest", "manual__1")

    _assert_plan_and_batches(instances, batch_count=250)
    pages = _StubAirflowHandler.task_instance_pages_served
    assert len(pages) > 1
    page_size = server_page_limit or pages[0][0]
    assert pages == [(page_size, offset) for offset in range(0, 251, page_size)]


@pytest.mark.parametrize("omit_total", [False, True], ids=["with-total", "without-total"])
def test_task_instances_stops_after_one_short_page(
    stub_server: str,
    omit_total: bool,
) -> None:
    _StubAirflowHandler.mapped_instance_count = 9
    _StubAirflowHandler.task_instance_omit_total = omit_total
    client = AirflowClient(stub_server, "airflow", "right-password")

    instances = client.task_instances("pipeline_ingest", "manual__1")

    _assert_plan_and_batches(instances, batch_count=9)
    assert len(_StubAirflowHandler.task_instance_pages_served) == 1


def test_task_instances_raises_when_a_later_page_fails(stub_server: str) -> None:
    # A failure past the first page must not return the pages already read as
    # though they were the whole run.
    _StubAirflowHandler.mapped_instance_count = 250
    _StubAirflowHandler.fail_task_instances_on_page = 2
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError) as error_info:
        client.task_instances("pipeline_ingest", "manual__1")
    assert error_info.value.status == 500


def test_task_instances_keeps_paging_when_pages_overlap(stub_server: str) -> None:
    # A server that re-sends rows it already sent pushes the offset past
    # total_entries while unique instances are still outstanding. Counting the
    # offset instead of what was kept drops the tail of the run.
    _StubAirflowHandler.mapped_instance_count = 250
    _StubAirflowHandler.task_instance_page_overlap = 60
    client = AirflowClient(stub_server, "airflow", "right-password")

    instances = client.task_instances("pipeline_ingest", "manual__1")

    _assert_plan_and_batches(instances, batch_count=250)


def test_task_instances_stops_when_a_page_repeats_what_was_already_read(
    stub_server: str,
) -> None:
    # A server that ignores offset and reports a total it never delivers: the
    # offset never catches the total and no page is ever empty, so the only
    # thing that ends the loop is the page that added nothing new.
    _StubAirflowHandler.mapped_instance_count = 250
    _StubAirflowHandler.task_instance_ignores_offset = True
    client = AirflowClient(stub_server, "airflow", "right-password")

    instances = client.task_instances("pipeline_ingest", "manual__1")

    pages = _StubAirflowHandler.task_instance_pages_served
    assert len(pages) == 2
    first_page_size, _ = pages[0]
    _assert_plan_and_batches(instances, batch_count=first_page_size - 1)


def test_task_instances_raises_when_a_page_carries_no_list(stub_server: str) -> None:
    # A response without the field is malformed, not the end of the run.
    _StubAirflowHandler.task_instances_response_body = {"total_entries": 4}
    client = AirflowClient(stub_server, "airflow", "right-password")

    with pytest.raises(AirflowClientError):
        client.task_instances("pipeline_ingest", "manual__1")


def test_dag_runs_is_still_capped_by_its_caller(stub_server: str) -> None:
    client = AirflowClient(stub_server, "airflow", "right-password")

    client.dag_runs("pipeline_ingest", limit=7)

    run_list_paths = [
        path
        for method, path, _payload, _authorization in _StubAirflowHandler.requests_seen
        if method == "GET" and path.endswith("dagRuns?limit=7")
    ]
    assert len(run_list_paths) == 1
