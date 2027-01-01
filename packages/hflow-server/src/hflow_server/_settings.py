"""Workspace launch settings and shared write restrictions."""

from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException

from hflow.storage import LocalStorageRoot, parse_storage_root

DEFAULT_HOST = "127.0.0.1"
# "HFLO" on a phone keypad; mirrored by the core CLI's DEFAULT_SERVER_PORT.
DEFAULT_PORT = 4356

# Port zero would leave the browser with an undialable URL.
MIN_PORT = 1
MAX_PORT = 65535


@dataclass(frozen=True)
class ServerSettings:
    """One ``hflow serve`` launch, fully parsed.

    ``data_root`` stays a string: it may be a local path or a bucket URL, and
    ``hflow.workspace.Workspace.parse`` owns that distinction. ``assets_dir``
    overrides where the built SPA is served from (tests and frontend dev).

    Nothing here is a credential: the server authenticates nobody, so ``host``
    is the whole access-control story (see docs/SERVE.md, "Trust posture").
    """

    data_root: str
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    assets_dir: Path | None = None
    open_browser: bool = True
    # When true, every mutating endpoint (manifest pinning, saved-query
    # writes, ingest triggering) answers 403 and /api/v1/config reports it
    # (CLI flag: --read-only).
    read_only: bool = False
    # ``path/to/pipeline.py[:app]`` (CLI flag: --pipeline). The server
    # imports -- EXECUTES -- this file exactly once at startup to serve
    # /api/v1/pipeline; ``None`` leaves that capability off.
    pipeline: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.port, int) or isinstance(self.port, bool):
            raise ValueError(f"port must be an int, not {type(self.port).__name__}: {self.port!r}")
        if not MIN_PORT <= self.port <= MAX_PORT:
            raise ValueError(f"port {self.port!r} is not in {MIN_PORT}-{MAX_PORT}")


def local_data_root_or_none(data_root: str) -> Path | None:
    """Only a local root can serve media and HTTP manifest downloads."""
    parsed_root = parse_storage_root(data_root)
    return parsed_root.path if isinstance(parsed_root, LocalStorageRoot) else None


def refuse_when_read_only(settings: ServerSettings, *, disabled_actions: str) -> None:
    if settings.read_only:
        raise HTTPException(
            status_code=403,
            detail=f"this workspace UI is running read-only; {disabled_actions} disabled",
        )
