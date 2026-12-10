"""Shared test setup.

Pins the whole suite to the system ffmpeg via the explicit override so tests
never trigger the pinned-build download (a per-machine, network-bound step).
Set at import time, before any test imports resolve the (cached) binary path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from hflow.storage import BucketStorageRoot

_system_ffmpeg = shutil.which("ffmpeg")
if _system_ffmpeg is not None:
    os.environ.setdefault("HFLOW_FFMPEG", _system_ffmpeg)


@pytest.fixture(scope="session")
def ffmpeg_with_fps_mode() -> None:
    ffmpeg = os.environ.get("HFLOW_FFMPEG") or _system_ffmpeg
    if ffmpeg is None:
        pytest.skip("FFmpeg with -fps_mode is required")
    ffprobe = (
        os.environ.get("HFLOW_FFPROBE")
        or str(Path(ffmpeg).with_name("ffprobe"))
        if Path(ffmpeg).with_name("ffprobe").is_file()
        else os.environ.get("HFLOW_FFPROBE") or shutil.which("ffprobe")
    )
    if ffprobe is None:
        pytest.skip("ffprobe is required alongside FFmpeg")
    try:
        help_output = subprocess.run(
            [ffmpeg, "-hide_banner", "-h", "full"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        pytest.fail(f"Cannot inspect FFmpeg at {ffmpeg!r}: {error}")
    if (
        "-fps_mode" not in help_output.stdout.split()
        and "-fps_mode" not in help_output.stderr.split()
    ):
        pytest.skip(f"{ffmpeg} does not support -fps_mode (install FFmpeg 5.1 or newer)")


@pytest.fixture
def advancing_catalog_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give sequential catalog appends deterministic, increasing timestamps."""
    import hflow.catalog as catalog

    class AdvancingClock:
        current = datetime(2020, 1, 1, tzinfo=UTC)

        @classmethod
        def now(cls, timezone: object) -> datetime:
            cls.current += timedelta(seconds=1)
            return cls.current

    monkeypatch.setattr(catalog, "datetime", AdvancingClock)


@pytest.fixture
def bucket_over_tmp(tmp_path: Path) -> tuple[BucketStorageRoot, Path]:
    """A real bucket root over obstore's local backend and its remote dir."""
    pytest.importorskip("obstore", reason="bucket tests need the hflow[bucket] extra")
    from hflow.storage import BucketStorageRoot

    remote_dir = tmp_path / "bucket"
    remote_dir.mkdir(parents=True, exist_ok=True)
    root = BucketStorageRoot(f"file://{remote_dir}", mirror=tmp_path / "bucket-mirror")
    return root, remote_dir


@pytest.fixture(scope="session")
def one_second_camera_less_episode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 1 s joints-only source episode, synthesized once for the whole run.

    Shared across modules, so treat it as read-only: a test that needs to
    change a source writes its own copy.
    """
    from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

    return synthesize_episode(
        tmp_path_factory.mktemp("camera-less-source") / "episode_0001.mcap",
        SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
    )
