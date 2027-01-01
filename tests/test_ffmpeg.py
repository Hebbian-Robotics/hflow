"""Tests for the ffmpeg helpers: pinned binary, frame instrument, contact sheet.

The suite conftest sets ``HFLOW_FFMPEG`` from PATH, so the
resolution tests below must clear the ``lru_cache`` around any environment
mutation. Remote availability and real-download tests are opt-in via
``HFLOW_NETWORK_TESTS=1``.
"""

import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import numpy as np
import pytest
from media_test_helpers import (
    ffmpeg_help_lists_fps_mode,
    make_extracted_frames,
    render_lavfi,
    run_ffmpeg,
    run_ffprobe,
    video_stream_dimensions,
)

from hflow._video_measurement_toolchain import (
    _frame_statistics_cache_path,
    measure_camera_summaries,
    measure_video_frame_statistics_for_hflow,
    resolved_video_measurement_toolchain,
)
from hflow._video_measurements import (
    FrameStatisticsExecutionError,
    FrameStatisticsParseError,
    FrameStatisticsSettings,
    LumaRangeEvidence,
    VideoFrameStatistics,
    VideoMeasurementToolchain,
    measure_video_frame_statistics,
)
from hflow._video_measurements._bounded_process import run_bounded_process
from hflow._video_measurements._frame_statistics import (
    _FILTER_LIST_ENTRY_PATTERN,
    _aggregate_frame_statistics_output,
)
from hflow._video_measurements._raw_frames import (
    DECODED_FRAME_HASH_TIMEOUT_SECONDS,
    FFPROBE_TIMEOUT_SECONDS,
    MAXIMUM_DECODED_FRAME_HASH_OUTPUT_BYTES,
    MAXIMUM_FFPROBE_OUTPUT_BYTES,
    RawFrameError,
    _decoded_frame_hashes,
    _first_sample_index,
    _probe_frame_rate,
    _probe_keyframe_indices,
    _scaled_frame_shape,
    luma_frames,
    rgb_frames,
)
from hflow.episode import ExtractedFrame
from hflow.ffmpeg import (
    PINNED_LINUX_X86_64_FFMPEG,
    PINNED_LINUX_X86_64_FFPROBE,
    _binary,
    _contact_sheet,
    verify_media_binary,
)
from hflow.ffmpeg._binary import (
    FFMPEG_ENV_VAR,
    FFPROBE_ENV_VAR,
    PINNED_VERSION_LABEL,
    FfmpegNotFoundError,
    FfprobeNotFoundError,
    PinnedBuild,
    PinnedDownloadError,
    _ffmpeg_filter_script_flag,
    _ffmpeg_major_version,
    _filter_script_flag_for_major,
    _install_pinned_build,
    _parse_major_version,
    _pinned_install_dir,
    ffmpeg_path,
    ffmpeg_version,
    ffprobe_path,
    ffprobe_version,
)
from hflow.ffmpeg._contact_sheet import (
    _find_usable_font_file,
    contact_sheet,
)


def test_rgb_frame_hash_trace_uses_bounded_media_command(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def completed_hash_process(
        _arguments: list[str], *, timeout_seconds: float, maximum_output_bytes: int
    ) -> SimpleNamespace:
        calls.update(
            timeout_seconds=timeout_seconds,
            maximum_output_bytes=maximum_output_bytes,
        )
        return SimpleNamespace(
            returncode=0,
            stdout=b"#tb 0: 1/1000000\n0, 1, 0, 1, 1, digest\n",
        )

    monkeypatch.setattr(
        "hflow._video_measurements._raw_frames.run_bounded_process", completed_hash_process
    )
    toolchain = cast(VideoMeasurementToolchain, SimpleNamespace(ffmpeg_executable=Path("ffmpeg")))

    decoded_indices, hashes = _decoded_frame_hashes(
        Path("video.mp4"),
        toolchain=toolchain,
        filter_graph="format=pix_fmts=rgb24",
        source_fps=30.0,
        sample_fps=30.0,
    )

    assert decoded_indices == [0]
    assert hashes == {0: {"digest"}}
    assert calls == {
        "timeout_seconds": DECODED_FRAME_HASH_TIMEOUT_SECONDS,
        "maximum_output_bytes": MAXIMUM_DECODED_FRAME_HASH_OUTPUT_BYTES,
    }


def test_rgb_frame_hash_trace_preserves_nonzero_source_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hflow._video_measurements._raw_frames.run_bounded_process",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=(
                b"#tb 0: 1/1000000\n"
                b"0, 0, 1000000, 33333, 1, first\n"
                b"0, 1000000, 1033333, 33333, 1, second\n"
            ),
        ),
    )
    toolchain = cast(VideoMeasurementToolchain, SimpleNamespace(ffmpeg_executable=Path("ffmpeg")))

    decoded_indices, hashes = _decoded_frame_hashes(
        Path("video.mp4"),
        toolchain=toolchain,
        filter_graph="format=pix_fmts=rgb24",
        source_fps=30.0,
        sample_fps=30.0,
    )

    assert decoded_indices == [30, 31]
    assert hashes == {30: {"first"}, 31: {"second"}}


def test_rgb_frame_hash_trace_times_out_a_stalled_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hflow._video_measurements._raw_frames.DECODED_FRAME_HASH_TIMEOUT_SECONDS", 0.1
    )

    def stalled_ffmpeg(
        _arguments: list[str], *, timeout_seconds: float, maximum_output_bytes: int
    ) -> object:
        return run_bounded_process(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_seconds=timeout_seconds,
            maximum_output_bytes=maximum_output_bytes,
        )

    monkeypatch.setattr("hflow._video_measurements._raw_frames.run_bounded_process", stalled_ffmpeg)
    toolchain = cast(VideoMeasurementToolchain, SimpleNamespace(ffmpeg_executable=Path("ffmpeg")))

    with pytest.raises(RawFrameError, match="timed out"):
        _decoded_frame_hashes(
            Path("video.mp4"),
            toolchain=toolchain,
            filter_graph="format=pix_fmts=rgb24",
            source_fps=30.0,
            sample_fps=30.0,
        )


@pytest.mark.parametrize(
    ("probe", "stdout", "expected"),
    [
        (
            _probe_frame_rate,
            b'{"streams":[{"avg_frame_rate":"30/1","r_frame_rate":"30/1"}]}',
            30.0,
        ),
        (_probe_keyframe_indices, b"K_\n_\n", frozenset({0})),
    ],
)
def test_frame_probes_use_bounded_media_command(
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[Path, VideoMeasurementToolchain], object],
    stdout: bytes,
    expected: object,
) -> None:
    calls: list[tuple[list[str], float, int]] = []

    def completed_probe(
        arguments: list[str], *, timeout_seconds: float, maximum_output_bytes: int
    ) -> SimpleNamespace:
        calls.append((arguments, timeout_seconds, maximum_output_bytes))
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(
        "hflow._video_measurements._raw_frames.run_bounded_process", completed_probe
    )
    toolchain = cast(VideoMeasurementToolchain, SimpleNamespace(ffprobe_executable=Path("ffprobe")))

    assert probe(Path("video.mp4"), toolchain) == expected
    assert len(calls) == 1
    arguments, timeout_seconds, maximum_output_bytes = calls[0]
    assert arguments[0] == "ffprobe"
    assert arguments[-1] == "video.mp4"
    assert timeout_seconds == FFPROBE_TIMEOUT_SECONDS
    assert maximum_output_bytes == MAXIMUM_FFPROBE_OUTPUT_BYTES


@pytest.mark.parametrize("probe", [_probe_frame_rate, _probe_keyframe_indices])
def test_frame_probes_time_out_a_stalled_ffprobe(
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[Path, VideoMeasurementToolchain], object],
) -> None:
    monkeypatch.setattr("hflow._video_measurements._raw_frames.FFPROBE_TIMEOUT_SECONDS", 0.1)

    def stalled_ffprobe(
        _arguments: list[str], *, timeout_seconds: float, maximum_output_bytes: int
    ) -> object:
        return run_bounded_process(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_seconds=timeout_seconds,
            maximum_output_bytes=maximum_output_bytes,
        )

    monkeypatch.setattr(
        "hflow._video_measurements._raw_frames.run_bounded_process", stalled_ffprobe
    )
    toolchain = cast(VideoMeasurementToolchain, SimpleNamespace(ffprobe_executable=Path("ffprobe")))

    with pytest.raises(RawFrameError, match="exceeded its bounds"):
        probe(Path("video.mp4"), toolchain)


@pytest.mark.parametrize(
    ("first_source_index", "source_fps", "sample_fps", "expected_sample_index"),
    [(10, 30.0, 30.0, 10), (11, 30.0, 3.0, 2), (10, 30.0, 40.0, 14)],
)
def test_first_sample_index_keeps_the_original_sampling_grid(
    first_source_index: int,
    source_fps: float,
    sample_fps: float,
    expected_sample_index: int,
) -> None:
    assert _first_sample_index(first_source_index, source_fps, sample_fps) == expected_sample_index


def _measure_frame_statistics(
    video: Path,
    *,
    freeze_minimum_duration_seconds: float = 2.0,
    overexposed_average_luma_threshold: float = 235.0,
) -> VideoFrameStatistics:
    return measure_video_frame_statistics(
        video,
        toolchain=resolved_video_measurement_toolchain(),
        settings=FrameStatisticsSettings(
            freeze_minimum_duration_seconds=freeze_minimum_duration_seconds,
            overexposed_average_luma_threshold=overexposed_average_luma_threshold,
        ),
    )


def _clear_all_binary_caches() -> None:
    ffmpeg_path.cache_clear()
    ffmpeg_version.cache_clear()
    _ffmpeg_major_version.cache_clear()
    _ffmpeg_filter_script_flag.cache_clear()
    ffprobe_path.cache_clear()
    ffprobe_version.cache_clear()


@pytest.fixture
def cleared_binary_caches() -> Iterator[None]:
    _clear_all_binary_caches()
    yield None
    _clear_all_binary_caches()


_BINARY_ENV_OVERRIDES = [
    pytest.param(ffmpeg_path, FFMPEG_ENV_VAR, FfmpegNotFoundError, "ffmpeg", id="ffmpeg"),
    pytest.param(ffprobe_path, FFPROBE_ENV_VAR, FfprobeNotFoundError, "my-ffprobe", id="ffprobe"),
]


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize(
    ("resolve_binary", "environment_variable", "not_found_error", "file_name"),
    _BINARY_ENV_OVERRIDES,
)
def test_env_override_wins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cleared_binary_caches: None,
    resolve_binary: Callable[[], Path],
    environment_variable: str,
    not_found_error: type[Exception],
    file_name: str,
    relative: bool,
) -> None:
    override_binary = tmp_path / file_name
    override_binary.write_text("#!/bin/sh\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(environment_variable, f"./{file_name}" if relative else str(override_binary))
    assert resolve_binary() == override_binary


@pytest.mark.parametrize(
    ("resolve_binary", "environment_variable", "not_found_error", "file_name"),
    _BINARY_ENV_OVERRIDES,
)
def test_env_override_to_missing_file_raises(
    monkeypatch: pytest.MonkeyPatch,
    cleared_binary_caches: None,
    resolve_binary: Callable[[], Path],
    environment_variable: str,
    not_found_error: type[Exception],
    file_name: str,
) -> None:
    monkeypatch.setenv(environment_variable, f"/nonexistent/{file_name}")
    with pytest.raises(not_found_error, match="does not exist"):
        resolve_binary()


_FAKE_ARCHIVE_ROOT = "ffmpeg-fake-build"


def _build_fake_release_archive(
    directory: Path, binaries: tuple[str, ...] = ("ffmpeg", "ffprobe")
) -> tuple[PinnedBuild, str]:
    """A local tar.xz shaped like a BtbN release asset, plus its true sha256."""
    archive = directory / "fake-release.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        for binary in binaries:
            script = directory / f"fake-{binary}-script"
            script.write_text(f"#!/bin/sh\necho fake-{binary}-ok\n")
            tar.add(script, arcname=f"{_FAKE_ARCHIVE_ROOT}/bin/{binary}")
    true_sha256_hex = hashlib.sha256(archive.read_bytes()).hexdigest()
    build = PinnedBuild(
        url=archive.as_uri(),
        sha256_hex=true_sha256_hex,
        archive_bin_dir=f"{_FAKE_ARCHIVE_ROOT}/bin",
    )
    return build, true_sha256_hex


def test_sha256_mismatch_names_both_hashes(tmp_path: Path) -> None:
    good_build, true_sha256_hex = _build_fake_release_archive(tmp_path)
    wrong_sha256_hex = "0" * 64
    tampered_build = PinnedBuild(
        url=good_build.url,
        sha256_hex=wrong_sha256_hex,
        archive_bin_dir=good_build.archive_bin_dir,
    )
    install_dir = tmp_path / "install"
    with pytest.raises(PinnedDownloadError) as exc_info:
        _install_pinned_build(tampered_build, install_dir)
    assert wrong_sha256_hex in str(exc_info.value)
    assert true_sha256_hex in str(exc_info.value)
    assert not (install_dir / "ffmpeg").exists()
    assert not (install_dir / "ffprobe").exists()


@pytest.mark.parametrize("binaries", [("ffmpeg",), ("ffmpeg", "ffprobe", "ffprobe")])
def test_incomplete_or_duplicate_release_preserves_installed_pair(
    tmp_path: Path, binaries: tuple[str, ...]
) -> None:
    build, _ = _build_fake_release_archive(tmp_path, binaries)
    install_dir = tmp_path / "install"
    install_dir.mkdir()
    for binary in ("ffmpeg", "ffprobe"):
        (install_dir / binary).write_text(f"previous {binary}")

    with pytest.raises(PinnedDownloadError, match="ffprobe"):
        _install_pinned_build(build, install_dir)

    assert (install_dir / "ffmpeg").read_text() == "previous ffmpeg"
    assert (install_dir / "ffprobe").read_text() == "previous ffprobe"


def test_local_install_extracts_both_binaries_and_executes(tmp_path: Path) -> None:
    build, _ = _build_fake_release_archive(tmp_path)
    install_dir = tmp_path / "install"
    installed_dir = _install_pinned_build(build, install_dir)
    assert installed_dir == install_dir
    expected_outputs_by_binary_name = {"ffmpeg": "fake-ffmpeg-ok", "ffprobe": "fake-ffprobe-ok"}
    for binary_name, expected_output in expected_outputs_by_binary_name.items():
        binary_path = install_dir / binary_name
        assert binary_path.is_file()
        assert os.access(binary_path, os.X_OK)
        completed = subprocess.run([str(binary_path)], capture_output=True, text=True, check=True)
        assert completed.stdout.strip() == expected_output
    # Reinstalling over an existing install must succeed (atomic os.replace).
    _install_pinned_build(build, install_dir)
    assert (install_dir / "ffmpeg").is_file()
    assert (install_dir / "ffprobe").is_file()


@pytest.mark.skipif(platform.system() != "Linux", reason="pinned-build path is Linux-only")
def test_pinned_build_resolution_without_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleared_binary_caches: None
) -> None:
    build, _ = _build_fake_release_archive(tmp_path)
    monkeypatch.delenv(FFMPEG_ENV_VAR, raising=False)
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(_binary, "PINNED_BUILDS_BY_MACHINE", {platform.machine(): build})
    resolved = ffmpeg_path()
    assert resolved.is_relative_to(tmp_path / "cache")
    assert os.access(resolved, os.X_OK)
    # One download installs BOTH binaries into the same versioned dir.
    installed_ffprobe = resolved.with_name("ffprobe")
    assert os.access(installed_ffprobe, os.X_OK)
    # A second resolution against the populated cache must not reinstall:
    # deleting the source archive proves the cached binaries are used as-is.
    Path(build.url.removeprefix("file://")).unlink()
    ffmpeg_path.cache_clear()
    assert ffmpeg_path() == resolved
    assert ffprobe_path() == installed_ffprobe


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux never falls back to PATH")
def test_linux_unsupported_machine_raises_instead_of_path_fallback(
    monkeypatch: pytest.MonkeyPatch, cleared_binary_caches: None
) -> None:
    monkeypatch.delenv(FFMPEG_ENV_VAR, raising=False)
    monkeypatch.setattr(_binary, "PINNED_BUILDS_BY_MACHINE", {})
    # ffmpeg IS on PATH here; on Linux we still must refuse to use it.
    if shutil.which("ffmpeg") is None:
        pytest.skip("requires system ffmpeg on PATH")
    with pytest.raises(FfmpegNotFoundError, match=FFMPEG_ENV_VAR):
        ffmpeg_path()


def test_ffprobe_prefers_sibling_of_ffmpeg_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleared_binary_caches: None
) -> None:
    # A user-managed build ships its own matching ffprobe next to ffmpeg;
    # that sibling must beat both the pinned cache and PATH.
    user_bin_dir = tmp_path / "user-build" / "bin"
    user_bin_dir.mkdir(parents=True)
    ffmpeg = user_bin_dir / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\necho selected-ffmpeg\n")
    ffmpeg.chmod(0o755)
    sibling_ffprobe = user_bin_dir / "ffprobe"
    sibling_ffprobe.write_text("#!/bin/sh\necho selected-ffprobe\n")
    sibling_ffprobe.chmod(0o755)
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.chdir(user_bin_dir)
    monkeypatch.setenv(FFMPEG_ENV_VAR, "./ffmpeg")
    assert ffmpeg_version() == "selected-ffmpeg"
    monkeypatch.chdir(tmp_path)
    assert ffprobe_path() == sibling_ffprobe
    assert ffprobe_version() == "selected-ffprobe"


def test_ffprobe_without_sibling_falls_back_to_path_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    cleared_binary_caches: None,
) -> None:
    lone_ffmpeg_dir = tmp_path / "lone"
    lone_ffmpeg_dir.mkdir()
    (lone_ffmpeg_dir / "ffmpeg").write_text("#!/bin/sh\n")
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.setenv(FFMPEG_ENV_VAR, str(lone_ffmpeg_dir / "ffmpeg"))
    system_ffprobe = tmp_path / "bin" / "ffprobe"
    system_ffprobe.parent.mkdir()
    system_ffprobe.write_text("#!/bin/sh\n")
    system_ffprobe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")
    with caplog.at_level(logging.WARNING, logger="hflow.ffmpeg._binary"):
        resolved = ffprobe_path()
    assert resolved == system_ffprobe
    warning_messages = [record.getMessage() for record in caplog.records]
    assert any(FFPROBE_ENV_VAR in message and "PATH" in message for message in warning_messages)


def test_ffprobe_without_sibling_or_path_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleared_binary_caches: None
) -> None:
    lone_ffmpeg_dir = tmp_path / "lone"
    lone_ffmpeg_dir.mkdir()
    (lone_ffmpeg_dir / "ffmpeg").write_text("#!/bin/sh\n")
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.setenv(FFMPEG_ENV_VAR, str(lone_ffmpeg_dir / "ffmpeg"))
    monkeypatch.setattr(shutil, "which", lambda _binary_name: None)
    with pytest.raises(FfprobeNotFoundError, match=FFPROBE_ENV_VAR):
        ffprobe_path()


@pytest.mark.skipif(platform.system() != "Linux", reason="pinned-build path is Linux-only")
def test_cache_dir_with_only_ffmpeg_is_healed_by_reinstall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleared_binary_caches: None
) -> None:
    """Older installs put a lone ffmpeg in the versioned dir; resolution must
    re-extract BOTH binaries from a fresh download (completion = both present)."""
    build, _ = _build_fake_release_archive(tmp_path)
    monkeypatch.delenv(FFMPEG_ENV_VAR, raising=False)
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(_binary, "PINNED_BUILDS_BY_MACHINE", {platform.machine(): build})
    install_dir = _pinned_install_dir(platform.machine())
    install_dir.mkdir(parents=True)
    stale_ffmpeg_contents = "#!/bin/sh\necho stale-old-layout\n"
    (install_dir / "ffmpeg").write_text(stale_ffmpeg_contents)
    resolved_ffprobe = ffprobe_path()
    assert resolved_ffprobe == install_dir / "ffprobe"
    completed = subprocess.run([str(resolved_ffprobe)], capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "fake-ffprobe-ok"
    # The heal reinstalled ffmpeg from the fresh archive too, not just ffprobe.
    assert (install_dir / "ffmpeg").read_text() != stale_ffmpeg_contents
    assert ffmpeg_path() == install_dir / "ffmpeg"


@pytest.mark.skipif(
    os.environ.get("HFLOW_NETWORK_TESTS") != "1",
    reason="network integration test; set HFLOW_NETWORK_TESTS=1 to run",
)
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_pinned_release_assets_available(machine: str) -> None:
    """Probe both remote pins without downloading either archive or using the cache."""
    build = _binary.PINNED_BUILDS_BY_MACHINE[machine]
    try:
        # Preserve HEAD across GitHub's redirect, including on older Pythons.
        response = httpx2.head(build.url, follow_redirects=True, timeout=30)
    except httpx2.HTTPError as error:
        pytest.fail(f"pinned FFmpeg asset unavailable for {machine}: {build.url}: {error}")
    assert response.status_code == 200, (
        f"pinned FFmpeg asset unavailable for {machine}: {build.url} (HTTP {response.status_code})"
    )


@pytest.mark.skipif(
    os.environ.get("HFLOW_NETWORK_TESTS") != "1",
    reason="network integration test; set HFLOW_NETWORK_TESTS=1 to run",
)
@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"),
    reason="pinned builds exist for Linux x86_64/aarch64 only",
)
def test_real_pinned_download_and_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleared_binary_caches: None
) -> None:
    monkeypatch.delenv(FFMPEG_ENV_VAR, raising=False)
    monkeypatch.delenv(FFPROBE_ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    resolved = ffmpeg_path()
    assert resolved == _pinned_install_dir(platform.machine()) / "ffmpeg"
    assert resolved.is_file()
    version_line = ffmpeg_version()
    assert PINNED_VERSION_LABEL in version_line
    # The same download must have produced a working ffprobe alongside.
    resolved_ffprobe = ffprobe_path()
    assert resolved_ffprobe == resolved.with_name("ffprobe")
    ffprobe_version_line = ffprobe_version()
    assert PINNED_VERSION_LABEL in ffprobe_version_line
    if platform.machine() == "x86_64":
        verified_ffmpeg = verify_media_binary(resolved, PINNED_LINUX_X86_64_FFMPEG)
        verified_ffprobe = verify_media_binary(resolved_ffprobe, PINNED_LINUX_X86_64_FFPROBE)
        assert verified_ffmpeg.version == verified_ffprobe.version


def _synthetic_frames(
    *frame_signals: dict[str, float | str],
    interval_s: float = 0.5,
) -> str:
    """Instrument stdout for frames declaring only the signals a test is about.

    Every signal the parser hard-requires gets a benign limited-range default,
    so a test reads as the one fact it pins rather than a wall of keys -- and a
    signal added to the instrument later needs one default here, not an edit to
    every fixture.
    """
    defaults: dict[str, float | str] = {
        "lavfi.blackframe.pblack": 0,
        "lavfi.signalstats.YMIN": 16,
        "lavfi.signalstats.YLOW": 32,
        "lavfi.signalstats.YAVG": 100,
        "lavfi.signalstats.YHIGH": 200,
        "lavfi.signalstats.YMAX": 235,
        "lavfi.signalstats.YDIF": 0,
        "lavfi.signalstats.TOUT": 0,
        "lavfi.signalstats.BRNG": 0,
    }
    blocks: list[str] = []
    for frame_index, signals in enumerate(frame_signals):
        pts_time_s = frame_index * interval_s
        lines = [f"frame:{frame_index}    pts:{frame_index * 512}    pts_time:{pts_time_s}"]
        lines.extend(f"{key}={value}" for key, value in (defaults | signals).items())
        blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n"


_SYNTHETIC_OUTPUT = _synthetic_frames(
    {"lavfi.signalstats.YAVG": 100},
    {"lavfi.signalstats.YAVG": 10, "lavfi.blackframe.pblack": 99.5},
    {"lavfi.signalstats.YAVG": 40},
)


def test_synthetic_output_aggregates_exactly() -> None:
    stats = _aggregate_frame_statistics_output(_SYNTHETIC_OUTPUT)
    assert stats.decoded_frame_count == 3
    assert stats.duration_seconds == pytest.approx(1.5)  # last pts + median interval
    assert stats.black_frame_count == 1
    assert stats.black_frame_percent == pytest.approx(100.0 / 3.0)
    assert stats.average_luma_mean == pytest.approx(50.0)
    assert stats.average_luma_minimum == pytest.approx(10.0)
    assert stats.average_luma_maximum == pytest.approx(100.0)
    assert stats.freeze_intervals == ()
    assert stats.freeze_total_seconds == 0.0
    assert type(stats.freeze_total_seconds) is float
    # Default threshold 235.0: none of 100, 10, 40 are >= 235
    assert stats.overexposed_frame_count == 0
    assert stats.overexposed_frame_percent == 0.0


def test_synthetic_overexposed_aggregates_exactly() -> None:
    # YAVG: 100 (normal), 240 (overexposed), 250 (overexposed) at default threshold 235.0
    output = _synthetic_frames(
        {"lavfi.signalstats.YAVG": 100},
        {"lavfi.signalstats.YAVG": 240},
        {"lavfi.signalstats.YAVG": 250},
    )
    stats = _aggregate_frame_statistics_output(output)
    assert stats.decoded_frame_count == 3
    assert stats.overexposed_frame_count == 2
    assert stats.overexposed_frame_percent == pytest.approx(66.666, abs=0.1)
    assert stats.average_luma_minimum == pytest.approx(100.0)
    assert stats.average_luma_maximum == pytest.approx(250.0)


def test_synthetic_freeze_intervals_including_unterminated() -> None:
    output_text = _synthetic_frames(
        {"lavfi.signalstats.YAVG": 1},
        {"lavfi.signalstats.YAVG": 1, "lavfi.freezedetect.freeze_start": 0.5},
        {
            "lavfi.signalstats.YAVG": 1,
            "lavfi.freezedetect.freeze_duration": 1.5,
            "lavfi.freezedetect.freeze_end": 2,
        },
        {"lavfi.signalstats.YAVG": 1, "lavfi.freezedetect.freeze_start": 2.5},
        interval_s=1.0,
    )
    stats = _aggregate_frame_statistics_output(output_text)
    # Unterminated freeze closes at the duration (3.0 + 1.0 median interval).
    assert stats.duration_seconds == pytest.approx(4.0)
    assert [
        (interval.start_seconds, interval.end_seconds) for interval in stats.freeze_intervals
    ] == [(0.5, 2.0), (2.5, 4.0)]
    assert stats.freeze_total_seconds == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("output_text", "message"),
    [
        pytest.param(
            _synthetic_frames({}, {}).replace("lavfi.signalstats.YAVG=100\n", "", 1),
            "YAVG",
            id="truncated-missing-yavg",
        ),
        # A frame silently dropped from a denominator turns "could not
        # measure" into "measured and clean", which this must never invent.
        pytest.param(
            _synthetic_frames({"lavfi.signalstats.YAVG": 100}).replace(
                "lavfi.signalstats.TOUT=0\n", ""
            ),
            "TOUT",
            id="missing-required-tout",
        ),
        pytest.param(
            "frame:0    pts:0    pts_time:0\nlavfi.signalstats.YA\n",
            "unparsable",
            id="unparsable-line",
        ),
        pytest.param(
            "frame:0    pts:0    pts_time:0\nlavfi.signalstats.YAVG=nan\n",
            "non-finite",
            id="nan-yavg",
        ),
        pytest.param("", "no frames", id="empty-output"),
        pytest.param(
            _synthetic_frames(
                {"lavfi.freezedetect.freeze_start": 2.0},
                {"lavfi.freezedetect.freeze_end": 1.0},
            ),
            "invalid freeze interval",
            id="freeze-ends-before-it-starts",
        ),
        # A lost format pin would put a 10-bit source on a 0-1023 scale, where
        # every threshold here is off by a factor of four. Fail loudly instead.
        pytest.param(
            _synthetic_frames({"lavfi.signalstats.YMAX": 1023}),
            "outside the 8-bit range",
            id="ten-bit-luma",
        ),
    ],
)
def test_malformed_frame_statistics_output_is_a_parse_error(output_text: str, message: str) -> None:
    with pytest.raises(FrameStatisticsParseError, match=message):
        _aggregate_frame_statistics_output(output_text)


@pytest.mark.parametrize(
    ("filter_listing_line", "expected_filter_name"),
    [
        (" T.. freezedetect      V->V       Detects frozen video input.", "freezedetect"),
        (" T. freezedetect       V->V      Detects frozen video input.", "freezedetect"),
    ],
)
def test_filter_listing_parser_accepts_supported_ffmpeg_layouts(
    filter_listing_line: str, expected_filter_name: str
) -> None:
    match = _FILTER_LIST_ENTRY_PATTERN.match(filter_listing_line)
    assert match is not None
    assert match.group("filter_name") == expected_filter_name


@pytest.mark.parametrize(
    ("help_text", "lists_fps_mode"),
    [
        pytest.param(
            "-vsync <>           set video sync method globally; deprecated, use -fps_mode\n"
            "-fps_mode[:<stream_spec>]  set framerate mode for matching video streams;"
            " overrides vsync\n",
            True,
            id="ffmpeg-8",
        ),
        pytest.param(
            "-fps_mode[:<stream_spec>]  set framerate mode for matching video streams\n",
            True,
            id="ffmpeg-9",
        ),
        pytest.param(
            "-vsync              video sync method\n-frame_drop_threshold  frame drop threshold\n",
            False,
            id="without-fps_mode",
        ),
    ],
)
def test_fps_mode_requirement_reads_supported_ffmpeg_help_layouts(
    help_text: str, lists_fps_mode: bool
) -> None:
    # FFmpeg 9 dropped -vsync, whose help was the only place FFmpeg 8 printed the
    # bare option name; the media tests were skipped there as if it were missing.
    assert ffmpeg_help_lists_fps_mode(help_text) is lists_fps_mode


_ULTRAFAST_H264 = ("-c:v", "libx264", "-preset", "ultrafast")


def _testsrc2_with_color_tail(output: Path, tail_color: str) -> Path:
    """4s of testsrc2 followed by 2s of ``tail_color``, 10 fps, h264: 60 frames."""
    return render_lavfi(
        output,
        "testsrc2=size=160x120:rate=10:duration=4,format=yuv420p",
        f"color={tail_color}:size=160x120:rate=10:duration=2,format=yuv420p",
        output_arguments=(
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[out]",
            "-map",
            "[out]",
            *_ULTRAFAST_H264,
        ),
    )


@pytest.fixture(scope="module")
def black_tail_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """4s of testsrc2 followed by 2s of black, 10 fps, h264: 60 frames total."""
    return _testsrc2_with_color_tail(
        tmp_path_factory.mktemp("videos") / "black_tail.mp4", tail_color="black"
    )


@pytest.fixture(scope="module")
def bright_tail_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """4s of testsrc2 followed by 2s of white, 10 fps, h264: 60 frames total."""
    return _testsrc2_with_color_tail(
        tmp_path_factory.mktemp("videos") / "bright_tail.mp4", tail_color="white"
    )


@pytest.fixture(scope="module")
def frozen_tail_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """2s of testsrc2 then the last frame held (cloned) for 3s, 10 fps."""
    return render_lavfi(
        tmp_path_factory.mktemp("videos") / "frozen_tail.mp4",
        "testsrc2=size=160x120:rate=10:duration=2,format=yuv420p",
        output_arguments=("-vf", "tpad=stop_mode=clone:stop_duration=3", *_ULTRAFAST_H264),
    )


def test_frame_stats_black_segment(black_tail_video: Path) -> None:
    # freeze_min_duration_s > the 2s black segment so no freeze fires here.
    stats = _measure_frame_statistics(black_tail_video, freeze_minimum_duration_seconds=3.0)
    assert stats.decoded_frame_count == 60
    assert stats.duration_seconds == pytest.approx(6.0, abs=0.3)
    # 20 of 60 frames are black; allow encoder edge effects.
    assert stats.black_frame_percent == pytest.approx(100.0 * 20 / 60, abs=7.0)
    # Encoded limited-range black lands around YAVG=16.
    assert stats.average_luma_minimum < 32.0
    assert stats.average_luma_minimum <= stats.average_luma_mean <= stats.average_luma_maximum
    assert stats.average_luma_maximum > 64.0
    assert stats.freeze_intervals == ()
    # Default threshold 235.0: testsrc2 max YAVG is well below.
    assert stats.overexposed_frame_count == 0
    assert stats.overexposed_frame_percent == 0.0
    assert stats.provenance.measurement_definition_version == "video-frame-statistics/v1"
    assert "blackframe=amount=0" in stats.provenance.filter_graph
    assert stats.provenance.settings.freeze_minimum_duration_seconds == 3.0


def test_frame_stats_bright_segment(bright_tail_video: Path) -> None:
    # freeze_min_duration_s > the 2s white segment so no freeze fires here.
    # Use a lower threshold to catch the white segment (limited-range white ~235).
    stats = _measure_frame_statistics(
        bright_tail_video,
        freeze_minimum_duration_seconds=3.0,
        overexposed_average_luma_threshold=200.0,
    )
    assert stats.decoded_frame_count == 60
    assert stats.duration_seconds == pytest.approx(6.0, abs=0.3)
    # 20 of 60 frames are white/overexposed; allow encoder edge effects.
    assert 10.0 < stats.overexposed_frame_percent < 50.0
    # Encoded limited-range white lands near YAVG=235.
    assert stats.average_luma_maximum > 200.0
    assert stats.average_luma_minimum <= stats.average_luma_mean <= stats.average_luma_maximum
    assert stats.freeze_intervals == ()


def test_frame_stats_freeze_interval(frozen_tail_video: Path) -> None:
    stats = _measure_frame_statistics(frozen_tail_video, freeze_minimum_duration_seconds=1.0)
    assert stats.decoded_frame_count == 50
    assert stats.duration_seconds == pytest.approx(5.0, abs=0.3)
    assert len(stats.freeze_intervals) == 1
    freeze_interval = stats.freeze_intervals[0]
    # The still segment spans roughly 2s..5s (the held frame displays from 1.9s).
    assert 1.5 <= freeze_interval.start_seconds <= 2.6
    assert 4.4 <= freeze_interval.end_seconds <= 5.4
    assert 2.0 <= stats.freeze_total_seconds <= 3.6


def test_frame_stats_truncated_video_file_raises(tmp_path: Path) -> None:
    not_a_video = tmp_path / "garbage.mp4"
    not_a_video.write_bytes(b"\x00\x01\x02not a video")
    with pytest.raises(FrameStatisticsExecutionError):
        _measure_frame_statistics(not_a_video)


@pytest.mark.parametrize(
    ("frame_reader", "expected_shape"),
    [
        pytest.param(luma_frames, (120, 160), id="luma"),
        pytest.param(rgb_frames, (120, 160, 3), id="rgb"),
    ],
)
def test_raw_frames_stream_every_frame_at_the_coded_size(
    black_tail_video: Path,
    frame_reader: Callable[..., Any],
    expected_shape: tuple[int, ...],
) -> None:
    """Full rate and no re-encode, which is what a frame-to-frame measurement
    needs and what ``Episode.frames()`` deliberately does not give.
    """
    with frame_reader(black_tail_video, toolchain=resolved_video_measurement_toolchain()) as frames:
        shapes = [getattr(frame, "pixels", frame).shape for frame in frames]
    assert len(shapes) == 60
    assert set(shapes) == {expected_shape}


@pytest.mark.parametrize(
    "frame_reader",
    [pytest.param(luma_frames, id="luma"), pytest.param(rgb_frames, id="rgb")],
)
def test_raw_frames_refuse_frames_over_the_pixel_limit_before_decoding(
    black_tail_video: Path, tmp_path: Path, frame_reader: Callable[..., Any]
) -> None:
    """The real FFprobe reports 160x120; a stand-in FFmpeg records any decode attempt."""
    decode_attempt_marker = tmp_path / "ffmpeg-was-started"
    recording_ffmpeg = tmp_path / "ffmpeg"
    recording_ffmpeg.write_text(f'#!/bin/sh\ntouch "{decode_attempt_marker}"\nexit 1\n')
    recording_ffmpeg.chmod(0o755)
    toolchain = replace(resolved_video_measurement_toolchain(), ffmpeg_executable=recording_ffmpeg)

    with (
        pytest.raises(RawFrameError, match="160x120 frames, which exceed the 19199-pixel"),
        frame_reader(
            black_tail_video, toolchain=toolchain, maximum_frame_pixels=160 * 120 - 1
        ) as frames,
    ):
        list(frames)
    assert not decode_attempt_marker.exists()


def test_luma_frames_reaps_ffmpeg_when_the_caller_stops_early(
    black_tail_video: Path,
) -> None:
    """Abandoning the iterator closes the pipe, which makes ffmpeg fail its
    write. That is not a decode failure and must not be raised as one -- and the
    exit code cannot tell the two apart, so the helper tracks whether the stream
    was drained instead.
    """
    with luma_frames(black_tail_video, toolchain=resolved_video_measurement_toolchain()) as frames:
        first_frame = next(iter(frames))
    assert first_frame.shape == (120, 160)


def _assert_same_luma_frames(
    reference_video: Path, candidate_video: Path, *, expected_shape: tuple[int, int] | None
) -> None:
    """Both videos decode to the same 60 luma frames, pixel for pixel."""
    toolchain = resolved_video_measurement_toolchain()
    with (
        luma_frames(reference_video, toolchain=toolchain) as reference_frames,
        luma_frames(candidate_video, toolchain=toolchain) as candidate_frames,
    ):
        frame_count = 0
        for reference_frame, candidate_frame in zip(
            reference_frames, candidate_frames, strict=True
        ):
            if expected_shape is not None:
                assert reference_frame.shape == candidate_frame.shape == expected_shape
            np.testing.assert_array_equal(reference_frame, candidate_frame)
            frame_count += 1
    assert frame_count == 60


def test_display_rotation_preserves_coded_frame_geometry_and_pixels(
    black_tail_video: Path, tmp_path: Path
) -> None:
    rotated_video = tmp_path / "rotation-metadata.mp4"
    run_ffmpeg(
        "-hide_banner",
        "-loglevel",
        "error",
        "-display_rotation",
        "90",
        "-i",
        str(black_tail_video),
        "-c",
        "copy",
        str(rotated_video),
    )
    rotation_probe = run_ffprobe(
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream_side_data=rotation",
        "-of",
        "default=nw=1:nk=1",
        str(rotated_video),
    )
    assert abs(int(rotation_probe.strip())) == 90
    _assert_same_luma_frames(black_tail_video, rotated_video, expected_shape=(120, 160))


def test_luma_frames_on_a_non_video_raises(tmp_path: Path) -> None:
    not_a_video = tmp_path / "garbage.mp4"
    not_a_video.write_bytes(b"\x00\x01\x02not a video")
    with (
        pytest.raises(RawFrameError),
        luma_frames(not_a_video, toolchain=resolved_video_measurement_toolchain()) as frames,
    ):
        list(frames)


def test_frame_decoder_selects_the_same_video_stream_as_dimension_probing(
    black_tail_video: Path, tmp_path: Path
) -> None:
    multi_stream_video = tmp_path / "two-video-streams.mkv"
    run_ffmpeg(
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(black_tail_video),
        "-f",
        "lavfi",
        "-i",
        "color=white:size=320x240:rate=10:duration=6",
        "-map",
        "0:v:0",
        "-map",
        "1:v:0",
        "-c:v:0",
        "copy",
        "-c:v:1",
        "libx264",
        "-preset",
        "ultrafast",
        str(multi_stream_video),
    )
    _assert_same_luma_frames(black_tail_video, multi_stream_video, expected_shape=None)


def test_rgb_frames_resamples_and_resizes_in_one_decode(black_tail_video: Path) -> None:
    """A local model wants few frames at its own size; doing both in the filter
    graph converts one frame's pixels per output tick rather than every
    frame's.
    """
    with rgb_frames(
        black_tail_video,
        toolchain=resolved_video_measurement_toolchain(),
        frames_per_second=1.0,
        long_edge_pixels=80,
    ) as frames:
        shapes = [frame.pixels.shape for frame in frames]
    # 6 seconds at 10 fps sampled to 1 fps, and 160x120 scaled to an 80 long edge.
    assert len(shapes) == 6
    assert set(shapes) == {(60, 80, 3)}


def test_rgb_frames_are_contiguous_uint8(black_tail_video: Path) -> None:
    """The layout a local vision model takes directly; a non-contiguous or
    wider dtype would have to be copied and converted at every call site.
    """
    with rgb_frames(black_tail_video, toolchain=resolved_video_measurement_toolchain()) as frames:
        frame = next(iter(frames))
    assert frame.pixels.dtype == np.uint8
    assert frame.pixels.flags["C_CONTIGUOUS"]


def test_rgb_frames_reject_a_non_positive_rate(black_tail_video: Path) -> None:
    with (
        pytest.raises(ValueError, match="frames_per_second must be positive"),
        rgb_frames(
            black_tail_video,
            toolchain=resolved_video_measurement_toolchain(),
            frames_per_second=0.0,
        ),
    ):
        pass


@pytest.fixture(scope="module")
def numbered_30fps_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """3s video at 30 fps (90 frames) with each frame's index encoded as a binary barcode."""
    width, height, source_fps, frame_count, bits = 160, 120, 30, 90, 8

    def draw_frame(index: int) -> np.ndarray:
        plane = np.full((height, width), 128, dtype=np.uint8)
        plane[:30] = 16
        for bit in range(bits):
            if (index >> (bits - 1 - bit)) & 1:
                plane[:30, bit * (width // bits) : (bit + 1) * (width // bits)] = 235
        return np.stack([plane, plane, plane], axis=-1)

    video_path = tmp_path_factory.mktemp("videos") / "numbered_30fps.mp4"
    raw_bytes = b"".join(draw_frame(i).tobytes() for i in range(frame_count))
    run_ffmpeg(
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(source_fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "10",
        "-preset",
        "ultrafast",
        str(video_path),
        stdin=raw_bytes,
    )
    return video_path


@pytest.mark.parametrize("sample_fps", [1.0, 3.0, 3.0000049, 4.0, 10.0, 30.0])
def test_rgb_frames_sampling_aligns_with_output_ticks(
    numbered_30fps_video: Path, sample_fps: float
) -> None:
    """rgb_frames must emit the frame visible at-or-before each output tick (round=up),
    matching source_log_times_for_sampled_frames attribution (#733).
    """
    width, bits = 160, 8

    def read_frame_index(rgb: np.ndarray) -> int:
        luma = rgb[:30].astype(np.float32).mean(axis=2)
        bit_width = width // bits
        return int(
            "".join(
                str(int(luma[:, bit * bit_width + 4 : (bit + 1) * bit_width - 4].mean() > 128))
                for bit in range(bits)
            ),
            2,
        )

    with rgb_frames(
        numbered_30fps_video,
        toolchain=resolved_video_measurement_toolchain(),
        frames_per_second=sample_fps,
    ) as frames:
        samples = list(frames)
        shown = [read_frame_index(sample.pixels) for sample in samples]

    effective_sample_fps = float(f"{sample_fps:g}")
    expected = [int(i * 30 / effective_sample_fps) for i in range(int(3 * effective_sample_fps))]
    assert shown == expected
    assert [sample.sample_index for sample in samples] == list(range(len(expected)))
    assert [sample.source_frame_index for sample in samples] == expected


@pytest.mark.parametrize(
    ("source_shape", "long_edge_pixels", "expected"),
    [
        ((120, 160), None, (120, 160)),  # unset leaves the coded size alone
        ((120, 160), 80, (60, 80)),
        ((160, 120), 80, (80, 60)),  # portrait: the long edge is the height
        ((120, 160), 320, (240, 320)),  # upscaling is allowed on purpose
        ((99, 160), 80, (50, 80)),  # 49.5 rounds half UP, not to even
    ],
)
def test_scaled_frame_shape_is_proportional_and_rounds_half_up(
    source_shape: tuple[int, int], long_edge_pixels: int | None, expected: tuple[int, int]
) -> None:
    assert _scaled_frame_shape(source_shape, long_edge_pixels) == expected


def test_scaled_frame_shape_refuses_a_degenerate_long_edge() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        _scaled_frame_shape((120, 160), 1)


def test_missing_motion_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The documented promise for the one built-in with an optional dependency:
    it fails with the command that fixes it, not a bare ImportError.

    Mocked at the import boundary, which is where the failure lives -- the suite
    installs the extra, so this case is otherwise unreachable.
    """
    import builtins

    from hflow._video_measurements import MotionExtraNotInstalledError
    from hflow._video_measurements._camera_motion import _import_cv2

    real_import = builtins.__import__

    def refuse_cv2(name: str, *arguments: object, **keywords: object) -> object:
        if name == "cv2":
            raise ModuleNotFoundError("No module named 'cv2'")
        return real_import(name, *arguments, **keywords)  # ty: ignore

    monkeypatch.setattr(builtins, "__import__", refuse_cv2)
    with pytest.raises(MotionExtraNotInstalledError, match=r"hflow\[motion\]"):
        _import_cv2()


@pytest.fixture(scope="module")
def ten_extracted_frames(tmp_path_factory: pytest.TempPathFactory) -> list[ExtractedFrame]:
    """Ten 320x240 jpegs extracted from a testsrc2 clip, 1s apart."""
    return make_extracted_frames(tmp_path_factory.mktemp("frames"), count=10, size="320x240")


def test_contact_sheet_grid_geometry(
    ten_extracted_frames: list[ExtractedFrame], tmp_path: Path
) -> None:
    output = tmp_path / "sheet.jpg"
    sheet = contact_sheet(ten_extracted_frames, output, columns=4, tile_width=320)
    assert sheet.path == output
    assert output.is_file()
    assert sheet.columns == 4
    assert sheet.rows == 3  # ceil(10 / 4)
    assert sheet.frames_sampled_from == 10
    assert sheet.tile_log_times_ns == [frame.log_time_ns for frame in ten_extracted_frames]
    width, height = video_stream_dimensions(output)
    assert width == 4 * 320
    assert height == 3 * 240  # 320x240 sources scaled to width 320 keep height 240
    assert sheet.timestamps_burned == (
        _find_usable_font_file() is not None
        and _contact_sheet._ffmpeg_supports_drawtext(ffmpeg_path())
    )


def test_contact_sheet_max_tiles_sampling(
    ten_extracted_frames: list[ExtractedFrame], tmp_path: Path
) -> None:
    output = tmp_path / "sampled_sheet.jpg"
    sheet = contact_sheet(ten_extracted_frames, output, columns=4, tile_width=160, max_tiles=6)
    assert output.is_file()
    assert sheet.frames_sampled_from == 10
    assert len(sheet.tile_log_times_ns) == 6
    assert sheet.tile_log_times_ns[0] == ten_extracted_frames[0].log_time_ns
    assert sheet.tile_log_times_ns[-1] == ten_extracted_frames[-1].log_time_ns
    assert sheet.tile_log_times_ns == sorted(set(sheet.tile_log_times_ns))
    assert sheet.rows == 2  # ceil(6 / 4); tile pads the two empty cells
    width, _height = video_stream_dimensions(output)
    assert width == 4 * 160


def test_contact_sheet_without_drawtext_still_produces_sheet(
    ten_extracted_frames: list[ExtractedFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _contact_sheet,
        "_find_usable_font_file",
        lambda: Path("/a/usable/font.ttf"),
    )
    monkeypatch.setattr(
        _contact_sheet,
        "_ffmpeg_supports_drawtext",
        lambda _ffmpeg_binary: False,
    )

    output = tmp_path / "sheet-without-drawtext.jpg"
    sheet = contact_sheet(ten_extracted_frames[:2], output, columns=2)

    assert output.is_file()
    assert video_stream_dimensions(output) == (640, 240)
    assert sheet.timestamps_burned is False


def test_contact_sheet_accepts_apostrophes_in_external_paths(
    ten_extracted_frames: list[ExtractedFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_font_path = _find_usable_font_file()
    if system_font_path is None:
        pytest.skip("requires a usable system font")
    if not _contact_sheet._ffmpeg_supports_drawtext(ffmpeg_path()):
        pytest.skip("requires ffmpeg drawtext support")

    external_path_directory = tmp_path / "wearer's assets"
    external_path_directory.mkdir()
    copied_frames: list[ExtractedFrame] = []
    for frame_index, source_frame in enumerate(ten_extracted_frames[:2]):
        copied_path = external_path_directory / f"frame-{frame_index}.jpg"
        copied_path.write_bytes(source_frame.path.read_bytes())
        copied_frames.append(ExtractedFrame(path=copied_path, log_time_ns=source_frame.log_time_ns))

    copied_font_path = external_path_directory / "worker's-font.ttf"
    copied_font_path.write_bytes(system_font_path.read_bytes())
    monkeypatch.setattr(
        _contact_sheet,
        "_find_usable_font_file",
        lambda: copied_font_path,
    )

    output = tmp_path / "quoted-path-sheet.jpg"
    sheet = contact_sheet(copied_frames, output, columns=2)

    assert output.is_file()
    assert video_stream_dimensions(output) == (640, 240)
    assert sheet.timestamps_burned is True


def _render_with_font(
    frames: list[ExtractedFrame],
    font_path: Path,
    output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    monkeypatch.setattr(_contact_sheet, "_find_usable_font_file", lambda: font_path)
    contact_sheet(frames, output, columns=2)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def test_an_apostrophe_font_path_reaches_drawtext_as_the_named_file(
    ten_extracted_frames: list[ExtractedFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The escaping test above cannot fail on a host that quietly substitutes.

    When ffmpeg cannot open the ``fontfile`` it names, drawtext falls back to a
    default face and still reports ``timestamps_burned``. On this machine a
    deliberately missing path renders byte-identically to the real one, so every
    assertion above holds while the font path never arrived. Rendering a face
    that is visibly not the default is what makes the quoting observable.
    """
    if _find_usable_font_file() is None:
        pytest.skip("requires a usable system font")
    if not _contact_sheet._ffmpeg_supports_drawtext(ffmpeg_path()):
        pytest.skip("requires ffmpeg drawtext support")
    distinctive_font = next(
        (
            candidate
            for candidate in (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
                Path("/usr/share/fonts/dejavu/DejaVuSerif.ttf"),
                Path("/usr/share/fonts/TTF/DejaVuSerif.ttf"),
                Path("/System/Library/Fonts/Times.ttc"),
            )
            if candidate.is_file()
        ),
        None,
    )
    if distinctive_font is None:
        pytest.skip("requires a second font distinguishable from the default")

    plain_directory = tmp_path / "plain assets"
    plain_directory.mkdir()
    quoted_directory = tmp_path / "wearer's assets"
    quoted_directory.mkdir()
    frames = ten_extracted_frames[:2]

    plain_font = plain_directory / "distinctive.ttf"
    plain_font.write_bytes(distinctive_font.read_bytes())
    quoted_font = quoted_directory / "worker's-distinctive.ttf"
    quoted_font.write_bytes(distinctive_font.read_bytes())

    plain_digest = _render_with_font(frames, plain_font, tmp_path / "plain.jpg", monkeypatch)
    default_digest = _render_with_font(
        frames, quoted_directory / "absent'-font.ttf", tmp_path / "absent.jpg", monkeypatch
    )
    # Only assert once this host can actually tell the two faces apart.
    if plain_digest == default_digest:
        pytest.skip("this host renders the distinctive font identically to its fallback")

    quoted_digest = _render_with_font(frames, quoted_font, tmp_path / "quoted.jpg", monkeypatch)

    assert quoted_digest == plain_digest, (
        "the apostrophe path rendered a different face than the same font at a plain path, "
        "so drawtext did not receive the file it was told to open"
    )


def test_contact_sheet_rejects_empty_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        contact_sheet([], tmp_path / "never.jpg")


def _refuse_ffmpeg_for_invalid_contact_sheet_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_contact_sheet, "_find_usable_font_file", lambda: None)

    def fail_if_ffmpeg_runs(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid contact_sheet arguments must be refused before ffmpeg runs")

    monkeypatch.setattr(_contact_sheet.subprocess, "run", fail_if_ffmpeg_runs)


def _unreadable_frame(tmp_path: Path) -> ExtractedFrame:
    return ExtractedFrame(path=tmp_path / "must-not-be-read.jpg", log_time_ns=0)


@pytest.mark.parametrize("parameter", ["columns", "tile_width", "max_tiles"])
@pytest.mark.parametrize("value", [0, -320])
def test_contact_sheet_rejects_non_positive_dimensions_before_ffmpeg(
    parameter: str, value: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_ffmpeg_for_invalid_contact_sheet_arguments(monkeypatch)
    with pytest.raises(ValueError, match=rf"^{parameter} must be > 0, got {value}$"):
        contact_sheet([_unreadable_frame(tmp_path)], tmp_path / "never.jpg", **{parameter: value})


@pytest.mark.parametrize("parameter", ["columns", "tile_width", "max_tiles"])
@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_contact_sheet_rejects_non_integer_dimensions_before_ffmpeg(
    parameter: str, value: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_ffmpeg_for_invalid_contact_sheet_arguments(monkeypatch)
    with pytest.raises(
        ValueError, match=rf"^{parameter} must be an int, got {type(value).__name__}$"
    ):
        contact_sheet(
            [_unreadable_frame(tmp_path)],
            tmp_path / "never.jpg",
            **{parameter: value},  # ty: ignore[invalid-argument-type]
        )


def test_coding_range_is_derived_from_luma_and_selects_the_exposure_gates() -> None:
    """Trusting a container's declared range published a defect share off by a
    factor of hundreds on real footage, so the range is measured from the pixels.
    A frame leaving 16-235 proves the stream is full-range, which moves the
    clipping gate from 246 to 254 -- and a p90 of 250 flips from defect to fine.
    """
    limited = _aggregate_frame_statistics_output(
        _synthetic_frames({"lavfi.signalstats.YHIGH": 250}, {"lavfi.signalstats.YHIGH": 250})
    )
    assert limited.luma_range_evidence is LumaRangeEvidence.NOMINAL_LIMITED_RANGE_COMPATIBLE
    assert limited.clipped_highlight_frame_percent == pytest.approx(100.0)

    full = _aggregate_frame_statistics_output(
        _synthetic_frames(
            {"lavfi.signalstats.YHIGH": 250, "lavfi.signalstats.YMAX": 255},
            {"lavfi.signalstats.YHIGH": 250, "lavfi.signalstats.YMAX": 255},
        )
    )
    assert full.luma_range_evidence is LumaRangeEvidence.EXTENDS_BEYOND_NOMINAL_LIMITED_RANGE
    assert full.clipped_highlight_frame_percent == 0.0


def test_the_nominal_range_bounds_are_inclusive() -> None:
    """16 and 235 are themselves limited-range legal; only leaving them counts."""
    at_bounds = _aggregate_frame_statistics_output(
        _synthetic_frames({"lavfi.signalstats.YMIN": 16, "lavfi.signalstats.YMAX": 235})
    )
    assert at_bounds.luma_range_evidence is LumaRangeEvidence.NOMINAL_LIMITED_RANGE_COMPATIBLE
    below = _aggregate_frame_statistics_output(
        _synthetic_frames({"lavfi.signalstats.YMIN": 15, "lavfi.signalstats.YMAX": 235})
    )
    assert below.luma_range_evidence is LumaRangeEvidence.EXTENDS_BEYOND_NOMINAL_LIMITED_RANGE


def test_crushed_shadows_use_the_range_selected_gate() -> None:
    limited = _aggregate_frame_statistics_output(
        _synthetic_frames({"lavfi.signalstats.YLOW": 3}, {"lavfi.signalstats.YLOW": 200})
    )
    assert limited.crushed_shadow_frame_percent == pytest.approx(50.0)
    # The same p10 in a full-range stream is well inside the wider gate of 1.0.
    full = _aggregate_frame_statistics_output(
        _synthetic_frames(
            {"lavfi.signalstats.YLOW": 3, "lavfi.signalstats.YMAX": 255},
            {"lavfi.signalstats.YLOW": 200, "lavfi.signalstats.YMAX": 255},
        )
    )
    assert full.crushed_shadow_frame_percent == 0.0


def test_black_pixel_share_is_reported_over_every_frame() -> None:
    """Asking the filter for every frame's share, not just the flagged ones, is
    what keeps a half-covered lens visible instead of rounding to "not black".
    """
    stats = _aggregate_frame_statistics_output(
        _synthetic_frames(
            {"lavfi.blackframe.pblack": 50},
            {"lavfi.blackframe.pblack": 99},
            {"lavfi.blackframe.pblack": 0},
        )
    )
    # Only the 99% frame clears the 98% flag, but the 50% frame is still evidence.
    assert stats.black_frame_count == 1
    assert stats.black_pixel_share_maximum == pytest.approx(99.0)
    assert stats.black_pixel_share_mean == pytest.approx(149.0 / 3.0)


def test_first_frame_frame_difference_is_excluded_by_position() -> None:
    """The opening frame has no predecessor, so its YDIF is a sentinel zero.
    Dropping zeros by value would delete the real stillness this measures.
    """
    stats = _aggregate_frame_statistics_output(
        _synthetic_frames(
            {"lavfi.signalstats.YDIF": 0},
            {"lavfi.signalstats.YDIF": 4},
            {"lavfi.signalstats.YDIF": 6},
        )
    )
    # Mean over the two real observations, not three.
    assert stats.frame_difference_mean == pytest.approx(5.0)
    assert stats.frame_difference_maximum == pytest.approx(6.0)

    still = _aggregate_frame_statistics_output(
        _synthetic_frames({"lavfi.signalstats.YDIF": 0}, {"lavfi.signalstats.YDIF": 0})
    )
    assert still.frame_difference_mean == 0.0


def test_hflow_cache_key_covers_graph_toolchain_and_video() -> None:
    video = Path("/work/wrist_cam.mp4")
    settings = FrameStatisticsSettings()
    toolchain = resolved_video_measurement_toolchain()
    baseline_cache_path = _frame_statistics_cache_path(video, settings, toolchain)
    assert baseline_cache_path is not None
    assert baseline_cache_path.parent == video.parent
    assert baseline_cache_path.name.startswith("wrist_cam.instrument.")

    changed_graph_cache_path = _frame_statistics_cache_path(
        video,
        FrameStatisticsSettings(black_pixel_luma_threshold=200),
        toolchain,
    )
    changed_toolchain_cache_path = _frame_statistics_cache_path(
        video,
        settings,
        VideoMeasurementToolchain(
            ffmpeg_executable=toolchain.ffmpeg_executable,
            ffprobe_executable=toolchain.ffprobe_executable,
            ffmpeg_version=toolchain.ffmpeg_version + "-different",
            ffprobe_version=toolchain.ffprobe_version,
        ),
    )
    assert changed_graph_cache_path != baseline_cache_path
    assert changed_toolchain_cache_path != baseline_cache_path
    assert _frame_statistics_cache_path(Path("/work/raw.h264"), settings, toolchain) is None


def test_cached_output_reaggregates_without_decoding_again(
    black_tail_video: Path, tmp_path: Path
) -> None:
    cached_video = tmp_path / "cached.mp4"
    shutil.copyfile(black_tail_video, cached_video)
    default_settings = FrameStatisticsSettings()
    first = measure_video_frame_statistics_for_hflow(cached_video, settings=default_settings)
    toolchain = resolved_video_measurement_toolchain()
    cache_path = _frame_statistics_cache_path(cached_video, default_settings, toolchain)
    assert cache_path is not None
    assert cache_path.is_file()

    initial_cache = cache_path.stat()
    tightened_settings = FrameStatisticsSettings(overexposed_average_luma_threshold=0.0)
    tightened = measure_video_frame_statistics_for_hflow(cached_video, settings=tightened_settings)
    assert tightened.decoded_frame_count == first.decoded_frame_count
    assert tightened.overexposed_frame_count == tightened.decoded_frame_count
    assert _frame_statistics_cache_path(cached_video, tightened_settings, toolchain) == cache_path
    assert os.path.samestat(initial_cache, cache_path.stat())
    assert initial_cache.st_mtime_ns == cache_path.stat().st_mtime_ns
    assert not list(tmp_path.glob(".*.tmp"))


def test_explicit_cache_rejects_changed_filter_or_source(
    black_tail_video: Path, tmp_path: Path
) -> None:
    cached_video = tmp_path / "cached.mp4"
    shutil.copyfile(black_tail_video, cached_video)
    cache_path = tmp_path / "frames.txt"
    toolchain = resolved_video_measurement_toolchain()

    def measure(threshold: int) -> VideoFrameStatistics:
        return measure_video_frame_statistics(
            cached_video,
            toolchain=toolchain,
            settings=FrameStatisticsSettings(black_pixel_luma_threshold=threshold),
            instrument_output_cache_path=cache_path,
        )

    normal = measure(17)
    all_black = measure(255)
    assert normal.black_frame_count < all_black.black_frame_count == all_black.decoded_frame_count
    with pytest.raises(ValueError, match="separate from the video"):
        measure_video_frame_statistics(
            cached_video, toolchain=toolchain, instrument_output_cache_path=cached_video
        )
    assert cached_video.read_bytes() == black_tail_video.read_bytes()
    cached_video.write_bytes(b"not a video anymore")
    with pytest.raises(FrameStatisticsExecutionError):
        measure(255)


def test_camera_summary_reuses_only_current_full_statistics(
    black_tail_video: Path, bright_tail_video: Path, tmp_path: Path
) -> None:
    video = tmp_path / "camera.mp4"
    settings = FrameStatisticsSettings()
    shutil.copyfile(black_tail_video, video)
    full = measure_video_frame_statistics_for_hflow(video, settings=settings)
    assert measure_camera_summaries({"camera": video}, settings=settings)["camera"] == full

    # Replacing the MP4 invalidates the full instrument. A summary request
    # must measure the new footage without rebuilding optional signal evidence.
    full_cache = _frame_statistics_cache_path(
        video, settings, resolved_video_measurement_toolchain()
    )
    assert full_cache is not None
    original_output = full_cache.read_bytes()
    shutil.copyfile(bright_tail_video, video)
    summary = measure_camera_summaries({"camera": video}, settings=settings)["camera"]
    assert summary.black_frame_count == 0 < full.black_frame_count
    assert full_cache.read_bytes() == original_output


@pytest.mark.parametrize("damage", ["invalid-header", "missing-last-frame"])
def test_corrupt_cache_is_replaced_from_a_fresh_decode(
    black_tail_video: Path, tmp_path: Path, damage: str
) -> None:
    cached_video = tmp_path / "cached.mp4"
    shutil.copyfile(black_tail_video, cached_video)
    settings = FrameStatisticsSettings()
    first = measure_video_frame_statistics_for_hflow(cached_video, settings=settings)
    cache_path = _frame_statistics_cache_path(
        cached_video, settings, resolved_video_measurement_toolchain()
    )
    assert cache_path is not None
    if damage == "missing-last-frame":
        # A prefix ending between frames is still valid FFmpeg metadata.
        complete = cache_path.read_bytes()
        cache_path.write_bytes(complete[: complete.rindex(b"\nframe:") + 1])
    else:
        cache_path.write_text("not valid instrument output\n", encoding="utf-8")

    repaired = measure_video_frame_statistics_for_hflow(cached_video, settings=settings)
    assert repaired == first
    assert "lavfi.signalstats.YAVG" in cache_path.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    ("banner", "expected_major"),
    [
        ("ffmpeg version 9.0.1 Copyright (c) 2000-2026 the FFmpeg developers", 9),
        ("ffmpeg version n8.1.2-50-g1a748fe2cd Copyright (c) 2000-2025 the FFmpeg developers", 8),
        ("ffmpeg version 7.0-static https://johnvansickle.com/ffmpeg/", 7),
        ("ffmpeg version 7.1.1 Copyright (c) 2000-2024 the FFmpeg developers", 7),
        ("ffmpeg version 6.1.1-1ubuntu1 Copyright (c) 2000-2023 the FFmpeg developers", 6),
        ("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021 the FFmpeg developers", 4),
        ("ffprobe version 9.0.1 Copyright (c) 2000-2026 the FFmpeg developers", 9),
        ("ffmpeg version git-unknown", None),
        ("invalid version string", None),
    ],
)
def test_parse_major_version(banner: str, expected_major: int | None) -> None:
    assert _parse_major_version(banner) == expected_major


@pytest.mark.parametrize(
    ("major", "expected_flag"),
    [
        (4, "-filter_script:v"),
        (5, "-filter_script:v"),
        (6, "-filter_script:v"),
        (7, "-/filter:v"),
        (8, "-/filter:v"),
        (9, "-/filter:v"),
        (None, "-/filter:v"),
    ],
)
def test_filter_script_flag_for_major(major: int | None, expected_flag: str) -> None:
    assert _filter_script_flag_for_major(major) == expected_flag


def test_ffmpeg_filter_script_flag_matches_resolved_binary() -> None:
    major = _ffmpeg_major_version()
    flag = _ffmpeg_filter_script_flag()
    if major is not None and major < 7:
        assert flag == "-filter_script:v"
    else:
        assert flag == "-/filter:v"


@pytest.mark.parametrize(
    ("banner", "expected_flag"),
    [
        ("ffmpeg version 9.0.1 Copyright (c) 2000-2026 the FFmpeg developers", "-/filter:v"),
        (
            "ffmpeg version n8.1.2-50-g1a748fe2cd Copyright (c) 2000-2025 the FFmpeg developers",
            "-/filter:v",
        ),
        ("ffmpeg version 7.0-static https://johnvansickle.com/ffmpeg/", "-/filter:v"),
        (
            "ffmpeg version 6.1.1-1ubuntu1 Copyright (c) 2000-2023 the FFmpeg developers",
            "-filter_script:v",
        ),
        ("ffmpeg version git-unknown", "-/filter:v"),
        ("ffmpeg version N-12345-gabcdef", "-/filter:v"),
    ],
)
def test_ffmpeg_filter_script_flag_for_simulated_versions(
    monkeypatch: pytest.MonkeyPatch,
    cleared_binary_caches: None,
    banner: str,
    expected_flag: str,
) -> None:
    monkeypatch.setattr(_binary, "ffmpeg_version", lambda: banner)
    assert _ffmpeg_filter_script_flag() == expected_flag
