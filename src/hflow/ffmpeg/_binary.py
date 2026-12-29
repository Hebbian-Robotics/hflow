"""Pinned ffmpeg/ffprobe management.

Different ffmpeg versions genuinely produce different measurements -- the
binary is a measuring instrument -- so the SDK never silently uses whatever is
on PATH. ffprobe ships in the same release archive and must match the ffmpeg
it probes for, so the pair is installed together and resolved by the same
policy. Resolution order for ffmpeg:

1. Explicit user override via ``HFLOW_FFMPEG`` (a deliberate choice;
   used by tests and users with their own managed builds).
2. The pinned static build, auto-downloaded once into the user cache dir and
   sha256-verified (Linux x86_64/aarch64 from BtbN/FFmpeg-Builds dated
   release assets; Windows runs the Linux path under WSL2). On Linux there is
   deliberately NO PATH fallback: either the pinned build resolves or we raise
   with instructions, so two Linux machines can never silently disagree.
3. On platforms without a pinned build (macOS, native Windows), the PATH
   binary, with a loud warning. Whatever is resolved, its version string is
   recorded in every measurement identity (``provenance/v1``).

ffprobe mirrors that order via ``HFLOW_FFPROBE``, with one exception:
when the ffmpeg override is set but no ffprobe override is, the sibling
``ffprobe`` next to the overridden ffmpeg wins (the user's build ships its own
matching probe), falling back to PATH with the loud warning.

Cache layout: ``<user cache>/hflow/ffmpeg/<release tag>-<machine>/``
holds BOTH ``ffmpeg`` and ``ffprobe``; an install counts as complete only when
both binaries are present. Older installs placed a lone ``ffmpeg`` in the same
directory -- such incomplete directories are healed by re-extracting both
binaries from a fresh verified download.
"""

import logging
import os
import platform
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from hflow._pinned_asset import (
    PinnedAssetError,
    download_url_to_file,
    verify_sha256,
)
from hflow.cache import user_cache_dir

logger = logging.getLogger(__name__)

FFMPEG_ENV_VAR = "HFLOW_FFMPEG"
FFPROBE_ENV_VAR = "HFLOW_FFPROBE"

# Both binaries come from one archive and are published together: presence of
# BOTH in the versioned install dir is the completion condition.
_PINNED_BINARY_NAMES = ("ffmpeg", "ffprobe")

# SHA256 pins prevent silently accepting changed bytes; they do not keep assets
# available. Choose the last successful build of a completed month from BtbN's
# release list (not just a calendar month-end date): it is retained for two years,
# while ordinary daily builds expire quickly. Refresh before that retention ends;
# never pin the floating "latest" tag.
PINNED_RELEASE_TAG = "autobuild-2026-08-31-13-27"
PINNED_VERSION_LABEL = "n8.1.2-50-g1a748fe2cd"

_RELEASE_DOWNLOAD_BASE_URL = (
    f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{PINNED_RELEASE_TAG}"
)


@dataclass(frozen=True)
class PinnedBuild:
    """One immutable release asset: where to get it and how to verify it."""

    url: str
    sha256_hex: str
    # Directory inside the tar.xz holding the binaries we extract
    # (``<archive_bin_dir>/ffmpeg`` and ``<archive_bin_dir>/ffprobe``).
    archive_bin_dir: str


PINNED_BUILDS_BY_MACHINE: dict[str, PinnedBuild] = {
    "x86_64": PinnedBuild(
        url=f"{_RELEASE_DOWNLOAD_BASE_URL}/ffmpeg-{PINNED_VERSION_LABEL}-linux64-gpl-8.1.tar.xz",
        sha256_hex="c733b4b2951e5957e15505f788b2c65a7a41b6da4b289e295852cc38079b4d2b",
        archive_bin_dir=f"ffmpeg-{PINNED_VERSION_LABEL}-linux64-gpl-8.1/bin",
    ),
    "aarch64": PinnedBuild(
        url=f"{_RELEASE_DOWNLOAD_BASE_URL}/ffmpeg-{PINNED_VERSION_LABEL}-linuxarm64-gpl-8.1.tar.xz",
        sha256_hex="ae5da4f51b9052390f414005f8ab26c1eed1268f327cce7cb79aa076b29bd66e",
        archive_bin_dir=f"ffmpeg-{PINNED_VERSION_LABEL}-linuxarm64-gpl-8.1/bin",
    ),
}


class FfmpegNotFoundError(RuntimeError):
    """ffmpeg or ffprobe binary could not be resolved."""


class FfprobeNotFoundError(FfmpegNotFoundError):
    """ffprobe specifically could not be resolved."""


class PinnedDownloadError(FfmpegNotFoundError):
    """The pinned build could not be downloaded, verified, or extracted."""


def _pinned_install_dir(machine: str) -> Path:
    return user_cache_dir("ffmpeg") / f"{PINNED_RELEASE_TAG}-{machine}"


def _install_is_complete(install_dir: Path) -> bool:
    return all((install_dir / binary_name).is_file() for binary_name in _PINNED_BINARY_NAMES)


def _extract_pinned_binaries(archive: Path, archive_bin_dir: str, staging_dir: Path) -> None:
    """Stream the XZ archive once, writing only the two expected executables."""
    destinations = {
        f"{archive_bin_dir}/{name}": staging_dir / name for name in _PINNED_BINARY_NAMES
    }
    with tarfile.open(archive, mode="r|xz", bufsize=1024 * 1024) as bundle:
        for member in bundle:
            destination = destinations.get(member.name)
            if destination is None:
                continue
            if not member.isfile() or destination.exists():
                raise PinnedDownloadError(f"invalid or duplicate binary {member.name!r}")
            source = bundle.extractfile(member)
            if source is None:
                raise PinnedDownloadError(f"cannot read binary {member.name!r}")
            with source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            destination.chmod(0o755)
    for member_name, destination in destinations.items():
        if not destination.is_file():
            raise PinnedDownloadError(f"archive {archive.name} has no member {member_name!r}")


def _install_pinned_build(build: PinnedBuild, install_dir: Path) -> Path:
    """Download once, verify, extract ffmpeg AND ffprobe, atomically publish.

    All temp files live next to ``install_dir`` contents so each final
    ``os.replace`` is an atomic same-filesystem rename: a concurrent second
    process either sees no file or a complete verified binary, never a partial
    write. Both binaries are extracted before either is published; a crash
    between the two renames leaves an incomplete dir that the next resolution
    heals from a fresh download (completion condition: both binaries present).
    """
    install_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=install_dir, prefix=".install-") as staging_dir_name:
        staging_dir = Path(staging_dir_name)
        archive_path = staging_dir / "download.tar.xz"
        # The shared mechanism raises its own error type; this module's callers
        # catch PinnedDownloadError (an FfmpegNotFoundError), so translate at
        # the boundary rather than widening what they must handle.
        try:
            download_url_to_file(build.url, archive_path)
            verify_sha256(archive_path, build.sha256_hex, build.url)
        except PinnedAssetError as error:
            raise PinnedDownloadError(str(error)) from error
        _extract_pinned_binaries(archive_path, build.archive_bin_dir, staging_dir)
        for binary_name in _PINNED_BINARY_NAMES:
            (staging_dir / binary_name).replace(install_dir / binary_name)
    return install_dir


def _resolve_pinned_linux_install_dir() -> Path:
    """The versioned cache dir holding both pinned binaries, installing if incomplete."""
    machine = platform.machine()
    build = PINNED_BUILDS_BY_MACHINE.get(machine)
    if build is None:
        raise FfmpegNotFoundError(
            f"no pinned ffmpeg/ffprobe build exists for Linux/{machine} "
            f"(pinned architectures: {sorted(PINNED_BUILDS_BY_MACHINE)}). "
            f"Set {FFMPEG_ENV_VAR}=/path/to/ffmpeg (and optionally "
            f"{FFPROBE_ENV_VAR}=/path/to/ffprobe) to use your own binaries."
        )
    install_dir = _pinned_install_dir(machine)
    if _install_is_complete(install_dir):
        return install_dir
    logger.info(
        "downloading pinned ffmpeg+ffprobe %s (%s) to %s", PINNED_RELEASE_TAG, machine, install_dir
    )
    try:
        return _install_pinned_build(build, install_dir)
    except PinnedDownloadError:
        raise
    except OSError as error:  # urllib.error.URLError is an OSError subclass
        raise PinnedDownloadError(
            f"failed to download the pinned ffmpeg build from {build.url}: {error}. "
            f"Retry with network access, or set {FFMPEG_ENV_VAR}=/path/to/ffmpeg "
            "to use your own binary."
        ) from error


def _which_with_pinning_warning(binary_name: str, override_env_var: str) -> Path | None:
    """PATH lookup used only where policy allows it, always with the loud warning."""
    path_binary = shutil.which(binary_name)
    if path_binary is None:
        return None
    executable = Path(path_binary).absolute()
    logger.warning(
        "using %s from PATH (%s); measurements are only comparable across "
        "runs using the same build -- pin one via %s",
        binary_name,
        executable,
        override_env_var,
    )
    return executable


@lru_cache(maxsize=1)
def ffmpeg_path() -> Path:
    """Resolve the ffmpeg binary per the policy above."""
    # (1) Explicit override always wins.
    override = os.environ.get(FFMPEG_ENV_VAR)
    if override:
        # Preserve the selected directory across subprocess working directories.
        # A bare "ffmpeg" would also cause a second lookup on PATH.
        override_path = Path(override).absolute()
        if not override_path.is_file():
            raise FfmpegNotFoundError(f"{FFMPEG_ENV_VAR}={override} does not exist")
        return override_path
    # (2) Linux: the pinned build (auto-downloaded), never PATH.
    if platform.system() == "Linux":
        return _resolve_pinned_linux_install_dir() / "ffmpeg"
    # (3) Non-Linux only: PATH fallback with a loud warning.
    path_binary = _which_with_pinning_warning("ffmpeg", FFMPEG_ENV_VAR)
    if path_binary is None:
        raise FfmpegNotFoundError(
            f"No ffmpeg found. Set {FFMPEG_ENV_VAR}=/path/to/ffmpeg or install ffmpeg "
            f"(no pinned build exists for {platform.system()})."
        )
    return path_binary


@lru_cache(maxsize=1)
def ffprobe_path() -> Path:
    """Resolve the ffprobe binary per the policy above."""
    # (1) Explicit override always wins.
    override = os.environ.get(FFPROBE_ENV_VAR)
    if override:
        override_path = Path(override).absolute()
        if not override_path.is_file():
            raise FfprobeNotFoundError(f"{FFPROBE_ENV_VAR}={override} does not exist")
        return override_path
    # (2) When the user pinned their own ffmpeg, the pinned-cache ffprobe would
    # be a mismatched instrument: prefer the sibling ffprobe shipped next to
    # their ffmpeg, falling back to PATH with the loud warning.
    if os.environ.get(FFMPEG_ENV_VAR):
        sibling_ffprobe = ffmpeg_path().with_name("ffprobe")
        if sibling_ffprobe.is_file():
            return sibling_ffprobe
        path_binary = _which_with_pinning_warning("ffprobe", FFPROBE_ENV_VAR)
        if path_binary is None:
            raise FfprobeNotFoundError(
                f"{FFMPEG_ENV_VAR} is set but no ffprobe exists next to it "
                f"({sibling_ffprobe}) or on PATH. Set {FFPROBE_ENV_VAR}=/path/to/ffprobe."
            )
        return path_binary
    # (3) Linux: the pinned build (auto-downloaded), never PATH.
    if platform.system() == "Linux":
        return _resolve_pinned_linux_install_dir() / "ffprobe"
    # (4) Non-Linux only: PATH fallback with a loud warning.
    path_binary = _which_with_pinning_warning("ffprobe", FFPROBE_ENV_VAR)
    if path_binary is None:
        raise FfprobeNotFoundError(
            f"No ffprobe found. Set {FFPROBE_ENV_VAR}=/path/to/ffprobe or install ffprobe "
            f"(no pinned build exists for {platform.system()})."
        )
    return path_binary


def _first_version_line(binary: Path) -> str:
    from hflow.ffmpeg._process import MediaToolError, run_media_command

    completed = run_media_command([str(binary), "-version"], timeout_seconds=10)
    lines = completed.stdout.decode(errors="replace").splitlines()
    if completed.returncode or not lines:
        raise MediaToolError("media binary version is unavailable")
    return lines[0].strip()


def _parse_major_version(version_line: str) -> int | None:
    tokens = version_line.split()
    if len(tokens) >= 3 and tokens[1] == "version":
        token = tokens[2].lstrip("n")
        match = re.match(r"^(\d+)", token)
        if match:
            return int(match.group(1))
    return None


def _filter_script_flag_for_major(major: int | None) -> str:
    if major is not None and major < 7:
        return "-filter_script:v"
    return "-/filter:v"


@lru_cache(maxsize=1)
def ffmpeg_version() -> str:
    """First line of ``ffmpeg -version`` for the resolved binary."""
    return _first_version_line(ffmpeg_path())


@lru_cache(maxsize=1)
def _ffmpeg_major_version() -> int | None:
    """Major version number of the resolved ffmpeg binary, or None if unparseable."""
    return _parse_major_version(ffmpeg_version())


@lru_cache(maxsize=1)
def _ffmpeg_filter_script_flag() -> str:
    """Option flag for loading a video filtergraph from a file.

    FFmpeg 7.0 introduced the ``-/opt <file>`` syntax and deprecated ``-filter_script``,
    which was removed in FFmpeg 9.0. Uses ``-/filter:v`` for FFmpeg >= 7.0 and unparseable
    git builds, and ``-filter_script:v`` for earlier versions.
    """
    return _filter_script_flag_for_major(_ffmpeg_major_version())


@lru_cache(maxsize=1)
def ffprobe_version() -> str:
    """First line of ``ffprobe -version`` for the resolved binary."""
    return _first_version_line(ffprobe_path())
