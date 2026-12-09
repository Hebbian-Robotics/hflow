"""Publish one enrichment step's declared artifacts to durable storage keys.

An enrichment returns local paths; the catalog records URIs. Between the two
sits a lifetime rule: a file under the episode's scratch directory is deleted
or replaced by a later sync rewrite, so its key must name its content (#545),
while a file the step already wrote somewhere durable keeps the key it has
always had. This module owns that rule and reports each artifact's outcome.
The episode runner decides when publication happens and what the step's
outcome becomes.
"""

import hashlib
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from hflow.episode import _sanitize_topic
from hflow.storage import StorageRoot


@dataclass(frozen=True)
class ScratchBoundArtifact:
    """Lives under the episode's scratch directory, which a sync rewrite clears."""


@dataclass(frozen=True)
class RunDirectoryArtifact:
    """Already written inside the durable run directory, at ``relative_key``."""

    relative_key: str


@dataclass(frozen=True)
class ExternalArtifact:
    """Written outside both, so it is copied in under a step-and-name key."""


ArtifactLocation = ScratchBoundArtifact | RunDirectoryArtifact | ExternalArtifact


@dataclass(frozen=True)
class ArtifactPublished:
    artifact_name: str
    uri: str


@dataclass(frozen=True)
class ArtifactPublicationFailed:
    """The artifact could not be read or stored; the step's failure, not the run's."""

    artifact_name: str
    artifact_path: Path
    # A short ``ExceptionType: message`` for log lines, and the bounded
    # traceback that the step's recorded error carries.
    exception_summary: str
    error: str


ArtifactPublication = ArtifactPublished | ArtifactPublicationFailed


def classify_artifact_location(
    resolved_artifact_path: Path, *, scratch_dir: Path, run_dir: Path
) -> ArtifactLocation:
    """Where the artifact lives decides how long its key may outlive the file.

    Scratch is checked first because it sits inside the run directory.
    """
    if resolved_artifact_path.is_relative_to(scratch_dir.resolve()):
        return ScratchBoundArtifact()
    if resolved_artifact_path.is_relative_to(run_dir.resolve()):
        return RunDirectoryArtifact(
            relative_key=resolved_artifact_path.relative_to(run_dir.resolve()).as_posix()
        )
    return ExternalArtifact()


def artifact_storage_key(
    *,
    step_name: str,
    step_version: str,
    artifact_name: str,
    artifact_path: Path,
    resolved_artifact_path: Path,
    location: ArtifactLocation,
) -> str:
    """The storage key an artifact is published under.

    Scratch-bound files get a content digest in their key, so a catalog row
    written before a sync rewrite still points at the bytes it measured.
    Durable files keep the established layout.
    """
    named_artifact_directory = (
        f"artifacts/{_sanitize_topic(step_name)}-{step_version}/"
        f"{_sanitize_topic(artifact_name)}-"
        f"{hashlib.sha256(artifact_name.encode()).hexdigest()[:8]}"
    )
    match location:
        case ScratchBoundArtifact():
            with resolved_artifact_path.open("rb") as artifact_stream:
                content_digest = hashlib.file_digest(artifact_stream, "sha256").hexdigest()
            return f"{named_artifact_directory}/{content_digest}/{artifact_path.name}"
        case RunDirectoryArtifact(relative_key=relative_key):
            return relative_key
        case ExternalArtifact():
            return f"{named_artifact_directory}/{artifact_path.name}"
        case _ as unreachable:
            assert_never(unreachable)


def publish_enrichment_artifacts(
    *,
    step_name: str,
    step_version: str,
    artifacts: Mapping[str, Path],
    storage_root: StorageRoot,
    scratch_dir: Path,
    run_dir: Path,
) -> tuple[ArtifactPublication, ...]:
    """Publish every declared artifact, in declaration order, one outcome each.

    A failure stops only its own artifact: the others still publish, so the
    caller can record their URIs next to the error.
    """
    publications: list[ArtifactPublication] = []
    for artifact_name, artifact_path in artifacts.items():
        try:
            resolved_artifact_path = artifact_path.resolve()
            artifact_key = artifact_storage_key(
                step_name=step_name,
                step_version=step_version,
                artifact_name=artifact_name,
                artifact_path=artifact_path,
                resolved_artifact_path=resolved_artifact_path,
                location=classify_artifact_location(
                    resolved_artifact_path, scratch_dir=scratch_dir, run_dir=run_dir
                ),
            )
            publications.append(
                ArtifactPublished(
                    artifact_name=artifact_name,
                    uri=storage_root.publish(resolved_artifact_path, artifact_key),
                )
            )
        except Exception as error:
            # A missing or unreadable file means user code declared a path it
            # never wrote: report it against this artifact and keep going.
            publications.append(
                ArtifactPublicationFailed(
                    artifact_name=artifact_name,
                    artifact_path=artifact_path,
                    exception_summary=f"{type(error).__name__}: {error}",
                    error=(
                        f"artifact {artifact_name!r} at {artifact_path} could not be "
                        f"published:\n{traceback.format_exc(limit=4)}"
                    ),
                )
            )
    return tuple(publications)
