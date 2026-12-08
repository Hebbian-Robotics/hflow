"""Enrichment artifact publication: where a declared file lands, and what one
unpublishable file does to its siblings."""

import asyncio
import hashlib
from pathlib import Path

import pytest

import hflow
from hflow._artifact_publication import (
    ArtifactPublicationFailed,
    ArtifactPublished,
    publish_enrichment_artifacts,
)
from hflow.episode import _sanitize_topic
from hflow.storage import LocalStorageRoot
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode


def _run_directory_layout(tmp_path: Path) -> tuple[LocalStorageRoot, Path, Path]:
    storage_root = LocalStorageRoot(tmp_path / "episodes" / "run")
    run_dir = storage_root.workspace
    scratch_dir = run_dir / "scratch" / "content-id"
    scratch_dir.mkdir(parents=True)
    return storage_root, run_dir, scratch_dir


def _published_uris(
    publications: tuple[ArtifactPublished | ArtifactPublicationFailed, ...],
) -> dict[str, str]:
    return {
        publication.artifact_name: publication.uri
        for publication in publications
        if isinstance(publication, ArtifactPublished)
    }


def test_each_artifact_location_publishes_under_its_lifetime_key(tmp_path: Path) -> None:
    storage_root, run_dir, scratch_dir = _run_directory_layout(tmp_path)
    scratch_file = scratch_dir / "clip.mp4"
    scratch_file.write_bytes(b"scratch bytes")
    run_directory_file = run_dir / "media" / "sheet.jpg"
    run_directory_file.parent.mkdir()
    run_directory_file.write_bytes(b"run directory bytes")
    external_file = tmp_path / "elsewhere" / "report.json"
    external_file.parent.mkdir()
    external_file.write_bytes(b"external bytes")

    publications = publish_enrichment_artifacts(
        step_name="my step",
        step_version="3",
        artifacts={"/cam/clip": scratch_file, "sheet": run_directory_file, "report": external_file},
        storage_root=storage_root,
        scratch_dir=scratch_dir,
        run_dir=run_dir,
    )

    uris = _published_uris(publications)
    assert [publication.artifact_name for publication in publications] == [
        "/cam/clip",
        "sheet",
        "report",
    ]
    step_directory = run_dir / "artifacts" / f"{_sanitize_topic('my step')}-3"
    clip_directory = (
        f"{_sanitize_topic('/cam/clip')}-{hashlib.sha256(b'/cam/clip').hexdigest()[:8]}"
    )
    report_directory = f"{_sanitize_topic('report')}-{hashlib.sha256(b'report').hexdigest()[:8]}"
    # Scratch is cleared by a sync rewrite, so its key names the content.
    assert Path(uris["/cam/clip"]) == (
        step_directory / clip_directory / hashlib.sha256(b"scratch bytes").hexdigest() / "clip.mp4"
    )
    # Durable files keep their established keys.
    assert Path(uris["sheet"]) == run_directory_file
    assert Path(uris["report"]) == step_directory / report_directory / "report.json"
    assert Path(uris["/cam/clip"]).read_bytes() == b"scratch bytes"
    assert Path(uris["sheet"]).read_bytes() == b"run directory bytes"
    assert Path(uris["report"]).read_bytes() == b"external bytes"


def test_an_unpublishable_artifact_keeps_its_siblings_published(tmp_path: Path) -> None:
    storage_root, run_dir, scratch_dir = _run_directory_layout(tmp_path)
    before = scratch_dir / "before.txt"
    before.write_bytes(b"before")
    after = tmp_path / "after.txt"
    after.write_bytes(b"after")
    missing_scratch_file = scratch_dir / "never-written.png"
    missing_external_file = tmp_path / "also-missing.txt"

    publications = publish_enrichment_artifacts(
        step_name="partial",
        step_version="1",
        artifacts={
            "before": before,
            "ghost": missing_scratch_file,
            "another ghost": missing_external_file,
            "after": after,
        },
        storage_root=storage_root,
        scratch_dir=scratch_dir,
        run_dir=run_dir,
    )

    assert {
        name: Path(uri).read_bytes() for name, uri in _published_uris(publications).items()
    } == {
        "before": b"before",
        "after": b"after",
    }
    assert [publication.artifact_name for publication in publications] == [
        "before",
        "ghost",
        "another ghost",
        "after",
    ]
    failure, second_failure = [
        publication
        for publication in publications
        if isinstance(publication, ArtifactPublicationFailed)
    ]
    assert failure.artifact_name == "ghost"
    assert failure.artifact_path == missing_scratch_file
    assert failure.exception_summary.startswith("FileNotFoundError:")
    assert failure.error.startswith(f"artifact 'ghost' at {missing_scratch_file} could not be ")
    assert "Traceback" in failure.error
    assert second_failure.artifact_path == missing_external_file
    assert second_failure.exception_summary.startswith("FileNotFoundError:")


@pytest.mark.parametrize("location", ["scratch", "run", "external"])
def test_symlink_uses_resolved_location_but_declared_filename(
    tmp_path: Path, location: str
) -> None:
    storage_root, run_dir, scratch_dir = _run_directory_layout(tmp_path)
    parent = {"scratch": scratch_dir, "run": run_dir, "external": tmp_path}[location]
    target = parent / "target.txt"
    target.write_bytes(b"target bytes")
    declared = tmp_path / "alias.txt"
    declared.symlink_to(target)
    (publication,) = publish_enrichment_artifacts(
        step_name="linked",
        step_version="1",
        artifacts={"linked": declared},
        storage_root=storage_root,
        scratch_dir=scratch_dir,
        run_dir=run_dir,
    )
    assert isinstance(publication, ArtifactPublished)
    named_directory = (
        run_dir
        / "artifacts"
        / f"{_sanitize_topic('linked')}-1"
        / f"{_sanitize_topic('linked')}-{hashlib.sha256(b'linked').hexdigest()[:8]}"
    )
    expected = {
        "scratch": named_directory / hashlib.sha256(b"target bytes").hexdigest() / "alias.txt",
        "run": target,
        "external": named_directory / "alias.txt",
    }[location]
    assert Path(publication.uri) == expected
    assert expected.read_bytes() == b"target bytes"


def test_scratch_read_failure_keeps_resolved_exception_and_declared_artifact(
    tmp_path: Path,
) -> None:
    storage_root, run_dir, scratch_dir = _run_directory_layout(tmp_path)
    target = scratch_dir / "missing-target.txt"
    declared = tmp_path / "declared-alias.txt"
    declared.symlink_to(target)
    (failure,) = publish_enrichment_artifacts(
        step_name="linked",
        step_version="1",
        artifacts={"linked": declared},
        storage_root=storage_root,
        scratch_dir=scratch_dir,
        run_dir=run_dir,
    )
    assert isinstance(failure, ArtifactPublicationFailed)
    assert failure.artifact_path == declared
    assert failure.error.startswith(f"artifact 'linked' at {declared} could not be published:\n")
    assert failure.exception_summary == (
        f"FileNotFoundError: [Errno 2] No such file or directory: '{target}'"
    )


@pytest.mark.parametrize("record", [True, False])
def test_storage_failures_preserve_canonical_and_completed_step_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: bool
) -> None:
    episode_file = synthesize_episode(
        tmp_path / "e.mcap", SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0)
    )
    app = hflow.App("publication-boundary", data_root=tmp_path / "data", default_checks=())
    canonical_bytes: list[bytes] = []
    completed_steps: list[str] = []
    publish = LocalStorageRoot.publish

    def publish_with_failures(root: LocalStorageRoot, source: Path, key: str) -> str:
        if key.endswith(".canonical.mcap"):
            canonical_bytes.append(source.read_bytes())
        if key.startswith("artifacts/"):
            assert completed_steps == ["partial", "sibling"]
            if source.name.startswith("denied"):
                raise PermissionError(f"synthetic storage refusal: {source.name}")
        return publish(root, source, key)

    monkeypatch.setattr(LocalStorageRoot, "publish", publish_with_failures)

    @app.enrich(version="1")
    def partial(ep: hflow.Episode) -> hflow.EnrichmentResult:
        artifacts = {}
        for name in ("before", "denied", "denied-again", "after"):
            path = ep.workdir / name
            path.write_text(name)
            artifacts[name] = path
        completed_steps.append("partial")
        return hflow.EnrichmentResult(labels={"partial_label": "retained"}, artifacts=artifacts)

    @app.enrich(version="1")
    def sibling(ep: hflow.Episode) -> hflow.EnrichmentResult:
        completed_steps.append("sibling")
        return hflow.EnrichmentResult(labels={"sibling_label": "retained"})

    report = asyncio.run(app.process(episode_file, record=record, verbose=False))
    partial_run, sibling_run = report.enrichments
    assert canonical_bytes == [report.canonical_path.read_bytes()]
    assert partial_run.status is hflow.CheckStatus.ERROR
    assert sibling_run.status is hflow.CheckStatus.MEASURED
    assert list(partial_run.artifact_uris) == ["before", "after"]
    assert {name: Path(uri).read_text() for name, uri in partial_run.artifact_uris.items()} == {
        "before": "before",
        "after": "after",
    }
    error = partial_run.error
    assert error is not None
    assert error.index("artifact 'denied'") < error.index("artifact 'denied-again'")
    assert error.count("Traceback") == 2
    assert "PermissionError: synthetic storage refusal: denied\n" in error
    assert "PermissionError: synthetic storage refusal: denied-again\n" in error
    assert report.has_errors
    assert not report.quarantined
    if record:
        assert report.catalog_entry is not None
        assert report.catalog_entry.written
        connection = hflow.open_catalog_connection(app.workspace.catalog_root)
        try:
            measurements = dict(
                connection.execute("SELECT key, value_text FROM measurements").fetchall()
            )
            statuses = connection.execute(
                "SELECT check_name, status, error FROM check_runs ORDER BY check_name"
            ).fetchall()
        finally:
            connection.close()
        assert measurements == {
            "partial_label": "retained",
            "sibling_label": "retained",
            **{f"artifact/{name}": uri for name, uri in partial_run.artifact_uris.items()},
        }
        assert statuses == [
            ("partial", hflow.CheckStatus.ERROR.value, error),
            ("sibling", hflow.CheckStatus.MEASURED.value, None),
        ]
    else:
        assert report.catalog_entry is None


def test_cataloged_scratch_artifact_stays_readable_after_a_sync_rewrite(tmp_path: Path) -> None:
    episode_file = synthesize_episode(
        tmp_path / "e.mcap", SyntheticEpisodeSpec(cameras=(), black_segment=None, duration_s=2.0)
    )
    data_root = tmp_path / "data"
    app = hflow.App("scratch-artifact-lifetime", data_root=data_root, default_checks=())
    summaries = iter([b"first measurement", b"second measurement"])

    @app.enrich(version="1")
    def scratch_summary(ep: hflow.Episode) -> hflow.EnrichmentResult:
        summary_path = ep.workdir / "summary.txt"
        summary_path.write_bytes(next(summaries))
        return hflow.EnrichmentResult(artifacts={"summary": summary_path})

    first = asyncio.run(app.process(episode_file, record=True, verbose=False))
    (first_run,) = first.enrichments
    first_uri = first_run.artifact_uris["summary"]
    assert "scratch" not in Path(first_uri).relative_to(first.canonical_path.parent).parts

    (first.canonical_path.parent / ".sync-complete.json").unlink()
    rewritten = asyncio.run(app.process(episode_file, record=True, verbose=False))
    assert not rewritten.sync_reused
    (rewritten_run,) = rewritten.enrichments
    rewritten_uri = rewritten_run.artifact_uris["summary"]

    assert rewritten_uri != first_uri
    assert Path(rewritten_uri).read_bytes() == b"second measurement"
    connection = hflow.open_catalog_connection(app.workspace.catalog_root)
    try:
        cataloged_uris = [
            row[0]
            for row in connection.execute(
                "SELECT value_text FROM measurements WHERE key = 'artifact/summary' "
                "ORDER BY recorded_at"
            ).fetchall()
        ]
    finally:
        connection.close()
    assert cataloged_uris == [first_uri, rewritten_uri]
    assert Path(first_uri).read_bytes() == b"first measurement"
