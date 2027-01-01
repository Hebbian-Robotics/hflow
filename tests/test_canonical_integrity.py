"""Recheck canonical integrity before consuming new or changed recordings."""

import asyncio
import os
from pathlib import Path

import pytest
from mcap.writer import Writer
from reuse_test_helpers import corrupt_first_chunk_crc, corrupt_zstd_chunk_payload

import hflow
import hflow.app
from hflow.app import CANONICAL_INTEGRITY_STEP_NAME
from hflow.curation import open_catalog_connection
from hflow.reader import (
    CANONICAL_CRC_MISMATCH_REASON,
    CANONICAL_DECOMPRESSION_FAILED_REASON,
    verify_canonical_integrity,
)
from hflow.stage_execution import process_stage_batch
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

SPEC = SyntheticEpisodeSpec(duration_s=2.0, cameras=())


def test_unindexed_integrity_still_checks_the_data_section_crc(tmp_path: Path) -> None:
    path = tmp_path / "unindexed.mcap"
    with path.open("wb") as stream:
        writer = Writer(stream, use_chunking=False, enable_data_crcs=True)
        writer.start()
        channel = writer.register_channel("/state", "json", 0)
        writer.add_message(channel, 1, b'{"state":1}', 1)
        writer.finish()

    assert verify_canonical_integrity(path) == (True, None)
    path.write_bytes(path.read_bytes().replace(b'{"state":1}', b'{"state":2}'))
    assert verify_canonical_integrity(path) == (False, CANONICAL_CRC_MISMATCH_REASON)


def test_missing_summary_channel_is_a_reader_error_even_with_a_valid_crc(tmp_path: Path) -> None:
    path = tmp_path / "missing-channel.mcap"
    with path.open("wb") as stream:
        writer = Writer(stream, repeat_channels=False)
        writer.start()
        channel = writer.register_channel("/state", "json", 0)
        writer.add_message(channel, 1, b"1", 1)
        writer.finish()

    with pytest.raises(KeyError) as raised:
        verify_canonical_integrity(path)
    assert raised.value.args == (channel,)


def _app_with_probe_check(
    data_root: Path,
) -> tuple[hflow.App, list[int], list[int]]:
    """An app whose one check and one enrichment count their invocations."""
    app = hflow.App("integrity", data_root=data_root, default_checks=())
    probe_runs: list[int] = []
    caption_runs: list[int] = []

    @app.check(version="1")
    async def probe(ep: hflow.Episode) -> hflow.CheckResult:
        probe_runs.append(1)
        return hflow.CheckResult(measurements={"probe": 1})

    @app.enrich(version="1")
    def caption(ep: hflow.Episode) -> hflow.EnrichmentResult:
        caption_runs.append(1)
        return hflow.EnrichmentResult(labels={"caption": "a robot arm moves"})

    return app, probe_runs, caption_runs


def test_a_decayed_canonical_is_refused_once_with_a_named_reason(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app, probe_runs, caption_runs = _app_with_probe_check(data_root)
    source = synthesize_episode(tmp_path / "episode.mcap", SPEC)

    healthy = asyncio.run(app.process(source, stages="full"))
    assert healthy.refusal_reason is None
    assert [run.status for run in healthy.checks] == [hflow.CheckStatus.MEASURED]
    assert not healthy.has_errors
    assert len(probe_runs) == 1
    assert verify_canonical_integrity(healthy.canonical_path) == (True, None)
    with open_catalog_connection(data_root / "catalog") as connection:
        assert connection.execute(
            "SELECT count(*) FROM check_runs WHERE status = 'error'"
        ).fetchone() == (0,)
    caption_runs_after_healthy = len(caption_runs)

    # A restored modification time must not resurrect the healthy verdict.
    original = healthy.canonical_path.stat()
    corrupt_first_chunk_crc(healthy.canonical_path)
    os.utime(healthy.canonical_path, ns=(original.st_atime_ns, original.st_mtime_ns))

    refused = asyncio.run(app.process(source, stages="metadata_backfill"))
    assert refused.refusal_reason == CANONICAL_CRC_MISMATCH_REASON
    assert refused.checks == []
    assert "REFUSED: canonical-crc-mismatch" in refused.summary()
    assert len(probe_runs) == 1
    assert refused.has_errors

    relabel_refused = asyncio.run(app.process(source, stages="relabel"))
    assert relabel_refused.refusal_reason == CANONICAL_CRC_MISMATCH_REASON
    assert relabel_refused.enrichments == []
    assert len(caption_runs) == caption_runs_after_healthy

    recheck_counts = asyncio.run(process_stage_batch(app, [str(source)], "meta"))
    assert recheck_counts == {"processed": 0, "quarantined": 0, "errors": 1}

    connection = open_catalog_connection(data_root / "catalog")
    try:
        refusal_rows = connection.execute(
            "SELECT check_name, status, error FROM check_runs WHERE error = ?",
            [CANONICAL_CRC_MISMATCH_REASON],
        ).fetchall()
        episode_status = connection.execute("SELECT status FROM episodes").fetchall()
    finally:
        connection.close()
    assert refusal_rows == [(CANONICAL_INTEGRITY_STEP_NAME, "error", CANONICAL_CRC_MISMATCH_REASON)]
    assert episode_status == [("unverified",)]


def test_retries_share_one_integrity_scan_for_unchanged_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strict_reads: list[Path] = []
    real_verify = hflow.app.verify_canonical_integrity

    def counting_verify(path: Path | str) -> tuple[bool, str | None]:
        strict_reads.append(Path(path))
        return real_verify(path)

    monkeypatch.setattr(hflow.app, "verify_canonical_integrity", counting_verify)

    data_root = tmp_path / "data"
    app, _probe_runs, _caption_runs = _app_with_probe_check(data_root)
    source = synthesize_episode(tmp_path / "episode.mcap", SPEC)

    synced = asyncio.run(app.process(source, stages={hflow.Stage.SYNC}, record=False))
    corrupt_first_chunk_crc(synced.canonical_path)

    first = asyncio.run(app.process(source, stages="metadata_backfill"))
    second = asyncio.run(app.process(source, stages="metadata_backfill"))

    assert strict_reads == [synced.canonical_path]
    assert first.refusal_reason == second.refusal_reason == CANONICAL_CRC_MISMATCH_REASON

    connection = open_catalog_connection(data_root / "catalog")
    try:
        refusal_row_count = connection.execute(
            "SELECT count(*) FROM check_runs WHERE error = ?", [CANONICAL_CRC_MISMATCH_REASON]
        ).fetchone()
    finally:
        connection.close()
    assert refusal_row_count is not None
    assert int(refusal_row_count[0]) == 1


def test_stages_without_consumers_do_not_refuse_corrupt_bytes(tmp_path: Path) -> None:
    app = hflow.App("no-steps", data_root=tmp_path / "data", default_checks=())
    source = synthesize_episode(tmp_path / "episode.mcap", SPEC)
    synced = asyncio.run(app.process(source, stages={hflow.Stage.SYNC}, record=False))
    corrupt_first_chunk_crc(synced.canonical_path)

    for stage in ("relabel", "metadata_backfill"):
        report = asyncio.run(app.process(source, stages=stage, record=False))
        assert report.refusal_reason is None
        assert not report.has_errors


def test_undecompressable_canonical_is_refused_before_user_steps(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app, probe_runs, caption_runs = _app_with_probe_check(data_root)
    source_uri = "episodes-in/episode.mcap"
    source = synthesize_episode(data_root / source_uri, SPEC)
    synced = asyncio.run(app.process(source, stages={hflow.Stage.SYNC}, record=False))
    assert verify_canonical_integrity(synced.canonical_path) == (True, None)
    corrupt_zstd_chunk_payload(synced.canonical_path)

    reason = CANONICAL_DECOMPRESSION_FAILED_REASON
    assert reason == "canonical-decompression-failed"
    assert verify_canonical_integrity(synced.canonical_path) == (False, reason)
    refused = asyncio.run(app.process(source, stages="metadata_backfill"))
    assert refused.refusal_reason == reason
    assert refused.has_errors
    assert refused.checks == []
    assert f"REFUSED: {reason}" in refused.summary()

    relabel_refused = asyncio.run(app.process(source, stages="relabel"))
    assert relabel_refused.refusal_reason == reason
    assert relabel_refused.enrichments == []
    assert asyncio.run(process_stage_batch(app, [source_uri], "meta")) == {
        "processed": 0,
        "quarantined": 0,
        "errors": 1,
    }
    assert probe_runs == []
    assert caption_runs == []

    connection = open_catalog_connection(data_root / "catalog")
    try:
        rows = connection.execute(
            "SELECT check_name, status, critical, error FROM check_runs"
        ).fetchall()
        episode_status = connection.execute("SELECT status FROM episodes").fetchall()
        failures = connection.execute("SELECT failure_kind FROM ingest_failures").fetchall()
    finally:
        connection.close()
    assert rows == [(CANONICAL_INTEGRITY_STEP_NAME, "error", True, reason)]
    assert episode_status == [("unverified",)]
    assert failures == []


def test_missing_canonical_remains_an_infrastructure_failure(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app, probe_runs, _caption_runs = _app_with_probe_check(data_root)
    source_uri = "episodes-in/episode.mcap"
    source = synthesize_episode(data_root / source_uri, SPEC)
    synced = asyncio.run(app.process(source, stages={hflow.Stage.SYNC}, record=False))
    synced.canonical_path.unlink()

    with pytest.raises(FileNotFoundError):
        verify_canonical_integrity(synced.canonical_path)
    with pytest.raises(FileNotFoundError, match="no canonical episode exists"):
        asyncio.run(app.process(source, stages="metadata_backfill"))
    assert asyncio.run(process_stage_batch(app, [source_uri], "meta")) == {
        "processed": 0,
        "quarantined": 0,
        "errors": 1,
    }
    assert probe_runs == []

    connection = open_catalog_connection(data_root / "catalog")
    try:
        failures = connection.execute(
            "SELECT source_uri, stage, failure_kind, error_type FROM ingest_failures"
        ).fetchall()
        refusal_rows = connection.execute("SELECT error FROM check_runs").fetchall()
    finally:
        connection.close()
    assert failures == [(source_uri, "meta", "infrastructure", "FileNotFoundError")]
    assert refusal_rows == []
