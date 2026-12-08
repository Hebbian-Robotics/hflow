"""Run profiles: the ingest stage graph's toggleable stages driven through App.process."""

import asyncio
import re
from pathlib import Path

import duckdb
import pytest

import hflow
from hflow.catalog import QuarantineHistory
from hflow.curation import open_catalog_connection
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

FAST_SPEC = SyntheticEpisodeSpec(duration_s=2.0, cameras=())
CAMERA_SPEC = SyntheticEpisodeSpec(duration_s=2.0, cameras=("wrist_cam",))


@pytest.fixture()
def source_episode(tmp_path: Path) -> Path:
    return synthesize_episode(tmp_path / "episode.mcap", FAST_SPEC)


def _app_with_check_and_enrichment(data_root: Path) -> hflow.App:
    app = hflow.App("profiles", data_root=data_root, default_checks=())

    @app.check(version="1")
    async def joints(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"joint_count": 7})

    @app.enrich(version="1")
    def caption(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"caption": "a robot arm moves"})

    return app


def _count(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    row = connection.execute(sql).fetchone()
    assert row is not None
    return int(row[0])


def test_full_then_relabel_appends_labels_without_rewriting_canonical(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    app = _app_with_check_and_enrichment(data_root)

    full_report = asyncio.run(app.process(source_episode, stages="full"))
    assert full_report.stages_run == frozenset(hflow.Stage)
    canonical_mtime_ns = full_report.canonical_path.stat().st_mtime_ns

    connection = open_catalog_connection(data_root / "catalog")
    try:
        measurements_after_full = _count(connection, "SELECT count(*) FROM measurements")
        check_rows_after_full = _count(
            connection, "SELECT count(*) FROM check_runs WHERE check_name = 'joints'"
        )
    finally:
        connection.close()

    relabel_report = asyncio.run(app.process(source_episode, stages="relabel"))
    assert relabel_report.stages_run == frozenset({hflow.Stage.LABELS})
    # The canonical file is untouched: relabel never re-runs the transform.
    assert full_report.canonical_path.stat().st_mtime_ns == canonical_mtime_ns
    # Stamps come back from the file's own provenance record.
    assert relabel_report.stamps == full_report.stamps
    assert not relabel_report.checks
    assert [run.enrichment.name for run in relabel_report.enrichments] == ["caption"]
    assert relabel_report.enrichments[0].status == hflow.CheckStatus.MEASURED

    connection = open_catalog_connection(data_root / "catalog")
    try:
        # New enrichment measurement rows landed; check rows did not grow.
        assert _count(connection, "SELECT count(*) FROM measurements") > measurements_after_full
        assert (
            _count(connection, "SELECT count(*) FROM check_runs WHERE check_name = 'joints'")
            == check_rows_after_full
        )
    finally:
        connection.close()


def test_metadata_backfill_runs_checks_only(source_episode: Path, tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app = _app_with_check_and_enrichment(data_root)
    asyncio.run(app.process(source_episode, stages="full"))

    backfill_report = asyncio.run(app.process(source_episode, stages="metadata_backfill"))
    assert backfill_report.stages_run == frozenset({hflow.Stage.META})
    assert [run.check.name for run in backfill_report.checks] == ["joints"]
    assert not backfill_report.enrichments
    assert backfill_report.catalog_entry is not None

    connection = open_catalog_connection(data_root / "catalog")
    try:
        backfill_row_names = connection.execute(
            "SELECT DISTINCT check_name FROM check_runs WHERE run_fingerprint = ?",
            [backfill_report.catalog_entry.run_fingerprint],
        ).fetchall()
    finally:
        connection.close()
    assert backfill_row_names == [("joints",)]


def test_step_selection_records_only_the_named_step(source_episode: Path, tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app = hflow.App("selected-steps", data_root=data_root, default_checks=())

    @app.check(version="1")
    async def selected_check(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"selected": 1.0})

    @app.check(version="1")
    async def unselected_check(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"unselected": 1.0})

    @app.enrich(version="1")
    def unselected_enrichment(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"caption": "not requested"})

    report = asyncio.run(
        app.process(
            source_episode,
            stages={hflow.Stage.SYNC, hflow.Stage.META, hflow.Stage.LABELS},
            step_names={"selected_check"},
        )
    )

    assert [run.check.name for run in report.checks] == ["selected_check"]
    assert not report.enrichments
    assert report.catalog_entry is not None
    connection = open_catalog_connection(data_root / "catalog")
    try:
        recorded_step_names = connection.execute(
            "SELECT check_name FROM check_runs WHERE run_fingerprint = ?",
            [report.catalog_entry.run_fingerprint],
        ).fetchall()
    finally:
        connection.close()
    assert recorded_step_names == [("selected_check",)]


def test_step_selection_runs_only_the_named_enrichment(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    app = hflow.App("selected-enrichment", data_root=data_root, default_checks=())

    @app.enrich(version="1")
    def selected_caption(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"caption": "selected"})

    @app.enrich(version="1")
    def unselected_embedding(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"embedding": "not requested"})

    report = asyncio.run(
        app.process(
            source_episode,
            stages={hflow.Stage.SYNC, hflow.Stage.LABELS},
            step_names={"selected_caption"},
        )
    )

    assert [run.enrichment.name for run in report.enrichments] == ["selected_caption"]
    assert report.enrichments[0].result is not None
    assert report.enrichments[0].result.labels == {"caption": "selected"}
    assert report.catalog_entry is not None
    connection = open_catalog_connection(data_root / "catalog")
    try:
        recorded_step_names = connection.execute(
            "SELECT check_name FROM check_runs WHERE run_fingerprint = ?",
            [report.catalog_entry.run_fingerprint],
        ).fetchall()
    finally:
        connection.close()
    assert recorded_step_names == [("selected_caption",)]


def test_step_selection_validates_names_and_enabled_stages_before_episode_io(
    tmp_path: Path,
) -> None:
    missing_episode = tmp_path / "missing.mcap"
    app = _app_with_check_and_enrichment(tmp_path / "data")

    with pytest.raises(ValueError, match=r"unknown step names.*not_registered"):
        asyncio.run(app.process(missing_episode, step_names={"not_registered"}))

    with pytest.raises(ValueError, match=r"caption \(labels\).+enabled stages: \['meta'\]"):
        asyncio.run(
            app.process(
                missing_episode,
                stages={hflow.Stage.META},
                step_names={"caption"},
            )
        )


def test_partial_metadata_run_preserves_unselected_quarantine_and_rechecked_gate_replaces_it(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    original_application = hflow.App("selected-quarantine", data_root=data_root, default_checks=())

    @original_application.check(version="1", name="safety_gate", critical=True)
    async def rejecting_safety_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    @original_application.check(version="1")
    async def refreshed_evidence(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"refreshed": 1.0})

    assert asyncio.run(original_application.process(source_episode)).quarantined

    partial_report = asyncio.run(
        original_application.process(
            source_episode,
            stages={hflow.Stage.META},
            step_names={"refreshed_evidence"},
        )
    )
    assert partial_report.quarantined
    assert partial_report.quarantine_tags == ["quarantined:safety_gate"]

    revised_application = hflow.App("selected-quarantine", data_root=data_root, default_checks=())

    @revised_application.check(version="2", name="safety_gate", critical=True)
    async def accepting_safety_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=True)

    revised_report = asyncio.run(
        revised_application.process(
            source_episode,
            stages={hflow.Stage.META},
            step_names={"safety_gate"},
        )
    )
    assert not revised_report.quarantined
    assert revised_report.quarantine_tags == []


def test_relabel_without_canonical_errors_helpfully(source_episode: Path, tmp_path: Path) -> None:
    app = _app_with_check_and_enrichment(tmp_path / "data")
    with pytest.raises(FileNotFoundError, match="run the full or sync profile first"):
        asyncio.run(app.process(source_episode, stages="relabel"))


def test_quarantine_is_honored_across_invocations_via_the_catalog(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    app = hflow.App("profiles-quarantine", data_root=data_root, default_checks=())
    enrichment_ran = False

    @app.check(version="1", critical=True)
    async def dead_camera(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    @app.enrich(version="1")
    def expensive_labeling(ep: hflow.Episode) -> hflow.EnrichmentResult:
        nonlocal enrichment_ran
        enrichment_ran = True
        return hflow.EnrichmentResult()

    full_report = asyncio.run(app.process(source_episode, stages="full"))
    assert full_report.quarantined

    relabel_report = asyncio.run(app.process(source_episode, stages="relabel"))
    assert not enrichment_ran
    assert relabel_report.enrichments[0].status == hflow.CheckStatus.SKIPPED
    not_run = relabel_report.enrichments[0].not_run
    assert isinstance(not_run, hflow.SkippedByQuarantine)
    assert "quarantined:dead_camera" in not_run.reason


def test_no_catalog_means_no_known_quarantine(source_episode: Path, tmp_path: Path) -> None:
    app = _app_with_check_and_enrichment(tmp_path / "data")
    # sync writes the canonical without recording anything to consult ...
    asyncio.run(app.process(source_episode, stages={hflow.Stage.SYNC}, record=False))
    # ... so a relabel run proceeds: no catalog = no known quarantine.
    relabel_report = asyncio.run(app.process(source_episode, stages="relabel", record=False))
    assert relabel_report.enrichments[0].status == hflow.CheckStatus.MEASURED


def test_media_stage_records_a_contact_sheet_artifact(tmp_path: Path) -> None:
    source_episode = synthesize_episode(tmp_path / "camera_episode.mcap", CAMERA_SPEC)
    data_root = tmp_path / "data"
    app = hflow.App("profiles-media", data_root=data_root, default_checks=())

    report = asyncio.run(app.process(source_episode, stages={hflow.Stage.SYNC, hflow.Stage.MEDIA}))
    media_runs = [run for run in report.enrichments if run.enrichment.name == "media/contact_sheet"]
    assert len(media_runs) == 1
    assert media_runs[0].status == hflow.CheckStatus.MEASURED
    assert media_runs[0].result is not None
    sheet_path = media_runs[0].result.artifacts["/wrist_cam/compressed"]
    assert sheet_path.is_file()
    assert sheet_path.parent.name == "media"
    assert re.fullmatch(r"wrist_cam_compressed-[0-9a-f]{12}\.jpg", sheet_path.name), (
        f"sheet name must be the readable stem plus its topic digest (#535): {sheet_path.name}"
    )

    connection = open_catalog_connection(data_root / "catalog")
    try:
        artifact_row = connection.execute(
            "SELECT value_text FROM measurements "
            "WHERE check_name = 'media/contact_sheet' AND key = 'artifact//wrist_cam/compressed'"
        ).fetchone()
    finally:
        connection.close()
    assert artifact_row is not None
    assert re.search(r"wrist_cam_compressed-[0-9a-f]{12}\.jpg$", str(artifact_row[0]))


def test_media_step_selection_distinguishes_unselected_from_requested(tmp_path: Path) -> None:
    source_episode = synthesize_episode(tmp_path / "camera_episode.mcap", CAMERA_SPEC)
    data_root = tmp_path / "data"
    app = hflow.App("selected-media", data_root=data_root, default_checks=())

    unselected_report = asyncio.run(
        app.process(
            source_episode,
            stages={hflow.Stage.SYNC, hflow.Stage.MEDIA},
            step_names=set(),
        )
    )
    assert not unselected_report.enrichments

    selected_report = asyncio.run(
        app.process(
            source_episode,
            stages={hflow.Stage.MEDIA},
            step_names={"media/contact_sheet"},
        )
    )
    assert [run.enrichment.name for run in selected_report.enrichments] == ["media/contact_sheet"]
    assert selected_report.enrichments[0].status == hflow.CheckStatus.MEASURED


def test_media_stage_is_silently_absent_without_cameras(
    source_episode: Path, tmp_path: Path
) -> None:
    app = hflow.App("profiles-no-media", data_root=tmp_path / "data")
    report = asyncio.run(
        app.process(source_episode, stages={hflow.Stage.SYNC, hflow.Stage.MEDIA}, record=False)
    )
    assert not report.enrichments  # no cameras: no media row claims otherwise


def test_stages_accepts_profile_string_and_explicit_set(
    source_episode: Path, tmp_path: Path
) -> None:
    app = _app_with_check_and_enrichment(tmp_path / "data")
    asyncio.run(app.process(source_episode, stages={hflow.Stage.SYNC}, record=False))

    from_profile = asyncio.run(
        app.process(source_episode, stages="metadata_backfill", record=False)
    )
    from_set = asyncio.run(app.process(source_episode, stages={hflow.Stage.META}, record=False))
    from_list = asyncio.run(app.process(source_episode, stages=[hflow.Stage.META], record=False))
    assert (
        from_profile.stages_run
        == from_set.stages_run
        == from_list.stages_run
        == frozenset({hflow.Stage.META})
    )
    assert "stages: metadata_backfill (meta)" in from_profile.summary()


def test_unknown_profile_errors_with_valid_names(source_episode: Path, tmp_path: Path) -> None:
    app = _app_with_check_and_enrichment(tmp_path / "data")
    with pytest.raises(ValueError, match="metadata_backfill"):
        asyncio.run(app.process(source_episode, stages="everything"))


def test_full_meta_run_preserves_quarantine_when_critical_check_crashes(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    failing_app = hflow.App("crashed-gate", data_root=data_root, default_checks=())

    @failing_app.check(version="1", name="safety_gate", critical=True)
    async def rejecting_safety_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    @failing_app.enrich(version="1")
    def downstream_label(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"status": "ok"})

    initial_report = asyncio.run(failing_app.process(source_episode))
    assert initial_report.quarantined
    assert initial_report.quarantine_tags == ["quarantined:safety_gate"]
    assert initial_report.catalog_entry is not None
    episode_id = initial_report.catalog_entry.episode_id

    with QuarantineHistory(failing_app.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) == ["quarantined:safety_gate"]

    # Re-running full meta where the critical check crashes with an infrastructure error
    crashing_app = hflow.App("crashed-gate", data_root=data_root, default_checks=())

    @crashing_app.check(version="2", name="safety_gate", critical=True)
    async def crashing_safety_gate(ep: hflow.Episode) -> hflow.CheckResult:
        raise RuntimeError("infrastructure connection failed")

    @crashing_app.enrich(version="1")
    def downstream_label_v2(ep: hflow.Episode) -> hflow.EnrichmentResult:
        return hflow.EnrichmentResult(labels={"status": "ok"})

    crashed_report = asyncio.run(crashing_app.process(source_episode, stages="full"))
    assert crashed_report.checks[0].result is None
    assert crashed_report.checks[0].status == hflow.CheckStatus.ERROR
    # The check crashing is infrastructure, not data: prior quarantine is preserved
    assert crashed_report.quarantined
    assert crashed_report.quarantine_tags == ["quarantined:safety_gate"]
    assert crashed_report.enrichments[0].status == hflow.CheckStatus.SKIPPED
    assert isinstance(crashed_report.enrichments[0].not_run, hflow.SkippedByQuarantine)

    with QuarantineHistory(crashing_app.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) == ["quarantined:safety_gate"]

    # Re-running full meta where the check actually produces a passing verdict clears it
    passing_app = hflow.App("crashed-gate", data_root=data_root, default_checks=())

    @passing_app.check(version="3", name="safety_gate", critical=True)
    async def passing_safety_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=True)

    passing_report = asyncio.run(passing_app.process(source_episode, stages={hflow.Stage.META}))
    assert not passing_report.quarantined
    assert passing_report.quarantine_tags == []

    with QuarantineHistory(passing_app.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) is None


def test_full_meta_run_drops_quarantine_for_unregistered_checks(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    app_with_gate = hflow.App("drop-gate", data_root=data_root, default_checks=())

    @app_with_gate.check(version="1", name="retired_gate", critical=True)
    async def retired_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    initial_report = asyncio.run(app_with_gate.process(source_episode))
    assert initial_report.quarantined
    assert initial_report.quarantine_tags == ["quarantined:retired_gate"]
    assert initial_report.catalog_entry is not None
    episode_id = initial_report.catalog_entry.episode_id

    # New pipeline version drops `retired_gate` and registers `current_check`
    app_without_gate = hflow.App("drop-gate", data_root=data_root, default_checks=())

    @app_without_gate.check(version="1", name="current_check")
    async def current_check(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(measurements={"x": 1.0})

    full_report = asyncio.run(app_without_gate.process(source_episode, stages={hflow.Stage.META}))
    # Stale quarantine from the check no longer registered is dropped on full meta run
    assert not full_report.quarantined
    assert full_report.quarantine_tags == []

    with QuarantineHistory(app_without_gate.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) is None


def test_full_meta_run_drops_quarantine_when_check_becomes_non_critical_and_crashes(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"
    critical_app = hflow.App("un-critical-gate", data_root=data_root, default_checks=())

    @critical_app.check(version="1", name="safety_gate", critical=True)
    async def rejecting_gate(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    initial_report = asyncio.run(critical_app.process(source_episode))
    assert initial_report.quarantined
    assert initial_report.quarantine_tags == ["quarantined:safety_gate"]
    assert initial_report.catalog_entry is not None
    episode_id = initial_report.catalog_entry.episode_id

    # The pipeline changes the check to non-critical (critical=False), and it crashes
    non_critical_app = hflow.App("un-critical-gate", data_root=data_root, default_checks=())

    @non_critical_app.check(version="2", name="safety_gate", critical=False)
    async def crashing_gate(ep: hflow.Episode) -> hflow.CheckResult:
        raise RuntimeError("infrastructure connection failed")

    full_report = asyncio.run(non_critical_app.process(source_episode, stages={hflow.Stage.META}))
    assert full_report.checks[0].status == hflow.CheckStatus.ERROR
    # Because safety_gate is no longer critical, the crash does not retain the quarantine tag
    assert not full_report.quarantined
    assert full_report.quarantine_tags == []

    with QuarantineHistory(non_critical_app.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) is None


def test_full_meta_run_drops_quarantine_when_check_is_superseded(
    source_episode: Path, tmp_path: Path
) -> None:
    data_root = tmp_path / "data"

    initial_app = hflow.App("superseded-gate", data_root=data_root, default_checks=())

    @initial_app.check(version="1", name="timestamp_regularity", critical=True)
    async def bad_timestamps(ep: hflow.Episode) -> hflow.CheckResult:
        return hflow.CheckResult(verdict=False)

    initial_report = asyncio.run(initial_app.process(source_episode))
    assert initial_report.quarantined
    assert initial_report.quarantine_tags == ["quarantined:timestamp_regularity"]
    assert initial_report.catalog_entry is not None
    episode_id = initial_report.catalog_entry.episode_id

    # Pipeline step supersedes default timestamp_regularity check
    revised_app = hflow.App("superseded-gate", data_root=data_root)

    @revised_app.check(version="1")
    async def timestamps(ep: hflow.Episode) -> hflow.CheckResult:
        return await hflow.checks.timestamp_regularity(ep, tolerance_s=0.001)

    full_report = asyncio.run(revised_app.process(source_episode, stages={hflow.Stage.META}))
    by_name = {run.check.name: run for run in full_report.checks}
    assert by_name["timestamp_regularity"].status is hflow.CheckStatus.SUPERSEDED
    # Superseded default did not error; its prior quarantine tag is not retained
    assert not full_report.quarantined
    assert full_report.quarantine_tags == []

    with QuarantineHistory(revised_app.workspace.catalog_root) as history:
        assert history.quarantine_tags(episode_id) is None


def test_reconcile_quarantine_tags_direct_rules() -> None:
    from hflow.app import (
        CheckOutcome,
        CheckRunReport,
        Errored,
        Measured,
        NotRun,
        RegisteredCheck,
        SupersededByPipeline,
        _reconcile_quarantine_tags,
    )
    from hflow.steps import StepVersion

    def _run(name: str, outcome: CheckOutcome, *, critical: bool = True) -> CheckRunReport:
        async def _noop(ep: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult()

        check = RegisteredCheck(
            name=name,
            function=_noop,
            critical=critical,
            requires=frozenset(),
            version=StepVersion("1"),
        )
        return CheckRunReport(check=check, outcome=outcome, duration_s=0.0)

    # No catalog history proceeds with current tags only
    assert _reconcile_quarantine_tags(
        None,
        ["quarantined:new_gate"],
        [],
        partial_meta_run=True,
    ) == ["quarantined:new_gate"]

    # Omitted metadata (no checks run) carries forward all prior tags in order
    assert _reconcile_quarantine_tags(
        ["quarantined:gate_a", "quarantined:gate_b"],
        [],
        [],
        partial_meta_run=True,
    ) == ["quarantined:gate_a", "quarantined:gate_b"]

    # Partial metadata replaces checks with results, retains errored/unselected, deduplicates
    partial_checks = [
        _run("gate_a", Measured(hflow.CheckResult(verdict=True))),
        _run("gate_b", Errored("boom")),
        _run("gate_c", Measured(hflow.CheckResult(verdict=False))),
    ]
    assert _reconcile_quarantine_tags(
        [
            "quarantined:gate_a",
            "quarantined:gate_b",
            "quarantined:gate_unselected",
            "quarantined:gate_c",
        ],
        ["quarantined:gate_c", "quarantined:gate_new"],
        partial_checks,
        partial_meta_run=True,
    ) == [
        "quarantined:gate_b",
        "quarantined:gate_unselected",
        "quarantined:gate_c",
        "quarantined:gate_new",
    ]

    # Full metadata retains only errored critical checks; drops removed, superseded, non-critical
    full_checks = [
        _run("errored_critical", Errored("timeout"), critical=True),
        _run("errored_non_critical", Errored("timeout"), critical=False),
        _run("superseded_gate", NotRun(SupersededByPipeline(("m",))), critical=True),
        _run("new_fail", Measured(hflow.CheckResult(verdict=False)), critical=True),
    ]
    assert _reconcile_quarantine_tags(
        [
            "quarantined:errored_critical",
            "quarantined:errored_non_critical",
            "quarantined:superseded_gate",
            "quarantined:removed_gate",
        ],
        ["quarantined:new_fail", "quarantined:errored_critical"],
        full_checks,
        partial_meta_run=False,
    ) == ["quarantined:errored_critical", "quarantined:new_fail"]
