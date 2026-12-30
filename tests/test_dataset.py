"""`hflow dataset create`: the pipeline's own policy as an immutable artifact."""

import asyncio
import json
import os
from pathlib import Path

import duckdb
import pytest

import hflow
from hflow.cli import main as cli_main
from hflow.dataset import (
    DATASET_MANIFEST_VERSION,
    create_dataset,
    dataset_slug,
    default_dataset_sql,
)
from hflow.stage_execution import run_stages_directly
from hflow.storage import BucketStorageRoot
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode
from hflow.workspace import Workspace

PIPELINE_SOURCE = """
import hflow

app = hflow.App("dataset-demo", default_checks=())


@app.check(version="1")
async def duration(ep: hflow.Episode) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"seconds": 1.0})
"""


def _make_project(
    project_directory: Path, one_second_camera_less_episode: Path, pipeline_source: str
) -> Path:
    """A project with one episode waiting in ``episodes-in`` and ``pipeline_source``."""
    episodes_in = project_directory / "data" / "episodes-in"
    episodes_in.mkdir(parents=True)
    (episodes_in / "episode_0001.mcap").write_bytes(one_second_camera_less_episode.read_bytes())
    (project_directory / "pipeline.py").write_text(pipeline_source)
    (project_directory / "hflow.toml").write_text('data_root = "./data"\n')
    return project_directory


@pytest.fixture
def ingested_project(tmp_path: Path, one_second_camera_less_episode: Path) -> Path:
    """A project whose one episode has been ingested by its own pipeline."""
    return _make_project(tmp_path, one_second_camera_less_episode, PIPELINE_SOURCE)


def _ingest(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HFLOW_DATA_ROOT", raising=False)
    monkeypatch.delenv("HFLOW_AIRFLOW_URL", raising=False)
    monkeypatch.chdir(project)
    assert cli_main(["ingest", "episodes-in/episode_0001.mcap"]) == 0


@pytest.mark.usefixtures("advancing_catalog_clock")
class TestDefaultPolicy:
    def test_a_check_that_errors_on_replay_excludes_its_episode(
        self, tmp_path: Path, one_second_camera_less_episode: Path
    ) -> None:
        data_root = tmp_path / "data"
        episode_uri = "episodes-in/episode_0001.mcap"
        episode_path = data_root / episode_uri
        episode_path.parent.mkdir(parents=True)
        episode_path.write_bytes(one_second_camera_less_episode.read_bytes())
        app = hflow.App("errored-check-dataset", data_root=data_root, default_checks=())
        should_fail = False

        @app.check(version="1")
        async def flaky_check(ep: hflow.Episode) -> hflow.CheckResult:
            if should_fail:
                raise RuntimeError("simulated check failure")
            return hflow.CheckResult(verdict=True)

        asyncio.run(run_stages_directly(app, [episode_uri], hflow.RUN_PROFILES["full"]))
        sql = f"SELECT episode_id FROM ({default_dataset_sql(app)})"
        with hflow.open_catalog_connection(app.workspace.catalog_root) as connection:
            assert len(connection.execute(sql).fetchall()) == 1

        should_fail = True
        with pytest.raises(RuntimeError, match="1 of 1 episodes had processing errors"):
            asyncio.run(run_stages_directly(app, [episode_uri], {hflow.Stage.META}))

        with hflow.open_catalog_connection(app.workspace.catalog_root) as connection:
            # A noncritical error leaves the episode ok; the latest-step rule
            # must withdraw it rather than relying on the critical-check gate.
            assert connection.execute("SELECT status FROM episodes").fetchall() == [("ok",)]
            assert connection.execute(sql).fetchall() == []

    def test_a_step_that_never_ran_excludes_its_episodes(
        self, ingested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A check added after the corpus was ingested leaves a hole; the
        dataset reports zero rows rather than a corpus with a hole in it."""
        _ingest(ingested_project, monkeypatch)
        app = hflow.import_pipeline_application(str(ingested_project / "pipeline.py"))

        @app.check(version="1")
        async def added_later(ep: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult()

        assert create_dataset(app, "with-a-hole").row_count == 0

    def test_evidence_only_checks_are_selected_not_excluded(
        self, ingested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The trap this policy exists to avoid. Evidence-only checks record
        `measured`, never `passed`, so a `status = 'passed'` reading would
        select nothing at all -- and HFlow's whole built-in library is
        evidence-only."""
        _ingest(ingested_project, monkeypatch)
        app = hflow.import_pipeline_application(str(ingested_project / "pipeline.py"))

        sql = default_dataset_sql(app)

        assert "'measured'" in sql
        dataset = create_dataset(app, "evidence-only")
        assert dataset.row_count == 1
        assert dataset.total_episodes == 1

    def test_a_quarantined_episode_is_left_out(
        self, ingested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (ingested_project / "pipeline.py").write_text(
            """
import hflow

app = hflow.App("dataset-demo", default_checks=())


@app.check(
    version="1",
    critical=True,
    gate=hflow.Gate(
        accept_when=(hflow.Threshold("seconds", hflow.Comparison.AT_MOST, 0.5),)
    ),
)
async def duration(ep: hflow.Episode) -> hflow.CheckResult:
    return hflow.CheckResult(measurements={"seconds": 1.0})
"""
        )
        _ingest(ingested_project, monkeypatch)
        app = hflow.import_pipeline_application(str(ingested_project / "pipeline.py"))

        dataset = create_dataset(app, "quarantine-excluded")

        assert dataset.total_episodes == 1
        assert dataset.row_count == 0

    def test_a_default_check_the_pipeline_supersedes_is_not_a_hole(
        self, tmp_path: Path, one_second_camera_less_episode: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The other empty-dataset trap, and the one the docs walk users into.

        Wrapping a built-in under a name of your own is how
        docs/how-to/enable-built-in-checks.md says to configure one, and the
        auto-registered copy then stands down and records `superseded` -- on
        every episode, forever, by design. Read as an unfilled hole it excluded
        every episode, so `hflow dataset create` returned an empty dataset that
        looked like a policy decision.
        """
        data_root = tmp_path / "data"
        _make_project(
            tmp_path,
            one_second_camera_less_episode,
            """
import hflow
from hflow.checks import episode_duration

app = hflow.App("wrapper-demo")


@app.check(version="1")
async def my_duration(ep: hflow.Episode) -> hflow.CheckResult:
    return await episode_duration(ep)
""",
        )
        _ingest(tmp_path, monkeypatch)
        app = hflow.import_pipeline_application(str(tmp_path / "pipeline.py"))

        report = asyncio.run(app.test(data_root / "episodes-in" / "episode_0001.mcap"))
        superseded = report.check("episode_duration")
        assert superseded.status is hflow.CheckStatus.SUPERSEDED

        dataset = create_dataset(app, "with-a-wrapper")
        assert dataset.row_count == 1
        # Nor is it a check that never ran: coverage lists the wrapper instead.
        fraction_by_check = {entry.check_name: entry.fraction for entry in dataset.coverage}
        assert fraction_by_check["my_duration"] == 1.0
        assert "episode_duration" not in fraction_by_check


class TestArtifacts:
    def test_the_manifest_and_its_provenance_land_together(
        self, ingested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ingest(ingested_project, monkeypatch)
        app = hflow.import_pipeline_application(str(ingested_project / "pipeline.py"))

        # Minted here because ingest does not mint one, and the assertion is
        # only worth making against a real id: with none stored the field is
        # None, which is also what dropping it from the payload would look like.
        workspace_id = Workspace(app.storage_root).ensure_identity().workspace_id

        # Passed rather than defaulted, so the assertion below pins that the
        # sidecar records the caller's stamp and not a second now() taken inside
        # _sidecar_payload.
        stamped_at = "2026-01-02T03:04:05+00:00"
        dataset = create_dataset(app, "Clean Corpus!", created_at=stamped_at)

        manifest_file = Path(dataset.manifest_path)
        sidecar_file = Path(dataset.sidecar_path)
        assert manifest_file.parent.name == "manifests"
        assert manifest_file.name.startswith("clean-corpus-")
        assert sidecar_file.is_file()

        # The manifest is what `hflow export snapshot --manifest` consumes.
        episode_ids = duckdb.execute(
            "SELECT episode_id FROM read_parquet(?)", [str(manifest_file)]
        ).fetchall()
        assert len(episode_ids) == 1

        provenance = json.loads(sidecar_file.read_text())
        assert provenance["pipeline"]["pipeline_name"] == "dataset-demo"
        assert provenance["pipeline"]["pipeline_version"] == app.pipeline_version
        assert [check["name"] for check in provenance["pipeline"]["checks"]] == ["duration"]

        # The rest of the payload as one dict, so a key going missing fails here
        # as loudly as a key holding the wrong value. `pipeline` is compared
        # above instead: it is the whole manifest, and pinning it whole would
        # mean restating every check on every pipeline change.
        assert provenance.pop("pipeline")
        assert provenance == {
            # Imported rather than written as a literal, so bumping the schema
            # moves this test and a bump nobody meant fails it.
            "dataset_manifest_version": DATASET_MANIFEST_VERSION,
            "name": "Clean Corpus!",
            "created_at": stamped_at,
            "sql": dataset.sql,
            "row_count": 1,
            "total_episodes": 1,
            # Real numbers, not merely a non-empty list: the auditability claim
            # is that this says how many episodes each check actually ran on,
            # and an empty list reads the same as a full one without them.
            "coverage": [{"check_name": "duration", "episodes_ran": 1, "total_episodes": 1}],
            "workspace_id": workspace_id,
        }

    def test_two_datasets_of_one_name_never_overwrite(
        self, ingested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ingest(ingested_project, monkeypatch)
        app = hflow.import_pipeline_application(str(ingested_project / "pipeline.py"))

        first = create_dataset(app, "clean")
        second = create_dataset(app, "clean")

        assert first.manifest_path != second.manifest_path
        assert Path(first.manifest_path).is_file()
        assert Path(second.manifest_path).is_file()


class TestCli:
    def test_print_sql_writes_nothing_and_shows_the_policy(
        self,
        ingested_project: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _ingest(ingested_project, monkeypatch)
        capsys.readouterr()

        assert cli_main(["dataset", "create", "clean", "--print-sql"]) == 0

        printed = capsys.readouterr().out
        assert "FROM episodes" in printed
        assert not (ingested_project / "data" / "manifests").exists()

    def test_create_writes_the_pair_and_reports(
        self,
        ingested_project: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _ingest(ingested_project, monkeypatch)
        capsys.readouterr()

        assert cli_main(["dataset", "create", "clean"]) == 0

        printed = capsys.readouterr().out
        assert "1 of 1 episodes" in printed
        manifests = sorted((ingested_project / "data" / "manifests").iterdir())
        assert [path.suffix for path in manifests] == [".json", ".parquet"]

    def test_own_sql_keeps_the_artifact_and_the_provenance(
        self,
        ingested_project: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _ingest(ingested_project, monkeypatch)
        capsys.readouterr()

        assert (
            cli_main(["dataset", "create", "mine", "--sql", "SELECT episode_id FROM episodes"]) == 0
        )

        sidecar = next((ingested_project / "data" / "manifests").glob("mine-*.json"))
        assert json.loads(sidecar.read_text())["sql"] == "SELECT episode_id FROM episodes"


def test_slugs_fall_back_rather_than_being_refused() -> None:
    assert dataset_slug("Clean Corpus!") == "clean-corpus"
    assert dataset_slug("!!!") == "dataset"


def test_a_bucket_backed_workspace_can_write_a_manifest(
    bucket_over_tmp: tuple[BucketStorageRoot, Path], one_second_camera_less_episode: Path
) -> None:
    """The hosted case, and the reason this moved out of the server: hosted
    workspaces are bucket data roots, and pinning used to refuse them with a
    501 because it did local path arithmetic."""
    from hflow.dataset import write_dataset_manifest

    storage_root, remote_dir = bucket_over_tmp
    workspace = Workspace(storage_root)
    app = hflow.App("bucket-demo", data_root=storage_root, default_checks=())
    asyncio.run(app.process(one_second_camera_less_episode, record=True, verbose=False))

    written = write_dataset_manifest(workspace, name="clean", sql="SELECT episode_id FROM episodes")

    assert written.relative_key.startswith("manifests/clean-")
    assert written.report.row_count == 1
    # The object really landed in the store, not only in the local mirror.
    assert (remote_dir / written.relative_key).is_file()


def test_a_manifest_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two writers racing one key: the store arbitrates, not a check-then-write."""
    from hflow.dataset import ManifestAlreadyExistsError, write_dataset_manifest
    from hflow.workspace import Workspace

    data_root = tmp_path / "data"
    app = hflow.App("collide", data_root=data_root, default_checks=())
    source = synthesize_episode(
        tmp_path / "episode_0001.mcap", SyntheticEpisodeSpec(duration_s=1.0, cameras=())
    )
    asyncio.run(app.process(source, record=True, verbose=False))
    workspace = Workspace.parse(data_root)

    write_dataset_manifest(
        workspace, name="clean", sql="SELECT episode_id FROM episodes", file_stem="pinned"
    )
    with pytest.raises(ManifestAlreadyExistsError):
        write_dataset_manifest(
            workspace, name="clean", sql="SELECT episode_id FROM episodes", file_stem="pinned"
        )


CRASHING_PIPELINE_SOURCE = """
import os
import hflow

app = hflow.App("dataset-demo", default_checks=())


@app.check(version="1", critical=True)
async def duration(ep: hflow.Episode) -> hflow.CheckResult:
    if os.environ.get("CRASH_DURATION"):
        raise RuntimeError("boom")
    return hflow.CheckResult(measurements={"seconds": 1.0})
"""


@pytest.mark.usefixtures("advancing_catalog_clock")
class TestSettledThenCrashed:
    """The one case the settled-steps rule cannot see on its own."""

    @pytest.mark.parametrize(
        ("first_errors", "stages", "bucket", "explicit_execution"),
        [
            (True, "full", False, False),
            (False, "full", True, True),
            (True, "metadata_backfill", True, False),
            (False, "metadata_backfill", False, True),
        ],
    )
    def test_recurring_outcome_becomes_current_and_consecutive_retries_deduplicate(
        self,
        tmp_path: Path,
        one_second_camera_less_episode: Path,
        monkeypatch: pytest.MonkeyPatch,
        bucket_over_tmp: tuple[BucketStorageRoot, Path],
        first_errors: bool,
        stages: str,
        bucket: bool,
        explicit_execution: bool,
    ) -> None:
        data_root = bucket_over_tmp[0] if bucket else tmp_path / "data"
        app = hflow.App("recurring-outcome", data_root=data_root, default_checks=())

        @app.check(critical=True, version="1")
        async def duration(_episode: hflow.Episode) -> hflow.CheckResult:
            if os.environ.get("CRASH_DURATION") == "1":
                raise RuntimeError("temporary service failure")
            return hflow.CheckResult(measurements={"seconds": 1.0})

        entries: list[hflow.catalog.AppendResult] = []
        for attempt, errors in enumerate([first_errors, not first_errors, first_errors]):
            monkeypatch.setenv("CRASH_DURATION", "1" if errors else "0")
            for retry in range(2):
                report = asyncio.run(
                    app.process(
                        one_second_camera_less_episode,
                        record=True,
                        stages="full" if attempt == retry == 0 else stages,
                        execution_id=f"attempt-{attempt}" if explicit_execution else None,
                    )
                )
                expected_check_status = "error" if errors else "measured"
                assert report.check("duration").status == expected_check_status
                entry = report.catalog_entry
                assert entry is not None
                assert entry.written is (retry == 0)
                if retry == 0:
                    entries.append(entry)
                else:
                    assert entry.run_fingerprint == entries[-1].run_fingerprint

                # Each observation uses a fresh connection; bucket reads must
                # discover newly committed occurrences despite a warm mirror.
                connection = hflow.open_catalog_connection(app.workspace.catalog_root)
                try:
                    assert connection.execute("SELECT status FROM episodes").fetchone() == (
                        "unverified" if errors else "ok",
                    )
                    assert connection.execute(
                        "SELECT status FROM check_runs_latest WHERE check_name = 'duration'"
                    ).fetchone() == (expected_check_status,)
                    assert connection.execute("SELECT count(*) FROM episodes_raw").fetchone() == (
                        attempt + 1,
                    )
                finally:
                    connection.close()
                assert create_dataset(app, f"attempt-{attempt}-retry-{retry}").row_count == (
                    0 if errors else 1
                )

        assert len({entry.episode_id for entry in entries}) == 1
        assert entries[0].run_fingerprint.split(".")[0] == entries[2].run_fingerprint.split(".")[0]
        assert len({entry.run_fingerprint for entry in entries}) == 3

    @pytest.fixture
    def project(self, tmp_path: Path, one_second_camera_less_episode: Path) -> Path:
        return _make_project(tmp_path, one_second_camera_less_episode, CRASHING_PIPELINE_SOURCE)

    def test_a_later_crash_withdraws_an_earlier_settled_result(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CRASH_DURATION", raising=False)
        _ingest(project, monkeypatch)

        app = hflow.import_pipeline_application(str(project / "pipeline.py"))
        assert create_dataset(app, "before-the-crash").row_count == 1

        monkeypatch.setenv("CRASH_DURATION", "1")
        # Exit 1: the crash is a processing error and ingest says so. --all-stages
        # is what re-runs a step the catalog already records at its current
        # version, which is what keeps this the same check_version as the
        # settled run above rather than a version bump rule 3 would catch.
        assert cli_main(["ingest", "--all-stages", "episodes-in/episode_0001.mcap"]) == 1

        connection = duckdb.connect()
        try:
            statuses = connection.execute(
                f"SELECT status FROM read_parquet('{project}/data/catalog/check_runs/**/*.parquet')"
            ).fetchall()
        finally:
            connection.close()
        assert sorted(str(row[0]) for row in statuses) == ["error", "measured"]

        assert create_dataset(app, "after-the-crash").row_count == 0
