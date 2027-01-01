"""Stage-run semantics (hflow.stage_execution): the library-owned contract
the generated DAGs are thin callers of -- lane planning, pipeline loading,
per-episode accounting, and the error/quarantine budgets."""

import asyncio
from pathlib import Path

import pytest

import hflow
from hflow.curation import open_catalog_connection
from hflow.runtime import parse_data_root_relative_uri
from hflow.stage_execution import (
    StageBatchCounts,
    load_pipeline_application,
    parse_conf_flag,
    plan_stage_batches,
    process_stage_batch,
    require_application_data_root,
    resolve_episode_reference,
    resolve_user_pipeline_path,
    summarize_error_budget,
    summarize_quarantine_budget,
)
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode


class TestBudgets:
    def test_error_budget_uses_a_floor_and_rounds_up(self) -> None:
        assert summarize_error_budget([])["budget"] == 8
        assert (
            summarize_error_budget([{"processed": 10_001, "quarantined": 0, "errors": 0}])["budget"]
            == 101
        )

    def test_errors_within_budget_pass_and_report_totals(self) -> None:
        summary = summarize_error_budget(
            [
                {"processed": 95, "quarantined": 2, "errors": 2},
                {"processed": 1, "quarantined": 0, "errors": 0},
            ]
        )
        assert summary == {"total": 100, "errors": 2, "budget": 8}

    def test_errors_over_budget_fail_loudly(self) -> None:
        with pytest.raises(RuntimeError, match="9 of 100 episodes had processing errors"):
            summarize_error_budget([{"processed": 91, "quarantined": 0, "errors": 9}])

    def test_all_errors_always_fails_even_under_budget(self) -> None:
        with pytest.raises(RuntimeError, match="2 of 2 episodes"):
            summarize_error_budget([{"processed": 0, "quarantined": 0, "errors": 2}])

    def test_quarantine_budget_applies_only_in_the_quarantine_summary(self) -> None:
        over_quarantine: list[StageBatchCounts] = [
            {"processed": 80, "quarantined": 20, "errors": 0}
        ]
        # The error gate treats quarantined episodes as part of the total.
        assert summarize_error_budget(over_quarantine)["errors"] == 0
        with pytest.raises(RuntimeError, match="quarantine is a tag, never a deletion"):
            summarize_quarantine_budget(over_quarantine)

    def test_quarantine_summary_still_budgets_errors(self) -> None:
        with pytest.raises(RuntimeError, match="processing errors"):
            summarize_quarantine_budget([{"processed": 0, "quarantined": 0, "errors": 9}])


class TestLanePlanning:
    def test_online_is_one_immediate_batch(self, tmp_path: Path) -> None:
        batches = plan_stage_batches(
            ["a.mcap", "b.mcap"], mode="online", batch_count=3, data_root=str(tmp_path)
        )
        assert batches == [{"items": ["a.mcap", "b.mcap"], "start_delay_s": 0.0}]

    def test_batch_lane_bin_packs_and_staggers_by_file_size(self, tmp_path: Path) -> None:
        for name, size in (("big.mcap", 4000), ("small-1.mcap", 100), ("small-2.mcap", 100)):
            (tmp_path / name).write_bytes(b"x" * size)
        batches = plan_stage_batches(
            ["big.mcap", "small-1.mcap", "small-2.mcap"],
            mode="batch",
            batch_count=2,
            data_root=str(tmp_path),
        )
        assert len(batches) == 2
        items_by_batch = sorted(batches, key=lambda batch: len(batch["items"]))
        assert items_by_batch[0]["items"] == ["big.mcap"]
        assert sorted(items_by_batch[1]["items"]) == ["small-1.mcap", "small-2.mcap"]
        assert {batch["start_delay_s"] for batch in batches} == {0.0, 2.0}

    def test_batch_lane_groups_by_step_names(self, tmp_path: Path) -> None:
        for name in ("a.mcap", "b.mcap", "c.mcap"):
            (tmp_path / name).write_bytes(b"x" * 100)
        batches = plan_stage_batches(
            ["a.mcap", "b.mcap", "c.mcap"],
            mode="batch",
            batch_count=1,
            data_root=str(tmp_path),
            step_names_by_uri={
                "a.mcap": ["check_1"],
                "b.mcap": ["check_1"],
                "c.mcap": ["check_2"],
            },
        )
        assert [batch["start_delay_s"] for batch in batches] == [0.0, 2.0]
        batch_by_steps: dict[tuple[str, ...], list[str]] = {}
        for batch in batches:
            step_names = batch.get("step_names")
            assert step_names is not None
            batch_by_steps[tuple(step_names)] = batch["items"]
        assert batch_by_steps[("check_1",)] == ["a.mcap", "b.mcap"]
        assert batch_by_steps[("check_2",)] == ["c.mcap"]

    def test_batch_lane_trims_uri_and_sizes_safe_internal_segments(self, tmp_path: Path) -> None:
        (tmp_path / "b.mcap").write_bytes(b"episode")

        batches = plan_stage_batches(
            ["  a/../b.mcap  "], mode="batch", batch_count=None, data_root=str(tmp_path)
        )

        assert batches == [{"items": ["a/../b.mcap"], "start_delay_s": 0.0}]

    @pytest.mark.parametrize("unavailable_reference", ["missing", "symlink-loop"])
    def test_batch_counts_unavailable_recording_without_blocking_its_sibling(
        self, tmp_path: Path, unavailable_reference: str
    ) -> None:
        recordings = tmp_path / "episodes-in"
        recordings.mkdir()
        synthesize_episode(
            recordings / "sibling.mcap", SyntheticEpisodeSpec(duration_s=1.0, cameras=())
        )
        unavailable = recordings / f"{unavailable_reference}.mcap"
        if unavailable_reference == "symlink-loop":
            unavailable.symlink_to(unavailable.name)
        uris = ["episodes-in/sibling.mcap", f"episodes-in/{unavailable.name}"]
        batches = plan_stage_batches(uris, mode="batch", batch_count=1, data_root=str(tmp_path))
        application = hflow.App("planning", data_root=tmp_path, default_checks=())

        assert len(batches) == 1
        assert asyncio.run(process_stage_batch(application, batches[0]["items"], "sync")) == {
            "processed": 1,
            "quarantined": 0,
            "errors": 1,
        }
        assert list((tmp_path / "episodes").glob("sibling-*/sibling.canonical.mcap"))

    def test_empty_uris_plan_nothing(self, tmp_path: Path) -> None:
        assert plan_stage_batches([], mode="batch", batch_count=None, data_root=str(tmp_path)) == []

    def test_unknown_mode_is_refused_loudly(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="unknown mode"):
            plan_stage_batches(["a.mcap"], mode="turbo", batch_count=None, data_root=str(tmp_path))

    def test_bucket_batches_use_normalized_object_sizes_and_preserve_uris(
        self, bucket_over_tmp: tuple[hflow.BucketStorageRoot, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bucket, storage_directory = bucket_over_tmp
        for name, size in (("a.mcap", 100), ("b.mcap", 300), ("c.mcap", 200)):
            (storage_directory / name).write_bytes(b"x" * size)
        monkeypatch.setattr("hflow.stage_execution.parse_storage_root", lambda _: bucket)

        batches = plan_stage_batches(
            ["a.mcap", "episodes/../b.mcap", "c.mcap"],
            mode="batch",
            batch_count=2,
            data_root="s3://bucket",
        )

        assert sorted(sorted(batch["items"]) for batch in batches) == [
            ["a.mcap", "c.mcap"],
            ["episodes/../b.mcap"],
        ]


class TestConfFlags:
    """The conf vocabulary's booleans, parsed where mode is parsed."""

    @pytest.mark.parametrize("spelling", ["1", "true", "TRUE", " yes ", "on"])
    def test_the_spellings_that_mean_yes(self, spelling: str) -> None:
        assert parse_conf_flag(spelling) is True

    @pytest.mark.parametrize("spelling", ["0", "false", "FALSE", "no", "off", "", "   "])
    def test_every_other_string_means_no(self, spelling: str) -> None:
        """The direction where a regression is silent. ``bool()`` on the raw
        string reads all of these as true, and a flag that gates a filter then
        turns the filter off without anything failing."""
        assert parse_conf_flag(spelling) is False

    def test_a_native_value_is_taken_as_it_stands(self) -> None:
        """render_template_as_native_obj hands a real bool straight through,
        and an unset param arrives as None."""
        assert parse_conf_flag(True) is True
        assert parse_conf_flag(False) is False
        assert parse_conf_flag(None) is False


class TestEpisodeReferences:
    def test_bucket_root_joins_as_url_and_local_as_path(self) -> None:
        uri = parse_data_root_relative_uri("episodes-in/a.mcap")
        assert (
            resolve_episode_reference("gs://bucket/prefix", uri)
            == "gs://bucket/prefix/episodes-in/a.mcap"
        )
        assert resolve_episode_reference("/opt/airflow/data", uri) == Path(
            "/opt/airflow/data/episodes-in/a.mcap"
        )

    def test_a_leading_slash_is_rejected_before_resolution(self) -> None:
        with pytest.raises(ValueError, match="relative to the data root"):
            parse_data_root_relative_uri("/episodes-in/a.mcap")


class TestPipelineLoading:
    def test_user_dir_environment_variable_relocates_the_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HFLOW_USER_DIR", raising=False)
        assert resolve_user_pipeline_path("pipeline.py") == "/opt/user/pipeline.py"
        monkeypatch.setenv("HFLOW_USER_DIR", "/mnt/synced/user/")
        assert resolve_user_pipeline_path("pipeline.py") == "/mnt/synced/user/pipeline.py"

    def test_loads_the_app_and_enforces_the_data_root_contract(self, tmp_path: Path) -> None:
        pipeline_file = tmp_path / "pipeline.py"
        pipeline_file.write_text(
            "import hflow\n\nmy_app = hflow.App('demo', data_root='/opt/airflow/data')\n"
        )
        app = load_pipeline_application(str(pipeline_file), "my_app")
        assert app.name == "demo"
        require_application_data_root(app, "/opt/airflow/data")
        with pytest.raises(RuntimeError, match="data_root must be /elsewhere"):
            require_application_data_root(app, "/elsewhere")

    def test_missing_app_variable_is_a_loud_contract_failure(self, tmp_path: Path) -> None:
        pipeline_file = tmp_path / "pipeline.py"
        pipeline_file.write_text("value = 42\n")
        with pytest.raises(RuntimeError, match=r"no hflow\.App named 'app'"):
            load_pipeline_application(str(pipeline_file), "app")

    def test_a_pipeline_can_import_a_sibling_module(self, tmp_path: Path) -> None:
        # A pipeline is an ordinary multi-file project: `python pipeline.py`
        # puts its directory on sys.path, and loading the same file BY PATH
        # (which is all the runtime ever does) has to agree.
        (tmp_path / "rig_constants.py").write_text("FLEET_NAME = 'kitchen'\n")
        pipeline_file = tmp_path / "pipeline.py"
        pipeline_file.write_text(
            "import hflow\n"
            "from rig_constants import FLEET_NAME\n\n"
            "app = hflow.App(FLEET_NAME, data_root='/opt/airflow/data')\n"
        )
        assert load_pipeline_application(str(pipeline_file), "app").name == "kitchen"

    def test_a_pipeline_exiting_at_import_fails_the_task_diagnosably(self, tmp_path: Path) -> None:
        # SystemExit is a BaseException: a module-scope sys.exit() (a config
        # guard, a stray argparse) must not walk past the loader and take the
        # worker down with the pipeline's own exit status.
        pipeline_file = tmp_path / "pipeline.py"
        pipeline_file.write_text("import sys\n\nsys.exit('set ROBOT_FLEET')\n")
        with pytest.raises(RuntimeError, match="set ROBOT_FLEET"):
            load_pipeline_application(str(pipeline_file), "app")


def test_stage_batch_counts_outcomes_and_records_the_run_on_success_and_failure(
    tmp_path: Path, one_second_camera_less_episode: Path
) -> None:
    application = hflow.App("batch", data_root=tmp_path, default_checks=())

    @application.check(version="1", critical=True)
    async def quality(episode: hflow.Episode) -> hflow.CheckResult:
        if episode.path.name.startswith("error"):
            raise RuntimeError("measurement unavailable")
        return hflow.CheckResult(verdict=not episode.path.name.startswith("quarantine"))

    uris = ["good.mcap", "quarantine.mcap", "error.mcap"]
    for uri in uris:
        (tmp_path / uri).write_bytes(one_second_camera_less_episode.read_bytes())
    run_id = "scheduled__2026-08-23T00:00:00+00:00"

    sync = asyncio.run(process_stage_batch(application, ["missing.mcap", *uris], "sync", run_id))
    assert sync == {"processed": 3, "quarantined": 0, "errors": 1}
    with open_catalog_connection(application.workspace.catalog_root) as catalog:
        assert catalog.execute(
            "SELECT source_uri, orchestrator_run_id FROM episodes ORDER BY source_uri"
        ).fetchall() == [(uri, run_id) for uri in sorted(uris)]
        assert catalog.execute(
            "SELECT source_uri, orchestrator_run_id FROM ingest_failures"
        ).fetchall() == [("missing.mcap", run_id)]

    meta = asyncio.run(process_stage_batch(application, uris, "meta"))
    assert meta == {"processed": 1, "quarantined": 1, "errors": 1}
    with open_catalog_connection(application.workspace.catalog_root) as catalog:
        assert catalog.execute(
            "SELECT source_uri FROM episodes WHERE orchestrator_run_id IS NULL ORDER BY source_uri"
        ).fetchall() == [(uri,) for uri in sorted(uris)]


def test_an_unknown_stage_is_refused_before_any_episode_is_touched(
    tmp_path: Path, one_second_camera_less_episode: Path
) -> None:
    application = hflow.App("batch", data_root=tmp_path, default_checks=())
    (tmp_path / "a.mcap").write_bytes(one_second_camera_less_episode.read_bytes())
    with pytest.raises(ValueError, match="not a valid Stage"):
        asyncio.run(process_stage_batch(application, ["a.mcap"], "nonsense"))
    assert not (tmp_path / "episodes").exists()
