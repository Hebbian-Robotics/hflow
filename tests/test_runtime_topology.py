"""Runtime topology exposed to DAG viewers."""

from itertools import pairwise
from pathlib import Path

import pytest

from hflow.runtime import (
    RuntimeConfig,
    ingest_dag_topology,
    render_bundle,
)
from hflow.steps import Stage

MASTER_DAG_ID = "kitchen_ingest"


@pytest.fixture(scope="module")
def rendered_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bundle_dir = tmp_path_factory.mktemp("topology-bundle")
    pipeline_file = bundle_dir / "kitchen.py"
    pipeline_file.write_text("import hflow\n\napp = hflow.App('kitchen')\n")
    paths = render_bundle(
        RuntimeConfig(pipeline_file=pipeline_file, data_root=bundle_dir / "data"),
        bundle_dir / "runtime",
    )
    return paths.bundle_dir / "dags"


def test_master_edges_describe_the_stage_chain() -> None:
    topology = ingest_dag_topology(MASTER_DAG_ID)
    assert [item.stage for item in topology.stages] == list(Stage)
    expected_edges = set()
    for item in topology.stages:
        assert item.gate_task_id == f"enabled_{item.stage.value}"
        assert item.trigger_task_id == f"trigger_{item.stage.value}"
        expected_edges.add(("resolve_profile", item.gate_task_id))
        expected_edges.add((item.gate_task_id, item.trigger_task_id))
    for upstream, downstream in pairwise(topology.stages):
        expected_edges.add((upstream.trigger_task_id, downstream.gate_task_id))
    assert set(topology.master.edges) == expected_edges


@pytest.mark.parametrize("stage", list(Stage))
def test_sub_dag_tasks_match_the_rendered_stage_dag(rendered_bundle: Path, stage: Stage) -> None:
    source = (rendered_bundle / f"ingest_{stage.value}.py").read_text()
    stage_topology = next(
        candidate
        for candidate in ingest_dag_topology(MASTER_DAG_ID).stages
        if candidate.stage is stage
    )

    assert stage_topology.dag.dag_id == f"kitchen_{stage.value}"
    assert f'dag_id="{stage_topology.dag.dag_id}"' in source
    for task in stage_topology.dag.tasks:
        assert f"def {task.task_id}(" in source, f"{task.task_id} missing from {stage.value}"
    expected_gate = "quarantine_budget_gate" if stage is Stage.META else "error_budget_gate"
    assert stage_topology.dag.edges == (
        ("plan", "process_batch"),
        ("process_batch", expected_gate),
    )
    assert [task.task_id for task in stage_topology.dag.tasks if task.mapped] == ["process_batch"]
    assert "process_batch.partial(" in source
    assert ".expand(" in source


def test_enabling_profiles_name_which_profiles_run_each_stage() -> None:
    profiles_by_stage = {
        stage_topology.stage: stage_topology.enabling_profiles
        for stage_topology in ingest_dag_topology(MASTER_DAG_ID).stages
    }
    assert profiles_by_stage == {
        Stage.SYNC: ("full",),
        Stage.META: ("full", "metadata_backfill"),
        Stage.LABELS: ("full", "relabel"),
        Stage.MEDIA: ("full",),
    }
