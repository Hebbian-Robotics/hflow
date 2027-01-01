"""Airflow task dependencies for clients that display the generated DAGs.

Registered checks and enrichments run inside mapped tasks. They are not DAG nodes.
"""

from dataclasses import dataclass, field

from hflow.runtime._bundle import StageBudgetGate, sub_dag_id_for_stage
from hflow.steps import RUN_PROFILES, Stage

RESOLVE_PROFILE_TASK_ID = "resolve_profile"

STAGE_GATE_TASK_PREFIX = "enabled_"
STAGE_TRIGGER_TASK_PREFIX = "trigger_"

PLAN_TASK_ID = "plan"
PROCESS_BATCH_TASK_ID = "process_batch"


@dataclass(frozen=True)
class DagTaskNode:
    """One task in a generated DAG."""

    task_id: str
    summary: str
    mapped: bool = False
    deferred: bool = False


@dataclass(frozen=True)
class DagTopology:
    """One generated DAG: its tasks and the edges between them."""

    dag_id: str
    tasks: tuple[DagTaskNode, ...]
    # (upstream task id, downstream task id) pairs, declaration order.
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class StageTopology:
    """One stage sub-DAG, plus how the master reaches it."""

    stage: Stage
    dag: DagTopology
    gate_task_id: str
    trigger_task_id: str
    enabling_profiles: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class IngestTopology:
    """The whole rendered bundle's task graph: master plus stage sub-DAGs."""

    master: DagTopology
    stages: tuple[StageTopology, ...]


def _sub_dag_topology(master_dag_id: str, stage: Stage) -> DagTopology:
    gate = StageBudgetGate.for_stage(stage)
    return DagTopology(
        dag_id=sub_dag_id_for_stage(master_dag_id, stage),
        tasks=(
            DagTaskNode(
                task_id=PLAN_TASK_ID,
                summary="group URIs by pending steps, then bin-pack or run each group immediately online",
            ),
            DagTaskNode(
                task_id=PROCESS_BATCH_TASK_ID,
                summary=f"run the {stage.value} stage over every episode in one batch",
                mapped=True,
            ),
            DagTaskNode(
                task_id=gate.value,
                summary=(
                    "fail the run when quarantines exceed the budget"
                    if gate is StageBudgetGate.QUARANTINE
                    else "fail the run when errors exceed the budget"
                ),
            ),
        ),
        edges=(
            (PLAN_TASK_ID, PROCESS_BATCH_TASK_ID),
            (PROCESS_BATCH_TASK_ID, gate.value),
        ),
    )


def _enabling_profiles(stage: Stage) -> tuple[str, ...]:
    return tuple(sorted(name for name, stages in RUN_PROFILES.items() if stage in stages))


def ingest_dag_topology(master_dag_id: str) -> IngestTopology:
    """The task graph a bundle rendered for ``master_dag_id`` will run."""
    master_tasks: list[DagTaskNode] = [
        DagTaskNode(
            task_id=RESOLVE_PROFILE_TASK_ID,
            summary="validate the run profile and mode; publish the enabled stages",
        )
    ]
    master_edges: list[tuple[str, str]] = []
    stages: list[StageTopology] = []

    previous_trigger_task_id: str | None = None
    for stage in Stage:
        gate_task_id = f"{STAGE_GATE_TASK_PREFIX}{stage.value}"
        trigger_task_id = f"{STAGE_TRIGGER_TASK_PREFIX}{stage.value}"
        master_tasks.append(
            DagTaskNode(
                task_id=gate_task_id,
                summary=f"skip {stage.value} when the run profile disables it",
            )
        )
        master_tasks.append(
            DagTaskNode(
                task_id=trigger_task_id,
                summary=f"trigger the {stage.value} sub-DAG and wait for it to finish",
                deferred=True,
            )
        )
        # resolve_profile feeds every gate its enabled-stage list, and the
        # previous stage's trigger must finish before the next gate opens --
        # that pair of edges is what makes the stages a chain, not a fan-out.
        master_edges.append((RESOLVE_PROFILE_TASK_ID, gate_task_id))
        master_edges.append((gate_task_id, trigger_task_id))
        if previous_trigger_task_id is not None:
            master_edges.append((previous_trigger_task_id, gate_task_id))
        previous_trigger_task_id = trigger_task_id

        stages.append(
            StageTopology(
                stage=stage,
                dag=_sub_dag_topology(master_dag_id, stage),
                gate_task_id=gate_task_id,
                trigger_task_id=trigger_task_id,
                enabling_profiles=_enabling_profiles(stage),
            )
        )

    return IngestTopology(
        master=DagTopology(
            dag_id=master_dag_id,
            tasks=tuple(master_tasks),
            edges=tuple(master_edges),
        ),
        stages=tuple(stages),
    )
