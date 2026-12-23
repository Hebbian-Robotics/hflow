"""Decide what a finished check means for its episode's quarantine state.

``App`` runs checks, reads prior tags from the catalog and persists the
result. This module owns the decisions in between: applying a registered
gate, tagging a failure or quarantining the episode, and reconciling the
outcome with tags recorded by earlier runs.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from hflow.steps import (
    GATE_UNEVALUATED_TAG_PREFIX,
    CheckStatus,
    GateAbstained,
    GateDecided,
    evaluate_gate,
)

if TYPE_CHECKING:
    from hflow.app import CheckRunReport


def _apply_gate(run: "CheckRunReport") -> None:
    """Turn a registered gate into the verdict the meta loop acts on.

    Evaluated here rather than inside user code: a threshold applied inside a
    check raises on a key this episode never produced, and the runner records
    that as an infrastructure error -- discarding every measurement the check
    had already computed. Out here the evidence is recorded either way, and a
    gate that cannot be evaluated abstains instead of quietly passing.
    """
    gate = run.check.gate
    result = run.result
    if gate is None or result is None or run.error is not None:
        return
    match evaluate_gate(gate, result.measurements):
        case GateAbstained(unevaluated_patterns=patterns):
            result.tags.extend(f"{GATE_UNEVALUATED_TAG_PREFIX}{pattern}" for pattern in patterns)
        case GateDecided(verdict=gate_verdict):
            # AND with the check's own verdict: a gate is an additional accept
            # condition the pipeline attached, so it can tighten policy and can
            # never resurrect an episode the check itself rejected.
            result.verdict = (
                gate_verdict if result.verdict is None else (result.verdict and gate_verdict)
            )


def apply_check_decision(run: "CheckRunReport") -> str | None:
    """Apply the check's gate, then act on the resulting verdict.

    Returns the quarantine tag a failed critical check adds to the episode. A
    failed noncritical check is tagged on its own result instead, and the run
    proceeds.
    """
    _apply_gate(run)
    result = run.result
    if result is None or result.verdict is not False:
        return None
    if run.check.critical:
        return f"quarantined:{run.check.name}"
    result.tags.append(f"failed:{run.check.name}")
    return None


def needs_prior_quarantine_tags(
    checks: Sequence["CheckRunReport"], *, partial_meta_run: bool
) -> bool:
    """Whether this invocation alone cannot settle the episode's quarantine state.

    A full metadata run without critical errors replaces every earlier decision,
    so only the other runs need the episode's latest cataloged tags.
    """
    return partial_meta_run or any(
        run.check.critical and run.status is CheckStatus.ERROR for run in checks
    )


def reconcile_quarantine_tags(
    prior_tags: Sequence[str] | None,
    current_tags: Sequence[str],
    checks: Sequence["CheckRunReport"],
    *,
    partial_meta_run: bool,
) -> list[str]:
    """Reconcile prior cataloged quarantine tags with the current invocation's outcomes.

    Partial metadata runs (including runs where ``Stage.META`` was omitted) replace
    prior decisions only for checks that produced a result and retain all other
    prior tags. Full metadata runs retain prior tags only for critical checks that
    errored in this invocation, dropping removed, superseded, and newly non-critical
    checks. Preserves tag ordering and deduplicates entries.
    """
    if prior_tags is None:
        return list(current_tags)
    if partial_meta_run:
        successfully_rechecked_names = {run.check.name for run in checks if run.result is not None}
        retained_tags = [
            tag
            for tag in prior_tags
            if not (
                tag.startswith("quarantined:")
                and tag.removeprefix("quarantined:") in successfully_rechecked_names
            )
        ]
    else:
        errored_critical_check_names = {
            run.check.name
            for run in checks
            if run.check.critical and run.status is CheckStatus.ERROR
        }
        retained_tags = [
            tag
            for tag in prior_tags
            if tag.startswith("quarantined:")
            and tag.removeprefix("quarantined:") in errored_critical_check_names
        ]
    return list(dict.fromkeys([*retained_tags, *current_tags]))
