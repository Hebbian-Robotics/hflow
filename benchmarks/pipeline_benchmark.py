"""Measure canonicalization or the full local pipeline on a recorded MCAP."""

import argparse
import asyncio
import hashlib
import json
import resource
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING

from hflow import write_canonical_episode

if TYPE_CHECKING:
    from hflow import ProcessReport


def _output_digest(report: "ProcessReport") -> str:
    """Compare checks and contact sheets independently of temporary workspace paths."""
    results = {
        run.check.name: asdict(run.result) for run in report.checks if run.result is not None
    }
    sheets = {
        topic: hashlib.sha256(artifact.read_bytes()).hexdigest()
        for run in report.enrichments
        if run.result is not None
        for topic, artifact in run.result.artifacts.items()
    }
    serialized = json.dumps([results, sheets], sort_keys=True, allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _child_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def _process_peak_mib() -> float:
    # Linux ru_maxrss can include the launching program's peak across exec.
    status = Path("/proc/self/status")
    if sys.platform == "linux" and status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    return _peak_mib(resource.RUSAGE_SELF)


def _peak_mib(who: int) -> float:
    units_per_mib = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(who).ru_maxrss / units_per_mib


def benchmark(source: Path, *, transform_only: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="hflow-pipeline-") as directory:
        output = Path(directory) / "canonical.mcap"
        if transform_only:
            app = None
        else:
            from hflow import App

            app = App("pipeline-benchmark", data_root=Path(directory))

        start_cpu = process_time() + _child_cpu_seconds()
        start_wall = perf_counter()
        if app is None:
            write_canonical_episode(source, output)
            report = None
        else:
            report = asyncio.run(app.process(source))
        wall_seconds = perf_counter() - start_wall
        results: dict[str, object] = {
            "wall_s": wall_seconds,
            "cpu_s": process_time() + _child_cpu_seconds() - start_cpu,
            "process_peak_mib": _process_peak_mib(),
            "largest_child_peak_mib": _peak_mib(resource.RUSAGE_CHILDREN),
        }

        if report is None:
            with output.open("rb") as recording:
                results["canonical_sha256"] = hashlib.file_digest(recording, "sha256").hexdigest()
            results["canonical_bytes"] = output.stat().st_size
        else:
            if (
                report.has_errors
                or report.catalog_entry is None
                or not report.catalog_entry.written
            ):
                raise RuntimeError(report.summary())
            steps = {run.check.name: run.duration_s for run in report.checks}
            steps.update({run.enrichment.name: run.duration_s for run in report.enrichments})
            results.update(
                step_wall_s=steps,
                remaining_wall_s=wall_seconds - sum(steps.values()),
                episode_id=report.catalog_entry.episode_id,
                output_sha256=_output_digest(report),
            )
        print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--transform-only", action="store_true", help="Write and hash only the canonical MCAP"
    )
    arguments = parser.parse_args()
    benchmark(arguments.input.resolve(strict=True), transform_only=arguments.transform_only)
