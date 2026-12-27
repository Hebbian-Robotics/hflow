"""Time dense ROS 2 telemetry without video or network I/O.

Run with `uv run python benchmarks/telemetry_benchmark.py` from the repository root.
Uses the root development environment for Arrow and only writes temporary MCAPs.
"""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import hebbian_mcap
import numpy as np
import pyarrow

from hflow.episode import Episode
from hflow.reader import verify_canonical_integrity
from hflow.resample import to_grid
from hflow.testing import JOINT_STATES_TOPIC, SyntheticEpisodeSpec, synthesize_episode
from hflow.transform import TransformConfig, write_canonical_episode

TELEMETRY = SyntheticEpisodeSpec(
    duration_s=30,
    cameras=(),
    joint_hz=1000,
    joint_jump_at_s=None,
)
REPETITIONS = 5


@dataclass(frozen=True)
class Timing:
    wall_seconds: float
    cpu_seconds: float


def measure_telemetry(source: Path, canonical: Path) -> dict[str, Timing]:
    timings: dict[str, Timing] = {}

    @contextmanager
    def measure(phase: str) -> Generator[None]:
        wall_start = perf_counter()
        cpu_start = process_time()
        yield
        timings[phase] = Timing(perf_counter() - wall_start, process_time() - cpu_start)

    with measure("Canonical transform"):
        write_canonical_episode(source, canonical, TransformConfig())
    with measure("Integrity scan"):
        valid, reason = verify_canonical_integrity(canonical)
    if not valid:
        raise RuntimeError(f"Canonical verification failed with {reason}")

    with Episode(canonical) as episode:
        with measure("Read raw channel"):
            channel = episode.channel(JOINT_STATES_TOPIC)
        # Force lazy decoding so both conversions start with the same cached messages.
        with measure("Decode CDR messages"):
            messages = channel.messages
        with measure("Stack positions into NumPy"):
            positions = channel.to_numpy("position")
        with measure("Resample positions to 100 Hz (includes stacking)"):
            grid = to_grid(channel, 100, field="position", policy="interpolate")
        with measure("Convert decoded fields to Arrow"):
            table = channel.to_arrow()
        # Control for the cost of inferring eligible fields and their shapes.
        # These columns and types are specific to the synthetic JointState schema.
        with measure("Build Arrow with known JointState columns"):
            projected = pyarrow.table(
                {
                    "log_time_ns": pyarrow.array(channel.timestamps),
                    **{
                        field: pyarrow.array(
                            [getattr(message, field) for message in messages],
                            type=pyarrow.list_(pyarrow.float64()),
                        )
                        for field in ("position", "velocity", "effort")
                    },
                }
            )

    # Use a fresh Episode for every public read. Accessing .messages first
    # would force the object decoder, bypassing the native numeric path.
    with measure("Open through Arrow"), Episode(canonical) as episode:
        direct_table = episode.channel(JOINT_STATES_TOPIC).to_arrow()
    with measure("Open through NumPy"), Episode(canonical) as episode:
        direct_positions = episode.channel(JOINT_STATES_TOPIC).to_numpy("position")
    with measure("Open through 100 Hz grid"), Episode(canonical) as episode:
        direct_grid = to_grid(
            episode.channel(JOINT_STATES_TOPIC), 100, field="position", policy="interpolate"
        )

    np.testing.assert_array_equal(direct_positions, positions)
    np.testing.assert_array_equal(direct_grid.timestamps_ns, grid.timestamps_ns)
    if direct_grid.values.keys() != grid.values.keys():
        raise RuntimeError("Resampled columns disagree")
    for name, values in grid.values.items():
        np.testing.assert_array_equal(direct_grid.values[name], values)
    if not direct_table.equals(table) or not table.equals(projected):
        raise RuntimeError("The fixed-schema control and ChannelData.to_arrow() disagree")
    sample_count = round(TELEMETRY.duration_s * TELEMETRY.joint_hz)
    if not (
        len(messages) == table.num_rows == sample_count
        and positions.shape == (sample_count, TELEMETRY.joint_count)
        and len(grid) == round(TELEMETRY.duration_s * 100)
    ):
        raise RuntimeError("Incomplete telemetry benchmark output")
    return timings


def main() -> None:
    with TemporaryDirectory(prefix="hflow-telemetry-") as directory:
        workspace = Path(directory)
        source = synthesize_episode(workspace / "source.mcap", TELEMETRY)
        measure_telemetry(source, workspace / "warmup.mcap")
        runs = [
            measure_telemetry(source, workspace / f"canonical-{index}.mcap")
            for index in range(REPETITIONS)
        ]
    print(
        f"JointState, {TELEMETRY.joint_count} joints, {TELEMETRY.duration_s:g} s at {TELEMETRY.joint_hz:g} Hz"
    )
    print("Native JointState reader available:", hasattr(hebbian_mcap, "read_joint_state_channel"))
    print(f"Medians over {REPETITIONS} runs after one warm-up")
    for phase in runs[0]:
        wall_ms = 1000 * median(run[phase].wall_seconds for run in runs)
        cpu_ms = 1000 * median(run[phase].cpu_seconds for run in runs)
        print(f"{phase}: {wall_ms:.1f} ms wall, {cpu_ms:.1f} ms CPU")


if __name__ == "__main__":
    main()
