"""The vertical slice in one file: one episode in, measurements out, zero
infrastructure.

Run without arguments to generate a sample. For your own MCAP the checks
expect at least two numeric ``/joint_states`` samples at 100 Hz and a
camera topic containing ``wrist_cam``. Adjust the checks as needed::

    uv run python examples/quickstart.py [episode.mcap]

The canonical episode it writes under ./data/test-runs/ opens directly in
Foxglove and Rerun.
"""

import asyncio
import sys
from pathlib import Path

import numpy as np

import hflow
from hflow.asyncio_utils import run_blocking

# Imported as functions because the pipeline calls them directly. The versions
# below are explicit compatibility promises; bump them when an implementation
# or configuration change makes old and new results no longer comparable.
from hflow.checks import camera_frame_stats, timestamp_regularity


def check_joint_smoothness(joints: np.ndarray, rate_hz: float) -> dict[str, float]:
    velocities = np.abs(np.diff(joints, axis=0)) * rate_hz
    return {
        "max_velocity_rad_s": float(velocities.max()),
        "mean_velocity_rad_s": float(velocities.mean()),
    }


app = hflow.App("kitchen-pipeline")


@app.check(version="1")
async def joint_smoothness(ep: hflow.Episode) -> hflow.CheckResult:
    def measure_joint_smoothness() -> dict[str, float]:
        joints = ep.channel("/joint_states").to_numpy()
        return check_joint_smoothness(joints, rate_hz=100)

    measurements = await run_blocking(measure_joint_smoothness)
    return hflow.CheckResult(measurements=dict(measurements))


@app.check(version="1")
async def timestamps(ep: hflow.Episode) -> hflow.CheckResult:
    return await timestamp_regularity(ep, tolerance_s=0.005)


@app.check(version="1", critical=True)
async def camera_blackout(ep: hflow.Episode) -> hflow.CheckResult:
    camera_topic = next(topic for topic in ep.cameras if "wrist_cam" in topic)
    evidence = await camera_frame_stats(ep, cameras=[camera_topic])
    black_frame_percent = evidence.measurements[f"{camera_topic}/black_frame_pct"]
    assert isinstance(black_frame_percent, float)
    return hflow.CheckResult(
        measurements={"black_pct": black_frame_percent},
        verdict=black_frame_percent < 50.0,
    )


def main() -> None:
    if len(sys.argv) > 1:
        episode_path = Path(sys.argv[1])
    else:
        episode_path = Path("./data/sample/episode_0001.mcap")
        if not episode_path.is_file():
            print(f"synthesizing a sample episode at {episode_path} ...")
            hflow.testing.synthesize_episode(episode_path)

    asyncio.run(app.test(episode_path))


if __name__ == "__main__":
    main()
