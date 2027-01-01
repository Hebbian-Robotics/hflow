import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.evaluate_episode import build_application
from hflow import App


def test_recommended_episode_evaluation_combines_default_and_hosted_checks(
    tmp_path: Path,
) -> None:
    application = build_application(
        data_root=tmp_path,
        hosted_base_url="https://hosted.example",
        camera="/head_camera",
        frame_time_seconds=0.0,
    )

    baseline = App("baseline", data_root=tmp_path)
    assert [check.name for check in application.checks] == [
        *(check.name for check in baseline.checks),
        "build_ai_hand_visibility",
        "build_ai_active_manipulation",
    ]
