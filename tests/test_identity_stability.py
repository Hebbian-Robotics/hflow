"""A release must not re-version a corpus that processed nothing differently."""

from collections import Counter
from pathlib import Path

import pytest
from episode_test_helpers import synthesize_canonical_episode
from mcap.reader import make_reader

import hflow
from hflow.format import GopPreset
from hflow.testing import SyntheticEpisodeSpec
from hflow.transform import (
    TransformConfig,
    compute_pipeline_version,
)


def test_pipeline_version_survives_a_release(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = compute_pipeline_version(TransformConfig())
    monkeypatch.setattr(hflow, "__version__", f"{hflow.__version__}-probe")
    assert compute_pipeline_version(TransformConfig()) == baseline


def test_pipeline_version_still_tracks_transform_configuration() -> None:
    baseline = compute_pipeline_version(TransformConfig())
    assert len(baseline) == 12
    assert compute_pipeline_version(TransformConfig()) == baseline
    assert compute_pipeline_version(TransformConfig(gop_preset=GopPreset.WORLD_MODEL)) != baseline
    assert compute_pipeline_version(TransformConfig(crf=30)) != baseline
    assert compute_pipeline_version(TransformConfig(), {"/derived/speed": "abc"}) != baseline


def test_pipeline_version_tracks_the_transform_behavior_version() -> None:
    """The deliberate lever still works: bumping behavior re-versions."""
    baseline = compute_pipeline_version(TransformConfig())
    import hflow.transform as transform_module

    original = transform_module.TRANSFORM_BEHAVIOR_VERSION
    # Any value but the current one; a literal here would silently stop
    # testing anything the moment the constant caught up with it.
    transform_module.TRANSFORM_BEHAVIOR_VERSION = f"{original}-probe"
    try:
        assert compute_pipeline_version(TransformConfig()) != baseline
    finally:
        transform_module.TRANSFORM_BEHAVIOR_VERSION = original


def test_pipeline_version_tracks_the_resample_policy_only_when_derived_channels_exist() -> None:
    """The HFlow-owned resample policy has its own pipeline identity input.

    Pipeline authors own derived-channel versions, so HFlow cannot silently
    change those values when its resampling policy changes.
    ``compute_pipeline_version`` therefore folds the policy in itself -- but
    only for episodes that actually have derived channels, so bumping the
    policy never churns a corpus that resampled nothing.
    """
    import hflow.transform as transform_module

    derived = {"/derived/joint_grid": "abc123"}
    original = transform_module.RESAMPLE_POLICY_VERSION
    without_derived = compute_pipeline_version(TransformConfig())
    with_derived = compute_pipeline_version(TransformConfig(), derived)

    transform_module.RESAMPLE_POLICY_VERSION = f"{original}-probe"
    try:
        assert compute_pipeline_version(TransformConfig(), derived) != with_derived, (
            "a resample policy bump must make derived-channel episodes stale"
        )
        assert compute_pipeline_version(TransformConfig()) == without_derived, (
            "a corpus with no derived channels must not move"
        )
    finally:
        transform_module.RESAMPLE_POLICY_VERSION = original


def test_canonical_write_order_is_total_so_identity_cannot_ride_on_append_order(
    tmp_path: Path,
) -> None:
    # A golden digest would also pin the local FFmpeg build.
    canonical = synthesize_canonical_episode(
        tmp_path,
        SyntheticEpisodeSpec(
            duration_s=6.0,
            cameras=("wrist_cam", "overhead_cam"),
            image_hz=30.0,
            joint_hz=100.0,
        ),
    )

    written: list[tuple[int, str]] = []
    with canonical.open("rb") as stream:
        for _schema, channel, message in make_reader(stream).iter_messages():
            written.append((message.log_time, channel.topic))

    timestamp_counts = Counter(log_time for log_time, _topic in written)
    tied_messages = sum(count for count in timestamp_counts.values() if count > 1)
    assert tied_messages > 0, "fixture has no simultaneous messages; it proves nothing"

    assert written == sorted(written), (
        "canonical messages must be written in (log_time, topic) order -- "
        f"{tied_messages} of {len(written)} share a timestamp, and without a "
        "total order their arrangement is decided by append order"
    )


def test_canonical_header_does_not_name_a_library_release(tmp_path: Path) -> None:
    """A dependency release that serializes the same way must write the same header."""
    canonical = synthesize_canonical_episode(
        tmp_path, SyntheticEpisodeSpec(duration_s=1.0, cameras=())
    )
    with canonical.open("rb") as stream:
        header = make_reader(stream).get_header()
    assert header.library == "hflow"
