"""MediaPipe hand detections per sampled frame.

Gloves, poor lighting and occlusion can hide hands from the model.
See docs/how-to/measure-hand-presence-with-mediapipe.md for interpretation.
"""

import importlib
import logging
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from hflow._file_digest import sha256_hex_of_file
from hflow._pinned_asset import (
    PinnedAssetError,
    download_verified_asset,
)
from hflow._video_measurement_toolchain import resolved_video_measurement_toolchain
from hflow._video_measurements._raw_frames import SampledRGBFrame, rgb_frames
from hflow.asyncio_utils import run_blocking
from hflow.cache import user_cache_dir
from hflow.episode import Episode
from hflow.steps import CheckResult, Interval, MeasurementValue

logger = logging.getLogger(__name__)

PINNED_HAND_MODEL_FILENAME = "hand_landmarker_float16_v1.task"
PINNED_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
PINNED_HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

HAND_LANDMARKER_MODEL_ENV_VAR = "HFLOW_HAND_LANDMARKER_MODEL"

MAXIMUM_HANDS = 2
# Changing the detector cap must not redefine the two-hand share.
_TWO_HANDS = 2

DEFAULT_SAMPLE_FPS = 1.0
DEFAULT_MINIMUM_CONFIDENCE = 0.5

# MediaPipe's video clock is integer milliseconds, so two frames inside one
# millisecond cannot carry distinct timestamps.
_MAXIMUM_SAMPLE_FPS = 1000.0
_MILLISECONDS_PER_SECOND = 1000


class MediapipeExtraNotInstalledError(RuntimeError):
    pass


class HandModelNotAvailableError(RuntimeError):
    pass


class HandLandmarkerError(RuntimeError):
    """MediaPipe returned a structurally unexpected result."""


class Handedness(StrEnum):
    """Unknown labels still count toward the total number of detected hands."""

    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FrameHandCounts:
    hand_count: int
    left_hand_count: int
    right_hand_count: int

    def __post_init__(self) -> None:
        if min(self.hand_count, self.left_hand_count, self.right_hand_count) < 0:
            raise ValueError(f"hand counts must not be negative: {self}")
        if self.left_hand_count + self.right_hand_count > self.hand_count:
            raise ValueError(f"more labelled hands than detected hands: {self}")


@dataclass(frozen=True)
class HandDetectionSummary:
    """One camera's frames, reduced to the counts a share needs."""

    frame_count: int
    frames_with_any_hand: int
    frames_with_two_hands: int
    frames_with_a_left_hand: int
    frames_with_a_right_hand: int

    @property
    def any_hand_share(self) -> float | None:
        """No samples means no evidence for a share, even a share of zero."""
        return self._share(self.frames_with_any_hand)

    @property
    def two_hand_share(self) -> float | None:
        return self._share(self.frames_with_two_hands)

    def _share(self, part: int) -> float | None:
        return part / self.frame_count if self.frame_count > 0 else None


def summarize_hand_detections(detections: Sequence[FrameHandCounts]) -> HandDetectionSummary:
    return HandDetectionSummary(
        frame_count=len(detections),
        frames_with_any_hand=sum(1 for frame in detections if frame.hand_count >= 1),
        frames_with_two_hands=sum(1 for frame in detections if frame.hand_count >= _TWO_HANDS),
        frames_with_a_left_hand=sum(1 for frame in detections if frame.left_hand_count >= 1),
        frames_with_a_right_hand=sum(1 for frame in detections if frame.right_hand_count >= 1),
    )


def _no_detection_intervals(
    log_times_ns: Sequence[int],
    detections: Sequence[FrameHandCounts],
    label: str,
    *,
    sample_indices: Sequence[int],
) -> list[Interval]:
    """Close each absence at the next detection or the last sample before a gap or EOF."""
    if len(log_times_ns) != len(detections):
        raise ValueError("log_times_ns and detections must have equal lengths")
    if len(sample_indices) != len(detections):
        raise ValueError("sample_indices and detections must have equal lengths")

    intervals: list[Interval] = []
    run_start_index: int | None = None
    for frame_index, frame in enumerate(detections):
        if frame_index > 0 and sample_indices[frame_index] != sample_indices[frame_index - 1] + 1:
            if run_start_index is not None and frame_index - 1 > run_start_index:
                intervals.append(
                    Interval(
                        start_ns=log_times_ns[run_start_index],
                        end_ns=log_times_ns[frame_index - 1],
                        label=label,
                    )
                )
            run_start_index = None
        if frame.hand_count == 0 and run_start_index is None:
            run_start_index = frame_index
        elif frame.hand_count > 0 and run_start_index is not None:
            intervals.append(
                Interval(
                    start_ns=log_times_ns[run_start_index],
                    end_ns=log_times_ns[frame_index],
                    label=label,
                )
            )
            run_start_index = None
    if run_start_index is not None and run_start_index < len(log_times_ns) - 1:
        intervals.append(
            Interval(
                start_ns=log_times_ns[run_start_index],
                end_ns=log_times_ns[-1],
                label=label,
            )
        )
    return intervals


def _import_mediapipe() -> ModuleType:
    """Defer the optional model dependency until inference so registration works without it."""
    try:
        return importlib.import_module("mediapipe")
    except ModuleNotFoundError as error:  # pragma: no cover - exercised by hand
        raise MediapipeExtraNotInstalledError(
            "hand detection needs MediaPipe, which ships in the optional "
            "'mediapipe' extra: pip install 'hflow[mediapipe]' (or uv add "
            "'hflow[mediapipe]'). It is a model, not a signal statistic, so it "
            "is deliberately not part of the core install."
        ) from error


@lru_cache(maxsize=1)
def hand_landmarker_model_path() -> Path:
    """Use the caller's model as supplied, or verify the pinned asset on download."""
    override = os.environ.get(HAND_LANDMARKER_MODEL_ENV_VAR)
    if override:
        override_path = Path(override)
        if not override_path.is_file():
            raise HandModelNotAvailableError(
                f"{HAND_LANDMARKER_MODEL_ENV_VAR}={override} does not exist"
            )
        return override_path

    model_path = user_cache_dir("models") / PINNED_HAND_MODEL_FILENAME
    if model_path.is_file():
        return model_path
    logger.info("downloading the pinned MediaPipe hand landmarker to %s", model_path)
    try:
        return download_verified_asset(PINNED_HAND_MODEL_URL, PINNED_HAND_MODEL_SHA256, model_path)
    except PinnedAssetError as error:
        raise HandModelNotAvailableError(
            f"{error} Retry with network access, or set "
            f"{HAND_LANDMARKER_MODEL_ENV_VAR}=/path/to/hand_landmarker.task."
        ) from error


@lru_cache(maxsize=1)
def _resolved_hand_model_digest() -> str:
    return sha256_hex_of_file(hand_landmarker_model_path())


def _handedness_of(handedness_categories: Sequence[Any]) -> Handedness:
    """The highest-scoring label MediaPipe assigned to one detected hand.

    The score is a handedness confidence, NOT a detection confidence, however
    much it looks like one: it says how sure the model is that the hand it
    already found is a left hand. It is used only to pick between the
    categories here, and never recorded as though it graded the detection.
    """
    best_category = max(
        handedness_categories,
        key=lambda category: getattr(category, "score", None) or float("-inf"),
        default=None,
    )
    raw_label = getattr(best_category, "category_name", None)
    if not isinstance(raw_label, str):
        return Handedness.UNKNOWN
    match raw_label.casefold():
        case "left":
            return Handedness.LEFT
        case "right":
            return Handedness.RIGHT
        case _:
            return Handedness.UNKNOWN


def detect_hands_in_frames(
    frames: Iterable[np.ndarray | SampledRGBFrame],
    *,
    sample_fps: float,
    minimum_hand_detection_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_hand_presence_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_tracking_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
) -> list[FrameHandCounts]:
    """Run the Hand Landmarker over RGB frames, in order.

    One landmarker per call, which makes the call boundary a real tracker
    reset boundary: VIDEO mode carries tracking state between frames, and
    state leaking across episodes would make an episode's numbers depend on
    which episode preceded it.
    """
    mediapipe = _import_mediapipe()
    options = mediapipe.tasks.vision.HandLandmarkerOptions(
        base_options=mediapipe.tasks.BaseOptions(
            model_asset_path=str(hand_landmarker_model_path())
        ),
        running_mode=mediapipe.tasks.vision.RunningMode.VIDEO,
        num_hands=MAXIMUM_HANDS,
        min_hand_detection_confidence=minimum_hand_detection_confidence,
        min_hand_presence_confidence=minimum_hand_presence_confidence,
        min_tracking_confidence=minimum_tracking_confidence,
    )
    detections: list[FrameHandCounts] = []
    with mediapipe.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for frame_index, sampled_frame in enumerate(frames):
            if isinstance(sampled_frame, SampledRGBFrame):
                frame = sampled_frame.pixels
                timestamp_ms = int(
                    sampled_frame.sample_index * _MILLISECONDS_PER_SECOND / sample_fps
                )
            else:
                frame = sampled_frame
                timestamp_ms = int(frame_index * _MILLISECONDS_PER_SECOND / sample_fps)
            # A copy because MediaPipe takes ownership of the buffer, and the
            # decoder's frames are read-only views over the pipe's bytes.
            image = mediapipe.Image(
                image_format=mediapipe.ImageFormat.SRGB, data=np.array(frame, dtype=np.uint8)
            )
            detections.append(_frame_hand_counts(landmarker.detect_for_video(image, timestamp_ms)))
    return detections


def _frame_hand_counts(result: Any) -> FrameHandCounts:
    """Require matching result arrays so incompatible model versions fail visibly."""
    hand_landmarks = result.hand_landmarks
    handedness_per_hand = result.handedness
    if len(handedness_per_hand) != len(hand_landmarks):
        raise HandLandmarkerError(
            f"MediaPipe returned {len(hand_landmarks)} landmark sets and "
            f"{len(handedness_per_hand)} handedness sets for one frame"
        )
    labels = [_handedness_of(categories) for categories in handedness_per_hand]
    return FrameHandCounts(
        hand_count=len(hand_landmarks),
        left_hand_count=labels.count(Handedness.LEFT),
        right_hand_count=labels.count(Handedness.RIGHT),
    )


async def mediapipe_hand_detection(
    episode: Episode,
    *,
    cameras: Sequence[str] | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    inference_long_edge_pixels: int | None = None,
    minimum_hand_detection_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_hand_presence_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_tracking_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
) -> CheckResult:
    """Measure hands without blocking the pipeline event loop."""
    return await run_blocking(
        _measure_mediapipe_hands,
        episode,
        cameras=cameras,
        sample_fps=sample_fps,
        inference_long_edge_pixels=inference_long_edge_pixels,
        minimum_hand_detection_confidence=minimum_hand_detection_confidence,
        minimum_hand_presence_confidence=minimum_hand_presence_confidence,
        minimum_tracking_confidence=minimum_tracking_confidence,
    )


def _validated_sampled_frames(
    frames: Iterable[SampledRGBFrame],
    *,
    source_frame_count: int,
    topic: str,
    collected_source_frame_indices: list[int],
    collected_sample_indices: list[int],
) -> Iterator[SampledRGBFrame]:
    for sampled_frame in frames:
        if not 0 <= sampled_frame.source_frame_index < source_frame_count:
            raise RuntimeError(
                f"decoded frame index {sampled_frame.source_frame_index} is outside "
                f"camera {topic!r}'s {source_frame_count} source messages"
            )
        collected_source_frame_indices.append(sampled_frame.source_frame_index)
        collected_sample_indices.append(sampled_frame.sample_index)
        yield sampled_frame


def _measure_mediapipe_hands(
    episode: Episode,
    *,
    cameras: Sequence[str] | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    inference_long_edge_pixels: int | None = None,
    minimum_hand_detection_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_hand_presence_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    minimum_tracking_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
) -> CheckResult:
    """How often MediaPipe detected hands in each camera's footage.

    Requires the ``mediapipe`` extra and downloads a pinned 7.8 MB model on
    first use. Evidence only, and it ships no recommended gate: a low share
    means the model saw nothing, which on gloved or dim footage says nothing
    about whether hands were there. Read
    ``docs/how-to/measure-hand-presence-with-mediapipe.md`` before treating
    these numbers as a quality signal.

    ``{topic}/hand_detected_frame_share`` is over
    ``{topic}/hand_detection_frame_count`` -- the frames actually sampled, not
    the frames the camera recorded. A camera that could not be sampled records
    the count alone and no share.

    ``inference_long_edge_pixels`` resizes each frame before inference. It
    changes which hands are found at all on small footage, so it is part of
    the question rather than a performance knob. Include it when deciding
    whether to bump the registration's explicit version.
    """
    if not 0.0 < sample_fps <= _MAXIMUM_SAMPLE_FPS:
        raise ValueError(
            f"sample_fps must be in (0, {_MAXIMUM_SAMPLE_FPS:g}], got {sample_fps}: "
            "MediaPipe timestamps video frames in whole milliseconds"
        )

    selected_cameras = list(cameras) if cameras is not None else episode.cameras
    measurements: dict[str, MeasurementValue] = {}
    intervals: list[Interval] = []
    for topic in selected_cameras:
        stamps_ns = episode.timestamps(topic)
        if len(stamps_ns) < 2:
            measurements[f"{topic}/hand_detection_frame_count"] = 0
            continue
        # The stream's real rate, not a nominal one: it decides which recorded
        # message each sampled frame is attributed to.
        median_interval_s = float(np.median(np.diff(stamps_ns)) / 1e9)
        if median_interval_s <= 0:
            measurements[f"{topic}/hand_detection_frame_count"] = 0
            continue

        with rgb_frames(
            episode.video(topic),
            toolchain=resolved_video_measurement_toolchain(),
            frames_per_second=sample_fps,
            long_edge_pixels=inference_long_edge_pixels,
            source_fps=1.0 / median_interval_s,
        ) as frames:
            sampled_source_frame_indices: list[int] = []
            sample_indices: list[int] = []
            detections = detect_hands_in_frames(
                _validated_sampled_frames(
                    frames,
                    source_frame_count=len(stamps_ns),
                    topic=topic,
                    collected_source_frame_indices=sampled_source_frame_indices,
                    collected_sample_indices=sample_indices,
                ),
                sample_fps=sample_fps,
                minimum_hand_detection_confidence=minimum_hand_detection_confidence,
                minimum_hand_presence_confidence=minimum_hand_presence_confidence,
                minimum_tracking_confidence=minimum_tracking_confidence,
            )

        summary = summarize_hand_detections(detections)
        measurements[f"{topic}/hand_detection_frame_count"] = summary.frame_count
        measurements[f"{topic}/hand_sample_fps"] = sample_fps
        if inference_long_edge_pixels is not None:
            measurements[f"{topic}/hand_inference_long_edge_pixels"] = inference_long_edge_pixels
        any_hand_share = summary.any_hand_share
        two_hand_share = summary.two_hand_share
        if any_hand_share is None or two_hand_share is None:
            continue
        measurements.update(
            {
                f"{topic}/hand_detected_frame_share": any_hand_share,
                f"{topic}/two_hand_detected_frame_share": two_hand_share,
                f"{topic}/left_hand_detected_frame_count": summary.frames_with_a_left_hand,
                f"{topic}/right_hand_detected_frame_count": summary.frames_with_a_right_hand,
                f"{topic}/mediapipe_version": _import_mediapipe().__version__,
                f"{topic}/hand_model_digest": _resolved_hand_model_digest(),
            }
        )
        log_times_ns = [int(stamps_ns[index]) for index in sampled_source_frame_indices]
        intervals.extend(
            _no_detection_intervals(
                log_times_ns,
                detections,
                f"no_hand_detected:{topic}",
                sample_indices=sample_indices,
            )
        )
    return CheckResult(measurements=measurements, intervals=intervals)
