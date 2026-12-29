"""FFmpeg outputs for sampling a remuxed camera alongside its decoded timestamps."""

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

# Only decoded timestamps are read from framecrc. Wrapping the frame lets
# FFmpeg checksum a small descriptor without copying and hashing every pixel.
DECODED_TIMESTAMP_OUTPUT_ARGS = (
    "-c:v",
    "wrapped_avframe",
    "-enc_time_base",
    "1:1000000",
    "-fps_mode",
    "passthrough",
    "-f",
    "framecrc",
)


@dataclass(frozen=True)
class FrameSampling:
    fps: float
    start_s: float | None = None
    end_s: float | None = None

    @property
    def sample_rate(self) -> Fraction:
        return Fraction(f"{self.fps:g}")

    @property
    def first_tick(self) -> int:
        return math.ceil(Fraction(f"{self.start_s or 0.0:.6f}") * self.sample_rate)

    def cache_directory(self, video: Path) -> Path:
        # The MP4 stem already encodes the full camera topic, including its digest.
        end_label = f"{self.end_s:.6f}" if self.end_s is not None else "end"
        return video.with_name(
            f"frames_v3_{video.stem}_f{self.fps:.6f}_s{self.start_s or 0.0:.6f}_e{end_label}"
        )

    def output_arguments(self, directory: Path) -> list[str]:
        start = ["-ss", f"{self.start_s:.6f}"] if self.start_s is not None else []
        end = ["-to", f"{self.end_s:.6f}"] if self.end_s is not None else []
        # At one sample per second or less, extra JPEG workers mostly retain
        # full-resolution pictures while waiting for the next sample.
        jpeg_threads = ["-threads:v", "1"] if self.fps <= 1 else []
        return [
            *start,
            *end,
            "-filter_complex",
            f"[0:v]split=2[decoded][candidate];[candidate]fps={self.fps:g}:round=up[sampled]",
            "-map",
            "[sampled]",
            "-fps_mode",
            "passthrough",
            *jpeg_threads,
            "-q:v",
            "2",
            str(directory / "frame_%06d.jpg"),
            "-map",
            "[decoded]",
            *DECODED_TIMESTAMP_OUTPUT_ARGS,
            *end,
            str(directory / "decoded.framecrc"),
        ]


@dataclass
class StagedFrameSamples:
    """One worker writes each candidate. Only the episode owner may publish it."""

    directory: Path
    sampling: FrameSampling
    decoded: bool = False
