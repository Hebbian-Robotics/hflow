"""Read FFmpeg's 8-bit monochrome YUV4MPEG2 output."""

import re
from collections.abc import Iterator
from typing import IO

import numpy as np

from hflow.ffmpeg._process import MediaToolError

_MAXIMUM_HEADER_BYTES = 512
_Y4M_DIMENSIONS = re.compile(rb"YUV4MPEG2 W(?P<width>[1-9]\d*) H(?P<height>[1-9]\d*) ")


class Y4mLumaFrames(Iterator[np.ndarray]):
    """Yield one uint8 luma plane per frame at the decoded display dimensions."""

    def __init__(self, stream: IO[bytes], *, maximum_frame_pixels: int) -> None:
        self._stream = stream
        self._maximum_frame_pixels = maximum_frame_pixels
        self._frame_shape: tuple[int, int] | None = None
        self.frame_count = 0

    def __next__(self) -> np.ndarray:
        if self._frame_shape is None:
            header = self._stream.readline(_MAXIMUM_HEADER_BYTES)
            if not header:
                raise StopIteration
            dimensions = _Y4M_DIMENSIONS.match(header)
            # Exactly one byte per pixel. Conflicting size or chroma tags would
            # make the next read start in the middle of a frame.
            layout_tags = [tag for tag in header.split()[3:] if tag.startswith((b"W", b"H", b"C"))]
            if dimensions is None or not header.endswith(b"\n") or layout_tags != [b"Cmono"]:
                raise MediaToolError("invalid luma stream header")
            frame_height, frame_width = int(dimensions["height"]), int(dimensions["width"])
            if frame_height * frame_width > self._maximum_frame_pixels:
                raise MediaToolError(
                    f"decoded {frame_width}x{frame_height} luma frames exceed "
                    f"the {self._maximum_frame_pixels}-pixel frame budget"
                )
            self._frame_shape = (frame_height, frame_width)
        frame_header = self._stream.readline(_MAXIMUM_HEADER_BYTES)
        if not frame_header:
            raise StopIteration
        if frame_header != b"FRAME\n":
            raise MediaToolError("invalid luma frame header")
        frame_byte_count = self._frame_shape[0] * self._frame_shape[1]
        frame_payload = self._stream.read(frame_byte_count)
        if len(frame_payload) != frame_byte_count:
            raise MediaToolError("truncated luma frame")
        self.frame_count += 1
        return np.frombuffer(frame_payload, dtype=np.uint8).reshape(self._frame_shape)
