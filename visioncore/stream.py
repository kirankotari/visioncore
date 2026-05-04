"""Streaming layer: camera capture, per-frame processing pipelines, and a runner."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import cv2

from .calibration import IntrinsicCalibration
from .types import Frame


@runtime_checkable
class FrameProcessor(Protocol):
    """Anything callable that maps a :class:`Frame` to a :class:`Frame`."""

    def __call__(self, frame: Frame) -> Frame:  # pragma: no cover - protocol
        ...


class CameraStream(AbstractContextManager):
    """Context-managed wrapper around :class:`cv2.VideoCapture`.

    Capture properties (``width``, ``height``, ``fps``) are only set on the
    underlying device when explicitly provided.
    """

    def __init__(
        self,
        source: int | str = 0,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._index = 0

    def open(self) -> None:
        """Open the capture device and apply any requested properties."""
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source!r}")
        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        if self.fps is not None:
            cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self._cap = cap
        self._index = 0

    def close(self) -> None:
        """Release the underlying capture device, if open."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> CameraStream:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read(self) -> Frame | None:
        """Grab one frame. Returns ``None`` on read failure or end-of-stream."""
        if self._cap is None:
            raise RuntimeError("CameraStream is not open")
        ok, image = self._cap.read()
        if not ok or image is None:
            return None
        frame = Frame(image=image, timestamp=time.time(), index=self._index)
        self._index += 1
        return frame

    def frames(self, max_frames: int | None = None) -> Iterator[Frame]:
        """Yield frames until the stream ends or ``max_frames`` is reached."""
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                return
            frame = self.read()
            if frame is None:
                return
            yield frame
            count += 1


@dataclass
class UndistortProcessor:
    """Apply :meth:`IntrinsicCalibration.undistort` to each frame."""

    calib: IntrinsicCalibration

    def __call__(self, frame: Frame) -> Frame:
        undistorted = self.calib.undistort(frame.image)
        return Frame(image=undistorted, timestamp=frame.timestamp, index=frame.index)


@dataclass
class Pipeline:
    """Chain of :class:`FrameProcessor`s applied in order."""

    processors: list[FrameProcessor] = field(default_factory=list)

    def __init__(self, *processors: FrameProcessor) -> None:
        self.processors = list(processors)

    def add(self, processor: FrameProcessor) -> Pipeline:
        """Append ``processor`` to the chain. Returns ``self`` for fluency."""
        self.processors.append(processor)
        return self

    def __call__(self, frame: Frame) -> Frame:
        for proc in self.processors:
            frame = proc(frame)
        return frame


def run(
    stream: CameraStream,
    process: FrameProcessor | None = None,
    on_frame: Callable[[Frame], bool | None] | None = None,
    max_frames: int | None = None,
) -> int:
    """Drive a stream through ``process`` and ``on_frame``.

    Parameters
    ----------
    stream:
        An *opened* :class:`CameraStream`.
    process:
        Optional :class:`FrameProcessor` (or :class:`Pipeline`) applied to
        each frame before it reaches ``on_frame``.
    on_frame:
        Optional callback. Returning ``False`` stops the loop.
    max_frames:
        Stop after this many frames have been read.

    Returns
    -------
    int
        Number of frames processed.
    """
    count = 0
    for frame in stream.frames(max_frames=max_frames):
        if process is not None:
            frame = process(frame)
        if on_frame is not None:
            keep_going = on_frame(frame)
            if keep_going is False:
                count += 1
                break
        count += 1
    return count


__all__ = [
    "CameraStream",
    "FrameProcessor",
    "Pipeline",
    "UndistortProcessor",
    "run",
]
