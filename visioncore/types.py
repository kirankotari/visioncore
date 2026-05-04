"""Core data types for visioncore.

All geometric primitives and detection results are expressed in pixel space.
Conversion to world units is done exclusively in :mod:`visioncore.measure`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Point:
    """A 2D point in pixel coordinates."""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        """Return ``(x, y)`` as a plain tuple."""
        return (self.x, self.y)

    def as_array(self) -> np.ndarray:
        """Return ``[x, y]`` as a 1D float64 NumPy array."""
        return np.array([self.x, self.y], dtype=np.float64)

    def distance_to(self, other: Point) -> float:
        """Euclidean distance to another :class:`Point`."""
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Box:
    """An axis-aligned bounding box in pixel coordinates.

    Parameters
    ----------
    x, y:
        Top-left corner.
    w, h:
        Width and height in pixels.
    label, score:
        Optional class label and confidence.
    """

    x: float
    y: float
    w: float
    h: float
    label: str | None = None
    score: float | None = None

    @property
    def x2(self) -> float:
        """Right edge (``x + w``)."""
        return self.x + self.w

    @property
    def y2(self) -> float:
        """Bottom edge (``y + h``)."""
        return self.y + self.h

    @property
    def center(self) -> Point:
        """Geometric center as a :class:`Point`."""
        return Point(self.x + self.w / 2.0, self.y + self.h / 2.0)

    def as_xyxy(self) -> tuple[float, float, float, float]:
        """Return ``(x1, y1, x2, y2)``."""
        return (self.x, self.y, self.x2, self.y2)


@dataclass
class Mask:
    """A binary segmentation mask.

    ``data`` must be a 2D array; it is cast to ``uint8`` if not already.
    """

    data: np.ndarray
    label: str | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.data)
        if arr.ndim != 2:
            raise ValueError(f"Mask data must be 2D; got ndim={arr.ndim}")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        self.data = arr

    @property
    def area_px(self) -> int:
        """Number of non-zero pixels."""
        return int(np.count_nonzero(self.data))

    def bbox(self) -> Box | None:
        """Tight bounding box around non-zero pixels, or ``None`` if empty."""
        ys, xs = np.where(self.data > 0)
        if xs.size == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return Box(float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1), label=self.label)


@dataclass(frozen=True)
class Keypoint:
    """A named keypoint with a position and visibility/score."""

    name: str
    point: Point
    score: float = 1.0
    visible: bool = True


@dataclass
class Pose:
    """A collection of named :class:`Keypoint`."""

    keypoints: list[Keypoint] = field(default_factory=list)
    label: str | None = None
    score: float | None = None

    def get(self, name: str) -> Keypoint | None:
        """Return the keypoint with ``name`` or ``None``."""
        for kp in self.keypoints:
            if kp.name == name:
                return kp
        return None


@dataclass
class Detection:
    """A bundle returned by detectors. Any combination of fields may be set."""

    box: Box | None = None
    mask: Mask | None = None
    pose: Pose | None = None
    label: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class Frame:
    """A single image with timing metadata."""

    image: np.ndarray
    timestamp: float
    index: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        """Image shape as ``(height, width)``."""
        return (int(self.image.shape[0]), int(self.image.shape[1]))


def points_to_array(points: Iterable[Point | tuple[float, float]]) -> np.ndarray:
    """Convert an iterable of points to an ``Nx2`` float64 array.

    Accepts :class:`Point` instances or plain ``(x, y)`` tuples.
    """
    out: list[tuple[float, float]] = []
    for p in points:
        if isinstance(p, Point):
            out.append((p.x, p.y))
        else:
            out.append((float(p[0]), float(p[1])))
    return np.asarray(out, dtype=np.float64)
