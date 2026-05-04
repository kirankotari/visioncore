"""Pose estimation primitives.

Defines the :class:`PoseEstimator` protocol, plus a couple of trivial helpers
useful for tests and for plugging in third-party estimators (MediaPipe,
RTMPose, etc.) without inheritance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from .types import Keypoint, Point, Pose


@runtime_checkable
class PoseEstimator(Protocol):
    """Anything that turns an image into a list of :class:`Pose`."""

    def estimate(self, image: np.ndarray) -> list[Pose]:  # pragma: no cover - protocol
        ...


@dataclass
class CallablePoseEstimator:
    """Wrap a plain function as a :class:`PoseEstimator`.

    Useful for adapting MediaPipe-style callables without writing a class.
    """

    fn: Callable[[np.ndarray], list[Pose]]

    def estimate(self, image: np.ndarray) -> list[Pose]:
        """Delegate to the wrapped callable."""
        return self.fn(image)


@dataclass
class ManualPose:
    """Build a :class:`Pose` from a ``{name: (x, y)}`` mapping.

    Convenient for tests and click-to-place UIs.
    """

    points: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_pose(self, score: float = 1.0) -> Pose:
        """Materialize a :class:`Pose` with one :class:`Keypoint` per entry."""
        kps = [
            Keypoint(name=name, point=Point(float(x), float(y)), score=score, visible=True)
            for name, (x, y) in self.points.items()
        ]
        return Pose(keypoints=kps, score=score)
