"""Object detection primitives.

Defines the :class:`Detector` protocol any detector must satisfy and ships a
classical :class:`ContourDetector` for objects that contrast clearly against
their background.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .types import Box, Detection, Mask


@runtime_checkable
class Detector(Protocol):
    """Anything that turns an image into a list of :class:`Detection`."""

    def detect(self, image: np.ndarray) -> list[Detection]:  # pragma: no cover - protocol
        ...


@dataclass
class ContourDetector:
    """Threshold-and-contour detector for high-contrast objects.

    Parameters
    ----------
    threshold:
        Pixel intensity threshold. ``0`` (default) selects Otsu.
    invert:
        If ``True`` use ``THRESH_BINARY_INV`` (dark objects on light background).
    min_area_px, max_area_px:
        Inclusive area bounds; contours outside this range are dropped.
    blur_ksize:
        Gaussian blur kernel size. Must be odd, or ``0`` to disable.
    label:
        Default label assigned to every detection.
    """

    threshold: int = 0
    invert: bool = False
    min_area_px: float = 100.0
    max_area_px: float | None = None
    blur_ksize: int = 5
    label: str = "object"

    def __post_init__(self) -> None:
        if self.blur_ksize < 0 or (self.blur_ksize > 0 and self.blur_ksize % 2 == 0):
            raise ValueError(
                f"blur_ksize must be 0 or a positive odd integer; got {self.blur_ksize}"
            )

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run the detection pipeline and return one :class:`Detection` per contour."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.blur_ksize > 0:
            gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)

        thresh_type = cv2.THRESH_BINARY_INV if self.invert else cv2.THRESH_BINARY
        if self.threshold == 0:
            _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, int(self.threshold), 255, thresh_type)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        h, w = gray.shape[:2]
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area_px:
                continue
            if self.max_area_px is not None and area > self.max_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            box = Box(float(x), float(y), float(bw), float(bh), label=self.label)
            mask_arr = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask_arr, [contour], -1, 255, thickness=cv2.FILLED)
            mask = Mask(data=mask_arr, label=self.label)
            detections.append(Detection(box=box, mask=mask, label=self.label))

        return detections
