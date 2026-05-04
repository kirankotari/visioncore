"""Pixel-space geometric primitives.

This module operates *exclusively* in pixel units. It must not import or
reference :class:`~visioncore.calibration.ScaleCalibration`. World-unit
conversion belongs in :mod:`visioncore.measure`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np

from .types import Mask, Point, points_to_array


def distance_px(a: Point | tuple[float, float], b: Point | tuple[float, float]) -> float:
    """Euclidean distance between two points, in pixels."""
    ax, ay = (a.x, a.y) if isinstance(a, Point) else (float(a[0]), float(a[1]))
    bx, by = (b.x, b.y) if isinstance(b, Point) else (float(b[0]), float(b[1]))
    return math.hypot(ax - bx, ay - by)


def polyline_length_px(points: Iterable[Point | tuple[float, float]]) -> float:
    """Sum of segment lengths along an open polyline, in pixels."""
    arr = points_to_array(points)
    if arr.shape[0] < 2:
        return 0.0
    diffs = np.diff(arr, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def polygon_area_px(points: Iterable[Point | tuple[float, float]]) -> float:
    """Signed-shoelace polygon area (absolute value), in pixels²."""
    arr = points_to_array(points)
    if arr.shape[0] < 3:
        return 0.0
    x = arr[:, 0]
    y = arr[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def angle_deg(
    a: Point | tuple[float, float],
    vertex: Point | tuple[float, float],
    c: Point | tuple[float, float],
) -> float:
    """Interior angle at ``vertex`` formed by rays to ``a`` and ``c``.

    Returns
    -------
    float
        Angle in degrees in ``[0, 180]``, or ``math.nan`` if either ray has
        zero length.
    """
    av = np.asarray(a.as_tuple() if isinstance(a, Point) else a, dtype=np.float64)
    vv = np.asarray(vertex.as_tuple() if isinstance(vertex, Point) else vertex, dtype=np.float64)
    cv_ = np.asarray(c.as_tuple() if isinstance(c, Point) else c, dtype=np.float64)
    u = av - vv
    w = cv_ - vv
    nu = float(np.linalg.norm(u))
    nw = float(np.linalg.norm(w))
    if nu == 0.0 or nw == 0.0:
        return math.nan
    cos_theta = float(np.dot(u, w) / (nu * nw))
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def mask_area_px(mask: Mask) -> float:
    """Number of foreground pixels."""
    return float(mask.area_px)


def mask_perimeter_px(mask: Mask) -> float:
    """Perimeter of the largest contour, in pixels. Returns 0 on empty mask."""
    contours, _ = cv2.findContours(mask.data, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    return float(cv2.arcLength(largest, closed=True))


def min_area_rect_px(mask: Mask) -> tuple[Point, float, float, float]:
    """Minimum-area rotated rectangle around the largest contour.

    Returns
    -------
    tuple
        ``(center, width, height, angle_deg)`` where ``width >= height``
        always — if OpenCV returned them swapped, they are swapped here and
        the angle is rotated by 90°.

    Raises
    ------
    ValueError
        If the mask contains no foreground pixels.
    """
    contours, _ = cv2.findContours(mask.data, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("min_area_rect_px requires a non-empty mask")
    largest = max(contours, key=cv2.contourArea)
    (cx, cy), (w, h), angle = cv2.minAreaRect(largest)
    if w < h:
        w, h = h, w
        angle += 90.0
    return Point(float(cx), float(cy)), float(w), float(h), float(angle)
