"""World-unit measurement layer.

This is the *only* module that reads :class:`~visioncore.calibration.ScaleCalibration`
and emits world units (mm, mm²). Everything else stays in pixel space.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .calibration import ScaleCalibration
from .geometry import (
    distance_px,
    mask_area_px,
    mask_perimeter_px,
    min_area_rect_px,
    polygon_area_px,
    polyline_length_px,
)
from .types import Detection, Mask, Point


@dataclass(frozen=True)
class Measurement:
    """A named scalar measurement carrying its unit."""

    name: str
    value: float
    unit: str

    def __str__(self) -> str:
        return f"{self.name}: {self.value:.3f} {self.unit}"


def measure_distance(
    a: Point | tuple[float, float],
    b: Point | tuple[float, float],
    scale: ScaleCalibration,
    name: str = "distance",
) -> Measurement:
    """Distance between two points, converted to mm."""
    return Measurement(name=name, value=scale.pixels_to_mm(distance_px(a, b)), unit="mm")


def measure_polyline_length(
    points: Iterable[Point | tuple[float, float]],
    scale: ScaleCalibration,
    name: str = "length",
) -> Measurement:
    """Polyline length in mm."""
    return Measurement(name=name, value=scale.pixels_to_mm(polyline_length_px(points)), unit="mm")


def measure_polygon_area(
    points: Iterable[Point | tuple[float, float]],
    scale: ScaleCalibration,
    name: str = "area",
) -> Measurement:
    """Polygon area in mm²."""
    return Measurement(
        name=name, value=scale.pixel_area_to_mm2(polygon_area_px(points)), unit="mm^2"
    )


def measure_mask_area(mask: Mask, scale: ScaleCalibration, name: str = "area") -> Measurement:
    """Mask area in mm²."""
    return Measurement(name=name, value=scale.pixel_area_to_mm2(mask_area_px(mask)), unit="mm^2")


def measure_mask_perimeter(
    mask: Mask, scale: ScaleCalibration, name: str = "perimeter"
) -> Measurement:
    """Mask perimeter (largest contour) in mm."""
    return Measurement(name=name, value=scale.pixels_to_mm(mask_perimeter_px(mask)), unit="mm")


def measure_object_dimensions(
    detection: Detection, scale: ScaleCalibration
) -> dict[str, Measurement]:
    """Width, height, area, and (when possible) perimeter for a detected object.

    Uses the mask if present — width/height come from the minimum-area rotated
    rectangle so they reflect the object's true extent regardless of orientation.
    Falls back to the axis-aligned bounding box if no mask is set; in that case
    ``perimeter`` is omitted.

    Raises
    ------
    ValueError
        If the detection has neither a mask nor a box.
    """
    out: dict[str, Measurement] = {}

    if detection.mask is not None:
        _center, w_px, h_px, _angle = min_area_rect_px(detection.mask)
        out["width"] = Measurement("width", scale.pixels_to_mm(w_px), "mm")
        out["height"] = Measurement("height", scale.pixels_to_mm(h_px), "mm")
        out["area"] = Measurement(
            "area", scale.pixel_area_to_mm2(mask_area_px(detection.mask)), "mm^2"
        )
        out["perimeter"] = Measurement(
            "perimeter", scale.pixels_to_mm(mask_perimeter_px(detection.mask)), "mm"
        )
        return out

    if detection.box is not None:
        box = detection.box
        out["width"] = Measurement("width", scale.pixels_to_mm(box.w), "mm")
        out["height"] = Measurement("height", scale.pixels_to_mm(box.h), "mm")
        out["area"] = Measurement(
            "area", scale.pixel_area_to_mm2(box.w * box.h), "mm^2"
        )
        return out

    raise ValueError("Detection has neither a mask nor a box; nothing to measure")
