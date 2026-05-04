"""visioncore — camera-based dimensional measurement on live video streams.

Public API. All other module paths should be considered internal.
"""

from __future__ import annotations

from .__about__ import __version__
from .calibration import (
    IntrinsicCalibration,
    ScaleCalibration,
    calibrate_intrinsics,
    calibrate_scale_from_reference,
)
from .detection import ContourDetector, Detector
from .geometry import (
    angle_deg,
    distance_px,
    mask_area_px,
    mask_perimeter_px,
    min_area_rect_px,
    polygon_area_px,
    polyline_length_px,
)
from .measure import (
    Measurement,
    measure_distance,
    measure_mask_area,
    measure_mask_perimeter,
    measure_object_dimensions,
    measure_polygon_area,
    measure_polyline_length,
)
from .pose import CallablePoseEstimator, ManualPose, PoseEstimator
from .stream import CameraStream, FrameProcessor, Pipeline, UndistortProcessor, run
from .types import (
    Box,
    Detection,
    Frame,
    Keypoint,
    Mask,
    Point,
    Pose,
    points_to_array,
)

__all__ = [
    "__version__",
    # types
    "Point",
    "Box",
    "Mask",
    "Keypoint",
    "Pose",
    "Detection",
    "Frame",
    "points_to_array",
    # calibration
    "IntrinsicCalibration",
    "calibrate_intrinsics",
    "ScaleCalibration",
    "calibrate_scale_from_reference",
    # detection
    "Detector",
    "ContourDetector",
    # pose
    "PoseEstimator",
    "CallablePoseEstimator",
    "ManualPose",
    # geometry
    "distance_px",
    "polyline_length_px",
    "polygon_area_px",
    "angle_deg",
    "mask_area_px",
    "mask_perimeter_px",
    "min_area_rect_px",
    # measure
    "Measurement",
    "measure_distance",
    "measure_polyline_length",
    "measure_polygon_area",
    "measure_mask_area",
    "measure_mask_perimeter",
    "measure_object_dimensions",
    # stream
    "FrameProcessor",
    "CameraStream",
    "UndistortProcessor",
    "Pipeline",
    "run",
]
