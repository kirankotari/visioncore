"""End-to-end tests for visioncore.

All tests use synthetic images so they run without a physical camera.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import visioncore as vc


def _white_rect_image(
    rect_w: int = 120,
    rect_h: int = 80,
    x: int = 200,
    y: int = 150,
    img_w: int = 640,
    img_h: int = 480,
) -> np.ndarray:
    """Black image with a single white axis-aligned rectangle drawn on it."""
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    img[y : y + rect_h, x : x + rect_w] = 255
    return img


# --- types -----------------------------------------------------------------


def test_point_distance():
    a = vc.Point(0.0, 0.0)
    b = vc.Point(3.0, 4.0)
    assert a.distance_to(b) == pytest.approx(5.0)
    assert a.as_tuple() == (0.0, 0.0)
    assert tuple(a.as_array()) == (0.0, 0.0)


def test_box_geometry():
    box = vc.Box(10.0, 20.0, 30.0, 40.0, label="x", score=0.5)
    assert box.x2 == pytest.approx(40.0)
    assert box.y2 == pytest.approx(60.0)
    assert box.center.x == pytest.approx(25.0)
    assert box.center.y == pytest.approx(40.0)
    assert box.as_xyxy() == (10.0, 20.0, 40.0, 60.0)


def test_mask_bbox_and_area():
    data = np.zeros((10, 10), dtype=np.uint8)
    data[2:5, 3:7] = 1
    mask = vc.Mask(data=data)
    assert mask.area_px == 12  # 3 * 4
    bb = mask.bbox()
    assert bb is not None
    assert (bb.x, bb.y, bb.w, bb.h) == (3.0, 2.0, 4.0, 3.0)


def test_mask_validates_ndim():
    with pytest.raises(ValueError):
        vc.Mask(data=np.zeros((4, 4, 4), dtype=np.uint8))


def test_empty_mask_bbox_is_none():
    assert vc.Mask(data=np.zeros((4, 4), dtype=np.uint8)).bbox() is None


def test_frame_shape():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    f = vc.Frame(image=img, timestamp=time.time(), index=2)
    assert f.shape == (100, 200)
    assert f.index == 2


# --- scale calibration -----------------------------------------------------


def test_scale_calibration_round_trip():
    scale = vc.calibrate_scale_from_reference((0, 0), (100, 0), known_distance_mm=50.0)
    assert scale.mm_per_pixel == pytest.approx(0.5)
    assert scale.pixels_to_mm(10.0) == pytest.approx(5.0)
    assert scale.mm_to_pixels(5.0) == pytest.approx(10.0)
    assert scale.pixel_area_to_mm2(4.0) == pytest.approx(1.0)


def test_scale_rejects_zero_or_negative():
    with pytest.raises(ValueError):
        vc.ScaleCalibration(0.0)
    with pytest.raises(ValueError):
        vc.ScaleCalibration(-1.0)


def test_scale_rejects_zero_distance():
    with pytest.raises(ValueError):
        vc.calibrate_scale_from_reference((0, 0), (10, 0), known_distance_mm=0.0)


def test_scale_rejects_coincident_points():
    with pytest.raises(ValueError):
        vc.calibrate_scale_from_reference((5, 5), (5, 5), known_distance_mm=10.0)


# --- contour detector ------------------------------------------------------


def test_contour_detector_finds_one_rectangle():
    img = _white_rect_image()
    detector = vc.ContourDetector(min_area_px=100)
    detections = detector.detect(img)
    assert len(detections) == 1
    det = detections[0]
    assert det.box is not None
    assert det.mask is not None
    # Box should match the drawn rect to within blur tolerance
    assert det.box.w == pytest.approx(120, abs=4)
    assert det.box.h == pytest.approx(80, abs=4)


def test_contour_detector_filters_by_min_area():
    img = _white_rect_image(rect_w=4, rect_h=4)
    detector = vc.ContourDetector(min_area_px=1000)
    assert detector.detect(img) == []


def test_contour_detector_invalid_blur():
    with pytest.raises(ValueError):
        vc.ContourDetector(blur_ksize=4)


# --- geometry --------------------------------------------------------------


def test_distance_px():
    assert vc.distance_px((0, 0), (3, 4)) == pytest.approx(5.0)


def test_polyline_length_px():
    assert vc.polyline_length_px([(0, 0), (3, 0), (3, 4)]) == pytest.approx(7.0)
    assert vc.polyline_length_px([(0, 0)]) == 0.0


def test_polygon_area_px():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert vc.polygon_area_px(sq) == pytest.approx(100.0)
    assert vc.polygon_area_px([(0, 0), (1, 1)]) == 0.0


def test_angle_deg_right_angle():
    assert vc.angle_deg((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)


def test_angle_deg_collinear():
    assert vc.angle_deg((1, 0), (0, 0), (-1, 0)) == pytest.approx(180.0)
    assert vc.angle_deg((1, 0), (0, 0), (1, 0)) == pytest.approx(0.0, abs=1e-6)


def test_angle_deg_zero_length_returns_nan():
    assert math.isnan(vc.angle_deg((0, 0), (0, 0), (1, 1)))
    assert math.isnan(vc.angle_deg((1, 1), (0, 0), (0, 0)))


def test_mask_area_and_perimeter():
    img = _white_rect_image(rect_w=20, rect_h=10, x=5, y=5, img_w=40, img_h=30)
    detector = vc.ContourDetector(min_area_px=10)
    det = detector.detect(img)[0]
    assert det.mask is not None
    assert vc.mask_area_px(det.mask) == pytest.approx(20 * 10, abs=10)
    perim = vc.mask_perimeter_px(det.mask)
    assert perim == pytest.approx(2 * (20 + 10), rel=0.2)


def test_min_area_rect_axis_aligned():
    img = _white_rect_image()
    detector = vc.ContourDetector(min_area_px=100)
    det = detector.detect(img)[0]
    assert det.mask is not None
    center, w, h, _angle = vc.min_area_rect_px(det.mask)
    assert w >= h
    assert w == pytest.approx(120, abs=4)
    assert h == pytest.approx(80, abs=4)
    assert center.x == pytest.approx(200 + 60, abs=2)
    assert center.y == pytest.approx(150 + 40, abs=2)


def test_min_area_rect_empty_mask_raises():
    empty = vc.Mask(data=np.zeros((20, 20), dtype=np.uint8))
    with pytest.raises(ValueError):
        vc.min_area_rect_px(empty)


# --- measure ---------------------------------------------------------------


def test_measure_distance_in_mm():
    scale = vc.ScaleCalibration(mm_per_pixel=0.5)
    m = vc.measure_distance((0, 0), (10, 0), scale)
    assert m.value == pytest.approx(5.0)
    assert m.unit == "mm"
    assert "5.000 mm" in str(m)


def test_measure_object_dimensions_mask_path():
    img = _white_rect_image()
    detector = vc.ContourDetector(min_area_px=100)
    det = detector.detect(img)[0]
    scale = vc.ScaleCalibration(mm_per_pixel=0.5)
    dims = vc.measure_object_dimensions(det, scale)
    assert set(dims.keys()) == {"width", "height", "area", "perimeter"}
    assert dims["width"].value >= dims["height"].value
    assert dims["width"].value == pytest.approx(120 * 0.5, abs=2)
    assert dims["height"].value == pytest.approx(80 * 0.5, abs=2)


def test_measure_object_dimensions_box_only_path():
    det = vc.Detection(box=vc.Box(0, 0, 100, 50, label="x"))
    scale = vc.ScaleCalibration(mm_per_pixel=0.5)
    dims = vc.measure_object_dimensions(det, scale)
    assert "perimeter" not in dims
    assert dims["width"].value == pytest.approx(50.0)
    assert dims["height"].value == pytest.approx(25.0)
    assert dims["area"].value == pytest.approx(100 * 50 * 0.25)


def test_measure_object_dimensions_requires_mask_or_box():
    det = vc.Detection()
    scale = vc.ScaleCalibration(mm_per_pixel=1.0)
    with pytest.raises(ValueError):
        vc.measure_object_dimensions(det, scale)


# --- pose ------------------------------------------------------------------


def test_manual_pose_builds_keypoints():
    mp = vc.ManualPose(points={"nose": (10.0, 20.0), "chin": (10.0, 50.0)})
    pose = mp.to_pose(score=0.9)
    assert len(pose.keypoints) == 2
    assert pose.get("nose") is not None
    assert pose.get("nose").point.x == pytest.approx(10.0)
    assert pose.get("missing") is None


def test_callable_pose_estimator_protocol():
    def fake_estimate(image: np.ndarray) -> list[vc.Pose]:
        return [vc.ManualPose({"a": (1.0, 2.0)}).to_pose()]

    est = vc.CallablePoseEstimator(fake_estimate)
    assert isinstance(est, vc.PoseEstimator)
    poses = est.estimate(np.zeros((10, 10, 3), dtype=np.uint8))
    assert len(poses) == 1 and poses[0].get("a") is not None


# --- stream / pipeline -----------------------------------------------------


def test_pipeline_chains_processors():
    def shift1(frame: vc.Frame) -> vc.Frame:
        return vc.Frame(image=frame.image + 1, timestamp=frame.timestamp, index=frame.index)

    def shift10(frame: vc.Frame) -> vc.Frame:
        return vc.Frame(image=frame.image + 10, timestamp=frame.timestamp, index=frame.index)

    pipe = vc.Pipeline(shift1).add(shift10)
    img = np.zeros((4, 4), dtype=np.int16)
    out = pipe(vc.Frame(image=img, timestamp=0.0, index=0))
    assert int(out.image[0, 0]) == 11
