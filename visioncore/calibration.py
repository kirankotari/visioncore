"""Camera intrinsics and pixel-to-world scale calibration.

Two unrelated concepts live here:

* :class:`IntrinsicCalibration` and :func:`calibrate_intrinsics` for lens
  distortion / camera matrix from chessboard images.
* :class:`ScaleCalibration` and :func:`calibrate_scale_from_reference` for
  converting between pixels and millimeters via a known reference distance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .types import Point


@dataclass
class IntrinsicCalibration:
    """Camera intrinsics produced by :func:`calibrate_intrinsics`.

    Parameters
    ----------
    camera_matrix:
        ``3x3`` intrinsic matrix.
    dist_coeffs:
        Lens distortion coefficients as returned by OpenCV.
    image_size:
        ``(width, height)`` of images used during calibration.
    rms_error:
        RMS reprojection error reported by ``cv2.calibrateCamera``.
    """

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms_error: float

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Return ``image`` with lens distortion removed."""
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)

    def save(self, path: str | Path) -> None:
        """Persist the calibration to ``path`` via :func:`numpy.savez`."""
        path = Path(path)
        np.savez(
            path,
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            image_size=np.asarray(self.image_size, dtype=np.int64),
            rms_error=np.float64(self.rms_error),
        )

    @classmethod
    def load(cls, path: str | Path) -> IntrinsicCalibration:
        """Load a calibration previously written by :meth:`save`."""
        path = Path(path)
        with np.load(str(path)) as data:
            size = tuple(int(v) for v in data["image_size"])
            return cls(
                camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
                dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
                image_size=(size[0], size[1]),
                rms_error=float(data["rms_error"]),
            )


def calibrate_intrinsics(
    images: Sequence[np.ndarray],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> IntrinsicCalibration:
    """Calibrate a camera from chessboard images.

    Parameters
    ----------
    images:
        Sequence of BGR or grayscale frames containing the chessboard.
    pattern_size:
        Inner-corner count as ``(cols, rows)``.
    square_size_mm:
        Edge length of one chessboard square in millimeters.

    Returns
    -------
    IntrinsicCalibration

    Raises
    ------
    ValueError
        If fewer than 3 boards are detected. 10 or more is recommended for
        a useful calibration.
    """
    if not images:
        raise ValueError("calibrate_intrinsics needs at least one image")

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
    objp *= float(square_size_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for img in images:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (int(gray.shape[1]), int(gray.shape[0]))
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp.copy())
        img_points.append(refined)

    if len(obj_points) < 3:
        raise ValueError(
            f"Detected chessboard in only {len(obj_points)} image(s); "
            "need at least 3 (10+ recommended for a usable calibration)"
        )

    assert image_size is not None
    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )
    return IntrinsicCalibration(
        camera_matrix=np.asarray(K, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64),
        image_size=image_size,
        rms_error=float(rms),
    )


@dataclass
class ScaleCalibration:
    """Uniform pixel-to-millimeter scale.

    Parameters
    ----------
    mm_per_pixel:
        Strictly positive scale factor.
    reference_label:
        Free-form description of what the scale was measured against.
    intrinsic:
        Optional :class:`IntrinsicCalibration` paired with this scale.

    Raises
    ------
    ValueError
        If ``mm_per_pixel`` is not strictly positive.
    """

    mm_per_pixel: float
    reference_label: str = ""
    intrinsic: IntrinsicCalibration | None = None

    def __post_init__(self) -> None:
        if not (self.mm_per_pixel > 0):
            raise ValueError(f"mm_per_pixel must be > 0; got {self.mm_per_pixel}")

    def pixels_to_mm(self, pixels: float) -> float:
        """Convert a length in pixels to millimeters."""
        return float(pixels) * self.mm_per_pixel

    def mm_to_pixels(self, mm: float) -> float:
        """Convert a length in millimeters to pixels."""
        return float(mm) / self.mm_per_pixel

    def pixel_area_to_mm2(self, area_px: float) -> float:
        """Convert an area in pixels² to mm²."""
        return float(area_px) * (self.mm_per_pixel ** 2)


def calibrate_scale_from_reference(
    p1: Point | tuple[float, float],
    p2: Point | tuple[float, float],
    known_distance_mm: float,
    label: str = "reference",
) -> ScaleCalibration:
    """Build a :class:`ScaleCalibration` from two clicked points and a known length.

    Raises
    ------
    ValueError
        If ``known_distance_mm`` is non-positive or the two points coincide.
    """
    if not (known_distance_mm > 0):
        raise ValueError(f"known_distance_mm must be > 0; got {known_distance_mm}")

    a = p1 if isinstance(p1, Point) else Point(float(p1[0]), float(p1[1]))
    b = p2 if isinstance(p2, Point) else Point(float(p2[0]), float(p2[1]))
    px = a.distance_to(b)
    if px <= 0:
        raise ValueError("Reference points are coincident; pick two distinct points")
    return ScaleCalibration(mm_per_pixel=known_distance_mm / px, reference_label=label)
