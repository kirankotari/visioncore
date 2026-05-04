"""Live measurement demo: measure household objects (remote, spoon, pan, ...).

Calibrates against a coin of known diameter — a US quarter by default. Place
the coin flat in the same plane as the objects you want to measure, then
click two points across its diameter.

Usage
-----
::

    python examples/live_measure.py

Controls:
    c   enter calibrate mode, click two points across the coin's diameter,
        press ``c`` again to confirm
    q   quit

Reference dimensions (override ``COIN_DIAMETER_MM`` to switch):

==============  ==============
Coin            Diameter (mm)
==============  ==============
US quarter      24.26
US nickel       21.21
US dime         17.91
US penny        19.05
Euro 1 EUR      23.25
Indian 10 INR   27.00
==============  ==============
"""

from __future__ import annotations

import cv2

import visioncore as vc

COIN_DIAMETER_MM = 24.26  # US quarter; change to match the coin you have on hand
COIN_LABEL = "us-quarter"
CALIB_PROMPT = "Click both edges across the coin diameter, then press 'c' to confirm"


def main() -> None:
    detector = vc.ContourDetector(min_area_px=2000, invert=True)
    state = {
        "scale": None,           # type: vc.ScaleCalibration | None
        "calibrating": False,
        "clicks": [],            # list[tuple[int, int]]
    }

    def on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and state["calibrating"]:
            if len(state["clicks"]) < 2:
                state["clicks"].append((x, y))

    window = "visioncore live measure"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    with vc.CameraStream(source=0) as stream:
        for frame in stream.frames():
            view = frame.image.copy()

            if state["calibrating"]:
                cv2.putText(
                    view, CALIB_PROMPT, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )
                for px in state["clicks"]:
                    cv2.circle(view, px, 6, (0, 255, 255), -1)
                if len(state["clicks"]) == 2:
                    cv2.line(view, state["clicks"][0], state["clicks"][1], (0, 255, 255), 2)
            elif state["scale"] is not None:
                for det in detector.detect(frame.image):
                    if det.box is None:
                        continue
                    dims = vc.measure_object_dimensions(det, state["scale"])
                    w_mm = dims["width"].value
                    h_mm = dims["height"].value
                    x, y = int(det.box.x), int(det.box.y)
                    bw, bh = int(det.box.w), int(det.box.h)
                    cv2.rectangle(view, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                    cv2.putText(
                        view, f"{w_mm:.1f} x {h_mm:.1f} mm",
                        (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )
            else:
                cv2.putText(
                    view, "Press 'c' to calibrate against a coin", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )

            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("c"):
                if not state["calibrating"]:
                    state["calibrating"] = True
                    state["clicks"] = []
                else:
                    if len(state["clicks"]) == 2:
                        try:
                            state["scale"] = vc.calibrate_scale_from_reference(
                                state["clicks"][0],
                                state["clicks"][1],
                                COIN_DIAMETER_MM,
                                label=COIN_LABEL,
                            )
                            state["calibrating"] = False
                            print(f"Calibrated: {state['scale'].mm_per_pixel:.4f} mm/px")
                        except ValueError as exc:
                            print(f"Calibration failed: {exc}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
