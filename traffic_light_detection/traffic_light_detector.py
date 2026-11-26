"""
Traffic light recognition module.
Stage 1 (localization): reuses the existing YOLOv8 model already
loaded for object_detection -- COCO class "traffic light" needs no
extra training.
Stage 2 (state classification): plain HSV color analysis within the
detected region -- red/yellow/green, no dataset or training needed.

Exposes: detect_traffic_light(frame) -> dict
"""
import cv2
import numpy as np
from ultralytics import YOLO

# Reuses a YOLOv8 model just like object_detection/detector.py does.
# If you want to share the SAME loaded model instance as your existing
# detector (to avoid loading it twice / using extra RAM), see the
# integration note at the bottom of this file.
model = YOLO("yolov8s.pt")

TRAFFIC_LIGHT_CONF = 0.35   # confidence floor for the YOLO detection itself
MIN_PIXELS_FOR_COLOR = 30   # ignore color regions too small to be reliable

# HSV color ranges -- red wraps around 0/180 in OpenCV's hue space,
# so red needs two ranges.
COLOR_RANGES = {
    "RED": [
        (np.array([0, 70, 50]),   np.array([10, 255, 255])),
        (np.array([170, 70, 50]), np.array([180, 255, 255])),
    ],
    "YELLOW": [
        (np.array([15, 70, 50]),  np.array([35, 255, 255])),
    ],
    "GREEN": [
        (np.array([40, 70, 50]),  np.array([90, 255, 255])),
    ],
}


def _count_color_pixels(hsv_crop, ranges):
    total = 0
    for lower, upper in ranges:
        mask = cv2.inRange(hsv_crop, lower, upper)
        total += cv2.countNonZero(mask)
    return total


def _classify_state(bgr_crop):
    """
    Splits the cropped traffic-light region into three horizontal
    thirds (top/middle/bottom -- standard red/yellow/green layout)
    and checks which third has the strongest matching color signal.
    This is more robust than scanning the whole crop at once, since
    it uses the traffic light's own physical layout as a hint.
    """
    h, w = bgr_crop.shape[:2]
    if h < 6 or w < 6:
        return None, 0.0

    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    third = h // 3
    regions = {
        "RED":    hsv[0:third, :],
        "YELLOW": hsv[third:2*third, :],
        "GREEN":  hsv[2*third:h, :],
    }

    scores = {}
    for state, region in regions.items():
        pixels = _count_color_pixels(region, COLOR_RANGES[state])
        scores[state] = pixels

    best_state = max(scores, key=scores.get)
    best_score = scores[best_state]

    if best_score < MIN_PIXELS_FOR_COLOR:
        return None, 0.0

    total_checked = sum(scores.values()) + 1  # avoid divide-by-zero
    confidence = round(best_score / total_checked, 2)
    return best_state, confidence


def detect_traffic_light(frame):
    """
    Main entry point. Takes a BGR frame (same format as the rest of
    your pipeline uses), returns a clean result dict:

    {"detected": True,  "state": "RED", "confidence": 0.78}
    {"detected": False, "state": None,  "confidence": 0.0}
    """
    results = model(frame, conf=TRAFFIC_LIGHT_CONF, verbose=False)
    boxes = results[0].boxes

    best_result = {"detected": False, "state": None, "confidence": 0.0}

    for box in boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        if label != "traffic light":
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(x1, 0), max(y1, 0)
        crop = frame[y1:y2, x1:x2]

        state, confidence = _classify_state(crop)
        if state is not None and confidence > best_result["confidence"]:
            best_result = {
                "detected": True,
                "state": state,
                "confidence": confidence,
            }

    return best_result


# ------------------------------------------------------------------
# INTEGRATION NOTE (for later -- do not act on this yet):
# Your object_detection/detector.py already loads a YOLOv8 model and
# already sees "traffic light" as a detection. Once this module is
# tested and working standalone, the efficient integration is to
# reuse detector.py's existing detection_cache instead of running
# YOLO a second time here -- avoids doubling your Pi's CPU load.
# We will do that step separately, after this module works alone.
# ------------------------------------------------------------------
