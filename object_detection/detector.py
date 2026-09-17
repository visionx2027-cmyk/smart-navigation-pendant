"""
Extracted, importable core of object detection — no camera, no loop, no
speak() calls. object_detection/main.py is untouched and still works
standalone; this file is what root main.py imports instead.

IMPORTANT: this file does NOT restrict which classes get detected.
Every class YOLO/COCO supports (person, car, bottle, cell phone, chair,
watch, etc.) is cached if it clears its confidence threshold. Deciding
what's actually spoken and in what order is the decision engine's job,
not this file's. This file only answers WHAT and WHERE.
"""
from ultralytics import YOLO
from collections import deque

model = YOLO("yolov8s.pt")

LEFT_ZONE_END = 1 / 3
RIGHT_ZONE_START = 2 / 3

# Classes treated as moving navigation hazards -- this ONLY affects
# priority tagging (is_nav) in the output, never whether something gets
# detected in the first place.
NAVIGATION_OBJECTS = {"person", "car", "bus", "motorcycle", "bicycle"}

# Friendly rename for classes whose raw COCO name doesn't match spoken
# spec (e.g. "dining table" -> "table", "tv" -> "TV" so it doesn't get
# capitalized down to "Tv" by the decision engine's display logic).
LABEL_DISPLAY_NAME = {
    "dining table": "table",
    "tv": "TV",
}

# Per-class confidence gate. Nav objects (especially "person") get a
# lower bar because real-world confidence for a person swings a lot more
# than for compact static objects (pose, distance, cropping, lighting).
# Everything else uses DEFAULT_CONF. This is what keeps low-res
# misclassifications (train/tie/cat) out WITHOUT hiding real classes --
# it's a confidence filter, not a class allowlist.
CONF_THRESHOLDS = {
    "person": 0.35,
    "car": 0.4,
    "bus": 0.4,
    "motorcycle": 0.4,
    "bicycle": 0.4,
}
DEFAULT_CONF = 0.45

# Print every raw detection + confidence before filtering, so you can
# verify what the model actually sees during your review demo.
DEBUG_PRINT_RAW_DETECTIONS = False

size_history = {}
detection_cache = {}


def get_direction(center_x, frame_width):
    if center_x < frame_width * LEFT_ZONE_END:
        return "left"
    elif center_x > frame_width * RIGHT_ZONE_START:
        return "right"
    return "center"


def run_yolo_and_update_cache(frame):
    # Run at a low base confidence -- our own per-class thresholds below
    # do the real filtering, class by class, instead of one blanket cut.
    results = model(frame, conf=0.25, verbose=False)
    boxes = results[0].boxes
    frame_width = frame.shape[1]
    seen_labels = set()

    for box in boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        conf = float(box.conf[0])

        if DEBUG_PRINT_RAW_DETECTIONS:
            print(f"[yolo raw] {label}: {conf:.2f}")

        threshold = CONF_THRESHOLDS.get(label, DEFAULT_CONF)
        if conf < threshold:
            continue

        x1, y1, x2, y2 = box.xyxy[0]
        center_x = float((x1 + x2) / 2)
        box_width = float(x2 - x1)
        direction = get_direction(center_x, frame_width)

        # smoothed_size is retained for possible future use (e.g. scaling
        # vibration intensity) but is NEVER used to estimate distance --
        # ultrasonic is the only source of real distance in this system.
        relative_size = box_width / frame_width
        if label not in size_history:
            size_history[label] = deque(maxlen=5)
        size_history[label].append(relative_size)
        smoothed_size = sum(size_history[label]) / len(size_history[label])

        detection_cache[label] = {
            "direction": direction,
            "confidence": conf,
            "smoothed_size": smoothed_size,
        }
        seen_labels.add(label)

    for label in list(detection_cache.keys()):
        if label not in seen_labels:
            del detection_cache[label]
            size_history.pop(label, None)

    return results


def get_object_events():
    """Returns every currently cached detection -- ALL classes, not just
    navigation ones. is_nav just tags which ones are safety-relevant
    moving hazards; the decision engine uses that tag to prioritize, not
    to filter."""
    events = []
    for label, data in detection_cache.items():
        events.append({
            "label": LABEL_DISPLAY_NAME.get(label, label),
            "raw_label": label,
            "direction": data["direction"],
            "is_nav": label in NAVIGATION_OBJECTS,
        })
    return events
