
from ultralytics import YOLO
import time
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "camera_module"))

from capture import get_camera, get_frame

MODEL_PATH = "doorway_detection/doorway_seg_yolo26n.pt"

model = YOLO(MODEL_PATH, task="segment")

CONFIDENCE = 0.35

CLASS_NAMES = {
    0: "doorway",
    1: "door",
    2: "person",
    3: "window",
    4: "mirror"
}


def detect_doorways(frame):
    results = model.predict(
        source=frame,
        conf=CONFIDENCE,
        imgsz=320,
        verbose=False
    )

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label = CLASS_NAMES.get(class_id, "unknown")

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "label": label,
            "confidence": round(confidence, 2),
            "box": (x1, y1, x2, y2)
        })

    return detections


if __name__ == "__main__":
    camera = get_camera(0)

    print("VISIONX DOORWAY DETECTION STARTED")
    print("Point camera towards a door or entrance.")
    print("Press Ctrl+C to quit.")

    try:
        while True:
            frame = get_frame(camera)

            start = time.perf_counter()
            detections = detect_doorways(frame)
            elapsed = time.perf_counter() - start

            print("\n--- DETECTION RESULTS ---")

            if detections:
                for item in detections:
                    print(
                        f"{item['label'].upper()} | "
                        f"Confidence: {item['confidence']}"
                    )
            else:
                print("No doorway or door detected")

            print(f"Inference time: {elapsed:.2f} seconds")

    except KeyboardInterrupt:
        print("\nDoorway detection stopped.")

    finally:
        camera.stop()
