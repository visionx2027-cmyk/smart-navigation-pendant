"""
Standalone test for traffic_light_detector.py -- works on static
images, no camera or Pi hardware needed. Run this first.
"""
import cv2
import os
import sys

sys.path.append(os.path.dirname(__file__))
from traffic_light_detector import detect_traffic_light

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_images")


def test_on_image(image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Could not read image: {image_path}")
        return
    result = detect_traffic_light(frame)
    print(f"{os.path.basename(image_path)}: {result}")


if __name__ == "__main__":
    if not os.path.isdir(SAMPLE_DIR):
        print(f"Create {SAMPLE_DIR} and add some traffic light test images first.")
        sys.exit(1)

    images = [f for f in os.listdir(SAMPLE_DIR)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not images:
        print(f"No images found in {SAMPLE_DIR}. Add some .jpg/.png test images.")
        sys.exit(1)

    for img_name in images:
        test_on_image(os.path.join(SAMPLE_DIR, img_name))
