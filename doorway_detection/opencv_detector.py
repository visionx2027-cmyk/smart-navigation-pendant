
import cv2
import numpy as np
import sys
import os
import time

# Import existing camera module
sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "camera_module")
)

from capture import get_camera, get_frame


def detect_doorway(frame):
    """
    Experimental doorway candidate detection
    using OpenCV vertical and horizontal edges.

    This is not a safety-certified detector.
    """

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=70,
        minLineLength=70,
        maxLineGap=25
    )

    if lines is None:
        return False, "No doorway candidate"

    vertical_lines = []
    horizontal_lines = []

    for line in lines:
        x1, y1, x2, y2 = np.asarray(line).reshape(-1)[:4]

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        # Identify vertical edges
        if dy > height * 0.25 and dx < 20:
            vertical_lines.append(
                (min(x1, x2), min(y1, y2),
                 max(x1, x2), max(y1, y2))
            )

        # Identify horizontal edges
        elif dx > width * 0.20 and dy < 20:
            horizontal_lines.append(
                (min(x1, x2), min(y1, y2),
                 max(x1, x2), max(y1, y2))
            )

    # Find possible rectangular entrance structures
    for left in vertical_lines:
        for right in vertical_lines:

            lx = (left[0] + left[2]) // 2
            rx = (right[0] + right[2]) // 2

            if rx - lx < width * 0.20:
                continue

            if rx - lx > width * 0.85:
                continue

            for top in horizontal_lines:

                if min(lx, rx) <= top[0] and max(lx, rx) >= top[2]:

                    ty = (top[1] + top[3]) // 2

                    if ty < min(left[1], right[1]) + height * 0.15:
                        return True, "Possible doorway detected"

    return False, "No doorway candidate"


# Main camera testing program
if __name__ == "__main__":

    camera = get_camera(0)

    print("\n================================")
    print(" VISIONX DOORWAY DETECTION")
    print("================================")
    print("Camera started successfully.")
    print("Point camera towards a doorway.")
    print("Press Ctrl+C to stop.\n")

    previous_message = ""

    try:
        while True:

            frame = get_frame(camera)

            start_time = time.perf_counter()

            detected, message = detect_doorway(frame)

            elapsed = time.perf_counter() - start_time

            # Print only when detection status changes
            if message != previous_message:
                print(message)
                previous_message = message

            print(
                f"\rProcessing time: {elapsed:.3f} seconds",
                end="",
                flush=True
            )

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n\nDoorway detection stopped.")

    finally:
        camera.stop()
        print("Camera closed.")
