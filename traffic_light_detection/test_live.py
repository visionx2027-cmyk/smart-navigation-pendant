import os, sys, time, glob
from collections import deque, Counter
import cv2

PROJECT = os.path.expanduser("~/smart-navigation-pendant")

# find capture.py anywhere in the project and add its folder to the import path
matches = [p for p in glob.glob(f"{PROJECT}/**/capture.py", recursive=True)
           if "venv" not in p]
if not matches:
    sys.exit("Could not find capture.py in the project folder.")
sys.path.append(os.path.dirname(matches[0]))
print("Using", matches[0])

from capture import get_camera, get_frame
from traffic_light_detector import detect_traffic_light

cam = get_camera()
history = deque(maxlen=5)   # last 5 results, to smooth out flicker
last_saved = 0

print("Running live traffic light test. Ctrl+C to stop.")
try:
    while True:
        t0 = time.time()
        frame = get_frame(cam)

        r = detect_traffic_light(frame)
        history.append(r["state"] if r["detected"] else None)
        stable = Counter(history).most_common(1)[0][0]
        conf = r.get("confidence") or 0

        print(f"raw={r['state']}  conf={conf:.2f}  stable={stable}  "
              f"{1 / (time.time() - t0):.1f} fps")

        # save a frame whenever something is detected (max once per 2s)
        if r["detected"] and time.time() - last_saved > 2:
            cv2.imwrite(f"debug_{r['state']}_{int(time.time())}.jpg", frame)
            last_saved = time.time()
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    cam.stop()
