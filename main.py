
import cv2
import sys
import os
import time
import threading
import queue
import select
import sys as _sys

from skimage.metrics import structural_similarity as ssim

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.append(os.path.join(BASE_DIR, "camera_module"))
sys.path.append(os.path.join(BASE_DIR, "shared"))
sys.path.append(os.path.join(BASE_DIR, "obstacle_detection"))
sys.path.append(os.path.join(BASE_DIR, "gps_module"))
sys.path.append(os.path.join(BASE_DIR, "object_detection"))
sys.path.append(os.path.join(BASE_DIR, "ocr_module"))
sys.path.append(os.path.join(BASE_DIR, "traffic_light_detection"))

# --------------------------------------------------
# MODULE IMPORTS
# --------------------------------------------------

from capture import get_camera, get_frame, save_frame
from vibration import vibrate, cleanup as vibration_cleanup
from sensor import read_distance_stable, cleanup as sensor_cleanup
from gps_reader import read_gps

from traffic_runner import (
    start_traffic_thread,
    set_traffic_frame,
    get_traffic_candidate
)

import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_recognition_module"))
import recognizer

FACE_RECENT_GRACE_SEC = 4.0
_face_state = {"last": 0}
import detector
import device_integration

from reader import read_text_from_frame

from decision_engine.decision_engine import build_candidates

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SSIM_THRESHOLD = 0.90
FORCE_REFRESH_SECONDS = 0.4

SPEAK_COOLDOWN_GLOBAL = 1.5

DEBUG_SAVE_FRAMES = True
DEBUG_SAVE_AT_FRAME_COUNTS = {10, 40, 80}

TAG_RESET_TIMEOUT = 15
MAX_REPEATS_PER_TAG = 999999

# --------------------------------------------------
# GLOBAL VARIABLES
# --------------------------------------------------

prev_frame_gray = None

last_yolo_time = 0
frame_count = 0
last_speak_time = 0

last_gps = (None, None)
latest_distance_cm = None

last_spoken_by_tag = {}
speak_count_by_tag = {}

key_queue = queue.Queue()

# --------------------------------------------------
# GPS BACKGROUND THREAD
# --------------------------------------------------

def gps_background_loop():
    global last_gps

    while True:
        try:
            last_gps = read_gps() or (None, None)
        except Exception as e:
            print(f"[GPS ERROR] {e}")

        time.sleep(1.5)

# --------------------------------------------------
# KEYBOARD LISTENER
# --------------------------------------------------

def keyboard_listener_loop():

    try:
        import termios
        import tty
    except ImportError:
        return

    if not _sys.stdin.isatty():
        return

    fd = _sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setcbreak(fd)

        while True:
            ready, _, _ = select.select(
                [_sys.stdin], [], [], 0.1
            )

            if ready:
                key = _sys.stdin.read(1)
                key_queue.put(key)

    finally:
        termios.tcsetattr(
            fd,
            termios.TCSADRAIN,
            old_settings
        )

# --------------------------------------------------
# OUTPUT AND VIBRATION CONTROL
# --------------------------------------------------

def try_speak_and_vibrate(
    tag,
    message,
    repeat_cooldown,
    vibration_pattern="off"
):

    global last_speak_time

    now = time.time()

    if now - last_speak_time < SPEAK_COOLDOWN_GLOBAL:
        return False

    if now - last_spoken_by_tag.get(tag, 0) < repeat_cooldown:
        return False

    if now - last_spoken_by_tag.get(tag, 0) > TAG_RESET_TIMEOUT:
        speak_count_by_tag[tag] = 0

    if speak_count_by_tag.get(tag, 0) >= MAX_REPEATS_PER_TAG:
        return False

    # Apply vibration
    vibrate(vibration_pattern)

    # Terminal output only -- NO VOICE
    print(
        f"[{time.strftime('%H:%M:%S')}] "
        f"{message} | vibration: {vibration_pattern}"
    )

    last_speak_time = now
    last_spoken_by_tag[tag] = now
    device_integration.report_event(tag, message, vibration_pattern, latest_distance_cm)

    speak_count_by_tag[tag] = (
        speak_count_by_tag.get(tag, 0) + 1
    )

    return True

# --------------------------------------------------
# OCR REQUEST
# --------------------------------------------------

def handle_ocr_request(frame):

    print("[OCR] Reading text from camera...")

    try:
        text = read_text_from_frame(frame)

        if text:
            print(f"[OCR RESULT] {text}")
            device_integration.send_ocr(text)
        else:
            print("[OCR] No text detected.")

    except Exception as e:
        print(f"[OCR ERROR] {e}")

# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    global prev_frame_gray
    global last_yolo_time
    global frame_count
    global latest_distance_cm

    cam = None

    try:

        cam = get_camera(0)
        device_integration.start()

        threading.Thread(
            target=gps_background_loop,
            daemon=True
        ).start()

        threading.Thread(
            target=keyboard_listener_loop,
            daemon=True
        ).start()

        start_traffic_thread()

        print("\n================================")
        print(" VISIONX SMART NAVIGATION SYSTEM")
        print("================================")
        print("Person detection: ON")
        print("All-object detection: ON")
        print("Face recognition: ON")
        print("Voice output: OFF")
        print("OCR: Press R")
        print("Quit: Press Q")
        print("================================\n")

        while True:

            # ------------------------------------------
            # CAMERA
            # ------------------------------------------

            frame = get_frame(cam)

            set_traffic_frame(frame)

            frame_count += 1
            current_time = time.time()

            if (
                DEBUG_SAVE_FRAMES
                and frame_count in DEBUG_SAVE_AT_FRAME_COUNTS
            ):
                save_frame(
                    frame,
                    f"debug_frame_{frame_count}.jpg"
                )

            # ------------------------------------------
            # KEYBOARD
            # ------------------------------------------

            while not key_queue.empty():

                key = key_queue.get_nowait()

                if key.lower() == "r":
                    handle_ocr_request(frame)

                elif key.lower() == "q":
                    raise KeyboardInterrupt

            # ------------------------------------------
            # ULTRASONIC SENSOR
            # ------------------------------------------

            try:
                distance = read_distance_stable()

                if distance is not None:
                    latest_distance_cm = distance

            except Exception as e:
                print(f"[SENSOR ERROR] {e}")

            # ------------------------------------------
            # YOLO FRAME CHANGE DETECTION
            # ------------------------------------------

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            gray_small = cv2.resize(
                gray,
                (160, 90)
            )

            should_run_yolo = (
                prev_frame_gray is None
                or ssim(prev_frame_gray, gray_small) < SSIM_THRESHOLD
                or current_time - last_yolo_time > FORCE_REFRESH_SECONDS
            )

            if should_run_yolo:

                detector.run_yolo_and_update_cache(frame)

                last_yolo_time = current_time

            prev_frame_gray = gray_small

            # ------------------------------------------
            # OBJECT DETECTION
            # FACE RECOGNITION DISABLED
            # ------------------------------------------

            object_events = detector.get_object_events()

            # Face recognition (restored): runs on every frame, like the original version
            face_events = recognizer.process_face_frame(frame, frame.shape[1])
            if face_events:
                _face_state["last"] = current_time
            face_recently_seen = (current_time - _face_state["last"]) < FACE_RECENT_GRACE_SEC

            candidates = build_candidates(
                face_events,
                object_events,
                latest_distance_cm,
                False,
                face_recently_seen=face_recently_seen
            )

            candidates = list(candidates)

            # ------------------------------------------
            # TRAFFIC LIGHT DETECTION
            # ------------------------------------------

            traffic_candidate = get_traffic_candidate(
                latest_distance_cm
            )

            if traffic_candidate:
                candidates.insert(0, traffic_candidate)

            # ------------------------------------------
            # TERMINAL OUTPUT AND VIBRATION
            # ------------------------------------------

            for (
                tag,
                message,
                repeat_cooldown,
                vibration_pattern
            ) in candidates:

                if try_speak_and_vibrate(
                    tag,
                    message,
                    repeat_cooldown,
                    vibration_pattern
                ):
                    break

            time.sleep(0.01)

    except KeyboardInterrupt:

        print("\n[VISIONX] System stopped.")

    except Exception as e:

        print(f"\n[VISIONX ERROR] {e}")
        raise

    finally:

        if cam is not None:
            device_integration.stop()
            cam.stop()

        vibration_cleanup()
        sensor_cleanup()

        print("[VISIONX] Hardware cleanup completed.")

# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
