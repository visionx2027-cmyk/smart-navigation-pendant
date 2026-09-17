
import cv2
import sys
import os
import time
import threading
import queue
import select
import sys as _sys
from collections import deque
from skimage.metrics import structural_similarity as ssim

sys.path.append(os.path.join(os.path.dirname(__file__), "camera_module"))
sys.path.append(os.path.join(os.path.dirname(__file__), "shared"))
sys.path.append(os.path.join(os.path.dirname(__file__), "decision_engine"))
sys.path.append(os.path.join(os.path.dirname(__file__), "obstacle_detection"))
sys.path.append(os.path.join(os.path.dirname(__file__), "gps_module"))
sys.path.append(os.path.join(os.path.dirname(__file__), "object_detection"))
sys.path.append(os.path.join(os.path.dirname(__file__), "face_recognition_module"))
sys.path.append(os.path.join(os.path.dirname(__file__), "ocr_module"))

from capture import get_camera, get_frame, save_frame
from voice import speak
from vibration import vibrate, cleanup as vibration_cleanup
from sensor import read_distance_real, cleanup as sensor_cleanup
from gps_reader import read_gps_simulated
import detector
import recognizer
from reader import read_text_from_frame
from decision_engine.decision_engine import (
    DISTANCE_HISTORY_LEN,
    is_approaching,
    build_candidates
)

SSIM_THRESHOLD = 0.90
FORCE_REFRESH_SECONDS = 0.7
FACE_EVERY_N_FRAMES = 1
SPEAK_COOLDOWN_GLOBAL = 5.0

DEBUG_SAVE_FRAMES = True
DEBUG_SAVE_AT_FRAME_COUNTS = {10, 40, 80}

prev_frame_gray = None
last_yolo_time = 0
frame_count = 0
last_speak_time = 0
last_gps = (None, None)
latest_distance_cm = None
distance_history = deque(maxlen=DISTANCE_HISTORY_LEN)
last_spoken_by_tag = {}
speak_count_by_tag = {}
last_message_by_tag = {}
MAX_REPEATS_PER_TAG = 2
last_face_seen_time = 0
FACE_RECENT_GRACE_SEC = 4.0
TAG_RESET_TIMEOUT = 15 
# Queue fed by the keyboard listener thread below. main() only ever
# reads from it -- it never blocks on stdin itself, so OCR-on-'r' can't
# stall the detection loop.
key_queue = queue.Queue()


def gps_background_loop():
    global last_gps
    while True:
        last_gps = read_gps_simulated()
        time.sleep(1.5)


def keyboard_listener_loop():
    """Reads single keypresses from the terminal without blocking and
    without needing an OpenCV display window -- works headless over SSH
    on the Pi, which is how this pendant actually runs. Falls back to
    doing nothing (rather than crashing) if stdin isn't a real terminal
    (e.g. running under a service manager / redirected input)."""
    try:
        import termios
        import tty
    except ImportError:
        # Not on a POSIX terminal (or termios unavailable) -- OCR/quit
        # via keyboard just won't be available in this environment.
        return

    if not _sys.stdin.isatty():
        return

    fd = _sys.stdin.fileno()    
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ready, _, _ = select.select([_sys.stdin], [], [], 0.1)
            if ready:
                ch = _sys.stdin.read(1)
                key_queue.put(ch)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def try_speak_and_vibrate(tag, message, repeat_cooldown, vibration_pattern="off"):
    global last_speak_time
    now = time.time()
    if (now - last_speak_time) < SPEAK_COOLDOWN_GLOBAL:
        return False
    if (now - last_spoken_by_tag.get(tag, 0)) < repeat_cooldown:
        return False
    if (now - last_spoken_by_tag.get(tag, 0)) > TAG_RESET_TIMEOUT:
        speak_count_by_tag[tag] = 0
    if speak_count_by_tag.get(tag, 0) >= MAX_REPEATS_PER_TAG:
        return False
    vibrate(vibration_pattern)
    print(f"[{time.strftime('%H:%M:%S')}] Speaking: {message} | vibration: {vibration_pattern}")    
    speak(message)
    last_speak_time = now
    last_spoken_by_tag[tag] = now
    speak_count_by_tag[tag] = speak_count_by_tag.get(tag, 0) + 1
    return True


def handle_ocr_request(frame):
    print("OCR requested -- reading text from frame...")
    try:
        text = read_text_from_frame(frame)
        print(f"[ocr debug] result: {text}")
        if text:
            speak(f"Text reads: {text}")
        else:
            speak("No text detected")
    except Exception as e:
        print(f"[ocr debug] ERROR: {e}")

def main():
    global prev_frame_gray, last_yolo_time, frame_count, latest_distance_cm,last_face_seen_time

    cam = get_camera(0)
    threading.Thread(target=gps_background_loop, daemon=True).start()
    threading.Thread(target=keyboard_listener_loop, daemon=True).start()

    print("VISIONX integrated system running. Press 'r' for OCR, 'q' to quit.")
    try:
        while True:
            frame = get_frame(cam)
            frame_count += 1
            current_time = time.time()

            if DEBUG_SAVE_FRAMES and frame_count in DEBUG_SAVE_AT_FRAME_COUNTS:
                save_frame(frame, f"debug_frame_{frame_count}.jpg")

            # --- Keyboard commands: 'r' = OCR now, 'q' = quit ---
            while not key_queue.empty():
                key = key_queue.get_nowait()
                if key == "r":
                    handle_ocr_request(frame)
                elif key == "q":
                    raise KeyboardInterrupt

            # --- Ultrasonic: fast, every loop ---
            distance = read_distance_real()
            if distance is not None:
                latest_distance_cm = distance
                distance_history.append(distance)
            approaching = is_approaching(distance_history)

            # --- SSIM gate for YOLO ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 90))
            should_run_yolo = (
                prev_frame_gray is None
                or ssim(prev_frame_gray, gray_small) < SSIM_THRESHOLD
                or (current_time - last_yolo_time) > FORCE_REFRESH_SECONDS
            )
            if should_run_yolo:
                detector.run_yolo_and_update_cache(frame)
                last_yolo_time = current_time
            prev_frame_gray = gray_small

            # --- Face recognition, independent cadence ---
            face_events = []
            if frame_count % FACE_EVERY_N_FRAMES == 0:
                face_events = recognizer.process_face_frame(frame, frame.shape[1])
            if face_events:
                last_face_seen_time = current_time
            face_recently_seen = (current_time - last_face_seen_time) < FACE_RECENT_GRACE_SEC
            object_events = detector.get_object_events()

            # ===== SINGLE DECISION LAYER =====
            candidates = build_candidates(
                face_events, object_events, latest_distance_cm, approaching,
                face_recently_seen=face_recently_seen
            )
            for tag, message, repeat_cooldown, vibration_pattern in candidates:
                if try_speak_and_vibrate(tag, message, repeat_cooldown, vibration_pattern):
                    break
            # ==================================

            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cam.stop()
        vibration_cleanup()
        sensor_cleanup()


if __name__ == "__main__":
    main()
