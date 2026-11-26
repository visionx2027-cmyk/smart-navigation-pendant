
import cv2
import mediapipe as mp
import math
import os
import time

# Model path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "hand_landmarker.task"
)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def classify_gesture(hand):
    # Finger tip and joint landmark indexes
    fingers = {
        "index": (8, 6),
        "middle": (12, 10),
        "ring": (16, 14),
        "pinky": (20, 18)
    }

    extended = {}

    for name, (tip, joint) in fingers.items():
        extended[name] = hand[tip].y < hand[joint].y

    # Thumb extension
    thumb_extended = (
        distance(hand[4], hand[0]) >
        distance(hand[3], hand[0]) * 1.25
    )

    # Gesture classification
    if all(extended.values()) and thumb_extended:
        return "OPEN PALM"

    if (
        thumb_extended
        and not any(extended.values())
    ):
        return "THUMBS UP"

    if (
        extended["index"]
        and extended["middle"]
        and not extended["ring"]
        and not extended["pinky"]
    ):
        return "VICTORY"

    if not any(extended.values()) and not thumb_extended:
        return "FIST"

    return "UNKNOWN"


def main():
    if not os.path.exists(MODEL_PATH):
        print("Hand Landmarker model not found!")
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    from picamera2 import Picamera2

    camera = Picamera2()
    config = camera.create_preview_configuration(
        main={"format": "RGB888", "size": (640, 480)}
    )
    camera.configure(config)
    camera.start()
    time.sleep(2)

    print("Hand Gesture Recognition Started")
    print("Press Q to stop")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                frame = camera.capture_array()

                if frame is None:
                    continue

                frame = cv2.rotate(frame, cv2.ROTATE_180)

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = int(time.monotonic() * 1000)

                result = landmarker.detect_for_video(
                    mp_image, timestamp
                )

                if result.hand_landmarks:
                    for hand in result.hand_landmarks:
                        gesture = classify_gesture(hand)

                        print("Detected Gesture:", gesture)

                        for point in hand:
                            x = int(point.x * frame.shape[1])
                            y = int(point.y * frame.shape[0])

                            cv2.circle(
                                frame, (x, y), 3,
                                (0, 255, 0), -1
                            )

                else:
                    print("No hand detected")

                # Terminal-only output; no voice or GUI
    finally:
        camera.stop()
        print("Hand Gesture Recognition Stopped")


if __name__ == "__main__":
    main()
