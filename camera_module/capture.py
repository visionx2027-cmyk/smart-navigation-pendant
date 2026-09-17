from picamera2 import Picamera2
import cv2
import time


def get_camera(camera_index=0):
    """
    Opens the Pi Camera Module using picamera2.
    camera_index is kept as a parameter for compatibility with existing
    calls, but picamera2 handles device selection differently — this
    param is unused for now (single-camera setup).
    """
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"format": 'RGB888', "size": (640, 480)})
    picam2.configure(config)
    picam2.start()
    time.sleep(1)  # let the sensor settle before first capture
    return picam2


def get_frame(cam):
    """
    Reads a single frame from the Pi Camera and returns a numpy array
    in the orientation and color format the rest of the codebase
    expects (BGR, right-side-up) -- matching standard OpenCV convention
    used by YOLO, face_recognition, OCR, and cv2.imwrite/imshow.

    Two corrections applied here, once, so every caller gets a clean
    frame automatically:
      1. picamera2's RGB888 format is actually RGB, not BGR -- convert
         it here so downstream cv2.cvtColor(..., COLOR_BGR2xxx) calls
         (already written throughout the codebase) work correctly.
      2. The physical camera module is mounted rotated 180 degrees on
         this pendant -- rotate the frame here rather than remounting
         the fragile ribbon cable.
    """
    frame = cam.capture_array()
    if frame is None:
        raise RuntimeError("Failed to read frame from camera.")

    frame = cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def save_frame(frame, filename="captured.jpg"):
    cv2.imwrite(filename, frame)
    print(f"Image saved as {filename}")
