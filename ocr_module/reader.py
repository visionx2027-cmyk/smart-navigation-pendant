import cv2
import pytesseract

def read_text_from_frame(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    text = pytesseract.image_to_string(rgb_frame).strip()
    return text if text else None
