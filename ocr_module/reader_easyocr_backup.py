"""Extracted, importable OCR — no camera, no loop, no keypress wait."""
import cv2
import easyocr

reader = easyocr.Reader(['en'])

DEBUG_OCR = True


def read_text_from_frame(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = reader.readtext(rgb_frame)

    if DEBUG_OCR:
        print(f"[ocr debug] raw results count: {len(results)}")
        for (_, t, c) in results:
            print(f"[ocr debug]   text='{t}' confidence={c:.2f}")

    text = " ".join([t for (_, t, c) in results if c > 0.2])
    return text if text else None
