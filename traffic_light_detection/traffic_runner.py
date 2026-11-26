import threading, time
from collections import deque
from traffic_light_detector import detect_traffic_light

INTERVAL = 1.5
_frame = None
_history = deque(maxlen=2)
_state = None
_state_time = 0

MESSAGES = {
    "RED": ("Red light. Stop.", "double"),
    "YELLOW": ("Yellow light. Be careful.", "double"),
    "GREEN": ("Green light ahead. Check surroundings before crossing.", "off"),
}


def set_traffic_frame(frame):
    global _frame
    _frame = frame


def _loop():
    global _state, _state_time
    while True:
        time.sleep(INTERVAL)
        frame = _frame
        if frame is None:
            continue
        try:
            r = detect_traffic_light(frame.copy())
        except Exception as e:
            print(f"[traffic] error: {e}")
            continue
        if r["detected"] and (r.get("confidence") or 0) >= 0.6:
            _history.append(r["state"])
        else:
            _history.append(None)
        if len(_history) == 2 and _history[0] and _history[0] == _history[1]:
            _state = _history[0]
            _state_time = time.time()


def start_traffic_thread():
    threading.Thread(target=_loop, daemon=True).start()


def get_traffic_candidate(distance_cm=None):
    if distance_cm is not None and distance_cm <= 30:
        return None
    if _state is None or time.time() - _state_time > 4:
        return None
    msg, vib = MESSAGES[_state]
    return (f"traffic_{_state}", msg, 8.0, vib)
