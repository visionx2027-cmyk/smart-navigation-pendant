"""
VISIONX extras: proximity, hand gestures and doorway alerts.

Same pattern as traffic_runner: background threads, and main.py asks for
candidate alerts shaped (tag, message, repeat_cooldown, vibration_pattern).
Change any setting below with one line.
"""
import importlib.util
import os
import statistics
import threading
import time
from collections import deque

# ------------------------- SETTINGS -------------------------
ENABLE_PROXIMITY = True
ENABLE_GESTURE = True
ENABLE_DOORWAY = True

# Gesture
GESTURE_INTERVAL = 0.25        # seconds between hand checks
GESTURE_ROTATE_180 = False     # your standalone test rotated 180; set True if main's frame is upside down
STOP_HOLD_SEC = 0.7            # OPEN PALM held this long -> says "Stop"
OK_HOLD_SEC = 0.5              # THUMBS UP held this long -> says "OK"
SOS_HOLD_SEC = 3.0             # FIST held this long -> HELP (sent to the app); long hold avoids false alarms
HAND_LOST_GRACE = 0.6          # hand may flicker this long without resetting the hold
SOS_COOLDOWN = 30.0

# Doorway
DOORWAY_INTERVAL = 1.5
DOORWAY_PREDICT_CONF = 0.10    # low, so mirrors are caught and suppressed
DOORWAY_OUT_CONF = 0.35
DOORWAY_COOLDOWN = 10.0

# Proximity (same levels as visionx_proximity)
PROX_CHECK_INTERVAL = 0.2
PROX_STABLE_COUNT = 3
PROX_MESSAGES = {
    "VERY CLOSE": "Warning! Object is very close.",
    "NEARBY": "Object is nearby.",
    "AHEAD": "Object is ahead.",
}
# ------------------------------------------------------------

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_frame = None
_started = False
_start_lock = threading.Lock()

_say = {}          # name -> dict(tag, msg, cooldown, vib, until)


def _load(name, rel_path):
    """Load a file by path so a name like 'detector' cannot clash with object_detection/detector.py."""
    spec = importlib.util.spec_from_file_location(
        "visionx_extras_" + name, os.path.join(BASE, rel_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set_say(name, tag, msg, cooldown, vib, window):
    _say[name] = {
        "tag": tag, "msg": msg, "cooldown": cooldown,
        "vib": vib, "until": time.time() + window,
    }


# ------------------------- GESTURE -------------------------
_g = {"name": None, "since": 0.0, "last_seen": 0.0, "fired": False}
_last_fire = {"sos": 0.0}


def _send_sos():
    try:
        import device_integration
        if not getattr(device_integration, "_enabled", False):
            print("[GESTURE] app link is OFF (not paired / no API address) -- HELP not sent")
            return False
        device_integration.send_sos("Help gesture: fist held")
        return True
    except Exception as e:
        print(f"[GESTURE] SOS send failed: {e}")
        return False


def _handle_gesture(gesture, now):
    if gesture in (None, "UNKNOWN"):
        if now - _g["last_seen"] > HAND_LOST_GRACE:
            _g.update(name=None, fired=False)
        return

    _g["last_seen"] = now
    if gesture != _g["name"]:
        _g.update(name=gesture, since=now, fired=False)
        return
    if _g["fired"]:
        return

    held = now - _g["since"]

    if gesture == "OPEN PALM" and held >= STOP_HOLD_SEC:
        print("[GESTURE] Open palm -> STOP")
        _set_say("stop", "gesture_stop", "Stop.", 3.0, "off", 2.0)
        _g["fired"] = True

    elif gesture == "FIST" and held >= SOS_HOLD_SEC:
        if now - _last_fire["sos"] > SOS_COOLDOWN:
            _last_fire["sos"] = now
            print("[GESTURE] Fist held -> HELP")
            if _send_sos():
                _set_say("sos", "gesture_sos", "Help requested.", SOS_COOLDOWN, "double", 6.0)
            else:
                _set_say("sos", "gesture_sos", "Help gesture detected, but the app is not connected.",
                         SOS_COOLDOWN, "double", 6.0)
        _g["fired"] = True

    elif gesture == "THUMBS UP" and held >= OK_HOLD_SEC:
        print("[GESTURE] Thumbs up -> OK")
        _set_say("ok", "gesture_ok", "OK.", 3.0, "off", 2.0)
        _g["fired"] = True


def _classify(hand):
    # same logic as your working realtime_hand.py
    import math

    def dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    extended = [hand[t].y < hand[p].y for t, p in zip(tips, pips)]

    thumb_tip = hand[4]
    thumb_mcp = hand[2]
    index_mcp = hand[5]
    pinky_mcp = hand[17]
    palm_width = dist(index_mcp, pinky_mcp)
    thumb_extended = dist(thumb_tip, index_mcp) > 0.45 * palm_width

    if all(extended) and thumb_extended:
        return "OPEN PALM"
    if not any(extended) and thumb_extended:
        return "THUMBS UP"
    if not any(extended) and not thumb_extended:
        return "FIST"
    return "OTHER GESTURE"


def _gesture_loop():
    try:
        import cv2
        import mediapipe as mp
        gd = _load("gesture_detector", os.path.join("hand_gesture", "gesture_detector.py"))
        if not os.path.exists(gd.MODEL_PATH):
            print("[GESTURE] hand_landmarker.task not found, gestures disabled")
            return
        options = gd.HandLandmarkerOptions(
            base_options=gd.BaseOptions(model_asset_path=gd.MODEL_PATH),
            running_mode=gd.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        landmarker = gd.HandLandmarker.create_from_options(options)
    except Exception as e:
        print(f"[GESTURE] could not start: {e}")
        return

    last_ts = 0
    while True:
        time.sleep(GESTURE_INTERVAL)
        frame = _frame
        if frame is None:
            continue
        try:
            img = frame.copy()
            if GESTURE_ROTATE_180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.monotonic() * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)
            gesture = None
            if result.hand_landmarks:
                gesture = _classify(result.hand_landmarks[0])
        except Exception as e:
            print(f"[GESTURE] error: {e}")
            continue
        print(f"[GESTURE dbg] hands={len(result.hand_landmarks)} gesture={gesture}", flush=True)
        if result.hand_landmarks:
            h = result.hand_landmarks[0]
            ext = [h[t].y < h[p].y for t, p in zip([8,12,16,20],[6,10,14,18])]
            print(f"   fingers_out={ext} thumb_tip_y={h[4].y:.2f} thumb_base_y={h[2].y:.2f}", flush=True)
        if result.hand_landmarks:
            h = result.hand_landmarks[0]
            ext = [h[t].y < h[p].y for t, p in zip([8,12,16,20],[6,10,14,18])]
            print(f"   fingers_out={ext} thumb_tip_y={h[4].y:.2f} thumb_base_y={h[2].y:.2f}", flush=True)
        _handle_gesture(gesture, time.time())


# ------------------------- DOORWAY -------------------------
_door_history = deque(maxlen=2)
_door_state = None
_door_time = 0.0


def _doorway_loop():
    global _door_state, _door_time
    try:
        from ultralytics import YOLO
        ms = _load("mirror_suppress", os.path.join("doorway_detection", "mirror_suppress.py"))
        model = YOLO(
            os.path.join(BASE, "doorway_detection", "doorway_seg_yolo26n.pt"),
            task="segment",
        )
    except Exception as e:
        print(f"[DOORWAY] could not start: {e}")
        return

    while True:
        time.sleep(DOORWAY_INTERVAL)
        frame = _frame
        if frame is None:
            continue
        try:
            img = frame.copy()
            width = img.shape[1]
            results = model.predict(
                source=img, conf=DOORWAY_PREDICT_CONF, imgsz=320, verbose=False
            )
            dets = ms.finalize(ms.dets_from_result(results[0]), out_conf=DOORWAY_OUT_CONF)
        except Exception as e:
            print(f"[DOORWAY] error: {e}")
            continue

        portals = [d for d in dets if d["cls"] in (0, 1)]
        if portals:
            best = max(portals, key=lambda d: d["conf"])
            cx = (best["box"][0] + best["box"][2]) / 2.0 / width
            side = "on your left" if cx < 0.35 else ("on your right" if cx > 0.65 else "ahead")
            label = "Door" if best["cls"] == 1 else "Doorway"
            _door_history.append((label, side))
        else:
            _door_history.append(None)

        # same idea as traffic: two matching checks in a row
        if len(_door_history) == 2 and _door_history[0] and _door_history[0] == _door_history[1]:
            _door_state = _door_history[0]
            _door_time = time.time()


# ------------------------- PROXIMITY -------------------------
_p = {
    "readings": deque(maxlen=5), "t": 0.0,
    "candidate": None, "counter": 0, "announced": None,
}


def _distance_level(d):
    if d < 50:
        return "VERY CLOSE"
    if d < 100:
        return "NEARBY"
    if d <= 200:
        return "AHEAD"
    return None


def _update_proximity(distance_cm):
    now = time.time()
    if distance_cm is None or distance_cm <= 0:
        return
    if now - _p["t"] < PROX_CHECK_INTERVAL:
        return
    _p["t"] = now
    _p["readings"].append(distance_cm)
    if len(_p["readings"]) < 5:
        return

    level = _distance_level(statistics.median(_p["readings"]))
    if level is None:
        _p.update(candidate=None, counter=0, announced=None)
        return
    if level == _p["candidate"]:
        _p["counter"] += 1
    else:
        _p["candidate"] = level
        _p["counter"] = 1

    if _p["counter"] >= PROX_STABLE_COUNT and level != _p["announced"]:
        _p["announced"] = level
        vib = "double" if level == "VERY CLOSE" else "off"
        _set_say("prox", "proximity_" + level.lower().replace(" ", "_"),
                 PROX_MESSAGES[level], 6.0, vib, 3.0)


# ------------------------- PUBLIC API -------------------------
def _start():
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    if ENABLE_GESTURE:
        threading.Thread(target=_gesture_loop, daemon=True).start()
    if ENABLE_DOORWAY:
        threading.Thread(target=_doorway_loop, daemon=True).start()


def set_extras_frame(frame):
    global _frame
    _frame = frame
    if not _started:
        _start()


def _active(name, now):
    s = _say.get(name)
    if s and now < s["until"]:
        return (s["tag"], s["msg"], s["cooldown"], s["vib"])
    return None


def get_extra_candidates(distance_cm=None):
    """Returns (front, back). front go before the other alerts, back go after them."""
    now = time.time()
    front, back = [], []

    if ENABLE_GESTURE:
        c = _active("sos", now)          # HELP goes first: it is an emergency
        if c:
            front.append(c)
        for name in ("stop", "ok"):      # STOP / OK go last so safety alerts speak first
            c = _active(name, now)
            if c:
                back.append(c)

    if ENABLE_DOORWAY and _door_state and now - _door_time <= 4:
        label, side = _door_state
        back.append((f"doorway_{label.lower()}_{side.replace(' ', '_')}",
                     f"{label} {side}.", DOORWAY_COOLDOWN, "off"))

    if ENABLE_PROXIMITY:
        _update_proximity(distance_cm)
        c = _active("prox", now)
        if c:
            back.append(c)

    return front, back
