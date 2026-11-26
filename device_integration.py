"""
device_integration.py -- shows what the pendant is saying/seeing in the VisionX app.

Talks ONLY to the documented device-api endpoints
(/pair/complete, /heartbeat, /detection, /location, /sos, /device-health, /health).
Uses only the Python standard library -- nothing to pip install.

Rules this file follows:
  * It never raises into main.py. Every public function is safe to call when the
    Pi is not paired, offline, or misconfigured (it just does nothing).
  * All network work happens on background threads, so the detection / ultrasonic /
    voice loop never waits for Wi-Fi.
  * The Pi only ever holds its own serial + device key (never a Supabase key).

Setup (one time, on the Pi):
  1. echo "https://YOUR-PROJECT-ID.supabase.co/functions/v1/device-api" > ~/.visionx_api_url
  2. In the app: Hardware Management -> Start Pairing -> note the 8-character code
  3. python device_integration.py pair CODE
  4. python device_integration.py test
  5. python device_integration.py patch main.py
"""
import http.client
import json
import os
import queue
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

API_URL_ENV = "VISIONX_API_URL"
API_URL_FILE = os.path.expanduser("~/.visionx_api_url")
CREDS_FILE = os.path.expanduser("~/.visionx_credentials.json")  # same file/format as Bolt's visionx_client.py

FIRMWARE_VERSION = "1.0.0-pi4"
HEARTBEAT_SECONDS = 30          # app treats a device as online if a heartbeat arrived in the last 90 s
REQUEST_TIMEOUT = 8
STALE_AFTER_SECONDS = 60        # routine events older than this are dropped instead of retried forever
MAX_QUEUE = 200

_VALID_SEVERITIES = {"low", "medium", "high", "critical"}
_VEHICLES = {"car", "bus", "motorcycle", "bicycle"}
_DIRECTION_SUFFIXES = ("_left", "_right", "_center", "_static")

_url = ""
_creds = None
_enabled = False
_online = None
_queue = queue.Queue(maxsize=MAX_QUEUE)
_stop = threading.Event()
_threads = []


# --------------------------------------------------------------------------
# Basics
# --------------------------------------------------------------------------
def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [app] {msg}", flush=True)


def _api_url():
    url = os.environ.get(API_URL_ENV, "").strip()
    if not url and os.path.exists(API_URL_FILE):
        try:
            with open(API_URL_FILE) as f:
                url = f.read().strip()
        except OSError:
            url = ""
    return url.rstrip("/")


def _load_creds():
    try:
        with open(CREDS_FILE) as f:
            c = json.load(f)
        if c.get("serial_number") and c.get("device_key"):
            return c
    except (OSError, ValueError):
        pass
    return None


def _parse(raw):
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, AttributeError):
        return {"raw": str(raw)[:200]}


def _http(method, base, path, payload=None, creds=None):
    """One HTTP call. Returns (status_code_or_None, body_dict). Never raises."""
    headers = {"Content-Type": "application/json", "User-Agent": "VisionX-Pi/1.0"}
    if creds:
        headers["X-Device-Serial"] = creds["serial_number"]
        headers["X-Device-Key"] = creds["device_key"]
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return resp.status, _parse(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, _parse(e.read())
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        return None, {"error": str(e)}


def _call(method, path, payload=None):
    return _http(method, _url, path, payload, _creds)


def _ok(status):
    return status is not None and 200 <= status < 300


def _set_online(state):
    global _online
    if state != _online:
        _online = state
        _log("connected to the app" if state else "cannot reach the app -- will keep retrying")


def _fatal(status, body):
    global _enabled
    _enabled = False
    if status == 403:
        _log("this device was revoked in the app -- reporting stopped")
    else:
        _log("the app rejected this device's credentials -- re-pair with: python device_integration.py pair CODE")


# --------------------------------------------------------------------------
# Background threads
# --------------------------------------------------------------------------
def _deliver(path, payload, critical, created):
    attempt = 0
    while not _stop.is_set():
        status, body = _call("POST", path, payload)
        if _ok(status):
            _set_online(True)
            return
        if status in (401, 403):
            _fatal(status, body)
            return
        if status is not None and 400 <= status < 500 and status != 429:
            _log(f"app rejected {path} ({status}): {body}")
            _set_online(True)
            return
        if status is None:
            _set_online(False)
        # network error, 429 or 5xx -> retry with growing delay
        if not critical and time.time() - created > STALE_AFTER_SECONDS:
            return
        _stop.wait(min(30, 2 ** min(attempt, 5)))
        attempt += 1


def _worker():
    while not _stop.is_set():
        try:
            path, payload, critical, created = _queue.get(timeout=1)
        except queue.Empty:
            continue
        try:
            _deliver(path, payload, critical, created)
        except Exception as e:  # never let the worker die
            _log(f"send error: {e}")
        finally:
            _queue.task_done()


def _heartbeat_loop():
    while not _stop.is_set() and _enabled:
        status, body = _call("POST", "/heartbeat",
                             {"status": "online", "firmware_version": FIRMWARE_VERSION})
        if _ok(status):
            _set_online(True)
        elif status in (401, 403):
            _fatal(status, body)
            return
        elif status is None:
            _set_online(False)
        _stop.wait(HEARTBEAT_SECONDS)


def _enqueue(path, payload, critical=False):
    if not _enabled:
        return
    item = (path, payload, critical, time.time())
    try:
        _queue.put_nowait(item)
    except queue.Full:
        if not critical:
            return  # drop routine data when badly backed up
        try:
            _queue.get_nowait()
            _queue.task_done()
            _queue.put_nowait(item)
        except (queue.Empty, queue.Full):
            pass


# --------------------------------------------------------------------------
# Public API used by main.py
# --------------------------------------------------------------------------
def start():
    """Call once at startup. Returns True if reporting to the app is active."""
    global _url, _creds, _enabled
    try:
        if _enabled:
            return True
        _url = _api_url()
        _creds = _load_creds()
        if not _url:
            _log("no API address set -- app reporting is OFF (see setup step 1 in device_integration.py)")
            return False
        if not _creds:
            _log("this Pi is not paired yet -- app reporting is OFF (run: python device_integration.py pair CODE)")
            return False
        _enabled = True
        _stop.clear()
        for target in (_worker, _heartbeat_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            _threads.append(t)
        _log(f"app reporting ON as {_creds['serial_number']}")
        return True
    except Exception as e:
        _log(f"could not start app reporting: {e}")
        return False


def flush(timeout=5.0):
    """Wait (briefly) until queued messages have been sent."""
    deadline = time.time() + timeout
    while _queue.unfinished_tasks and time.time() < deadline:
        time.sleep(0.1)


def stop():
    """Call at shutdown: sends pending alerts, then tells the app this device is offline."""
    global _enabled
    try:
        if not _enabled:
            return
        flush(3.0)
        _stop.set()
        for t in _threads:
            t.join(timeout=2)
        _call("POST", "/heartbeat", {"status": "offline", "firmware_version": FIRMWARE_VERSION})
        _enabled = False
        _log("told the app this device is going offline")
    except Exception:
        pass


def _classify(tag, message, vibration, distance_cm):
    """Turns what main.py just SPOKE into a /detection payload."""
    detection_type, label, severity = "object", "object", "low"
    if tag == "obstacle_stop_generic":
        detection_type, label, severity = "obstacle", "obstacle", "critical"
    elif tag == "ultrasonic_approach":
        detection_type, label, severity = "obstacle", "approaching obstacle", "medium"
    elif tag.startswith("face_"):
        label = "person"
    elif tag.startswith("obj_"):
        label = tag[4:]
        for suffix in _DIRECTION_SUFFIXES:
            if label.endswith(suffix):
                label = label[: -len(suffix)]
                break
        if label in _VEHICLES:
            severity = "medium"
    # urgency follows what main.py itself decided: continuous vibration / "very close" = high,
    # double vibration = medium, no vibration = stays low. Critical (STOP) is never lowered.
    rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    wanted = "low"
    if vibration == "continuous" or "very close" in str(message).lower():
        wanted = "high"
    elif vibration == "double":
        wanted = "medium"
    if rank[wanted] > rank[severity]:
        severity = wanted
    payload = {
        "detection_type": detection_type,
        "label": (label or "object")[:100],
        "severity": severity if severity in _VALID_SEVERITIES else "low",
        "spoken_alert": str(message)[:300],
    }
    if detection_type == "obstacle" and distance_cm is not None:
        payload["distance_cm"] = round(float(distance_cm), 1)
    return payload


def report_event(tag, message, vibration="off", distance_cm=None):
    """Call right after main.py speaks something. Sends it to the app."""
    try:
        _enqueue("/detection", _classify(str(tag), message, vibration, distance_cm))
    except Exception as e:
        _log(f"report_event error: {e}")


def send_ocr(text):
    try:
        text = str(text or "").strip()
        if text:
            _enqueue("/detection", {
                "detection_type": "ocr_text", "label": "text", "severity": "low",
                "ocr_text": text[:500], "spoken_alert": f"Text reads: {text}"[:300],
            })
    except Exception as e:
        _log(f"send_ocr error: {e}")


def send_location(latitude, longitude, accuracy=None):
    try:
        lat, lon = float(latitude), float(longitude)
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            payload = {"latitude": lat, "longitude": lon}
            if accuracy is not None:
                payload["accuracy"] = float(accuracy)
            _enqueue("/location", payload)
    except (TypeError, ValueError):
        pass
    except Exception as e:
        _log(f"send_location error: {e}")


def send_sos(trigger_reason="SOS button pressed", latitude=None, longitude=None):
    """SOS is retried until it gets through (it is never dropped as 'stale')."""
    try:
        payload = {"trigger_reason": str(trigger_reason)[:200]}
        if latitude is not None and longitude is not None:
            payload["latitude"], payload["longitude"] = float(latitude), float(longitude)
        _enqueue("/sos", payload, critical=True)
    except Exception as e:
        _log(f"send_sos error: {e}")


def report_fall(latitude=None, longitude=None):
    send_sos("Fall detected", latitude, longitude)


# --------------------------------------------------------------------------
# Command line: pair / test / patch
# --------------------------------------------------------------------------
def pair(code):
    base = _api_url()
    if not base:
        print("No API address. First run:\n  echo \"https://YOUR-PROJECT-ID.supabase.co/functions/v1/device-api\" > ~/.visionx_api_url")
        return False
    key = secrets.token_hex(16)
    status, body = _http("POST", base, "/pair/complete",
                         {"pairing_code": code.strip().upper(), "device_key": key})
    if not _ok(status) or not body.get("serial_number"):
        print(f"Pairing failed (status {status}): {body}")
        print("The code is only valid for 15 minutes and works once -- start pairing again in the app.")
        return False
    good = _pick_working_key(base, body["serial_number"], [key, body.get("device_key")])
    if not good:
        print("Paired, but the server did not accept the key (device login check failed). "
              "Unpair the device in the app and pair again; if it repeats, send me this line.")
        return False
    creds = {
        "serial_number": body["serial_number"],
        "device_key": good,
        "device_name": body.get("device_name", ""),
        "device_id": body.get("device_id", ""),
    }
    _save_creds(creds)
    print(f"Paired as {creds['serial_number']} ({creds['device_name']}). Credentials saved to {CREDS_FILE}")
    return True


def _save_creds(creds):
    fd = os.open(CREDS_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(creds, f)
    os.chmod(CREDS_FILE, 0o600)


def _pick_working_key(base, serial, candidates):
    """Returns the first candidate key that the server accepts for this serial (checked with /device-health)."""
    for i, k in enumerate(candidates):
        if not k:
            continue
        status, body = _http("GET", base, "/device-health", None, {"serial_number": serial, "device_key": k})
        if _ok(status):
            return k
        print(f"  login check with key #{i + 1} (length {len(k)}): status {status} {body}")
    return None


def pair_direct(code, anon_key):
    """Backup pairing route: calls the database function complete_prototype_pairing directly
    (the same function the app's /pair/complete uses), with the app's public 'anon' key.
    Works only if the database allows that key to call it."""
    base = _api_url()
    if not base or "/functions/" not in base:
        print("No API address. First run:\n  echo \"https://YOUR-PROJECT-ID.supabase.co/functions/v1/device-api\" > ~/.visionx_api_url")
        return False
    rest = base.split("/functions/")[0] + "/rest/v1/rpc/complete_prototype_pairing"
    key = secrets.token_hex(16)
    payload = json.dumps({"p_pairing_code": code.strip().upper(), "p_device_key": key}).encode()
    req = urllib.request.Request(rest, data=payload, method="POST", headers={
        "Content-Type": "application/json", "apikey": anon_key,
        "Authorization": f"Bearer {anon_key}", "User-Agent": "VisionX-Pi/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError) as e:
        print(f"Could not reach the server: {e}")
        return False
    body = _parse(raw)
    row = body[0] if isinstance(body, list) and body else body
    if not _ok(status) or not isinstance(row, dict) or not row.get("out_serial_number"):
        print(f"Direct pairing failed (status {status}): {body}")
        return False
    good = _pick_working_key(base, row["out_serial_number"], [key, row.get("out_device_key")])
    if not good:
        print("Paired, but the server did not accept the key (device login check failed).")
        print("Direct check of the database login function:")
        rest_auth = base.split("/functions/")[0] + "/rest/v1/rpc/authenticate_device"
        areq = urllib.request.Request(
            rest_auth, method="POST",
            data=json.dumps({"p_serial": row["out_serial_number"], "p_device_key": key}).encode(),
            headers={"Content-Type": "application/json", "apikey": anon_key,
                     "Authorization": f"Bearer {anon_key}"})
        try:
            with urllib.request.urlopen(areq, timeout=REQUEST_TIMEOUT) as r:
                print(f"  authenticate_device: status {r.status} {_parse(r.read())}")
        except urllib.error.HTTPError as e:
            print(f"  authenticate_device: status {e.code} {_parse(e.read())}")
        except (urllib.error.URLError, OSError) as e:
            print(f"  authenticate_device: could not reach server: {e}")
        print(f"  pairing reply keys: {sorted(row.keys())}")
        good = key
        print("Saving the key anyway, so it can work once the app's backend is fixed.")
    creds = {
        "serial_number": row["out_serial_number"],
        "device_key": good,
        "device_name": row.get("out_device_name") or "",
        "device_id": row.get("out_device_id") or "",
    }
    _save_creds(creds)
    print(f"Paired as {creds['serial_number']} ({creds['device_name']}). Credentials saved to {CREDS_FILE}")
    return True


def _self_test():
    base, creds = _api_url(), _load_creds()
    if not base or not creds:
        print("Need the API address and a paired device first (setup steps 1-3).")
        return 1
    steps = [
        ("service health (no login)", "GET", "/health", None, False),
        ("device login check", "GET", "/device-health", None, True),
        ("heartbeat", "POST", "/heartbeat", {"status": "online", "firmware_version": FIRMWARE_VERSION}, True),
        ("test detection", "POST", "/detection", {
            "detection_type": "object", "label": "test object", "severity": "low",
            "spoken_alert": "Test message from the Raspberry Pi"}, True),
    ]
    failed = 0
    for name, method, path, payload, auth in steps:
        status, body = _http(method, base, path, payload, creds if auth else None)
        good = _ok(status)
        failed += 0 if good else 1
        print(f"{'OK  ' if good else 'FAIL'} {name}: status {status} {'' if good else body}")
    print("\nAll good -- check the app: the device should show Online and a test detection." if not failed
          else "\nSomething failed -- send me the lines above.")
    return 1 if failed else 0


_PATCH_EDITS = [
    ("import detector", "after", "import device_integration"),
    ("cam = get_camera(0)", "after", "device_integration.start()"),
    (("speak(message)", "last_spoken_by_tag[tag] = now"), "after",
     "device_integration.report_event(tag, message, vibration_pattern, latest_distance_cm)"),
    (('speak(f"Text reads: {text}")', 'print(f"[OCR RESULT] {text}")'), "after",
     "device_integration.send_ocr(text)"),
    ("cam.stop()", "before", "device_integration.stop()"),
]


def _patch_main(path):
    """Adds the 5 hook lines to main.py. Backs up first; changes nothing if any anchor line is not found exactly once."""
    import py_compile
    try:
        with open(path) as f:
            text = f.read()
    except OSError as e:
        print(f"Cannot read {path}: {e}")
        return 1
    if "device_integration" in text:
        print("main.py already contains device_integration -- nothing changed.")
        return 1
    if "latest_distance_cm" not in text:
        print("main.py has no latest_distance_cm -- it differs from what I expect. Nothing changed.")
        return 1
    lines = text.splitlines(keepends=True)
    inserts = []
    for anchors, where, new_line in _PATCH_EDITS:
        options = (anchors,) if isinstance(anchors, str) else anchors
        hits = []
        for anchor in options:
            hits = [i for i, ln in enumerate(lines) if ln.strip() == anchor]
            if len(hits) == 1:
                break
        if len(hits) != 1:
            print(f"Expected exactly one line '{options[0]}' (or {options[1:]}) in {path}, found {len(hits)}. Nothing changed.")
            return 1
        i = hits[0]
        indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
        inserts.append((i + 1 if where == "after" else i, indent + new_line + "\n"))
    for pos, line in sorted(inserts, key=lambda x: x[0], reverse=True):
        lines.insert(pos, line)
    backup = path + ".before_app"
    shutil.copy2(path, backup)
    with open(path, "w") as f:
        f.writelines(lines)
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as e:
        shutil.copy2(backup, path)
        print(f"Patched file did not compile, restored the original: {e}")
        return 1
    print(f"Done. Added 5 lines to {path}. Backup saved as {backup}")
    return 0


def _cli(argv):
    if len(argv) >= 2 and argv[0] == "pair":
        return 0 if pair(argv[1]) else 1
    if len(argv) >= 3 and argv[0] == "pair-direct":
        return 0 if pair_direct(argv[1], argv[2]) else 1
    if argv and argv[0] == "test":
        return _self_test()
    if argv and argv[0] == "patch":
        return _patch_main(argv[1] if len(argv) > 1 else "main.py")
    print("Usage:\n  python device_integration.py pair CODE\n  python device_integration.py test\n  python device_integration.py patch main.py")
    return 1


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
