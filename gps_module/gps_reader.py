import time
import random
import serial
import pynmea2

USE_REAL_GPS = True

_ser = None
_last_fix = None


def read_gps_simulated():
    latitude = round(random.uniform(12.90, 13.05), 6)
    longitude = round(random.uniform(77.55, 77.70), 6)
    return latitude, longitude


def _get_port():
    global _ser
    if _ser is None or not _ser.is_open:
        _ser = serial.Serial("/dev/serial0", baudrate=9600, timeout=0.2)
    return _ser


def read_gps_real(timeout=1.0):
    """Return the first valid GPS fix received before timeout, otherwise None."""
    try:
        ser = _get_port()
    except serial.SerialException as exc:
        print(f"[GPS] Cannot open serial port: {exc}")
        return None

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            if line.startswith(("$GPGGA", "$GNGGA")):
                msg = pynmea2.parse(line)
                if int(msg.gps_qual or 0) > 0:
                    return round(msg.latitude, 6), round(msg.longitude, 6)
        except (pynmea2.ParseError, serial.SerialException, ValueError):
            continue

    return None


def read_gps():
    global _last_fix
    if not USE_REAL_GPS:
        return read_gps_simulated()

    pos = read_gps_real(timeout=1.0)
    if pos is not None:
        _last_fix = pos
    return _last_fix


def read_gps_demo():
    pos = read_gps()
    if pos is not None:
        return pos

    print("[GPS] No satellite fix, showing SIMULATED coordinates")
    return read_gps_simulated()


if __name__ == "__main__":
    print("GPS test. Press Ctrl+C to stop.")
    try:
        while True:
            pos = read_gps_real(timeout=1.0)
            print(pos if pos is not None else "No GPS fix yet")
    except KeyboardInterrupt:
        print("\nGPS test stopped.")
    finally:
        if _ser is not None and _ser.is_open:
            _ser.close()
