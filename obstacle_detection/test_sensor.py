"""
Standalone HC-SR04 ultrasonic sensor test — bypasses camera/YOLO/face
recognition entirely. Just prints raw distance readings once a second
so you can confirm the sensor is tracking real-world distance.

Usage:
    python3 test_sensor.py

While it's running, move your hand/an object to a few known distances
(e.g. 20cm, 50cm, 100cm, then move it away) and check whether the
printed numbers actually track what you're doing.

This first tries to reuse your existing sensor.py (so it tests the
exact same code path main.py uses). If that import fails for any
reason, it falls back to a raw lgpio HC-SR04 read so you can still
test the hardware directly.
"""

import sys
import time

# --- Attempt 1: reuse your actual sensor.py ---------------------------------
try:
    import sensor  # your existing module

    print("Using sensor.py's own read function.\n")

    # Try common function names — adjust this line if yours is named
    # differently (check sensor.py for the actual function name).
    read_fn = None
    for name in ("get_distance", "read_distance", "measure_distance", "get_distance_cm", "read_distance_real"):
        if hasattr(sensor, name):
            read_fn = getattr(sensor, name)
            print(f"Found and using sensor.{name}()")
            break

    if read_fn is None:
        print("Could not find a distance-reading function in sensor.py.")
        print("Open sensor.py and check the function name, then edit this")
        print("script's 'read_fn' lookup list above to match it.")
        sys.exit(1)

    print("Reading once per second. Press Ctrl+C to stop.\n")
    while True:
        try:
            dist = read_fn()
            print(f"Distance: {dist} cm")
        except Exception as e:
            print(f"Read error: {e}")
        time.sleep(1)

except ImportError:
    print("Could not import sensor.py — falling back to raw lgpio HC-SR04 read.")
    print("EDIT THE TRIG_PIN / ECHO_PIN BELOW to match your actual wiring")
    print("(check sensor.py for the GPIO pin numbers it uses).\n")

    import lgpio

    TRIG_PIN = 23  # <-- CHANGE to match your wiring / sensor.py
    ECHO_PIN = 24  # <-- CHANGE to match your wiring / sensor.py

    h = lgpio.gpiochip_open(0)
    lgpio.gpio_claim_output(h, TRIG_PIN)
    lgpio.gpio_claim_input(h, ECHO_PIN)

    def read_raw_distance_cm(timeout=0.05):
        # Send 10us trigger pulse
        lgpio.gpio_write(h, TRIG_PIN, 0)
        time.sleep(0.000002)
        lgpio.gpio_write(h, TRIG_PIN, 1)
        time.sleep(0.00001)
        lgpio.gpio_write(h, TRIG_PIN, 0)

        start_wait = time.time()
        pulse_start = None
        while lgpio.gpio_read(h, ECHO_PIN) == 0:
            pulse_start = time.time()
            if pulse_start - start_wait > timeout:
                return None  # timed out waiting for echo to go high

        pulse_end = None
        start_wait = time.time()
        while lgpio.gpio_read(h, ECHO_PIN) == 1:
            pulse_end = time.time()
            if pulse_end - start_wait > timeout:
                return None  # timed out waiting for echo to go low

        if pulse_start is None or pulse_end is None:
            return None

        duration = pulse_end - pulse_start
        distance_cm = (duration * 34300) / 2  # speed of sound ~343 m/s
        return round(distance_cm, 1)

    print("Reading once per second. Press Ctrl+C to stop.\n")
    try:
        while True:
            d = read_raw_distance_cm()
            if d is None:
                print("Distance: no echo / timeout")
            else:
                print(f"Distance: {d} cm")
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        lgpio.gpiochip_close(h)
