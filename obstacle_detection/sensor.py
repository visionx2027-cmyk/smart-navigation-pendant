import lgpio
import time

TRIG_PIN = 23
ECHO_PIN = 24

chip = lgpio.gpiochip_open(0)
lgpio.gpio_claim_output(chip, TRIG_PIN, 0)
lgpio.gpio_claim_input(chip, ECHO_PIN)


def read_distance_real(timeout=0.04):
    # Send 10 microsecond trigger pulse
    lgpio.gpio_write(chip, TRIG_PIN, 1)
    time.sleep(0.00001)
    lgpio.gpio_write(chip, TRIG_PIN, 0)

    start_wait = time.time()
    # Wait for echo to become HIGH
    while lgpio.gpio_read(chip, ECHO_PIN) == 0:
        if time.time() - start_wait > timeout:
            return None

    start_time = time.time()
    # Wait for echo to become LOW
    while lgpio.gpio_read(chip, ECHO_PIN) == 1:
        if time.time() - start_time > timeout:
            return None

    elapsed = time.time() - start_time
    distance_cm = (elapsed * 34300) / 2
    if distance_cm > 400 or distance_cm < 20:
        return None
    return round(distance_cm, 1)


def read_distance_stable(samples=5, max_spread_cm=30):
    """Takes several quick readings and returns the median, rejecting
    the whole batch if readings disagree too much -- a sign of a noisy
    or unstable ECHO signal rather than a real, consistent obstacle.
    This is what main.py should call instead of read_distance_real()
    directly, so a single bad sample can never trigger a false STOP."""
    readings = []
    for _ in range(samples):
        d = read_distance_real()
        if d is not None:
            readings.append(d)
        time.sleep(0.005)

    if len(readings) < 3:
        return None

    readings.sort()
    spread = readings[-1] - readings[0]
    if spread > max_spread_cm:
        return None

    mid = len(readings) // 2
    return readings[mid]


def cleanup():
    lgpio.gpio_free(chip, TRIG_PIN)
    lgpio.gpio_free(chip, ECHO_PIN)
    lgpio.gpiochip_close(chip)



