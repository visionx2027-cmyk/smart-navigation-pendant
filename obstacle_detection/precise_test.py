import lgpio
import time

TRIG = 23
ECHO = 24

chip = lgpio.gpiochip_open(0)

lgpio.gpio_claim_output(chip, TRIG, 0)
lgpio.gpio_claim_alert(chip, ECHO, lgpio.BOTH_EDGES)

rise_time = None
distance = None

def echo_callback(chip, gpio, level, timestamp):
    global rise_time, distance

    if level == 1:
        rise_time = timestamp

    elif level == 0 and rise_time is not None:
        pulse_time = (timestamp - rise_time) / 1_000_000_000
        distance = (pulse_time * 34300) / 2
        rise_time = None

cb = lgpio.callback(chip, ECHO, lgpio.BOTH_EDGES, echo_callback)

try:
    for i in range(10):

        distance = None

        # Trigger pulse
        lgpio.gpio_write(chip, TRIG, 1)
        time.sleep(0.00001)
        lgpio.gpio_write(chip, TRIG, 0)

        # Wait for echo
        time.sleep(0.1)

        if distance is not None:
            print(f"Distance: {distance:.1f} cm")
        else:
            print("NO ECHO")

        time.sleep(1)

finally:
    cb.cancel()
    lgpio.gpio_free(chip, TRIG)
    lgpio.gpio_free(chip, ECHO)
    lgpio.gpiochip_close(chip)
