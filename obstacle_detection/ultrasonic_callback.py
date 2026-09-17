import lgpio
import time
import threading

TRIG = 23
ECHO = 24

chip = lgpio.gpiochip_open(0)

lgpio.gpio_claim_output(chip, TRIG, 0)
lgpio.gpio_claim_alert(chip, ECHO, lgpio.BOTH_EDGES)

rise_tick = None
distance = None
done = threading.Event()


def echo_callback(chip, gpio, level, tick):
    global rise_tick, distance

    if level == 1:
        # Rising edge
        rise_tick = tick

    elif level == 0 and rise_tick is not None:
        # Falling edge
        pulse_ns = tick - rise_tick

        # Convert nanoseconds to seconds
        pulse_seconds = pulse_ns / 1_000_000_000

        distance = (pulse_seconds * 34300) / 2

        done.set()


callback = lgpio.callback(
    chip,
    ECHO,
    lgpio.BOTH_EDGES,
    echo_callback
)


def read_distance():
    global distance, rise_tick

    distance = None
    rise_tick = None
    done.clear()

    # Trigger pulse
    lgpio.gpio_write(chip, TRIG, 0)
    time.sleep(0.05)

    lgpio.gpio_write(chip, TRIG, 1)
    time.sleep(0.00001)
    lgpio.gpio_write(chip, TRIG, 0)

    # Wait for echo
    if done.wait(0.1):
        return round(distance, 1)

    return None


print("Ultrasonic callback test")
print("Place your hand directly in front of the sensor.")

try:
    while True:
        d = read_distance()

        if d is None:
            print("TIMEOUT - no echo")
        else:
            print(f"Distance: {d} cm")

        time.sleep(0.3)

except KeyboardInterrupt:
    print("\nStopped")

finally:
    callback.cancel()
    lgpio.gpio_free(chip, TRIG)
    lgpio.gpio_free(chip, ECHO)
    lgpio.gpiochip_close(chip)
