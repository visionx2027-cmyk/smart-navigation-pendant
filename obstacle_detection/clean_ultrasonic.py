import lgpio
import time

TRIG = 23
ECHO = 24

chip = lgpio.gpiochip_open(0)

lgpio.gpio_claim_output(chip, TRIG, 0)
lgpio.gpio_claim_input(chip, ECHO)

def read_distance():
    # Make sure trigger starts LOW
    lgpio.gpio_write(chip, TRIG, 0)
    time.sleep(0.05)

    # Send 10 us trigger pulse
    lgpio.gpio_write(chip, TRIG, 1)
    time.sleep(0.00001)
    lgpio.gpio_write(chip, TRIG, 0)

    # Wait for ECHO HIGH
    start_wait = time.monotonic()

    while lgpio.gpio_read(chip, ECHO) == 0:
        if time.monotonic() - start_wait > 0.1:
            return None

    # ECHO just became HIGH
    start = time.monotonic_ns()

    # Wait for ECHO LOW
    while lgpio.gpio_read(chip, ECHO) == 1:
        if time.monotonic() - start_wait > 0.1:
            return None

    # ECHO just became LOW
    end = time.monotonic_ns()

    # Convert nanoseconds to seconds
    elapsed = (end - start) / 1_000_000_000

    distance = (elapsed * 34300) / 2

    return round(distance, 1)


print("Ultrasonic test started")
print("Place your hand directly in front of the two round sensors.")

try:
    while True:
        distance = read_distance()

        if distance is None:
            print("TIMEOUT - no ECHO received")
        else:
            print(f"Distance: {distance} cm")

        time.sleep(0.3)

except KeyboardInterrupt:
    print("\nStopped")

finally:
    lgpio.gpio_free(chip, TRIG)
    lgpio.gpio_free(chip, ECHO)
    lgpio.gpiochip_close(chip)
