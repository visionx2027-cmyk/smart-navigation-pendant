import lgpio
import time

TRIG = 23
ECHO = 24

chip = lgpio.gpiochip_open(0)

lgpio.gpio_claim_output(chip, TRIG, 0)
lgpio.gpio_claim_input(chip, ECHO)

try:
    for i in range(10):

        # Trigger sensor
        lgpio.gpio_write(chip, TRIG, 1)
        time.sleep(0.00001)
        lgpio.gpio_write(chip, TRIG, 0)

        # Wait for ECHO HIGH
        timeout = time.perf_counter() + 0.05

        while lgpio.gpio_read(chip, ECHO) == 0:
            if time.perf_counter() > timeout:
                print("NO ECHO")
                break
        else:
            start = time.perf_counter()

            # Wait for ECHO LOW
            timeout = time.perf_counter() + 0.05

            while lgpio.gpio_read(chip, ECHO) == 1:
                if time.perf_counter() > timeout:
                    print("ECHO TIMEOUT")
                    break
            else:
                end = time.perf_counter()

                duration = end - start
                distance = duration * 34300 / 2

                print(f"Distance: {distance:.1f} cm")

        time.sleep(1)

finally:
    lgpio.gpio_free(chip, TRIG)
    lgpio.gpio_free(chip, ECHO)
    lgpio.gpiochip_close(chip)
