
import time
import socket
import statistics
from collections import deque

from gpiozero import DistanceSensor

# ---------------- CONFIGURATION ----------------

TRIG_PIN = 23
ECHO_PIN = 24

VOICE_HOST = "192.168.0.102"
VOICE_PORT = 5006

CHECK_INTERVAL = 0.2
STABLE_COUNT = 3

# ---------------- VOICE MESSAGES ----------------

MESSAGES = {
    "VERY CLOSE": "Warning! Object is very close.",
    "NEARBY": "Object is nearby.",
    "AHEAD": "Object is ahead."
}

# ---------------- DISTANCE LEVELS ----------------

def get_distance_level(distance_cm):

    if distance_cm < 50:
        return "VERY CLOSE"

    elif distance_cm < 100:
        return "NEARBY"

    elif distance_cm <= 200:
        return "AHEAD"

    else:
        return None


# ---------------- INITIALIZE SENSOR ----------------

sensor = DistanceSensor(
    echo=ECHO_PIN,
    trigger=TRIG_PIN,
    max_distance=4,
    queue_len=5
)

# ---------------- MAIN PROGRAM ----------------

voice_socket = None

readings = deque(maxlen=5)

current_level = None
candidate_level = None
stable_counter = 0

print("\nVISIONX PROXIMITY DETECTION STARTED")
print("Ultrasonic sensor is active.")
print("Press Ctrl+C to stop.\n")

try:

    voice_socket = socket.create_connection(
        (VOICE_HOST, VOICE_PORT),
        timeout=10
    )

    voice_socket.settimeout(None)

    print("Laptop voice connected!")

    while True:

        distance_cm = sensor.distance * 100

        readings.append(distance_cm)

        # Wait for enough readings
        if len(readings) < 5:
            time.sleep(CHECK_INTERVAL)
            continue

        # Use median to reduce fluctuating readings
        average_distance = statistics.median(readings)

        level = get_distance_level(average_distance)

        print(
            f"Distance: {average_distance:.1f} cm",
            flush=True
        )

        # No announcement beyond 200 cm
        if level is None:
            current_level = None
            candidate_level = None
            stable_counter = 0

        else:

            if level == candidate_level:
                stable_counter += 1
            else:
                candidate_level = level
                stable_counter = 1

            # Announce only after a stable level change
            if stable_counter >= STABLE_COUNT:

                if level != current_level:

                    message = MESSAGES[level]

                    voice_socket.sendall(
                        (message + "\n").encode("utf-8")
                    )

                    print(
                        "VOICE ANNOUNCEMENT:",
                        message,
                        flush=True
                    )

                    current_level = level

        time.sleep(CHECK_INTERVAL)

except KeyboardInterrupt:
    print("\nStopping VisionX proximity detection...")

except Exception as error:
    print("Error:", error)

finally:

    if voice_socket:
        voice_socket.close()

    sensor.close()

    print("Ultrasonic sensor stopped.")
