
"""
VISIONX - Decision Engine

Responsibilities:
- Announce people on the left, ahead, or right.
- Trigger vibration when a detected person is within 40 cm.
- Announce all other YOLO-detected objects.
- Prioritize people and navigation-related objects.
- Ignore face-recognition events.
- Do not generate generic ultrasonic STOP messages.
- Do not generate ultrasonic approaching messages.

Voice output is disabled in main.py.
This module returns terminal-display messages and vibration patterns.
"""

# Kept for compatibility with main.py
DISTANCE_HISTORY_LEN = 5

# Ultrasonic threshold for close-person vibration
CRITICAL_CM = 40

# Repeat cooldowns
REPEAT_COOLDOWN_PERSON = 3.0
REPEAT_COOLDOWN_MOVING = 4.0
REPEAT_COOLDOWN_OTHER = 5.0

# Navigation-related objects
NAVIGATION_OBJECTS = {
    "person",
    "car",
    "bus",
    "motorcycle",
    "bicycle",
}

# Direction descriptions
DIRECTION_PHRASE = {
    "left": "on your left",
    "right": "on your right",
    "center": "ahead",
}

# --------------------------------------------------
# Compatibility function
# Generic ultrasonic approaching alerts are disabled.
# --------------------------------------------------

def is_approaching(distance_history):
    return False


# --------------------------------------------------
# Distance state
# --------------------------------------------------

def distance_state(distance_cm):
    if distance_cm is None:
        return "unknown"

    if distance_cm <= CRITICAL_CM:
        return "critical"

    return "safe"


# --------------------------------------------------
# Object display name
# --------------------------------------------------

def _display_label(label):
    if not label:
        return "Object"

    # Preserve abbreviations such as TV.
    if label.lower() == "tv":
        return "TV"

    return label[0].upper() + label[1:]


# --------------------------------------------------
# Person message
# --------------------------------------------------

def _person_phrase(direction, close=False):
    direction_text = DIRECTION_PHRASE.get(
        direction,
        "nearby"
    )

    if close:
        return f"Person very close {direction_text}", "continuous"

    if direction == "center":
        return "Person ahead", "off"

    return f"Person {direction_text}", "off"


# --------------------------------------------------
# Other object message
# --------------------------------------------------

def _object_phrase(label, direction):
    display = _display_label(label)

    direction_text = DIRECTION_PHRASE.get(
        direction,
        "nearby"
    )

    return f"{display} detected {direction_text}"


# --------------------------------------------------
# Main decision function
# --------------------------------------------------

def build_candidates(
    face_events,
    object_events,
    distance_cm,
    approaching,
    face_recently_seen=False
):
    """
    Returns candidates in priority order.

    Each candidate:
        (tag, message, repeat_cooldown, vibration_pattern)

    face_events and face_recently_seen are accepted for
    compatibility but intentionally ignored.
    """

    candidates = []

    if not object_events:
        return candidates

    # --------------------------------------------------
    # Separate people, navigation objects and other objects
    # --------------------------------------------------

    person_events = []
    navigation_events = []
    other_events = []

    for event in object_events:

        raw_label = str(
            event.get("raw_label", "")
        ).lower()

        label = event.get("label", raw_label)

        direction = str(
            event.get("direction", "center")
        ).lower()

        if raw_label == "person":

            person_events.append({
                "label": label,
                "raw_label": raw_label,
                "direction": direction,
            })

        elif raw_label in NAVIGATION_OBJECTS:

            navigation_events.append({
                "label": label,
                "raw_label": raw_label,
                "direction": direction,
            })

        else:

            other_events.append({
                "label": label,
                "raw_label": raw_label,
                "direction": direction,
            })

    # --------------------------------------------------
    # Priority 1: People
    # --------------------------------------------------

    for event in person_events:

        direction = event["direction"]

        close = (
            distance_cm is not None
            and distance_cm <= CRITICAL_CM
        )

        message, vibration = _person_phrase(
            direction,
            close
        )

        tag = f"person_{direction}"

        if close:
            tag = f"person_close_{direction}"

        candidates.append((
            tag,
            message,
            REPEAT_COOLDOWN_PERSON,
            vibration,
        ))

    # --------------------------------------------------
    # Priority 2: Navigation objects
    # --------------------------------------------------

    for event in navigation_events:

        message = _object_phrase(
            event["label"],
            event["direction"]
        )

        tag = (
            f"navigation_{event['raw_label']}_"
            f"{event['direction']}"
        )

        candidates.append((
            tag,
            message,
            REPEAT_COOLDOWN_MOVING,
            "off",
        ))

    # --------------------------------------------------
    # Priority 3: All other YOLO objects
    # --------------------------------------------------

    for event in other_events:

        message = _object_phrase(
            event["label"],
            event["direction"]
        )

        tag = (
            f"object_{event['raw_label']}_"
            f"{event['direction']}"
        )

        candidates.append((
            tag,
            message,
            REPEAT_COOLDOWN_OTHER,
            "off",
        ))

    return candidates
