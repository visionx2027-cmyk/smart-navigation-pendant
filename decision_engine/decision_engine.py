"""
Single decision layer for VISIONX.

Answers: given everything the camera (YOLO + face recognition) and the
ultrasonic sensor currently see, what ONE thing should be spoken this
cycle, and how urgently?

Design:
- YOLO says WHAT + WHERE. It does NOT decide distance.
- Ultrasonic says HOW FAR (real physical distance, cm).
- Face recognition says WHO, when a person is present.
- This file combines all three into a ranked candidate list, priority
  first. main.py tries each candidate in order and speaks the first one
  not currently on cooldown -- so lower-priority detections still get
  their turn once the higher ones cool down, instead of being silenced
  forever.

Priority order (top to bottom):
    1. Critical obstacle (ultrasonic) -- ALWAYS the generic
       "STOP. Obstacle very close." message. This does not get
       personalized by what YOLO/face recognition sees -- when it's
       critical, the danger message is the same regardless of what's
       nearby. This is what makes "critical obstacle" the top tier
       instead of a flavor on top of the person tier.
    2. Recognized person
    3. Unknown / unrecognized person (includes the "no face available"
       plain "Person" fallback)
    4. Moving hazard: car / bus / motorcycle / bicycle
    5. Every other detected object (bottle, cell phone, chair, TV,
       watch, ...) -- always included, never dropped, just lowest
       priority.
    6. Ultrasonic "getting closer" fallback, when nothing above already
       covers the obstacle and there's a real sustained approach.

Vibration: the real hardware (vibration.py) only supports three flat
patterns -- "off" | "double" | "continuous" -- via a single motor.
There is no directional vibration hardware, so direction only ever
affects the SPOKEN message, never the vibration pattern.
"""
from collections import deque

DIRECTION_PHRASE = {"left": "on your left", "right": "on your right", "center": "ahead"}

# --- Distance thresholds (ultrasonic-driven, NOT bounding-box size) ---
CRITICAL_CM = 40    # stop-level danger
WARNING_CM = 60    # "very close" but not stop-level

# --- Ultrasonic trend history for "getting closer" detection ---
DISTANCE_HISTORY_LEN = 5
APPROACH_DROP_THRESHOLD_CM = 20
NOISE_TOLERANCE_CM = 2

# --- Per-tag repeat cooldowns: how long before the SAME message can
# repeat. This is what turns "everything fires every second" into a
# clean rotating queue -- once the top item is on cooldown, the next
# priority tier gets its turn. ---
REPEAT_COOLDOWN_CRITICAL = 2.0     # STOP warnings
REPEAT_COOLDOWN_PERSON = 5.0       # known/unknown/generic person
REPEAT_COOLDOWN_MOVING = 5.0       # car/bus/motorcycle/bicycle
REPEAT_COOLDOWN_OTHER = 8.0        # everything else (bottle, chair, etc.)
REPEAT_COOLDOWN_APPROACH = 5.0

# Maps ultrasonic distance_state -> the ONLY vibration patterns the real
# hardware supports. No directional variants exist.
VIBRATION_FOR_STATE = {
    "critical": "continuous",
    "warning": "double",
    "safe": "off",
    "unknown": "off",
}

# Names used for the two "not a confidently-identified individual" cases.
# Kept as constants so the phrase builder can tell them apart from a real
# recognized name without any extra flag.
UNKNOWN_PERSON_LABEL = "Unknown person"
GENERIC_PERSON_LABEL = "Person"


def is_approaching(distance_history: deque) -> bool:
    """True only on a real, sustained decreasing trend across the
    rolling window -- not one low reading, not sensor noise."""
    if len(distance_history) < DISTANCE_HISTORY_LEN:
        return False
    values = list(distance_history)
    net_drop = values[0] - values[-1]
    if net_drop < APPROACH_DROP_THRESHOLD_CM:
        return False
    decreasing_steps = sum(
        1 for i in range(1, len(values))
        if values[i] < values[i - 1] - NOISE_TOLERANCE_CM
    )
    return decreasing_steps >= (len(values) - 2)


def distance_state(distance_cm):
    """SAFE / WARNING / CRITICAL / UNKNOWN, driven only by ultrasonic."""
    if distance_cm is None:
        return "unknown"
    if distance_cm <= CRITICAL_CM:
        return "critical"
    if distance_cm <= WARNING_CM:
        return "warning"
    return "safe"


def _display_label(label):
    """Capitalizes just the first letter, without lowercasing the rest
    -- so 'TV' stays 'TV' instead of becoming 'Tv', while 'cell phone'
    still becomes 'Cell phone'."""
    if not label:
        return label
    return label[0].upper() + label[1:]


def _person_phrase(name_label, direction, state):
    """Builds (message, vibration) for a person, given ultrasonic's
    (already-capped-at-warning) distance_state.

    A real recognized NAME gets 'is' phrasing: 'Mahisha is on your
    right.' / 'Mahisha is very close on your right.'

    'Unknown person' / 'Person' (no face available) drop the 'is':
    'Unknown person on your right.' / 'Person on your right.' /
    'Person very close on your right.'
    """
    dir_phrase = DIRECTION_PHRASE.get(direction, "nearby")
    vib = VIBRATION_FOR_STATE[state]
    is_named = name_label not in (UNKNOWN_PERSON_LABEL, GENERIC_PERSON_LABEL)

    if state == "warning":
        if is_named:
            message = f"{name_label} is very close {dir_phrase}"
        else:
            message = f"{name_label} very close {dir_phrase}"
    else:
        if is_named:
            message = f"{name_label} is {dir_phrase}"
        else:
            message = f"{name_label} {dir_phrase}"
    return message, vib


def _vehicle_phrase(label, direction, state):
    """Builds (message, vibration) for a moving hazard (car/bus/
    motorcycle/bicycle). Safe: 'Car detected on your left.' Warning:
    'Car very close ahead.'"""
    dir_phrase = DIRECTION_PHRASE.get(direction, "nearby")
    vib = VIBRATION_FOR_STATE[state]
    display = _display_label(label)
    if state == "warning":
        message = f"{display} very close {dir_phrase}"
    else:
        message = f"{display} detected {dir_phrase}"
    return message, vib


def build_candidates(face_events, object_events, distance_cm, approaching,face_recently_seen=False):
    """Returns a PRIORITY-ORDERED list of (tag, message, cooldown,
    vibration) candidates. Caller tries them top to bottom, speaks the
    first not on cooldown, and stops.
    """
    candidates = []
    state = distance_state(distance_cm)
    face_seen_this_frame = len(face_events) > 0 or face_recently_seen

    # --- Tier 0: CRITICAL OBSTACLE. Highest priority, always the same
    # generic message regardless of what YOLO/face recognition sees --
    # a critical obstacle is a safety event first, an identification
    # question second. This is tried before every person/object tier
    # below, so it always wins the announcement slot while active. ---
    if state == "critical":
        candidates.append((
            "obstacle_stop_generic",
            "STOP. Obstacle very close.",
            REPEAT_COOLDOWN_CRITICAL,
            "continuous",
        ))

    # Tiers 1-5 use "warning" as their most severe distance flavor --
    # tier 0 above already owns the critical case, so we cap it here to
    # avoid a second, differently-worded STOP-ish message competing for
    # the same slot.
    capped_state = "warning" if state == "critical" else state

    # --- Tier 1: known person ---
    for fe in face_events:
        if fe["name"] != "Unknown" and fe["should_announce"]:
            message, vib = _person_phrase(fe["name"], fe["direction"], capped_state)
            candidates.append((
                f"face_{fe['name']}_{fe['direction']}", message, REPEAT_COOLDOWN_PERSON, vib
            ))

    # --- Tier 2: unknown person (a face WAS found, just not matched) ---
    for fe in face_events:
        if fe["name"] == "Unknown" and fe["should_announce"]:
            message, vib = _person_phrase(UNKNOWN_PERSON_LABEL, fe["direction"], capped_state)
            candidates.append((
                f"face_unknown_{fe['direction']}", message, REPEAT_COOLDOWN_PERSON, vib
            ))

    # --- Tier 3: generic "Person" fallback. Only used when NO face was
    # found this frame at all (person facing away, face pipeline
    # skipped this cadence, etc.) but YOLO still sees a person box. If a
    # face box already fired above, this is suppressed to avoid
    # announcing the same person twice. ---
    if not face_seen_this_frame:
        for e in object_events:
            if e["raw_label"] == "person":
                message, vib = _person_phrase(GENERIC_PERSON_LABEL, e["direction"], capped_state)
                candidates.append((
                    f"obj_person_{e['direction']}", message, REPEAT_COOLDOWN_PERSON, vib
                ))

    # --- Tier 4: other moving hazards (car/bus/motorcycle/bicycle). ---
    vehicle_events = [
        e for e in object_events if e["is_nav"] and e["raw_label"] != "person"
    ]
    for e in vehicle_events:
        message, vib = _vehicle_phrase(e["label"], e["direction"], capped_state)
        candidates.append((
            f"obj_{e['raw_label']}_{e['direction']}", message, REPEAT_COOLDOWN_MOVING, vib
        ))

    # --- Tier 5: EVERY other detected object. Not filtered out, just
    # lowest priority. This is what lets the review demo show "Bottle
    # detected" / "Cell phone detected" / "Watch detected" etc. These
    # don't carry ultrasonic distance wording -- the single ultrasonic
    # sensor is a front-facing safety sensor, not a per-object range
    # finder, so "very close" is reserved for people/vehicles. ---
    other_events = [e for e in object_events if not e["is_nav"]]
    for e in other_events:
        dir_phrase = DIRECTION_PHRASE.get(e["direction"], "nearby")
        display = _display_label(e["label"])
        message = f"{display} detected {dir_phrase}"
        candidates.append((f"obj_{e['raw_label']}_static", message, REPEAT_COOLDOWN_OTHER, "off"))

    # --- Tier 6: pure ultrasonic "getting closer" fallback -- only
    # relevant when not already critical (tier 0 owns that case). ---
    if state != "critical" and approaching:
        candidates.append((
            "ultrasonic_approach",
            f"Obstacle getting closer, {int(distance_cm)} centimeters",
            REPEAT_COOLDOWN_APPROACH,
            "double",
        ))

    return candidates
