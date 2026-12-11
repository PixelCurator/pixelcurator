"""How NudeNet detections turn into a label and an album.

Shared by 02_nsfw.py (full run), 06_taxonomy.py and 07_incremental.py so that
new photos are treated like the rest of the library. Stdlib only.
"""

# Sexual / genitalia / anus exposed
EXPLICIT = {
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
    "BUTTOCKS_EXPOSED",
}
# Non-genital nudity
NUDE = {
    "FEMALE_BREAST_EXPOSED",
    "MALE_BREAST_EXPOSED",
}

ALBUMS = {"explicit": "Pornografie", "nude": "Nacktheit"}


def classify(detections):
    """NudeNet detections -> (label, confidence, explicit_max, nude_max)."""
    explicit_max = nude_max = 0.0
    for det in detections:
        cls, score = det.get("class", ""), float(det.get("score", 0.0))
        if cls in EXPLICIT:
            explicit_max = max(explicit_max, score)
        elif cls in NUDE:
            nude_max = max(nude_max, score)
    if explicit_max >= nude_max and explicit_max > 0:
        return "explicit", explicit_max, explicit_max, nude_max
    if nude_max > 0:
        return "nude", nude_max, explicit_max, nude_max
    return "safe", 0.0, explicit_max, nude_max


def album_for(label, confidence, main, unsure):
    """NSFW album for a score, or None if it does not override the topic."""
    album = ALBUMS.get(label)
    if album is None or confidence < unsure:
        return None
    return album if confidence >= main else f"{album}-unsure"
