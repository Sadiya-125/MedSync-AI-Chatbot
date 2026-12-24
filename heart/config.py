"""Static configuration for the MedSync Heart affect module.

Everything here is a design choice, not a learned value. The distress weights
and valence groups are hand-written heuristics, documented so they can be
audited and changed. They are not clinically validated.
"""

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_DIM = 384
MAX_TURNS = 8
MAX_CHARS_PER_TURN = 2000

# How much each GoEmotions label contributes to the distress score.
# Combined with a noisy-OR so that one strong signal is enough, and several
# weak ones add up without ever exceeding 1.
DISTRESS_WEIGHTS = {
    "fear": 1.0,
    "grief": 1.0,
    "nervousness": 0.9,
    "sadness": 0.8,
    "remorse": 0.6,
    "anger": 0.6,
    "disappointment": 0.5,
    "embarrassment": 0.4,
    "disgust": 0.4,
    "annoyance": 0.3,
    "confusion": 0.3,
}

# EmpatheticDialogues emotions grouped by valence. Used only for evaluation:
# a good distress score should be higher for the negative group.
ED_NEGATIVE = {
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed",
    "devastated", "disappointed", "disgusted", "embarrassed", "furious",
    "guilty", "jealous", "lonely", "sad", "terrified",
}
ED_POSITIVE = {
    "caring", "confident", "content", "excited", "faithful", "grateful",
    "hopeful", "impressed", "joyful", "proud", "trusting",
}
