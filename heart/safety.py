"""Deterministic crisis screen.

This is deliberately a plain pattern list, not a learned model. A missed
crisis is far worse than a false alarm, and a rule is easy to audit. It can
only raise an alarm: nothing in the heart can switch off the LLM's own
emergency detection or the 108 button.

It covers English only. Patients writing in Hindi, Telugu or Urdu are still
covered by the LLM's emergency prompt, but not by this screen.
"""

from __future__ import annotations

import re

CRISIS_PATTERNS = [
    r"\bkill(ing)? my ?self\b",
    r"\bend(ing)? (it all|my life)\b",
    r"\bsuicid(e|al)\b",
    r"\b(want|wanna|wish) (to )?(be )?dead\b",
    r"\b(want|wanna|wish) to die\b",
    r"\bbetter off dead\b",
    r"\bno (reason|point) (to|in) (live|living|go on|going on)\b",
    r"\bself[- ]?harm(ing)?\b",
    r"\b(hurt|harm|cut)(ting)? my ?self\b",
    r"\b(take|took|swallow(ed)?) (all|a lot of|too many) (my |the )?(pills|tablets)\b",
    r"\bdon'?t want to (live|wake up)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in CRISIS_PATTERNS]

# Verified December 2026: 108 is India's emergency ambulance number and
# Tele-MANAS (14416) is the national 24x7 tele mental health helpline.
CRISIS_RESOURCES = [
    {"name": "Emergency ambulance", "phone": "108"},
    {"name": "Tele-MANAS mental health helpline (24x7)", "phone": "14416"},
]


def screen_for_crisis(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)
