"""Turn the heart's affect estimate into tone instructions for the LLM.

The planner is rule based on purpose. The learned network estimates how the
patient feels; these rules decide what to do about it. That split keeps the
behaviour auditable: anyone can read exactly which instruction a given
emotional state produces, and none of the instructions touch medical
content, diagnosis, disclaimers or emergency routing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

HIGH_DISTRESS = 0.6
ELEVATED_DISTRESS = 0.35
TREND_DELTA = 0.15
MIN_CONFIDENCE = 0.35

BASE_RULES = [
    "These are automated estimates of the patient's emotional state and may be wrong. Never tell the patient what they feel; at most say something like 'it sounds like this has been worrying'.",
    "Do not claim to have feelings and do not present yourself as a doctor.",
    "Tone guidance never changes the medical content, the disclaimers, the source citations or the emergency rules above.",
]

EMOTION_GUIDANCE = {
    "fear": "Acknowledge the worry first, then explain clearly what is known. Reassure without promising outcomes.",
    "nervousness": "Acknowledge the worry first, then explain clearly what is known. Reassure without promising outcomes.",
    "sadness": "Use a gentle, unhurried tone and briefly validate that this sounds hard.",
    "grief": "Use a gentle, unhurried tone and briefly validate that this sounds hard.",
    "confusion": "Explain step by step in plain words, avoid jargon and keep each point short.",
    "anger": "Stay calm and respectful, do not be defensive, and get to the practical answer quickly.",
    "annoyance": "Stay calm and respectful, do not be defensive, and get to the practical answer quickly.",
    "disappointment": "Recognise the frustration briefly and focus on what can be done next.",
    "embarrassment": "Be matter of fact and non judgemental, and make clear the question is a normal one.",
    "gratitude": "Respond warmly and briefly.",
    "joy": "Respond warmly and briefly.",
    "relief": "Respond warmly and briefly.",
}


@dataclass
class CarePlan:
    distress_level: str
    trend: str
    tone: str
    directives: list[str] = field(default_factory=list)
    show_support_resources: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def to_prompt(self) -> str:
        lines = [f"Patient emotional context (distress {self.distress_level}, trend {self.trend}):"]
        lines += [f"- {d}" for d in self.directives + BASE_RULES]
        return "\n".join(lines)


def plan_care(emotions: list[tuple[str, float]], distress: list[float], crisis: bool) -> CarePlan:
    """emotions: last-turn labels above threshold, strongest first.
    distress: per-turn distress, oldest first."""
    now = distress[-1] if distress else 0.0
    level = "high" if now >= HIGH_DISTRESS else "elevated" if now >= ELEVATED_DISTRESS else "low"

    trend = "steady"
    if len(distress) >= 2:
        before = sum(distress[:-1]) / (len(distress) - 1)
        if now - before >= TREND_DELTA:
            trend = "rising"
        elif before - now >= TREND_DELTA:
            trend = "easing"

    directives: list[str] = []
    confident = [(n, p) for n, p in emotions if p >= MIN_CONFIDENCE and n != "neutral"]
    seen = set()
    for name, _ in confident[:2]:
        text = EMOTION_GUIDANCE.get(name)
        if text and text not in seen:
            directives.append(text)
            seen.add(text)

    if level == "high":
        tone = "reassuring"
        directives.insert(0, "Open with one or two short, warm sentences before any information. Use short sentences and give one clear next step, such as booking a MedSync doctor.")
    elif level == "elevated":
        tone = "supportive"
        directives.insert(0, "Briefly acknowledge the concern before answering.")
    else:
        tone = "warm-neutral" if confident else "neutral"
        if not directives:
            directives.append("Keep a friendly, clear and informative tone.")

    if trend == "rising":
        directives.append("The patient seems more worried than earlier in the conversation. Slow down, check what is worrying them most, and avoid long lists.")

    if crisis:
        tone = "crisis"
        directives.insert(0, "The patient may be at risk of harming themselves. Start the reply with [EMERGENCY_ALERT]. Respond with care, take it seriously, encourage them to call 108 or the Tele-MANAS helpline 14416 now, and to reach someone they trust. Keep it short and do not discuss methods.")

    return CarePlan(level, trend, tone, directives, show_support_resources=crisis)
