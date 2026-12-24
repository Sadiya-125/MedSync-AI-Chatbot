"""Runtime wrapper used by the embedding service.

    engine = HeartEngine.load("heart/weights/heart_v1.pt", encoder)
    result = engine.analyze(["I have had chest tightness since morning", "I'm really scared"])

The encoder is passed in so the service can share the MiniLM instance it
already holds for /embed. Nothing is stored: each call is stateless.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .care_planner import plan_care
from .config import ENCODER_NAME, MAX_CHARS_PER_TURN, MAX_TURNS
from .distress import distress_from_probs
from .model import HeartConfig, HeartModule
from .safety import CRISIS_RESOURCES, screen_for_crisis


class HeartEngine:
    def __init__(self, model: HeartModule, thresholds: np.ndarray, go_names: list[str], ed_names: list[str], encoder, version: str):
        self.model = model.eval()
        self.thresholds = thresholds
        self.go_names = go_names
        self.ed_names = ed_names
        self.encoder = encoder
        self.version = version

    @classmethod
    def load(cls, path: str | Path, encoder=None) -> HeartEngine:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "medsync-heart/1":
            raise ValueError(f"Unsupported heart checkpoint format: {ckpt.get('format')}")
        if ckpt["encoder"] != ENCODER_NAME:
            raise ValueError(f"Checkpoint expects encoder {ckpt['encoder']}")
        model = HeartModule(HeartConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(ENCODER_NAME, device="cpu")
        return cls(model, ckpt["thresholds"].numpy(), ckpt["go_names"], ckpt["ed_names"], encoder, Path(path).stem)

    @torch.no_grad()
    def analyze(self, turns: list[str]) -> dict:
        start = time.perf_counter()
        turns = [t.strip()[:MAX_CHARS_PER_TURN] for t in turns if t and t.strip()][-MAX_TURNS:]
        if not turns:
            raise ValueError("At least one non-empty message is required")

        emb = self.encoder.encode(turns, convert_to_numpy=True).astype(np.float32)
        emb_t = torch.from_numpy(emb).unsqueeze(0)
        out = self.model.forward_conversation(emb_t, torch.tensor([len(turns)]))
        probs = torch.sigmoid(out["emotion_logits"][0]).cpu().numpy()  # (T, E)
        context = torch.softmax(out["context_logits"][0], -1).cpu().numpy()

        last = probs[-1]
        above = [(self.go_names[i], float(last[i])) for i in np.argsort(-last) if last[i] >= self.thresholds[i]]
        distress = [round(float(d), 3) for d in distress_from_probs(probs, self.go_names)]
        crisis = any(screen_for_crisis(t) for t in turns[-2:])
        plan = plan_care(above, distress, crisis)

        return {
            "model_version": self.version,
            "emotions": [{"label": n, "score": round(p, 3)} for n, p in above[:3]],
            "distress": {"current": distress[-1], "peak": max(distress), "per_turn": distress},
            "context_emotions": [{"label": self.ed_names[i], "score": round(float(context[i]), 3)} for i in np.argsort(-context)[:3]],
            "crisis": crisis,
            "support_resources": CRISIS_RESOURCES if plan.show_support_resources else [],
            "care_plan": plan.to_dict(),
            "prompt_block": plan.to_prompt(),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }
