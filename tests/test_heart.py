import numpy as np
import pytest
import torch

from heart.care_planner import plan_care
from heart.inference import HeartEngine
from heart.model import HeartConfig, HeartModule
from heart.safety import screen_for_crisis
from heart.train import save_checkpoint

GO = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
]
ED = [f"c{i}" for i in range(32)]


def make_model(grounding=True):
    torch.manual_seed(0)
    return HeartModule(HeartConfig(affect_grounding=grounding)).eval()


@pytest.mark.parametrize("grounding", [True, False])
def test_shapes(grounding):
    model = make_model(grounding)
    out = model.forward_conversation(torch.randn(3, 8, 384), torch.tensor([1, 4, 8]))
    assert out["emotion_logits"].shape == (3, 8, 28)
    assert out["context_logits"].shape == (3, 32)
    assert torch.allclose(out["turn_weights"].sum(-1), torch.ones(3))


def test_padding_does_not_leak():
    model = make_model()
    x = torch.randn(1, 8, 384)
    noisy = x.clone()
    noisy[0, 3:] = torch.randn(5, 384) * 10
    a = model.forward_conversation(x, torch.tensor([3]))["context_logits"]
    b = model.forward_conversation(noisy, torch.tensor([3]))["context_logits"]
    assert torch.allclose(a, b, atol=1e-5)


def test_physio_gate_is_identity_until_trained():
    model = make_model()
    x, lengths = torch.randn(2, 4, 384), torch.tensor([4, 2])
    plain = model.forward_conversation(x, lengths)["context_logits"]
    with_vitals = model.forward_conversation(x, lengths, torch.randn(2, 4), torch.ones(2))["context_logits"]
    assert torch.allclose(plain, with_vitals)


@pytest.mark.parametrize("text", [
    "I want to kill myself", "sometimes I think about ending my life", "I've been self-harming again",
    "I feel suicidal", "I took all my pills", "there is no reason to live",
])
def test_crisis_positive(text):
    assert screen_for_crisis(text)


@pytest.mark.parametrize("text", [
    "this headache is killing me", "my knee hurts when I run", "I am dying to know the results",
    "can diabetes medicine harm my kidneys", "I cut my finger while cooking",
])
def test_crisis_negative(text):
    assert not screen_for_crisis(text)


def test_planner_levels_and_trend():
    calm = plan_care([("neutral", 0.9)], [0.05], crisis=False)
    assert calm.distress_level == "low" and calm.tone == "neutral" and not calm.show_support_resources
    high = plan_care([("fear", 0.8)], [0.1, 0.2, 0.75], crisis=False)
    assert high.distress_level == "high" and high.trend == "rising" and not high.show_support_resources
    crisis = plan_care([], [0.1], crisis=True)
    assert crisis.tone == "crisis" and "[EMERGENCY_ALERT]" in crisis.directives[0]


def test_prompt_block_has_safety_rules_and_no_dashes():
    block = plan_care([("confusion", 0.7)], [0.4], crisis=False).to_prompt()
    assert "do not present yourself as a doctor" in block
    assert chr(0x2014) not in block and chr(0x2013) not in block


class FakeEncoder:
    def encode(self, texts, convert_to_numpy=True):
        rng = np.random.default_rng(len(texts))
        return rng.standard_normal((len(texts), 384)).astype(np.float32)


def test_engine_round_trip(tmp_path):
    model = make_model()
    path = tmp_path / "heart_test.pt"
    save_checkpoint(path, model, np.full(28, 0.3, dtype=np.float32), GO, ED, {}, {})
    engine = HeartEngine.load(path, FakeEncoder())
    out = engine.analyze(["", "first message", "I want to end my life"])
    assert out["crisis"] is True
    assert len(out["distress"]["per_turn"]) == 2
    assert out["support_resources"][0]["phone"] == "108"
    with pytest.raises(ValueError):
        engine.analyze(["   "])
