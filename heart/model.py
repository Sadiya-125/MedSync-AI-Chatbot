"""MedSync Heart: an affect module that sits beside a frozen sentence encoder.

The "brain" is the existing language stack: the frozen MiniLM encoder that
MedSync already uses for retrieval embeddings, and the LLM that writes the
reply. The "heart" is this small trainable network. It reads the same
sentence embeddings, tracks how the patient feels across the conversation,
and produces signals that steer the tone of the reply. It never writes
medical content itself.

Architecture (shapes for one conversation of T user turns):

    MiniLM embedding e_t (384, frozen)
        emotion pathway: Utterance Affect Encoder (LayerNorm, 2 layer MLP)
            -> Emotion head (multi-label, GoEmotions)          p_t (28)
        context pathway: Context Encoder (LayerNorm, 1 layer)  x_t (H)
    [x_t ; p_t]  -> Affective Memory (GRU over turns)          m_t (H)
    attention pool over m_1..m_T, concat last state            c (2H)
    optional Physiological Gate (zero initialised)             c' (2H)
        -> Context head (EmpatheticDialogues, 32 classes)

Feeding the per-turn emotion probabilities p_t into the GRU is what we call
affect grounding: the memory is pushed to reason over explicit emotion
evidence as well as raw semantics. The ablation in experiments.py
measures whether that helps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class HeartConfig:
    encoder_dim: int = 384
    hidden_dim: int = 256
    num_emotions: int = 28
    num_contexts: int = 32
    physio_dim: int = 4
    dropout: float = 0.2
    affect_grounding: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class PhysiologicalGate(nn.Module):
    """Optional fusion of wearable signals (for example heart rate z-score).

    The output layer starts at zero, so the gate is an exact identity until
    it is trained on data that pairs conversations with vitals. No public
    dataset does that today, so the shipped checkpoint leaves it untrained
    and the inference engine does not feed vitals into it.
    """

    def __init__(self, physio_dim: int, state_dim: int):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(physio_dim, 32), nn.GELU())
        self.gate = nn.Linear(32 + state_dim, state_dim)
        self.delta = nn.Linear(32, state_dim)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, state: torch.Tensor, physio: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.encode(physio)
        g = torch.sigmoid(self.gate(torch.cat([z, state], dim=-1)))
        return state + mask.unsqueeze(-1) * g * self.delta(z)


class HeartModule(nn.Module):
    def __init__(self, config: HeartConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.utterance_encoder = nn.Sequential(
            nn.LayerNorm(config.encoder_dim),
            nn.Linear(config.encoder_dim, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.emotion_head = nn.Linear(h, config.num_emotions)

        # Separate context pathway: the emotion pathway is frozen after stage 1
        # and only knows 28 emotions, while situations need broader semantics.
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(config.encoder_dim),
            nn.Linear(config.encoder_dim, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        memory_in = h + (config.num_emotions if config.affect_grounding else 0)
        self.memory = nn.GRU(memory_in, h, batch_first=True)
        self.attention = nn.Linear(h, 1)
        self.physio_gate = PhysiologicalGate(config.physio_dim, 2 * h)
        self.context_head = nn.Sequential(
            nn.Linear(2 * h, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, config.num_contexts),
        )

    def encode_utterances(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """emb: (..., encoder_dim) -> hidden (..., H), emotion logits (..., E)."""
        hidden = self.utterance_encoder(emb)
        return hidden, self.emotion_head(hidden)

    def forward_conversation(
        self,
        emb: torch.Tensor,
        lengths: torch.Tensor,
        physio: torch.Tensor | None = None,
        physio_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """emb: (B, T, encoder_dim), lengths: (B,) number of real turns."""
        steps = emb.shape[1]
        _, emo_logits = self.encode_utterances(emb)
        context = self.context_encoder(emb)
        if self.config.affect_grounding:
            memory_in = torch.cat([context, torch.sigmoid(emo_logits)], dim=-1)
        else:
            memory_in = context

        packed = pack_padded_sequence(memory_in, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, last = self.memory(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=steps)

        valid = torch.arange(steps, device=emb.device)[None, :] < lengths[:, None]
        scores = self.attention(out).squeeze(-1).masked_fill(~valid, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), out).squeeze(1)
        state = torch.cat([pooled, last[-1]], dim=-1)

        if physio is not None and physio_mask is not None:
            state = self.physio_gate(state, physio, physio_mask)

        return {
            "emotion_logits": emo_logits,
            "context_logits": self.context_head(state),
            "turn_weights": weights,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
