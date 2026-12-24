"""Dataset loading and embedding cache.

Datasets (both pulled from the Hugging Face Hub):
  * GoEmotions, simplified config (google-research-datasets/go_emotions).
    58k Reddit comments, 27 emotions plus neutral, multi-label. Apache 2.0.
  * EmpatheticDialogues (Rashkin et al., 2019), via the parquet mirror
    Estwld/empathetic_dialogues_llm. 25k conversations grounded in one of
    32 emotions. The original Facebook release is CC BY-NC 4.0, so treat the
    mirror as non-commercial too, whatever its card says.

Texts are embedded once with the frozen MiniLM encoder and cached as .npz,
so training the heart itself takes minutes on a laptop CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ENCODER_NAME, MAX_TURNS

GOEMOTIONS_ID = "google-research-datasets/go_emotions"
ED_ID = "Estwld/empathetic_dialogues_llm"


@dataclass
class GoSplit:
    emb: np.ndarray  # (N, 384)
    labels: np.ndarray  # (N, 28) multi-hot
    texts: list[str]


@dataclass
class EdSplit:
    emb: np.ndarray  # (N, MAX_TURNS, 384) zero padded
    lengths: np.ndarray  # (N,)
    labels: np.ndarray  # (N,)
    texts: list[list[str]]


def _encoder(device: str = "cpu"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(ENCODER_NAME, device=device)


def _embed(encoder, texts: list[str], batch_size: int = 256) -> np.ndarray:
    # Same call as embedding_service.py (no normalisation), so the heart sees
    # exactly the vectors that production computes.
    return encoder.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True).astype(np.float32)


def load_goemotions(cache: Path, device: str = "cpu") -> tuple[dict[str, GoSplit], list[str]]:
    from datasets import load_dataset

    ds = load_dataset(GOEMOTIONS_ID, "simplified")
    names = ds["train"].features["labels"].feature.names
    cache.mkdir(parents=True, exist_ok=True)
    encoder = None
    splits = {}
    for split in ("train", "validation", "test"):
        texts = list(ds[split]["text"])
        multi = np.zeros((len(texts), len(names)), dtype=np.float32)
        for i, labs in enumerate(ds[split]["labels"]):
            multi[i, labs] = 1.0
        path = cache / f"go_{split}.npy"
        if path.exists():
            emb = np.load(path)
        else:
            encoder = encoder or _encoder(device)
            emb = _embed(encoder, texts)
            np.save(path, emb)
        splits[split] = GoSplit(emb, multi, texts)
    return splits, names


def _user_turns(conversation: list[dict]) -> list[str]:
    # In EmpatheticDialogues the "user" is the speaker who lived the emotion,
    # which matches a patient describing their situation.
    turns = [t["content"].strip() for t in conversation if t["role"] == "user" and t["content"].strip()]
    return turns[:MAX_TURNS]


def load_empathetic(cache: Path, device: str = "cpu") -> tuple[dict[str, EdSplit], list[str]]:
    from datasets import load_dataset

    ds = load_dataset(ED_ID)
    names = sorted(set(ds["train"]["emotion"]))
    index = {n: i for i, n in enumerate(names)}
    cache.mkdir(parents=True, exist_ok=True)
    encoder = None
    splits = {}
    for split, hub_split in (("train", "train"), ("validation", "valid"), ("test", "test")):
        rows = [(_user_turns(r["conversations"]), r["emotion"]) for r in ds[hub_split]]
        rows = [(turns, emo) for turns, emo in rows if turns]
        flat = [t for turns, _ in rows for t in turns]
        path = cache / f"ed_{split}.npy"
        if path.exists():
            flat_emb = np.load(path)
        else:
            encoder = encoder or _encoder(device)
            flat_emb = _embed(encoder, flat)
            np.save(path, flat_emb)
        emb = np.zeros((len(rows), MAX_TURNS, flat_emb.shape[1]), dtype=np.float32)
        lengths = np.zeros(len(rows), dtype=np.int64)
        labels = np.zeros(len(rows), dtype=np.int64)
        cursor = 0
        for i, (turns, emo) in enumerate(rows):
            n = len(turns)
            emb[i, :n] = flat_emb[cursor : cursor + n]
            cursor += n
            lengths[i] = n
            labels[i] = index[emo]
        splits[split] = EdSplit(emb, lengths, labels, [t for t, _ in rows])
    return splits, names
