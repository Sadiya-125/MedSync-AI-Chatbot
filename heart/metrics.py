"""Metric helpers shared by training, evaluation and baselines."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .config import ED_NEGATIVE, ED_POSITIVE


def tune_thresholds(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-label threshold that maximises F1 on a validation split (vectorised)."""
    grid = np.concatenate([np.arange(0.01, 0.05, 0.01), np.arange(0.05, 0.96, 0.05)])
    pred = probs[None, :, :] >= grid[:, None, None]  # (G, N, L)
    pos = labels.astype(bool)[None]
    tp = (pred & pos).sum(1)
    fp = (pred & ~pos).sum(1)
    fn = (~pred & pos).sum(1)
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)  # (G, L)
    return grid[f1.argmax(0)].astype(np.float32)


def multilabel_report(probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray, names: list[str]) -> dict:
    pred = probs >= thresholds[None, :]
    per_label = f1_score(labels, pred, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, pred, average="micro", zero_division=0)),
        "per_label_f1": {n: round(float(f), 4) for n, f in zip(names, per_label)},
    }


def multiclass_report(logits: np.ndarray, labels: np.ndarray) -> dict:
    pred = logits.argmax(-1)
    top3 = np.argsort(-logits, axis=-1)[:, :3]
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean([labels[i] in top3[i] for i in range(len(labels))])),
    }


def distress_auroc(conv_distress: np.ndarray, ed_labels: np.ndarray, ed_names: list[str]) -> dict:
    """Does distress separate negative from positive EmpatheticDialogues conversations?"""
    groups = np.array([1 if ed_names[y] in ED_NEGATIVE else 0 if ed_names[y] in ED_POSITIVE else -1 for y in ed_labels])
    mask = groups >= 0
    return {
        "auroc_negative_vs_positive": float(roc_auc_score(groups[mask], conv_distress[mask])),
        "mean_distress_negative": float(conv_distress[groups == 1].mean()),
        "mean_distress_positive": float(conv_distress[groups == 0].mean()),
        "n": int(mask.sum()),
    }
