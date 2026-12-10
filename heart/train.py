"""Train the MedSync Heart module.

Usage (from the repository root):

    python -m heart.train --out heart/weights/heart_v1.pt
    python -m heart.train --no-affect-grounding --out /tmp/ablation.pt

Training runs in two stages (see train()). In stage 2, conversations are
randomly cut to a prefix half the time, so the memory learns to give useful
answers after one turn, not only at the end of a conversation.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import ENCODER_NAME
from .data import load_empathetic, load_goemotions
from .distress import distress_from_probs
from .metrics import (
    distress_auroc,
    multiclass_report,
    multilabel_report,
    tune_thresholds,
)
from .model import HeartConfig, HeartModule, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_go(model: HeartModule, emb: np.ndarray) -> np.ndarray:
    model.eval()
    _, logits = model.encode_utterances(torch.from_numpy(emb))
    return torch.sigmoid(logits).numpy()


@torch.no_grad()
def predict_ed(model: HeartModule, emb: np.ndarray, lengths: np.ndarray, max_turns: int | None = None) -> dict[str, np.ndarray]:
    model.eval()
    lengths = lengths if max_turns is None else np.minimum(lengths, max_turns)
    out = model.forward_conversation(torch.from_numpy(emb), torch.from_numpy(lengths))
    return {
        "context_logits": out["context_logits"].numpy(),
        "emotion_probs": torch.sigmoid(out["emotion_logits"]).numpy(),
        "lengths": lengths,
    }


def evaluate(model: HeartModule, go, ed, go_names, ed_names, thresholds) -> dict:
    go_probs = predict_go(model, go["test"].emb)
    report = {"goemotions_test": multilabel_report(go_probs, go["test"].labels, thresholds, go_names)}

    split = ed["test"]
    full = predict_ed(model, split.emb, split.lengths)
    report["empathetic_test"] = multiclass_report(full["context_logits"], split.labels)
    report["empathetic_test_by_prefix"] = {
        f"first_{k}_turns": multiclass_report(predict_ed(model, split.emb, split.lengths, k)["context_logits"], split.labels)["accuracy"]
        for k in (1, 2, 3)
    }

    per_turn = distress_from_probs(full["emotion_probs"], go_names)
    valid = np.arange(per_turn.shape[1])[None, :] < split.lengths[:, None]
    conv = (per_turn * valid).sum(1) / split.lengths
    report["distress_on_empathetic_test"] = distress_auroc(conv, split.labels, ed_names)
    return report


def _ed_batch_lengths(full: torch.Tensor) -> torch.Tensor:
    """Cut half the conversations to a random prefix of at least one turn."""
    lengths = full.clone()
    cut = torch.rand(len(full)) < 0.5
    lengths[cut] = (torch.rand(int(cut.sum())) * full[cut].float()).long() + 1
    return torch.minimum(lengths, full)


def train(
    go,
    ed,
    go_names: list[str],
    ed_names: list[str],
    seed: int = 13,
    affect_grounding: bool = True,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-3,
    patience: int = 4,
    pos_weight_power: float = 0.0,
    log=print,
) -> tuple[HeartModule, np.ndarray, dict]:
    """Two stages, chosen after a joint multi-task run hurt GoEmotions (see RESULTS.md).

    Stage 1 trains the utterance encoder and emotion head on GoEmotions.
    Stage 2 freezes them and trains the affective memory and context head on
    EmpatheticDialogues, so conversation training cannot erode the emotion head.
    """
    set_seed(seed)
    config = HeartConfig(num_emotions=len(go_names), num_contexts=len(ed_names), affect_grounding=affect_grounding)
    model = HeartModule(config)

    # Stage 1: utterance emotions.
    stage1 = list(model.utterance_encoder.parameters()) + list(model.emotion_head.parameters())
    opt = torch.optim.AdamW(stage1, lr=lr, weight_decay=1e-2)
    # pos_weight_power > 0 up-weights rare emotions: weight = (negatives / positives) ** power.
    positives = torch.from_numpy(go["train"].labels).sum(0).clamp(min=1)
    pos_weight = ((len(go["train"].labels) - positives) / positives) ** pos_weight_power
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    go_x, go_y = torch.from_numpy(go["train"].emb), torch.from_numpy(go["train"].labels)
    best, best_state, best_epoch, bad, best_th = -1.0, None, 0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm, t0, total = torch.randperm(len(go_x)), time.time(), 0.0
        steps = len(go_x) // batch_size
        for step in range(steps):
            idx = perm[step * batch_size : (step + 1) * batch_size]
            _, logits = model.encode_utterances(go_x[idx])
            loss = bce(logits, go_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        val_probs = predict_go(model, go["validation"].emb)
        th = tune_thresholds(val_probs, go["validation"].labels)
        f1 = multilabel_report(val_probs, go["validation"].labels, th, go_names)["macro_f1"]
        log(f"stage1 epoch {epoch:02d} loss {total / steps:.4f} val_go_macro_f1 {f1:.4f} ({time.time() - t0:.1f}s)")
        if f1 > best:
            best, best_epoch, bad, best_th = f1, epoch, 0, th
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    info = {"stage1_best_epoch": best_epoch, "stage1_val_go_macro_f1": best}

    # Stage 2: conversation memory on a frozen emotion encoder.
    for p in stage1:
        p.requires_grad_(False)
    stage2 = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(stage2, lr=lr, weight_decay=1e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    ed_x, ed_len, ed_y = (torch.from_numpy(a) for a in (ed["train"].emb, ed["train"].lengths, ed["train"].labels))
    best, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        model.utterance_encoder.eval()  # keep frozen dropout off
        perm, t0, total = torch.randperm(len(ed_x)), time.time(), 0.0
        steps = len(ed_x) // batch_size
        for step in range(steps):
            idx = perm[step * batch_size : (step + 1) * batch_size]
            out = model.forward_conversation(ed_x[idx], _ed_batch_lengths(ed_len[idx]))
            loss = ce(out["context_logits"], ed_y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(stage2, 1.0)
            opt.step()
            total += loss.item()
        val = predict_ed(model, ed["validation"].emb, ed["validation"].lengths)
        acc = multiclass_report(val["context_logits"], ed["validation"].labels)["accuracy"]
        log(f"stage2 epoch {epoch:02d} loss {total / steps:.4f} val_ed_acc {acc:.4f} ({time.time() - t0:.1f}s)")
        if acc > best:
            best, best_epoch, bad = acc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    for p in stage1:
        p.requires_grad_(True)
    info.update({"stage2_best_epoch": best_epoch, "stage2_val_ed_acc": best, "parameters": count_parameters(model)})
    return model, best_th, info


def save_checkpoint(path: Path, model: HeartModule, thresholds, go_names, ed_names, info, report) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "medsync-heart/1",
            "encoder": ENCODER_NAME,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "thresholds": torch.from_numpy(np.asarray(thresholds)),
            "go_names": go_names,
            "ed_names": ed_names,
            "physio_trained": False,
            "train_info": info,
            "test_report": report,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path(".heart_cache"))
    parser.add_argument("--out", type=Path, default=Path("heart/weights/heart_v1.pt"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--no-affect-grounding", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    go, go_names = load_goemotions(args.cache)
    ed, ed_names = load_empathetic(args.cache)

    model, thresholds, info = train(go, ed, go_names, ed_names, seed=args.seed, affect_grounding=not args.no_affect_grounding, epochs=args.epochs)
    report = evaluate(model, go, ed, go_names, ed_names, thresholds)
    save_checkpoint(args.out, model, thresholds, go_names, ed_names, info, report)
    print(json.dumps({"train_info": info, **{k: v for k, v in report.items() if k != "goemotions_test"}, "goemotions_test_macro_f1": report["goemotions_test"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
