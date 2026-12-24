"""Reproduce every number in heart/results/RESULTS.md.

    python -m heart.experiments

Runs, on frozen MiniLM embeddings:
  1. Baselines: logistic regression on single embeddings (GoEmotions), and
     logistic regression on the first turn or the mean of all turns
     (EmpatheticDialogues).
  2. The full heart model over three seeds. The seed 13 run is saved as the
     shipped checkpoint.
  3. An ablation without affect grounding (emotion probabilities not fed
     into the memory), same three seeds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .data import load_empathetic, load_goemotions
from .metrics import multiclass_report, multilabel_report, tune_thresholds
from .train import evaluate, save_checkpoint, train

SEEDS = (13, 21, 42)
OUT = Path("heart/results")


def baselines(go, ed, go_names) -> dict:
    res = {}
    clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, C=1.0), n_jobs=-1).fit(go["train"].emb, go["train"].labels)
    th = tune_thresholds(clf.predict_proba(go["validation"].emb), go["validation"].labels)
    res["goemotions_logreg_macro_f1"] = multilabel_report(clf.predict_proba(go["test"].emb), go["test"].labels, th, go_names)["macro_f1"]

    def pooled(split, first_only):
        if first_only:
            return split.emb[:, 0]
        return split.emb.sum(1) / split.lengths[:, None]

    for name, first in (("first_turn", True), ("mean_of_turns", False)):
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(pooled(ed["train"], first), ed["train"].labels)
        res[f"empathetic_logreg_{name}"] = multiclass_report(clf.decision_function(pooled(ed["test"], first)), ed["test"].labels)
    return res


def summarise(reports: list[dict]) -> dict:
    def stat(values):
        return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values)), 4)}

    return {
        "goemotions_macro_f1": stat([r["goemotions_test"]["macro_f1"] for r in reports]),
        "goemotions_micro_f1": stat([r["goemotions_test"]["micro_f1"] for r in reports]),
        "empathetic_accuracy": stat([r["empathetic_test"]["accuracy"] for r in reports]),
        "empathetic_macro_f1": stat([r["empathetic_test"]["macro_f1"] for r in reports]),
        "empathetic_top3": stat([r["empathetic_test"]["top3_accuracy"] for r in reports]),
        "empathetic_acc_first_1": stat([r["empathetic_test_by_prefix"]["first_1_turns"] for r in reports]),
        "empathetic_acc_first_2": stat([r["empathetic_test_by_prefix"]["first_2_turns"] for r in reports]),
        "distress_auroc": stat([r["distress_on_empathetic_test"]["auroc_negative_vs_positive"] for r in reports]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "training_log.txt"
    log_path.write_text("")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a") as fh:
            fh.write(msg + "\n")

    go, go_names = load_goemotions(Path(".heart_cache"))
    ed, ed_names = load_empathetic(Path(".heart_cache"))
    results: dict = {"splits": {
        "goemotions": {k: len(v.texts) for k, v in go.items()},
        "empathetic": {k: len(v.texts) for k, v in ed.items()},
    }}

    t = time.time()
    results["baselines"] = baselines(go, ed, go_names)
    log(f"baselines done in {time.time() - t:.0f}s: {json.dumps(results['baselines'])}")

    for variant, grounding in (("heart_full", True), ("heart_no_affect_grounding", False)):
        reports = []
        for seed in SEEDS:
            log(f"== {variant} seed {seed}")
            t = time.time()
            model, th, info = train(go, ed, go_names, ed_names, seed=seed, affect_grounding=grounding, log=log)
            report = evaluate(model, go, ed, go_names, ed_names, th)
            report["train_info"] = {**info, "seconds": round(time.time() - t)}
            reports.append(report)
            if variant == "heart_full" and seed == SEEDS[0]:
                save_checkpoint(Path("heart/weights/heart_v1.pt"), model, th, go_names, ed_names, info, report)
        results[variant] = {"runs": reports, "summary": summarise(reports)}
        log(f"{variant} summary: {json.dumps(results[variant]['summary'])}")

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    log("wrote heart/results/results.json")


if __name__ == "__main__":
    main()
