# MedSync Heart: results

Every number here comes from `python -m heart.experiments`, run on 10 December 2026 on a 4 core CPU with no GPU. Raw output is in `results.json` and `training_log.txt`. Test splits were used only for the final report; model selection and threshold tuning used the validation splits.

Setup: frozen `all-MiniLM-L6-v2` embeddings, three seeds (13, 21, 42), mean and standard deviation across seeds. A full training run takes 26 to 42 seconds once embeddings are cached (embedding both datasets takes about 4 minutes).

| Split sizes | Train | Validation | Test |
|---|---|---|---|
| GoEmotions (comments) | 43,410 | 5,426 | 5,427 |
| EmpatheticDialogues (conversations) | 19,533 | 2,770 | 2,547 |

## Utterance emotions (GoEmotions test, 28 labels, thresholds tuned per label on validation)

| Model | Macro F1 | Micro F1 |
|---|---|---|
| Logistic regression on frozen MiniLM | 0.376 | not computed |
| Heart emotion head (3 seeds) | 0.382 ± 0.010 | 0.472 ± 0.004 |
| Reference: fine-tuned BERT-base, GoEmotions paper (Demszky et al., 2020, Table 4) | 0.46 | |

The heart's emotion head is at parity with a linear probe, which is expected: the encoder is frozen and small. It is clearly below a fully fine-tuned BERT. That trade is deliberate, because reusing the encoder MedSync already runs costs nothing extra in production. Rare emotions are weak: nervousness scores F1 0.11 and grief 0.22 (seed 13), which matters because both feed the distress score.

## Conversation context (EmpatheticDialogues test, 32 situations)

| Model | Accuracy | Macro F1 | Top 3 accuracy |
|---|---|---|---|
| Logistic regression, first patient turn only | 0.417 | 0.408 | 0.688 |
| Logistic regression, mean of all patient turns | 0.423 | 0.411 | 0.718 |
| Heart without affect grounding (3 seeds) | 0.445 ± 0.003 | 0.430 ± 0.003 | 0.719 ± 0.008 |
| Heart, full (3 seeds) | **0.455 ± 0.006** | **0.441 ± 0.002** | 0.723 ± 0.004 |

Accuracy by how much of the conversation the heart has seen (full model): 0.409 after the first patient turn, 0.451 after two, 0.455 for the whole conversation. The memory gains about 4.6 points as the conversation unfolds. After one turn it is no better than the first turn baseline.

Affect grounding (feeding the emotion head's probabilities into the memory) adds about 1.0 point of accuracy and 1.1 points of macro F1. The gap is consistent across all three seeds but small, so present it as a modest effect, not a breakthrough.

## Distress score (external check on EmpatheticDialogues test)

The distress score is a hand-written noisy-OR over GoEmotions probabilities; it is not trained on EmpatheticDialogues. As a sanity check, conversations from negative situations (afraid, anxious, devastated, lonely and so on, 16 classes) should score higher than positive ones (grateful, joyful, proud and so on, 11 classes).

| | Full model | Without grounding |
|---|---|---|
| AUROC, negative versus positive conversations (n = 2,102) | 0.860 ± 0.003 | 0.858 ± 0.005 |

Seed 13: mean distress 0.24 for negative conversations and 0.08 for positive ones.

This shows the score tracks emotional valence on data it never saw. It does **not** show clinical validity. Nobody has checked it against real patient messages or clinician judgement.

## Shipped checkpoint

`heart/weights/heart_v1.pt` is the seed 13 run of the full model: 1,123,805 parameters, 4.5 MB, GoEmotions test macro F1 0.373, EmpatheticDialogues test accuracy 0.459. The physiological gate is untrained (`physio_trained: False`).

Measured through the local FastAPI service on CPU: 20 to 62 ms per `/affect` call, including MiniLM encoding of up to 8 messages. Average 15.6 ms over 20 warm calls from the Node client.

## History of what did not work

1. Joint multi-task training (one GoEmotions batch and one EmpatheticDialogues batch per step, shared encoder) reached only 0.32 to 0.33 validation macro F1 on GoEmotions, below the linear probe. The conversation task overfitted within a few epochs and dragged the shared encoder with it.
2. Two-stage training with a single shared pathway fixed GoEmotions (0.41 validation) but dropped EmpatheticDialogues to 0.36, because a frozen 28 emotion space cannot describe situations like "prepared" or "nostalgic".
3. The final design keeps two stages and adds a separate context pathway for the memory. That recovered both tasks.

## Follow-up: class weighting for rare emotions

Because nervousness and grief score poorly, stage 1 now accepts `pos_weight_power`, which up-weights rare labels by (negatives / positives) to that power. Run on 10 December 2026 with the same three seeds (test split, mean):

| Setting | Val macro F1 | Test macro F1 | ED accuracy | Distress AUROC | Nervousness F1 | Grief F1 | Fear F1 |
|---|---|---|---|---|---|---|---|
| 0.0 (shipped) | 0.410 | 0.382 | 0.455 | 0.860 | 0.136 | 0.362 | 0.525 |
| 0.5 | 0.408 | 0.380 | 0.455 | 0.853 | 0.214 | 0.372 | 0.497 |

Weighting lifts nervousness by about 8 points but costs about 3 points on fear and a little distress AUROC, and validation macro F1 does not improve. By the rule used everywhere else (choose on validation), the shipped checkpoint stays at 0.0. It is a reasonable switch to flip if nervous patients matter more than frightened ones for your use.
