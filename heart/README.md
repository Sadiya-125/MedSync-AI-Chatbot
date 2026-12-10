# MedSync Heart

MedSync Heart is a small neural module that gives the MedSync AI assistant a sense of how the patient is feeling, so the reply can be warmer, calmer or more urgent in tone. The existing "brain" (the MiniLM encoder used for retrieval and Gemini, which writes the answer) is unchanged. The heart reads the same sentence embeddings, tracks emotion across the conversation, and hands Gemini a short block of tone instructions. It never writes medical content, never diagnoses, and can only add safety alarms, never remove them.

![Architecture](docs/architecture.png)

## What is in here

| File | Purpose |
|---|---|
| `model.py` | The network: utterance affect encoder and emotion head, context encoder, GRU affective memory with attention pooling, untrained physiological gate, context head |
| `data.py` | Loads GoEmotions and EmpatheticDialogues from the Hugging Face Hub and caches MiniLM embeddings |
| `train.py` | Two-stage training and test evaluation; `python -m heart.train` |
| `experiments.py` | Baselines, 3 seeds, ablation; reproduces `results/RESULTS.md` |
| `metrics.py`, `distress.py` | Threshold tuning, F1, AUROC, the distress score |
| `care_planner.py` | Rules that turn the affect estimate into tone instructions |
| `safety.py` | Pattern-based crisis screen with 108 and Tele-MANAS 14416 |
| `inference.py` | `HeartEngine`, used by `embedding_service.py` at `/affect` |
| `weights/heart_v1.pt` | Trained checkpoint (4.5 MB) |

## How it works

1. Each of the patient's last 8 messages is embedded by the frozen `all-MiniLM-L6-v2` encoder, the same model the embedding Space already runs for Pinecone retrieval.
2. **Emotion pathway.** A two layer MLP and a linear head predict 28 GoEmotions labels per message (multi-label, with per-label thresholds tuned on validation data).
3. **Context pathway and affective memory.** A separate projection of each embedding is concatenated with that message's emotion probabilities (affect grounding) and fed through a GRU. Attention pooling over turns plus the last hidden state feed a head that predicts one of 32 EmpatheticDialogues situations.
4. **Distress.** A noisy-OR over weighted negative emotions (fear, grief, nervousness, sadness and others; weights in `config.py`) gives a per-turn distress score between 0 and 1, so the planner can see whether worry is rising or easing.
5. **Crisis screen.** A deterministic pattern list flags self-harm language in the last two messages.
6. **Care planner.** Rules map emotions, distress level, trend and crisis to a tone (neutral, warm-neutral, supportive, reassuring, crisis) and a few plain-language instructions, plus fixed rules: the estimate may be wrong, never tell the patient what they feel, never claim feelings or to be a doctor, never change medical content, disclaimers, citations or emergency rules.

Training runs in two stages. Stage 1 trains the emotion pathway on GoEmotions. Stage 2 freezes it and trains the context pathway, memory and context head on EmpatheticDialogues, cutting half of the conversations to a random prefix so the memory works from the first message onward. Training a joint model first hurt GoEmotions; `results/RESULTS.md` records what was tried.

## Results in one paragraph

On held-out test data, averaged over three seeds: GoEmotions macro F1 0.382 (a linear probe on the same embeddings gets 0.376; fine-tuned BERT-base in the GoEmotions paper gets 0.46). EmpatheticDialogues accuracy 0.455 across 32 classes (best logistic regression baseline 0.423); removing affect grounding drops it to 0.445. The distress score separates negative from positive EmpatheticDialogues conversations with AUROC 0.86, without being trained on that dataset. Full tables, per-seed numbers and caveats are in [`results/RESULTS.md`](results/RESULTS.md).

## What is new and what is not

Being precise about this matters for an academic report.

Established work this builds on: affective computing and text emotion classification (GoEmotions, EmpatheticDialogues), frozen-encoder probing, GRU dialogue state tracking, attention pooling, gated multimodal fusion, and steering an LLM through its prompt rather than its weights.

What this project contributes is the combination and its safety framing for telemedicine:

* an affect module that reuses the retrieval encoder the platform already runs, so emotion awareness costs about 20 ms of CPU and roughly 80 prompt tokens, with no extra LLM call and no fine-tuning of the LLM;
* affect grounding, where explicit per-turn emotion evidence feeds a conversation memory (a measured but modest gain of about one point);
* a split between a learned estimator and an auditable rule-based care planner, so every tone instruction can be traced to a readable rule;
* monotone safety coupling: the heart can raise the emergency flag but has no path to lower it, and when it is unavailable the chat behaves exactly as before.

It is not a new kind of neural layer, and it should not be described as one.

## Limitations

* The emotion labels come from Reddit comments and crowd-written dialogues, not patients. Nothing here is validated on clinical conversations.
* Nervousness (F1 0.11) and grief (0.22) are recognised poorly, because they are rare in GoEmotions. Both feed distress.
* English only. The crisis patterns are English only too; the LLM's own emergency prompt still covers other languages.
* The physiological gate is untrained because no public dataset pairs chat text with heart rate. It is zero-initialised, so it is an exact identity and the engine does not feed vitals to it.
* The context head is often wrong on short messages (for example "Thanks, that helped" was labelled "annoyed" in a manual check). The care planner does not use it; it is returned for analysis only.

## Licences

* GoEmotions: Apache 2.0 (Hugging Face dataset card).
* EmpatheticDialogues: CC BY-NC 4.0 (original Facebook release). The parquet mirror used for download says Apache 2.0, but a mirror cannot relicense the original, so treat it as non-commercial. The shipped checkpoint was trained on it, so if MedSync becomes a commercial product, retrain stage 2 on data you are allowed to use commercially.
* `all-MiniLM-L6-v2`: Apache 2.0.

## Running it

```bash
pip install -r heart/requirements.txt          # runtime: torch, sentence-transformers, numpy
pip install -r heart/requirements-train.txt    # training: also datasets, scikit-learn
python -m heart.experiments                    # about 4 min on 4 CPU cores, plus 4 min to embed on first run
python -m pytest tests                         # 22 tests
EMBED_DEVICE=cpu uvicorn embedding_service:app --port 7860
curl -s localhost:7860/affect -H 'content-type: application/json' \
  -d '{"messages": ["I have had chest tightness since morning", "I am really scared"]}'
```

The service only uses the heart when `heart/weights/heart_v1.pt` loads; otherwise `/affect` returns 503 and `/embed` keeps working. Set `HEART_API_KEY` on the Space (and the same value on Vercel) so only MedSync can call `/affect`. Patient messages are not logged or stored.
