import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

app = FastAPI()
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=os.getenv("EMBED_DEVICE", "cuda"))
logger = logging.getLogger("embedding_service")

class EmbedRequest(BaseModel):
    text: str

class EmbedResponse(BaseModel):
    embedding: list[float]

@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    if not req.text:
        raise HTTPException(status_code=400, detail="Text is Required")
    vec = model.encode(req.text)
    return {"embedding": vec.tolist() if hasattr(vec, "tolist") else list(vec)}


# MedSync Heart: affect estimate and tone plan for the chat (see heart/README.md).
# It reuses the MiniLM instance above, so it adds no second model download.
HEART_WEIGHTS = Path(os.getenv("HEART_WEIGHTS", Path(__file__).parent / "heart" / "weights" / "heart_v1.pt"))
heart_engine = None
try:
    from heart.inference import HeartEngine

    heart_engine = HeartEngine.load(HEART_WEIGHTS, model)
except Exception:
    logger.exception("MedSync Heart is disabled: could not load %s", HEART_WEIGHTS)


class AffectRequest(BaseModel):
    # The patient's own messages, oldest first. Only the last 8 are used.
    messages: list[str] = Field(min_length=1, max_length=50)


@app.post("/affect")
async def affect(req: AffectRequest):
    if heart_engine is None:
        raise HTTPException(status_code=503, detail="Affect Model Not Loaded")
    try:
        return heart_engine.analyze(req.messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
async def health():
    return {"status": "ok", "heart": heart_engine is not None}
