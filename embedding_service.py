import hmac
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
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


# Optional shared secret. When set, /affect requires "Authorization: Bearer <key>",
# so only the MedSync backend can send patient messages to this public Space.
HEART_API_KEY = os.getenv("HEART_API_KEY", "")


class AffectRequest(BaseModel):
    # The patient's own messages, oldest first. Only the last 8 are used.
    messages: list[Annotated[str, Field(max_length=8000)]] = Field(min_length=1, max_length=50)


# A plain def, not async: FastAPI runs it in a worker thread, so CPU-bound
# encoding does not block other requests on the event loop.
@app.post("/affect")
def affect(req: AffectRequest, authorization: Annotated[str, Header()] = ""):
    if HEART_API_KEY and not hmac.compare_digest(authorization, f"Bearer {HEART_API_KEY}"):
        raise HTTPException(status_code=401, detail="Unauthorized")
    if heart_engine is None:
        raise HTTPException(status_code=503, detail="Affect Model Not Loaded")
    try:
        return heart_engine.analyze(req.messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
async def health():
    return {"status": "ok", "heart": heart_engine is not None}
