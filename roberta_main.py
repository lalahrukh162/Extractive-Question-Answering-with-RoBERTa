"""
Extractive QA — FastAPI Backend
--------------------------------
Run with:  uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
import torch
import os

app = FastAPI(title="Extractive QA API", version="1.0.0")

# ── CORS — allow frontend to call this API ──────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Change to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model ──────────────────────────────────────────────────────────────
# Change MODEL_PATH to "./bert-squad2-final" once your training is done.
# For now it uses deepset's pre-trained model so the frontend works immediately.
MODEL_PATH = r"F:\checkpoints\roberta_checkpoint\checkpoint-2000"

print(f"Loading model from: {MODEL_PATH}")
qa_pipeline = pipeline(
    "question-answering",
    model=MODEL_PATH,
    tokenizer=MODEL_PATH,
    device=0 if torch.cuda.is_available() else -1,
    handle_impossible_answer=True,   # KEY: enables no-answer detection
)
print("Model loaded ✅")

# ── Request / Response schemas ───────────────────────────────────────────────
class QARequest(BaseModel):
    passage: str
    question: str

class QAResponse(BaseModel):
    answer: str
    score: float
    start: int
    end: int
    is_impossible: bool

# ── No-answer threshold ──────────────────────────────────────────────────────
NO_ANSWER_THRESHOLD = 0.05  # If confidence < this, return "not found"

# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "Extractive QA API is running ✅"}


@app.post("/predict", response_model=QAResponse)
def predict(request: QARequest):
    # Validate inputs
    if not request.passage.strip():
        raise HTTPException(status_code=400, detail="Passage cannot be empty.")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(request.passage) > 10000:
        raise HTTPException(status_code=400, detail="Passage too long (max 10,000 chars).")

    # Run inference
    result = qa_pipeline(
        question=request.question,
        context=request.passage,
    )

    answer   = result["answer"]
    score    = round(result["score"], 4)
    start    = result.get("start", 0)
    end      = result.get("end", 0)

    # Decide if answer is impossible
    is_impossible = (
        score < NO_ANSWER_THRESHOLD or
        not answer.strip() or
        answer.strip() == ""
    )

    if is_impossible:
        answer = ""
        start  = 0
        end    = 0

    return QAResponse(
        answer=answer,
        score=score,
        start=start,
        end=end,
        is_impossible=is_impossible,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
