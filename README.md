# Extractive Question Answering with RoBERTa

A fine-tuned **RoBERTa-base** model for extractive question answering on SQuAD 2.0, served via a **FastAPI** backend and tested through a browser-based frontend. The model extracts answers directly from a given passage and correctly handles unanswerable questions.

---

## Results

| Metric | Score |
|--------|-------|
| Exact Match | **74.80** |
| F1 Score | **77.51** |

---

## Project Structure

```
.
├── new_roberta.ipynb     # Model training notebook (Google Colab)
├── roberta.py            # FastAPI backend
├── roberta.html          # Frontend UI
├── train.csv             # Training data
├── validation.csv        # Validation data
└── README.md
```

> **Note:** The model checkpoint is not included in this repository due to its large size (~500MB). See the [Getting the Model](#getting-the-model) section below for how to obtain or recreate it.

---

## Model Details

| Property | Value |
|----------|-------|
| Base model | `roberta-base` |
| Task | Extractive Question Answering |
| Dataset | SQuAD 2.0 (answerable + unanswerable) |
| Max token length | 256 |
| Stride | 128 |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 3 |
| Learning rate | 3e-5 |
| LR scheduler | Cosine |
| Warmup ratio | 0.1 |
| Batch size (train) | 16 |
| Gradient accumulation | 2 (effective batch = 32) |
| Weight decay | 0.01 |
| Max grad norm | 1.0 |
| Mixed precision | fp16 |
| Early stopping patience | 7 |
| Eval / save every | 500 steps |
| Trained on | Google Colab (T4 GPU) |

---

## Getting the Model

The checkpoint is **not pushed to this repo** due to file size. You have two options:

**Option A — Retrain from scratch:**

Open `new_roberta.ipynb` in Google Colab, upload `train.csv` and `validation.csv`, and run all cells. The best checkpoint will be saved to your Google Drive at `qa_results/checkpoint-2000`. Download it and place it at the path set in `roberta.py`:
```
F:\checkpoints\roberta_checkpoint\checkpoint-2000
```
Or update `MODEL_PATH` in `roberta.py` to match wherever you save it.

**Option B — Use a public pretrained model temporarily:**

To test the API without your own checkpoint, change `MODEL_PATH` in `roberta.py` to a public Hugging Face model:
```python
MODEL_PATH = "deepset/roberta-base-squad2"
```
This downloads automatically (~500MB) on first run.

---

## Running the Project

### 1. Install dependencies

```bash
pip install fastapi uvicorn transformers torch pydantic
```

### 2. Update the checkpoint path

Open `roberta.py` and set `MODEL_PATH` to your local checkpoint folder:
```python
MODEL_PATH = r"F:\checkpoints\roberta_checkpoint\checkpoint-2000"
```

### 3. Start the backend

```bash
python -m uvicorn roberta:app --reload --port 8000
```

Verify it is running by visiting `http://localhost:8000`. You should see:
```json
{"status": "Extractive QA API is running ✅"}
```

### 4. Open the frontend

Open `roberta.html` directly in your browser — no extra server needed. The frontend connects to the backend at `http://localhost:8000/predict` automatically.

---

## API Reference

### `POST /predict`

**Request body:**
```json
{
  "passage": "The Eiffel Tower is located in Paris, France.",
  "question": "Where is the Eiffel Tower?"
}
```

**Response:**
```json
{
  "answer": "Paris, France",
  "score": 0.9821,
  "start": 35,
  "end": 48,
  "is_impossible": false
}
```

When the answer is not present in the passage, `is_impossible` returns `true` and `answer` returns an empty string.

### `GET /health`

Returns the current model path and device (CPU/GPU).

---

## Sample Questions to Test

**Passage:**
```
The Amazon River is the largest river in the world by discharge volume.
It flows through Brazil, Peru, and Colombia and is approximately 6,400 kilometres long.
```

| Question | Expected Answer |
|----------|----------------|
| How long is the Amazon River? | `6,400 kilometres` |
| Which countries does it flow through? | `Brazil, Peru, and Colombia` |
| What is the ticket price? | ⚠ Answer not found |

---

## Dependencies

```
torch
transformers
fastapi
uvicorn
pydantic
pandas
numpy
datasets
accelerate
evaluate
```

---

## Notes

- The no-answer threshold in `roberta.py` is set to `0.05`. Predictions with a confidence score below this are treated as unanswerable regardless of what the model returns.
- The model runs on CPU automatically if no GPU is detected (`device=-1`). On a CPU-only machine expect 2–5 seconds per prediction.
- The frontend sends `passage` and `question` which map directly to the `QARequest` schema in `roberta.py`.
- Training used `EarlyStoppingCallback` with patience 7, evaluating every 500 steps and keeping only the 2 best checkpoints to save Drive space.
