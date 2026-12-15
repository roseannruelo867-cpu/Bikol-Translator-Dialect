PROJECT_DIR = "/content/Viracnon_Caramoranon_NMT_Project"
os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(os.path.join(PROJECT_DIR, "adapter"), exist_ok=True)

api_code = r'''
import os, time, sqlite3
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = os.getenv("MODEL_NAME", "google/mt5-small")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", str(BASE_DIR / "adapter"))
DB_PATH = str(BASE_DIR / "feedback.db")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not (Path(ADAPTER_DIR) / "adapter_config.json").exists():
    raise RuntimeError(f"LoRA adapter not found in {ADAPTER_DIR}. Copy the trained adapter files into the adapter folder.")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=False)
base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR).to(DEVICE).eval()

app = FastAPI(title="Viracnon and Caramoranon NMT API", version="1.0.0")

class TranslateRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=3000)
    source_lang: str = Field(default="Viracnon")
    target_lang: str = Field(default="English")

class FeedbackRequest(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str = "English"
    translated_text: str
    user_comment: str = ""

def init_db():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                user_comment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )"""
        )

init_db()

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}

@app.post("/api/v1/translate")
def translate(request: TranslateRequest):
    if request.source_lang not in ("Viracnon", "Caramoranon"):
        raise HTTPException(status_code=400, detail="source_lang must be Viracnon or Caramoranon.")
    if request.target_lang != "English":
        raise HTTPException(status_code=400, detail="This trained pipeline currently translates dialects to English.")
    text = request.source_text.strip()
    prompt = f"translate from {request.source_lang} to English: {text}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=128, num_beams=4,
            output_scores=True, return_dict_in_generate=True
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000
    translated = tokenizer.decode(generated.sequences[0], skip_special_tokens=True)
    if not translated.strip():
        raise HTTPException(status_code=500, detail="The model returned an empty translation. Check the trained adapter and loss history.")
    return {
        "status": "success",
        "translated_text": translated.strip(),
        "confidence_score": None,
        "confidence_note": "Confidence scoring is not implemented; no probability is reported.",
        "inference_latency_ms": round(latency_ms, 2)
    }

@app.post("/api/v1/feedback")
def save_feedback(request: FeedbackRequest):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """INSERT INTO feedback
            (source_text, source_lang, target_lang, translated_text, user_comment)
            VALUES (?, ?, ?, ?, ?)""",
            (request.source_text, request.source_lang, request.target_lang,
             request.translated_text, request.user_comment)
        )
    return {"status": "success", "message": "Feedback recorded."}
'''

with open(os.path.join(PROJECT_DIR, "main.py"), "w", encoding="utf-8") as f:
    f.write(api_code)

print("Created:", os.path.join(PROJECT_DIR, "main.py"))
