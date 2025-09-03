from fastapi import FastAPI, HTTPException
from .schemas import TextRequest, PredictionResponse
from .model import sentiment_pipeline

app = FastAPI(title="AI/ML Backend", version="1.0")

@app.get("/ping")
def ping():
    return {"status": "ok", "message": "AI/ML backend running"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: TextRequest):
    text = request.text
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="`text` must be provided and non-empty")

    try:
        result = sentiment_pipeline(text)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model inference error: {e}")

    label = result.get("label", "").lower()
    if label.startswith("pos"):
        label = "positive"
    elif label.startswith("neg"):
        label = "negative"

    return PredictionResponse(label=label, score=round(float(result.get("score", 0.0)), 4))
