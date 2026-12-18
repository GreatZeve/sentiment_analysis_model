from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run 'main.ipynb' notebook first."
    )

model = joblib.load(MODEL_PATH)
app = FastAPI(title="Restaurant Review Sentiment Analysis API")


class ReviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class PredictionResponse(BaseModel):
    prediction: int
    sentiment: Literal["positive", "negative"]


@app.post("/predict", response_model=PredictionResponse)
def predict_review(request: ReviewRequest) -> PredictionResponse:
    review = request.text.strip()
    if not review:
        raise HTTPException(
            status_code=422, detail="text must contain non-whitespace characters"
        )

    prediction = int(model.predict([review])[0])
    sentiment: Literal["positive", "negative"] = (
        "positive" if prediction == 1 else "negative"
    )
    return PredictionResponse(prediction=prediction, sentiment=sentiment)
