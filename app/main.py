from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Natural Gas Direction API")
model = joblib.load("models/model.joblib")
FEATURES = ["ret_1", "ret_5", "ma_ratio", "vol_10", "volu_chg", "oi_chg"]
class PredictRequest(BaseModel):
    ret_1: float
    ret_5: float
    ma_ratio: float
    vol_10: float
    volu_chg: float
    oi_chg: float

class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability_up: float

@app.get("/")
def root():
    return {"message": "Natural Gas API is running"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    X = pd.DataFrame([req.model_dump()])[FEATURES]
    pred = int(model.predict(X)[0])
    prob_up = float(model.predict_proba(X)[0][1])
    return PredictResponse(
        prediction=pred,
        label="up" if pred == 1 else "down",
        probability_up=prob_up,
    )