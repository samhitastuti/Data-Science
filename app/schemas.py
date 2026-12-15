from typing import List
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    ret_1: float = Field(..., ge=-1, le=1, description="1-day return")
    ret_5: float = Field(..., ge=-1, le=1, description="5-day return")
    ma_ratio: float = Field(..., gt=0, le=5, description="5-day MA / 20-day MA")
    vol_10: float = Field(..., ge=0, le=1, description="10-day volatility")
    volu_chg: float = Field(..., description="Volume % change")
    oi_chg: float = Field(..., description="Open interest % change")


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability_up: float


class BatchRequest(BaseModel):
    items: List[PredictRequest]


class BatchResponse(BaseModel):
    count: int
    predictions: List[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool