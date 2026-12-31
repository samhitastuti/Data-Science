from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app.config import MAX_BATCH_SIZE
from app.logger import get_logger
from app.model import model_service
from app.schemas import (
    PredictRequest, PredictResponse,
    BatchRequest, BatchResponse, HealthResponse,
)

log = get_logger("ng-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    yield
    log.info("Shutting down")


app = FastAPI(title="Natural Gas Direction API", version="1.0", lifespan=lifespan)


def to_response(pred: int, prob: float) -> PredictResponse:
    return PredictResponse(
        prediction=pred,
        label="up" if pred == 1 else "down",
        probability_up=round(prob, 4),
    )


def require_model():
    if not model_service.loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if model_service.loaded else "degraded",
        model_loaded=model_service.loaded,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    require_model()
    try:
        pred, prob = model_service.predict([req.model_dump()])[0]
    except Exception:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")
    log.info(f"predict | input={req.model_dump()} | pred={pred} | p_up={prob:.3f}")
    return to_response(pred, prob)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    require_model()
    if not req.items:
        raise HTTPException(status_code=400, detail="items cannot be empty")
    if len(req.items) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"max {MAX_BATCH_SIZE} items per request")
    try:
        results = model_service.predict([i.model_dump() for i in req.items])
    except Exception:
        log.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed")
    log.info(f"predict_batch | n={len(results)}")
    return BatchResponse(count=len(results), predictions=[to_response(p, pr) for p, pr in results])