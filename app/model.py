import joblib
import pandas as pd
from app.config import MODEL_PATH, FEATURES
from app.logger import get_logger

log = get_logger(__name__)


class ModelService:
    def __init__(self):
        self.model = None

    def load(self):
        try:
            self.model = joblib.load(MODEL_PATH)
            log.info(f"Model loaded from {MODEL_PATH}")
        except Exception:
            log.exception("Failed to load model")
            self.model = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def predict(self, rows: list[dict]):
        X = pd.DataFrame(rows)[FEATURES]
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)[:, 1]
        return [(int(p), float(pr)) for p, pr in zip(preds, probs)]


model_service = ModelService()