import logging
import os
from app.config import LOG_FILE

os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),          # console
        logging.FileHandler(LOG_FILE),    # logs/api.log
    ],
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)