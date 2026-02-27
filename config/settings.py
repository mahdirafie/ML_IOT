from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    MONGO_URI: str = "mongodb://host.docker.internal:27017"
    MONGO_DB: str = "plc_db"

    # Prediction/modeling interval (set to 5 or 10 minutes)
    MODEL_INTERVAL_MINUTES: int = 5
    LOOKBACK_HOURS: int = 8
    FORECAST_HOURS: int = 6
    MAX_TRAIN_SAMPLES: int = 4000     # cap sequence windows to reduce memory/time
    PREDICTION_INTERVAL_MINUTES: int = 15
    RETRAIN_INTERVAL_DAYS: int = 7

    # Anomaly
    ANOMALY_CONTAMINATION: float = 0.05   # expected proportion of anomalies
    ANOMALY_THRESHOLD: float = 0.0        # decision threshold (if score < threshold)

    # Alert classification (synthetic labelling)
    TEMP_CRITICAL: float = 40.0
    TEMP_WARNING: float = 35.0
    HUMIDITY_CRITICAL: float = 80.0
    HUMIDITY_WARNING: float = 70.0
    SMOKE_CRITICAL: float = 1.0           # 1 = smoke detected

    # Model storage
    MODEL_DIR: str = "/app/models_storage"

    # Logging
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

    @property
    def MODEL_INTERVAL_SECONDS(self) -> int:
        return self.MODEL_INTERVAL_MINUTES * 60

    @property
    def STEPS_PER_HOUR(self) -> int:
        return max(1, 60 // self.MODEL_INTERVAL_MINUTES)

    @property
    def LOOKBACK_STEPS(self) -> int:
        return self.LOOKBACK_HOURS * self.STEPS_PER_HOUR

    @property
    def FORECAST_STEPS(self) -> int:
        return self.FORECAST_HOURS * self.STEPS_PER_HOUR

settings = Settings()