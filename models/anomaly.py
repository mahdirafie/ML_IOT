import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from typing import Optional
from config.settings import settings
from data.preprocessor import SENSOR_COLUMNS, clean_data
import logging

logger = logging.getLogger(__name__)

class AnomalyDetector:
    def __init__(self, plc_id: str):
        self.plc_id = plc_id
        self.model = None
        self.feature_columns = None
        self.model_path = os.path.join(settings.MODEL_DIR, f"iforest_{plc_id}.pkl")

    def train(self, df: pd.DataFrame):
        logger.info(f"Training Isolation Forest for PLC {self.plc_id}")
        df_clean = clean_data(df)
        if df_clean.empty:
            raise ValueError("No data after cleaning")

        # Use all available sensor columns
        available_cols = [c for c in SENSOR_COLUMNS if c in df_clean.columns]
        df_clean = df_clean[available_cols].fillna(0)
        self.feature_columns = available_cols

        self.model = IsolationForest(
            contamination=settings.ANOMALY_CONTAMINATION,
            random_state=42
        )
        self.model.fit(df_clean)

        os.makedirs(settings.MODEL_DIR, exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump((self.model, self.feature_columns), f)

    def load(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Anomaly model not found for PLC {self.plc_id}")
        with open(self.model_path, 'rb') as f:
            self.model, self.feature_columns = pickle.load(f)

    def score(self, data_point: pd.Series) -> float:
        """Return anomaly score (more negative = more anomalous)."""
        if self.model is None:
            self.load()

        # Ensure data_point has required columns
        missing = set(self.feature_columns) - set(data_point.index)
        if missing:
            # Fill missing with 0 (or could use mean from training)
            for col in missing:
                data_point[col] = 0.0

        X = data_point[self.feature_columns].values.reshape(1, -1)
        score = self.model.decision_function(X)[0]  # lower = more anomalous
        return float(score)