import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple
import pandas as pd
from config.settings import settings
from data.preprocessor import SENSOR_COLUMNS, clean_data, create_sequences, normalize_data
import logging

logger = logging.getLogger(__name__)

class LSTMPredictor:
    def __init__(self, plc_id: str, lookback: int = None, forecast: int = None):
        self.plc_id = plc_id
        self.lookback = lookback or settings.LOOKBACK_STEPS
        self.forecast = forecast or settings.FORECAST_STEPS
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.model_path = os.path.join(settings.MODEL_DIR, f"lstm_{plc_id}.h5")
        self.scaler_path = os.path.join(settings.MODEL_DIR, f"scaler_{plc_id}.pkl")

    def _build_model(self, n_features: int):
        model = Sequential([
            Input(shape=(self.lookback, n_features)),
            LSTM(32, return_sequences=True),
            Dropout(0.2),
            LSTM(16, return_sequences=False),
            Dropout(0.2),
            Dense(self.forecast * n_features)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def _resample_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            raise ValueError("Input data must include timestamp column")
        local_df = df.copy()
        local_df["timestamp"] = pd.to_datetime(local_df["timestamp"])
        local_df = local_df.sort_values("timestamp").set_index("timestamp")
        rule = f"{settings.MODEL_INTERVAL_MINUTES}min"
        # Use mean aggregation to stabilize noisy high-frequency signals.
        return local_df.resample(rule).mean(numeric_only=True).dropna(how="all").reset_index()

    def train(self, df: pd.DataFrame):
        """Train LSTM on historical data for this PLC."""
        logger.info(f"Training LSTM for PLC {self.plc_id}")
        df = self._resample_df(df)
        # Clean and select available sensors
        df_clean = clean_data(df)
        if df_clean.empty:
            raise ValueError("No data after cleaning")

        # Keep only columns that exist and are in SENSOR_COLUMNS
        available_cols = [c for c in SENSOR_COLUMNS if c in df_clean.columns]
        df_clean = df_clean[available_cols]
        self.feature_columns = available_cols

        # Normalize
        df_norm, self.scaler = normalize_data(df_clean)

        # Create sequences
        X, y = create_sequences(df_norm.values.astype(np.float32), self.lookback, self.forecast)
        if len(X) == 0:
            raise ValueError("Not enough resampled data to build training sequences")
        if len(X) > settings.MAX_TRAIN_SAMPLES:
            X = X[-settings.MAX_TRAIN_SAMPLES:]
            y = y[-settings.MAX_TRAIN_SAMPLES:]
        # y shape: (samples, forecast_steps, n_features)
        # Reshape y to (samples, forecast_steps * n_features) for Dense layer
        n_features = len(available_cols)
        y = y.reshape(-1, self.forecast * n_features)

        # Build and train
        self.model = self._build_model(n_features)
        early_stop = EarlyStopping(monitor='loss', patience=5)
        self.model.fit(X, y, epochs=30, batch_size=16, callbacks=[early_stop], verbose=0)

        # Save
        os.makedirs(settings.MODEL_DIR, exist_ok=True)
        self.model.save(self.model_path)
        with open(self.scaler_path, 'wb') as f:
            pickle.dump((self.scaler, self.feature_columns), f)

    def load(self):
        """Load pretrained model and scaler."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found for PLC {self.plc_id}")
        self.model = load_model(self.model_path, compile=False)
        self.model.compile(optimizer='adam', loss='mse')
        with open(self.scaler_path, 'rb') as f:
            self.scaler, self.feature_columns = pickle.load(f)

    def predict(self, recent_df: pd.DataFrame) -> np.ndarray:
        """Predict future values given recent data (same columns as training)."""
        if self.model is None:
            self.load()

        recent_df = self._resample_df(recent_df)
        # Ensure recent_df has the same columns as training
        missing_cols = set(self.feature_columns) - set(recent_df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")

        recent_df = recent_df[self.feature_columns].copy()
        # Clean and fill
        recent_df = recent_df.ffill().fillna(0)
        # Normalize using fitted scaler
        recent_norm, _ = normalize_data(recent_df, self.scaler)

        # Take last lookback steps
        if len(recent_norm) < self.lookback:
            raise ValueError(f"Insufficient data: need {self.lookback} steps, got {len(recent_norm)}")
        X = recent_norm.values[-self.lookback:].astype(np.float32).reshape(1, self.lookback, -1)

        y_pred = self.model.predict(X, verbose=0)
        n_features = len(self.feature_columns)
        y_pred = y_pred.reshape(-1, self.forecast, n_features)

        # Inverse transform
        y_pred_inv = []
        for step in range(self.forecast):
            step_pred = y_pred[0, step, :].reshape(1, -1)
            step_inv = self.scaler.inverse_transform(step_pred)
            y_pred_inv.append(step_inv.flatten())

        return np.array(y_pred_inv)  # shape (forecast, n_features)