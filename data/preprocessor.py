import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.preprocessing import StandardScaler

SENSOR_COLUMNS = [
    "temperature", "humidity", "smoke", "rack1", "rack2", "rack3",
    "airConditioner", "upsPower", "cityPower", "waterLeakage",
    "rackDoor", "roomDoor", "rack4", "rack5", "rack6", "rack7",
    "rack8", "rack9", "maxRoomTemperature", "maxRoomHumidity",
    "maxRackTemperature", "maxWaterLeakage", "maxSmoke2", "maxWaterLeakage2",
    "sensorStatus", "sensorStatus2", "smoke2", "waterLeakage2"
]

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Forward fill short gaps, drop rows with too many NaNs."""
    df = df.copy()
    # Keep only sensor columns + timestamp
    cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    df = df[["timestamp"] + cols].set_index("timestamp")
    # Fill missing with forward fill (bounded short gaps only)
    df = df.ffill(limit=6)
    # Drop rows where all sensors are NaN
    df = df.dropna(how='all')
    return df

def create_sequences(data: np.ndarray, lookback: int, forecast: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(data) - lookback - forecast + 1):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback:i+lookback+forecast])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def normalize_data(df: pd.DataFrame, scaler: StandardScaler = None) -> Tuple[pd.DataFrame, StandardScaler]:
    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(df)
    else:
        scaled = scaler.transform(df)
    scaled_df = pd.DataFrame(scaled, index=df.index, columns=df.columns, dtype=np.float32)
    return scaled_df, scaler