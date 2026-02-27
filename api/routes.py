from fastapi import APIRouter, HTTPException
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np

from data.database import ml_predictions
from data.repositories import get_latest_data, get_plc_data
from models.predictor import LSTMPredictor
from models.anomaly import AnomalyDetector
from models.classifier import AlertClassifier
from models.recommender import RuleBasedRecommender
from config.settings import settings
from data.preprocessor import SENSOR_COLUMNS

router = APIRouter(prefix="/api/v1")
STEPS_PER_HOUR = settings.STEPS_PER_HOUR

recommender = RuleBasedRecommender()
classifier = AlertClassifier()
try:
    classifier.load()
except FileNotFoundError:
    pass  # will be trained later

@router.get("/predict/{plc_id}")
async def predict(plc_id: str, sensor: Optional[str] = None, hours: int = 6):
    """Return predicted values for the next `hours` for the given PLC."""
    try:
        # 1. Get the latest data point to know the most recent timestamp
        latest = get_latest_data(plc_id)
        if not latest:
            raise HTTPException(status_code=404, detail="No data found for this PLC")

        # 2. Use its timestamp as the end of the lookback window
        end = latest["timestamp"]
        start = end - timedelta(seconds=settings.LOOKBACK_STEPS * settings.MODEL_INTERVAL_SECONDS)

        # 3. Fetch historical data for that window
        data = get_plc_data(plc_id, start, end)
        if not data:
            raise HTTPException(status_code=404, detail="No historical data found in the required window")

        # 4. Convert to DataFrame
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # 5. Load or create predictor
        predictor = LSTMPredictor(plc_id)
        try:
            predictor.load()
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Model not trained yet")

        # 6. Get predictions
        pred_array = predictor.predict(df)
        # pred_array shape: (forecast, n_features)
        requested_steps = hours * STEPS_PER_HOUR
        if requested_steps <= 0:
            raise HTTPException(status_code=400, detail="hours must be greater than 0")
        if requested_steps > predictor.forecast:
            max_hours = predictor.forecast // STEPS_PER_HOUR
            raise HTTPException(
                status_code=400,
                detail=f"Requested horizon exceeds trained forecast. Max supported hours: {max_hours}"
            )

        # 7. Build response timestamps (starting from latest + sensor interval)
        timestamps = [
            end + timedelta(seconds=settings.MODEL_INTERVAL_SECONDS * (i + 1))
            for i in range(requested_steps)
        ]

        # 8. Format output, replacing NaN/inf with None
        result = {}
        for idx, col in enumerate(predictor.feature_columns):
            if sensor and col != sensor:
                continue
            values = []
            for i, ts in enumerate(timestamps):
                val = pred_array[i, idx]
                if not np.isfinite(val):
                    val = None
                else:
                    val = float(val)   # convert to Python float
                values.append({"timestamp": ts.isoformat(), "value": val})
            result[col] = values
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/anomaly/{plc_id}")
async def anomaly(plc_id: str):
    """Return anomaly score and flag for latest data point."""
    latest = get_latest_data(plc_id)
    if not latest:
        raise HTTPException(status_code=404, detail="No data found")
    try:
        detector = AnomalyDetector(plc_id)
        try:
            detector.load()
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Anomaly model not trained")
        series = pd.Series(latest)
        score = detector.score(series)
        is_anomaly = score < settings.ANOMALY_THRESHOLD
        return {"plc_id": plc_id, "timestamp": latest['timestamp'], "anomaly_score": score, "is_anomaly": is_anomaly}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/alert/{plc_id}")
async def alert(plc_id: str):
    """Return current alert level and details."""
    latest = get_latest_data(plc_id)
    if not latest:
        raise HTTPException(status_code=404, detail="No data found")
    try:
        df = pd.DataFrame([latest])
        features = df.reindex(columns=SENSOR_COLUMNS, fill_value=0).fillna(0)

        # Include first-step predicted values to classify by current + near-future risk
        pred_doc = ml_predictions.find_one({"plc_id": plc_id}, sort=[("timestamp", -1)])
        if pred_doc:
            for key, values in pred_doc.get("predictions", {}).items():
                if isinstance(values, list) and values:
                    features[f"{key}_predicted"] = values[0]

        level, probabilities = classifier.predict(features)
        return {
            "plc_id": plc_id,
            "timestamp": latest['timestamp'],
            "alert_level": level,
            "probabilities": probabilities
        }
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Alert classifier model not trained")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/recommendation/{plc_id}")
async def recommendation(plc_id: str):
    """Return list of recommended actions based on current state."""
    latest = get_latest_data(plc_id)
    if not latest:
        raise HTTPException(status_code=404, detail="No data found")
    try:
        # Build context dict with sensor values + maybe predictions
        context = {k: v for k, v in latest.items() if k in SENSOR_COLUMNS and v is not None}
        # Add predicted values? Could fetch from ml_predictions
        pred_doc = ml_predictions.find_one({"plc_id": plc_id}, sort=[("timestamp", -1)])
        if pred_doc:
            for key, values in pred_doc.get("predictions", {}).items():
                if isinstance(values, list) and values:
                    context[f"{key}_predicted"] = values[0]
        recs = recommender.evaluate(context)
        return {"plc_id": plc_id, "timestamp": latest['timestamp'], "recommendations": recs}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Admin/training endpoints
@router.post("/train")
async def trigger_training(plc_id: Optional[str] = None):
    """Retrain models. If plc_id omitted, retrain all."""
    # This would trigger background task; for simplicity we call directly
    from scheduler.jobs import train_all_plcs
    try:
        if plc_id:
            # train single PLC (predictor + anomaly)
            # ... similar to train_all but for one
            pass
        else:
            train_all_plcs()
        return {"status": "training started"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))