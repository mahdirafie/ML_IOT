from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
import logging
from datetime import datetime, timedelta
import pandas as pd

from data.database import plc_collection, plc_data_collection, ml_predictions, ml_anomalies, ml_alerts, ml_recommendations
from data.repositories import get_all_active_plcs, get_plc_data
from models.predictor import LSTMPredictor
from models.anomaly import AnomalyDetector
from models.classifier import AlertClassifier
from models.recommender import RuleBasedRecommender
from config.settings import settings
from data.preprocessor import SENSOR_COLUMNS

logger = logging.getLogger(__name__)
scheduler = BackgroundScheduler()

def update_predictions():
    """Run prediction for all active PLCs and store results."""
    plcs = get_all_active_plcs()
    logger.info(f"Running prediction update for {len(plcs)} PLCs")
    for plc in plcs:
        plc_id = str(plc['_id'])
        try:
            # Fetch recent data for prediction
            end = datetime.utcnow()
            start = end - timedelta(seconds=settings.LOOKBACK_STEPS * settings.MODEL_INTERVAL_SECONDS)
            data = get_plc_data(plc_id, start, end)
            if len(data) < settings.LOOKBACK_STEPS:
                logger.warning(f"Insufficient data for PLC {plc_id}, skipping")
                continue

            df = pd.DataFrame(data)
            predictor = LSTMPredictor(plc_id)
            try:
                predictor.load()
            except FileNotFoundError:
                logger.warning(f"Model for PLC {plc_id} not found, skipping")
                continue

            pred_array = predictor.predict(df)
            # Store predictions
            doc = {
                "plc_id": plc_id,
                "timestamp": datetime.utcnow(),
                "predictions": {
                    col: pred_array[:, i].tolist()
                    for i, col in enumerate(predictor.feature_columns)
                },
                "forecast_start": end,
                "forecast_end": end + timedelta(seconds=settings.FORECAST_STEPS * settings.MODEL_INTERVAL_SECONDS)
            }
            ml_predictions.insert_one(doc)
        except Exception as e:
            logger.error(f"Error predicting PLC {plc_id}: {e}")

def update_anomalies():
    """Compute anomaly score for latest data point of each PLC."""
    plcs = get_all_active_plcs()
    for plc in plcs:
        plc_id = str(plc['_id'])
        try:
            latest = plc_data_collection.find_one({"plc": plc['_id']}, sort=[("timestamp", -1)])
            if not latest:
                continue
            detector = AnomalyDetector(plc_id)
            try:
                detector.load()
            except FileNotFoundError:
                continue
            series = pd.Series(latest)
            score = detector.score(series)
            is_anomaly = score < settings.ANOMALY_THRESHOLD
            ml_anomalies.insert_one({
                "plc_id": plc_id,
                "timestamp": latest['timestamp'],
                "anomaly_score": score,
                "is_anomaly": is_anomaly
            })
        except Exception as e:
            logger.error(f"Error anomaly for PLC {plc_id}: {e}")

def update_alerts():
    """Classify alert level for latest data of each PLC."""
    classifier = AlertClassifier()
    try:
        classifier.load()
    except FileNotFoundError:
        logger.error("Alert classifier not trained")
        return

    plcs = get_all_active_plcs()
    for plc in plcs:
        plc_id = str(plc['_id'])
        try:
            latest = plc_data_collection.find_one({"plc": plc['_id']}, sort=[("timestamp", -1)])
            if not latest:
                continue
            features = pd.DataFrame([latest]).reindex(columns=SENSOR_COLUMNS, fill_value=0).fillna(0)

            # Include first-step predicted values to classify by current + near-future risk
            pred_doc = ml_predictions.find_one({"plc_id": plc_id}, sort=[("timestamp", -1)])
            if pred_doc:
                for key, values in pred_doc.get("predictions", {}).items():
                    if isinstance(values, list) and values:
                        features[f"{key}_predicted"] = values[0]

            level, probabilities = classifier.predict(features)
            ml_alerts.insert_one({
                "plc_id": plc_id,
                "timestamp": latest['timestamp'],
                "alert_level": level,
                "probabilities": probabilities
            })
        except Exception as e:
            logger.error(f"Error alert for PLC {plc_id}: {e}")

def update_recommendations():
    """Generate recommendations for each PLC based on latest state."""
    recommender = RuleBasedRecommender()
    plcs = get_all_active_plcs()
    for plc in plcs:
        plc_id = str(plc['_id'])
        try:
            latest = plc_data_collection.find_one({"plc": plc['_id']}, sort=[("timestamp", -1)])
            if not latest:
                continue
            context = {k: v for k, v in latest.items() if k in SENSOR_COLUMNS and v is not None}
            # Include latest predictions if available
            pred_doc = ml_predictions.find_one({"plc_id": plc_id}, sort=[("timestamp", -1)])
            if pred_doc:
                for key, values in pred_doc.get("predictions", {}).items():
                    if isinstance(values, list) and values:
                        context[f"{key}_predicted"] = values[0]
            recs = recommender.evaluate(context)
            ml_recommendations.insert_one({
                "plc_id": plc_id,
                "timestamp": latest['timestamp'],
                "recommendations": recs
            })
        except Exception as e:
            logger.error(f"Error recommendation for PLC {plc_id}: {e}")

def train_all_plcs():
    """Train LSTM and Isolation Forest models for all PLCs with sufficient data."""
    plcs = get_all_active_plcs()
    logger.info(f"Starting training for {len(plcs)} PLCs")
    for plc in plcs:
        plc_id = str(plc['_id'])
        try:
            # Anchor training window to the latest available PLC timestamp.
            latest = plc_data_collection.find_one({"plc": plc["_id"]}, sort=[("timestamp", -1)])
            if not latest or "timestamp" not in latest:
                logger.warning(f"No timestamped data for PLC {plc_id}, skipping training")
                continue
            end = latest["timestamp"]
            start = end - timedelta(days=30)
            data = get_plc_data(plc_id, start, end)
            if len(data) < 1000:  # arbitrary threshold
                logger.warning(f"Insufficient data for PLC {plc_id}, skipping training")
                continue

            df = pd.DataFrame(data)

            # Train predictor
            predictor = LSTMPredictor(plc_id)
            predictor.train(df)

            # Train anomaly detector
            detector = AnomalyDetector(plc_id)
            detector.train(df)

            logger.info(f"Trained models for PLC {plc_id}")
        except Exception as e:
            logger.error(f"Training failed for PLC {plc_id}: {e}")

    # Train global alert classifier using data from all PLCs
    try:
        global_latest = plc_data_collection.find_one(sort=[("timestamp", -1)])
        if not global_latest or "timestamp" not in global_latest:
            logger.warning("No global timestamped PLC data found; skipping alert classifier training")
            return
        training_window_start = global_latest["timestamp"] - timedelta(days=30)
        all_data = list(plc_data_collection.find({"timestamp": {"$gte": training_window_start}}))
        if len(all_data) > 100:
            df_all = pd.DataFrame(all_data)
            classifier = AlertClassifier()
            classifier.train(df_all)
    except Exception as e:
        logger.error(f"Failed to train global classifier: {e}")

def start_scheduler():
    scheduler.add_job(
        update_predictions,
        trigger=IntervalTrigger(minutes=settings.PREDICTION_INTERVAL_MINUTES),
        id="update_predictions",
        replace_existing=True
    )
    scheduler.add_job(
        update_anomalies,
        trigger=IntervalTrigger(minutes=5),
        id="update_anomalies",
        replace_existing=True
    )
    scheduler.add_job(
        update_alerts,
        trigger=IntervalTrigger(minutes=5),
        id="update_alerts",
        replace_existing=True
    )
    scheduler.add_job(
        update_recommendations,
        trigger=IntervalTrigger(minutes=5),
        id="update_recommendations",
        replace_existing=True
    )
    # Train once a week
    scheduler.add_job(
        train_all_plcs,
        trigger=IntervalTrigger(days=settings.RETRAIN_INTERVAL_DAYS),
        id="train_all_plcs",
        replace_existing=True
    )
    scheduler.start()
    logger.info("Scheduler started")