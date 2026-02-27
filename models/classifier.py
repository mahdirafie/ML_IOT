import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class AlertClassifier:
    """Global classifier for alert severity (Critical, Warning, Normal)."""

    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.model_path = os.path.join(settings.MODEL_DIR, "alert_classifier.pkl")

    def _generate_labels(self, df: pd.DataFrame) -> pd.Series:
        """Synthetic labelling based on thresholds."""
        critical_conditions = []
        warning_conditions = []
        # Temperature
        if 'temperature' in df.columns:
            critical_conditions.append(df['temperature'] >= settings.TEMP_CRITICAL)
            warning_conditions.append(
                (df['temperature'] >= settings.TEMP_WARNING) & (df['temperature'] < settings.TEMP_CRITICAL)
            )
        if 'temperature_predicted' in df.columns:
            critical_conditions.append(df['temperature_predicted'] >= settings.TEMP_CRITICAL)
            warning_conditions.append(
                (df['temperature_predicted'] >= settings.TEMP_WARNING)
                & (df['temperature_predicted'] < settings.TEMP_CRITICAL)
            )
        # Humidity
        if 'humidity' in df.columns:
            critical_conditions.append(df['humidity'] >= settings.HUMIDITY_CRITICAL)
            warning_conditions.append(
                (df['humidity'] >= settings.HUMIDITY_WARNING) & (df['humidity'] < settings.HUMIDITY_CRITICAL)
            )
        if 'humidity_predicted' in df.columns:
            critical_conditions.append(df['humidity_predicted'] >= settings.HUMIDITY_CRITICAL)
            warning_conditions.append(
                (df['humidity_predicted'] >= settings.HUMIDITY_WARNING)
                & (df['humidity_predicted'] < settings.HUMIDITY_CRITICAL)
            )
        # Smoke (1 = critical)
        if 'smoke' in df.columns:
            critical_conditions.append(df['smoke'] >= settings.SMOKE_CRITICAL)
        if 'smoke_predicted' in df.columns:
            critical_conditions.append(df['smoke_predicted'] >= settings.SMOKE_CRITICAL)

        # Combine: critical if any critical condition, warning if any warning, else normal
        critical = (
            pd.concat(critical_conditions, axis=1).any(axis=1)
            if critical_conditions else pd.Series(False, index=df.index)
        )
        warning = (
            pd.concat(warning_conditions, axis=1).any(axis=1)
            if warning_conditions else pd.Series(False, index=df.index)
        )

        labels = pd.Series('Normal', index=df.index)
        labels[warning] = 'Warning'
        labels[critical] = 'Critical'
        return labels

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create feature vector from raw sensor data."""
        base_cols = [
            c for c in df.columns
            if c in ['temperature', 'humidity', 'smoke', 'temperature_predicted', 'humidity_predicted', 'smoke_predicted']
        ]
        features = df[base_cols].copy()
        features = features.apply(pd.to_numeric, errors='coerce')
        # Add rolling mean / std if enough data
        if 'temperature' in df.columns and len(df) > 10:
            features['temp_rolling_mean_10'] = df['temperature'].rolling(10).mean()
            features['temp_rolling_std_10'] = df['temperature'].rolling(10).std()
        if 'temperature_predicted' in df.columns and len(df) > 10:
            features['temp_pred_rolling_mean_10'] = df['temperature_predicted'].rolling(10).mean()
            features['temp_pred_rolling_std_10'] = df['temperature_predicted'].rolling(10).std()
        # Fill NaNs
        features = features.fillna(0)
        return features

    def train(self, df_all: pd.DataFrame):
        """
        Train on historical data from all PLCs.
        df_all should contain sensor columns and possibly other features.
        """
        logger.info("Training global alert classifier with synthetic labels")
        labels = self._generate_labels(df_all)
        features = self._extract_features(df_all)
        if features.shape[1] == 0:
            raise ValueError("No usable alert features found (expected temperature/humidity/smoke columns)")
        self.feature_columns = list(features.columns)

        # Encode labels
        label_map = {'Normal': 0, 'Warning': 1, 'Critical': 2}
        y = labels.map(label_map)

        # Drop rows where label is missing (if no thresholds applied)
        mask = y.notna()
        X = features[mask]
        y = y[mask].astype(int)

        if len(X) == 0:
            raise ValueError("No labeled data available for training")

        if len(X) < 20:
            raise ValueError("Not enough labeled data to train alert classifier (need at least 20 rows)")

        class_counts = y.value_counts()
        can_stratify = class_counts.min() >= 2 and len(class_counts) > 1
        stratify_y = y if can_stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_y
        )
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        acc = self.model.score(X_test, y_test)
        logger.info(f"Classifier trained, test accuracy: {acc:.3f}")

        os.makedirs(settings.MODEL_DIR, exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump((self.model, self.feature_columns), f)

    def load(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("Alert classifier model not found")
        with open(self.model_path, 'rb') as f:
            loaded = pickle.load(f)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                self.model, self.feature_columns = loaded
            else:
                self.model = loaded
                self.feature_columns = None

    def predict(self, features: pd.DataFrame) -> Tuple[str, Dict[str, float]]:
        """Predict severity and probabilities."""
        if self.model is None:
            self.load()
        features_df = self._extract_features(features)
        if self.feature_columns:
            features_df = features_df.reindex(columns=self.feature_columns, fill_value=0)
        raw_probs = self.model.predict_proba(features_df)[0]
        model_classes = list(self.model.classes_)
        pred = self.model.predict(features_df)[0]
        label_map = {0: 'Normal', 1: 'Warning', 2: 'Critical'}
        probability_map = {'Normal': 0.0, 'Warning': 0.0, 'Critical': 0.0}
        for class_id, prob in zip(model_classes, raw_probs):
            probability_map[label_map.get(int(class_id), 'Normal')] = float(prob)
        return label_map[int(pred)], probability_map