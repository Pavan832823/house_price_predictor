"""
models/price_model.py
─────────────────────────────────────────────────────────────────
STEP 3 — XGBoost Price Regression

Inputs:
  - house_type  (from classifier, encoded)
  - cv_features (from OpenCV analysis, including finish_quality)
  - sq_ft       (optional manual input)

Trained on California Housing + augmented with house-type priors.
"""

import os
import joblib
import logging
import numpy as np

logger = logging.getLogger(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "price_model.pkl")

# House type encoding (ordinal by typical price tier)
HOUSE_TYPE_ENCODING = {
    "luxury_villa":  7,
    "commercial":    6,
    "modern_house":  5,
    "townhouse":     4,
    "apartment":     3,
    "cottage":       2,
    "old_house":     1,
    "unknown":       3,   # default lower — unknown should not assume mid-tier
}

# Base USD/sqft by house type (US market reference)
BASE_USD_SQFT = {
    "luxury_villa":  480,
    "commercial":    320,
    "modern_house":  290,
    "townhouse":     210,
    "apartment":     230,
    "cottage":       175,
    "old_house":     145,
    "unknown":       180,  # lowered from 220
}

# Finish quality → income multiplier applied to the quality score
FINISH_QUALITY_MULTIPLIER = {
    "premium":  1.00,
    "standard": 0.72,
    "budget":   0.42,
    "bare":     0.22,
}

# Room context → price adjustment factor
CONTEXT_PRICE_FACTOR = {
    "interior_bright": 1.00,
    "wide_angle":      1.00,
    "standard":        0.95,
    "portrait":        0.88,
    "low_light":       0.78,
    "overexposed":     0.70,   # blown light = poor quality photo / space
}


def _train_model():
    """Train XGBoost on California Housing with feature engineering."""
    logger.info("Training XGBoost price model...")
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import r2_score, mean_absolute_error
    import xgboost as xgb
    import pandas as pd

    data = fetch_california_housing()
    df   = pd.DataFrame(data.data, columns=data.feature_names)

    # Feature engineering
    df["RoomsPerPerson"]  = df["AveRooms"]  / (df["AveOccup"] + 1e-9)
    df["BedroomRatio"]    = df["AveBedrms"] / (df["AveRooms"] + 1e-9)
    df["PopDensity"]      = df["Population"]/ (df["AveOccup"] + 1e-9)
    df["IncomePerRoom"]   = df["MedInc"]    / (df["AveRooms"] + 1e-9)
    df["CoastalProx"]     = np.sqrt((df["Latitude"]-34.0)**2 + (df["Longitude"]+118.0)**2)

    X = df.values
    y = data.target * 100_000  # USD

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.15, random_state=42)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", xgb.XGBRegressor(
            n_estimators=600, max_depth=6, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.8,
            min_child_weight=3, reg_alpha=0.1, reg_lambda=1.2,
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    pipe.fit(X_tr, y_tr)

    r2  = r2_score(y_te, pipe.predict(X_te))
    mae = mean_absolute_error(y_te, pipe.predict(X_te))
    logger.info(f"Price model — R²={r2:.4f}  MAE=${mae:,.0f}")

    joblib.dump({"model": pipe, "r2": r2, "mae": mae,
                 "features": list(df.columns)}, MODEL_PATH)
    return pipe, r2


def load_price_model():
    if os.path.exists(MODEL_PATH):
        obj = joblib.load(MODEL_PATH)
        if isinstance(obj, dict):
            return obj["model"], obj.get("r2", 0.84)
        return obj, 0.84
    return _train_model()


class HousePriceModel:
    def __init__(self):
        self._model, self.r2 = load_price_model()

    def predict(self, house_type: str, cv_features: dict, sq_ft: float = None) -> dict:
        """
        Returns price prediction with confidence interval.
        sq_ft is optional — estimated from house type + visual features if not provided.
        """
        brightness = cv_features.get("brightness_score", 0.5)
        edge       = cv_features.get("edge_complexity_score", 0.5)
        color      = cv_features.get("color_quality_score", 0.5)
        sharpness  = cv_features.get("sharpness_score", 0.5)
        texture    = cv_features.get("texture_richness_score", 0.5)
        space      = cv_features.get("space_openness_score", 0.5)
        finish     = cv_features.get("finish_quality", "standard")
        context    = cv_features.get("room_context", "standard")

        # Raw weighted quality score from CV signals
        raw_quality = (
            brightness * 0.18 + edge * 0.20 + color * 0.22 +
            sharpness  * 0.16 + texture * 0.14 + space * 0.10
        )

        # Apply finish quality multiplier — this is the key correction
        # A budget room should dramatically reduce the quality score
        finish_mult = FINISH_QUALITY_MULTIPLIER.get(finish, 0.65)
        avg_quality = raw_quality * finish_mult

        # Context penalty applied to final price, not quality score
        context_factor = CONTEXT_PRICE_FACTOR.get(context, 0.90)

        # House type prior
        type_enc    = HOUSE_TYPE_ENCODING.get(house_type, 3)
        type_factor = type_enc / 7.0  # normalise 0→1

        # Combine quality + type — quality dominates more now
        combined_quality = avg_quality * 0.75 + type_factor * 0.25

        est_rooms    = max(2.0, (sq_ft / 200.0) if sq_ft else (2 + type_enc * 0.4))
        est_bedrooms = max(1.0, est_rooms / 3.2)
        # Income estimate is more conservative now
        est_income   = 1.0 + combined_quality * 7.0   # was 2.0 + cq * 9.0
        house_age    = max(1, 50 - combined_quality * 35)
        ave_occup    = max(1.5, 4.0 - combined_quality * 1.5)
        population   = 800 + combined_quality * 900

        X = np.array([[
            est_income, house_age, est_rooms, est_bedrooms,
            population, ave_occup,
            34.0 + combined_quality * 3.0,
            -118.0 - combined_quality * 2.0,
            est_rooms / ave_occup,
            est_bedrooms / est_rooms,
            population / ave_occup,
            est_income / est_rooms,
            2.0 + (1 - combined_quality) * 9.0,
        ]])

        raw_pred = float(self._model.predict(X)[0])

        # Scale by sq_ft
        if sq_ft and sq_ft > 0:
            sqft_factor = (sq_ft / 1400.0) ** 0.80
        else:
            default_sqft = {
                "luxury_villa": 4500, "modern_house": 2200,
                "apartment": 900,    "townhouse": 1600,
                "cottage": 1100,     "old_house": 1400,
                "commercial": 3000,  "unknown": 1000,  # lowered from 1600
            }
            estimated_sq = default_sqft.get(house_type, 1000)
            sqft_factor  = (estimated_sq / 1400.0) ** 0.80

        price_usd = raw_pred * sqft_factor * context_factor
        price_usd = max(5_000, price_usd)

        # Wider uncertainty for budget/bare finishes
        base_uncertainty = 0.14 + (1 - avg_quality) * 0.12
        if finish in ("budget", "bare"):
            base_uncertainty += 0.08
        low  = price_usd * (1 - base_uncertainty)
        high = price_usd * (1 + base_uncertainty)

        # Grade uses raw_quality (before finish mult) for display fairness
        grade_map = [(0.82,"A"),(0.68,"B"),(0.52,"C"),(0.36,"D")]
        grade = next((g for t, g in grade_map if raw_quality >= t), "F")

        logger.info(f"Price: ${price_usd:,.0f}  grade={grade}  raw_q={raw_quality:.3f}  finish={finish}  ctx={context}")

        return {
            "price_usd":       round(price_usd, 2),
            "price_low_usd":   round(max(5_000, low), 2),
            "price_high_usd":  round(high, 2),
            "quality_score":   round(raw_quality * 100, 1),
            "grade":           grade,
            "confidence":      round((1 - base_uncertainty) * 100, 1),
            "sq_ft_used":      sq_ft if sq_ft else None,
            "sq_ft_estimated": sq_ft is None,
            "finish_quality":  finish,
        }


_model_instance = None

def get_price_model() -> HousePriceModel:
    global _model_instance
    if _model_instance is None:
        _model_instance = HousePriceModel()
    return _model_instance