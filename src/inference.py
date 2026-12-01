"""Load the saved podium model and validate complete manual feature rows."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load(Path(__file__).resolve().parents[1] / "reports" / "models" / "podium_companion.joblib")

# Bounds follow the modeling_table.csv input ranges for the supplied 2003–2024 data.
INPUT_RANGES = {
    "grid_for_analysis": (1, 24),
    "qualifying_position": (1, 24),
    "recent_podium_rate": (0, 100),
    "recent_avg_finish": (1, 24),
    "past_races_used": (0, 5),
    "driver_points_before_race": (0, 549),
    "driver_standing_before_race": (1, 27),
    "constructor_points_before_race": (0, 822),
    "constructor_standing_before_race": (1, 12),
}
INTEGER_INPUTS = {
    "grid_for_analysis", "qualifying_position", "past_races_used",
    "driver_standing_before_race", "constructor_standing_before_race",
}


def predict_manual_podium(record, fitted_bundle=None):
    """Require every manual input to be present, finite, and within the documented range."""
    fitted = bundle if fitted_bundle is None else fitted_bundle
    if not isinstance(record, dict):
        raise TypeError("Provide a dictionary of pre-race features.")
    numeric = fitted["numeric_features"]
    required = numeric + (["constructorId"] if fitted["include_constructor"] else [])
    unexpected = set(record) - set(required)
    if unexpected:
        raise ValueError("Unexpected or post-race fields: " + ", ".join(sorted(unexpected)))
    values = {}
    for feature in required:
        value = record.get(feature)
        if not pd.api.types.is_scalar(value) or value is None or pd.isna(value):
            raise ValueError(feature + " is required.")
        if isinstance(value, str):
            value = value.strip()
            if value in ("", r"\N"):
                raise ValueError(feature + " is required.")
        if feature == "constructorId":
            values[feature] = value
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(feature + " must be numeric.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(feature + " must be numeric.") from None
        if not np.isfinite(number):
            raise ValueError(feature + " must be a finite number.")
        lower, upper = INPUT_RANGES[feature]
        if not lower <= number <= upper:
            raise ValueError(f"{feature} must be between {lower} and {upper}.")
        if feature in INTEGER_INPUTS and not number.is_integer():
            raise ValueError(feature + " must be a whole number.")
        values[feature] = number
    return predict_podium(values, fitted_bundle=fitted)


def predict_podium(record, fitted_bundle=None):
    """Score a complete or partial row using the fitted Milestone 1 imputer."""
    fitted = bundle if fitted_bundle is None else fitted_bundle
    if not isinstance(record, dict):
        raise TypeError("Provide a dictionary of pre-race features.")
    numeric = fitted["numeric_features"]
    columns = numeric + (["constructorId"] if fitted["include_constructor"] else [])
    unexpected = set(record) - set(columns)
    if unexpected:
        raise ValueError("Unexpected or post-race fields: " + ", ".join(sorted(unexpected)))
    values = {}
    for feature in numeric:
        value = record.get(feature, np.nan)
        if isinstance(value, (list, tuple, dict, np.ndarray)):
            raise ValueError(feature + " must be a scalar.")
        if value is None or (isinstance(value, str) and value in ["", r"\N"]):
            value = np.nan
        try:
            value = float(value) if not pd.isna(value) else np.nan
        except (TypeError, ValueError):
            raise ValueError(feature + " must be numeric or missing.")
        if np.isinf(value):
            raise ValueError(feature + " cannot be infinite.")
        values[feature] = value
    if pd.notna(values["grid_for_analysis"]) and values["grid_for_analysis"] <= 0:
        values["grid_for_analysis"] = np.nan
    for feature in ["recent_podium_rate", "constructor_recent_podium_rate"]:
        if feature in values and pd.notna(values[feature]) and not 0 <= values[feature] <= 100:
            raise ValueError(feature + " must be a percentage in [0, 100].")
    for feature in ["past_races_used", "constructor_past_races_used"]:
        if feature in values and pd.notna(values[feature]) and not 0 <= values[feature] <= 5:
            raise ValueError(feature + " must be in [0, 5].")
    if fitted["include_constructor"]:
        category = record.get("constructorId")
        if category is None or pd.isna(category) or str(category) in ["", r"\N"]:
            category = "Unknown"
        elif isinstance(category, (int, float, np.integer, np.floating)):
            category = str(int(category)) if float(category).is_integer() else str(category)
        values["constructorId"] = str(category)
    missing = [feature for feature in numeric if pd.isna(values[feature])]
    if fitted["include_constructor"] and values["constructorId"] == "Unknown":
        missing.append("constructorId")
    inputs = pd.DataFrame([values], columns=columns)
    probability = float(fitted["pipeline"].predict_proba(inputs)[0, 1])
    return {
        "podium_probability": probability,
        "prediction": "Podium" if probability >= fitted["threshold"] else "No podium",
        "threshold": float(fitted["threshold"]),
        "filled_features": ", ".join(missing) or "None"
    }
