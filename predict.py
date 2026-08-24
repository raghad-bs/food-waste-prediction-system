"""
predict.py  (v2 — auto-detects feature columns from saved model)
──────────────────────────────────────────────────────────────────
Core prediction engine for the Food Waste ML system.
Supports:
  • Regression      → Quantity Wasted (kg)
  • Classification  → Waste Reason Final

KEY FIX: Instead of hardcoding feature column lists, this version
reads the expected feature names directly from the trained model
(or its internal pipeline steps), so it always stays in sync with
whatever was used during training.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# ── File paths ────────────────────────────────────────────────────────────────
REGRESSION_MODEL_PATH     = os.path.join("models", "best_regression_tuned_model.pkl")
CLASSIFICATION_MODEL_PATH = os.path.join("models", "best_classification_tuned_model.pkl")

# ── Class labels ──────────────────────────────────────────────────────────────
CLASS_LABELS = {0: "Leftover", 1: "Overcooked", 2: "Spoiled"}
CLASS_EMOJI  = {"Leftover": "🍱", "Overcooked": "🔥", "Spoiled": "🦠"}
CLASS_COLOR  = {"Leftover": "#3B82F6", "Overcooked": "#F59E0B", "Spoiled": "#EF4444"}

# ── Raw input fields (what the user fills in) ─────────────────────────────────
RAW_FEATURE_COLS = [
    "Year", "Month", "Day", "Day_of_Week", "Season",
    "Food Category", "Food Name",
    "Quantity Purchased (kg)", "Cost_per_kg",
]

NUMERIC_COLS = ["Year", "Month", "Day", "Quantity Purchased (kg)", "Cost_per_kg"]

CATEGORICAL_MAP = {
    "Day_of_Week":   "Day_of_Week_",
    "Season":        "Season_",
    "Food Category": "Food Category_",
    "Food Name":     "Food Name_",
}


# ── Model loading ─────────────────────────────────────────────────────────────
_reg_model = None
_clf_model = None

def _load_model(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[{label}] Model not found: '{path}'\n"
            "  → Place your .pkl file in the models/ directory."
        )
    return joblib.load(path)

def get_regression_model():
    global _reg_model
    if _reg_model is None:
        _reg_model = _load_model(REGRESSION_MODEL_PATH, "Regression")
    return _reg_model

def get_classification_model():
    global _clf_model
    if _clf_model is None:
        _clf_model = _load_model(CLASSIFICATION_MODEL_PATH, "Classification")
    return _clf_model


# ── Extract feature column names from model ───────────────────────────────────
def _get_feature_names_from_model(model):
    """
    Read the exact feature column list the model expects.
    Tries several locations where scikit-learn stores this info.
    """
    # 1. Direct attribute (most common for tree models trained on DataFrames)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    # 2. Pipeline: check each step from last to first
    if hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)

    # 3. named_steps dict
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)

    return []


# ── Reverse-engineer OHE categories from column names ────────────────────────
def _extract_categories_from_columns(feature_cols):
    """
    Given post-OHE column names like 'Day_of_Week_Monday',
    return {raw_col: [list_of_category_values]}.
    """
    cats = {k: [] for k in CATEGORICAL_MAP}
    for col in feature_cols:
        for raw_col, prefix in CATEGORICAL_MAP.items():
            if col.startswith(prefix):
                cats[raw_col].append(col[len(prefix):])
    return {k: sorted(v) for k, v in cats.items()}


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_input(raw, feature_cols):
    """
    Build a 1-row DataFrame aligned to `feature_cols`.
    Numeric columns are passed through directly.
    Categorical columns are One-Hot Encoded against the known column names.
    Any missing column is filled with 0.
    """
    row = {}

    # Numeric
    for col in NUMERIC_COLS:
        if col in raw:
            row[col] = float(raw[col])

    # OHE: set 1 only for the column matching the user's selection
    for raw_col, prefix in CATEGORICAL_MAP.items():
        user_value = raw.get(raw_col, "")
        for col in feature_cols:
            if col.startswith(prefix):
                row[col] = 1 if col[len(prefix):] == user_value else 0

    df = pd.DataFrame([row])
    df = df.reindex(columns=feature_cols, fill_value=0)
    return df


# ── Prediction functions ──────────────────────────────────────────────────────
def predict_waste_quantity(raw):
    model        = get_regression_model()
    feature_cols = _get_feature_names_from_model(model)
    if not feature_cols:
        raise RuntimeError(
            "Cannot read feature names from regression model.\n"
            "Ensure the model was trained with a pandas DataFrame input."
        )
    X    = preprocess_input(raw, feature_cols)
    pred = model.predict(X)[0]
    return max(0.0, float(pred))


def predict_waste_reason(raw):
    model        = get_classification_model()
    feature_cols = _get_feature_names_from_model(model)
    if not feature_cols:
        raise RuntimeError(
            "Cannot read feature names from classification model.\n"
            "Ensure the model was trained with a pandas DataFrame input."
        )
    X        = preprocess_input(raw, feature_cols)
    class_id = int(model.predict(X)[0])
    label    = CLASS_LABELS.get(class_id, str(class_id))

    proba_dict = {}
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[0]
            proba_dict = {CLASS_LABELS.get(i, str(i)): float(p)
                          for i, p in enumerate(proba)}
        except Exception:
            pass

    return {
        "label":         label,
        "class_id":      class_id,
        "emoji":         CLASS_EMOJI.get(label, "❓"),
        "color":         CLASS_COLOR.get(label, "#6b7280"),
        "probabilities": proba_dict,
    }


# ── UI helper: return category lists read from saved model ────────────────────
def get_ui_categories(model_getter):
    """
    Called by app.py to populate sidebar dropdowns.
    Returns dict of {raw_col: [values]} extracted from the model's column names.
    Falls back to empty dict if model is not yet available.
    """
    try:
        model = model_getter()
    except FileNotFoundError:
        return {}
    feature_cols = _get_feature_names_from_model(model)
    if not feature_cols:
        return {}
    return _extract_categories_from_columns(feature_cols)


# ── CLI smoke test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Smoke Test — reading columns from saved models")
    print("=" * 60)

    for label, getter in [("Regression", get_regression_model),
                           ("Classification", get_classification_model)]:
        try:
            m    = getter()
            cols = _get_feature_names_from_model(m)
            cats = _extract_categories_from_columns(cols)
            print(f"\n[{label}]  {len(cols)} feature columns detected")
            for raw_col, vals in cats.items():
                print(f"  {raw_col}: {vals[:5]}{'...' if len(vals)>5 else ''}")
        except FileNotFoundError as e:
            print(f"\n[{label}]  {e}")

    # Sample prediction
    print("\n" + "-" * 60)
    try:
        m    = get_regression_model()
        cols = _get_feature_names_from_model(m)
        cats = _extract_categories_from_columns(cols)

        sample = {
            "Year": 2023, "Month": 7, "Day": 15,
            "Day_of_Week":   (cats.get("Day_of_Week")   or ["Monday"])[0],
            "Season":        (cats.get("Season")        or ["Summer"])[0],
            "Food Category": (cats.get("Food Category") or ["Protein"])[0],
            "Food Name":     (cats.get("Food Name")     or ["Chicken"])[0],
            "Quantity Purchased (kg)": 5.0,
            "Cost_per_kg": 120.0,
        }
        print(f"Sample input: {sample}")
        qty = predict_waste_quantity(sample)
        rsn = predict_waste_reason(sample)
        print(f"Regression    → {qty:.3f} kg wasted")
        print(f"Classification→ {rsn['emoji']} {rsn['label']}")
    except Exception as e:
        print(f"Error: {e}")
