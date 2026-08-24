# 🥗 Food Waste Prediction System — Deployment Guide

A Streamlit web application that serves two trained ML models to predict:
- **Quantity Wasted (kg)** via Regression
- **Waste Reason** (Leftover / Overcooked / Spoiled) via Classification

---

## 📁 Project Structure

```
food_waste_app/
├── models/
│   ├── best_regression_tuned_model.pkl        ← trained regression model
│   └── best_classification_tuned_model.pkl    ← trained classification model
├── app.py                               ← Streamlit UI application
├── predict.py                           ← preprocessing + inference engine
├── requirements.txt                     ← Python dependencies
└── README.md                            ← this file
```

---

## ⚡ Quick Start

### 1. Clone / copy the project folder

```bash
# Make sure you are inside food_waste_app/
cd food_waste_app
```

### 2. Place your trained models

Copy the `.pkl` files produced by your training pipeline into the `models/` directory:

```bash
cp /path/to/best_regression_tuned_model.pkl     models/
cp /path/to/best_classification_tuned_model.pkl models/
```

> **Tip:** The expected filenames are `best_regression_model.pkl` and
> `best_classification_model.pkl`. If you used different names during training,
> update `REGRESSION_MODEL_PATH` and `CLASSIFICATION_MODEL_PATH` at the top of
> `predict.py`.

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# or
venv\Scripts\activate           # Windows
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run app.py
```

Streamlit will open the app automatically in your browser at:
```
http://localhost:8501
```

---

## 🖥️ Using the Application

### Sidebar — Input Panel

| Field | Description |
|---|---|
| **Prediction Mode** | Switch between Regression (quantity) and Classification (reason) |
| **Year / Month / Day** | Date of the food service record |
| **Day of Week** | Monday … Sunday |
| **Season** | Autumn / Spring / Summer / Winter |
| **Food Category** | Dairy / Grains / Protein / Vegetables |
| **Food Name** | Specific food item (filtered by category) |
| **Quantity Purchased (kg)** | How much was bought |
| **Cost per kg (₹)** | Unit cost of the food item |

### Steps

1. Select **Prediction Mode** (Regression or Classification).
2. Fill in all fields in the sidebar.
3. Click the **Predict** button.
4. The result appears in the main panel.

### Regression result
Shows predicted waste in kg, estimated waste rate (%), potential savings, and cost of waste.

### Classification result
Shows the predicted waste reason with a colour-coded card, probability bar chart (if the model supports it), and a contextual action recommendation.

---

## 🧪 Testing the Prediction Engine (CLI)

Run `predict.py` directly to verify the models load and produce output:

```bash
python predict.py
```

Expected output (with models present):
```
==================================================
Food Waste Prediction — Smoke Test
==================================================
Input: {'Year': 2023, 'Month': 7, ...}

[Regression]     Predicted waste : 0.842 kg
[Classification] Predicted reason: 🍱 Leftover
  Probabilities:
    Leftover    : 62.3%
    Spoiled     : 24.1%
    Overcooked  : 13.6%
```

---

## 🔧 Configuration

All model paths and feature lists are defined at the top of `predict.py`:

```python
REGRESSION_MODEL_PATH     = os.path.join("models", "best_regression_model.pkl")
CLASSIFICATION_MODEL_PATH = os.path.join("models", "best_classification_model.pkl")
```

If your trained models use a different set of food names, categories, or seasons,
update the corresponding lists (`FOOD_NAME_CATS`, `FOOD_CATEGORY_CATS`, etc.) in
`predict.py` to match the values seen during training exactly.

---

## ⚠️ Common Issues

| Issue | Fix |
|---|---|
| `FileNotFoundError: Model file not found` | Ensure `.pkl` files are inside `models/` |
| `ModuleNotFoundError: No module named 'xgboost'` | Run `pip install -r requirements.txt` |
| Prediction looks wrong | Verify feature lists in `predict.py` match training preprocessing |
| Streamlit not found | Activate your virtual environment first |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web application framework |
| `scikit-learn` | Model loading + preprocessing |
| `xgboost` | XGBoost model support |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `joblib` | Model serialisation / loading |
