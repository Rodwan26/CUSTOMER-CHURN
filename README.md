
<p align="center">
  <h1>Customer Churn Prediction</h1>
  <p>End-to-end ML system for predicting customer churn in the telecom industry — from dirty data to production-ready FastAPI service.</p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-blue">
  <img src="https://img.shields.io/badge/FastAPI-0.115-green">
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-orange">
  <img src="https://img.shields.io/badge/XGBoost-3.2%2B-red">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## Overview

This project predicts whether a customer will churn using demographic, account, and service usage data. It demonstrates a complete ML workflow:

- **Dirty data ingestion** — real-world messy CSV with missing values, negatives, mixed types
- **Clean architecture** — `src/` package for reusable ML logic, `api/` for FastAPI service
- **Single Pipeline** — preprocessing + model saved as one `joblib` file to prevent train/inference mismatch
- **CLI + API** — run predictions from the terminal or via HTTP
- **Production-ready layering** — thin controllers, DI singleton, framework-agnostic service layer

---

## Quick Start

```bash
# Clone
git clone https://github.com/Rodwan26/Customer-Churn.git
cd Customer-Churn

# Install
pip install -r requirements.txt

# Train
python scripts/train.py

# Predict via CLI
python scripts/predict.py --input data/dirty_data.csv --threshold 0.3

# Run API
uvicorn api.main:app --reload
```

---

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Status + model version |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

**Response**:
```json
{
  "churn_probability": 0.4453,
  "churn_prediction": "No",
  "model_version": "v1"
}
```

Swagger UI at [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Results

| Model | Recall (Churn=1) | ROC-AUC |
|-------|:-:|:-:|
| Logistic Regression | **0.822** | **0.827** |
| Random Forest (GridSearch) | 0.758 | 0.827 |
| XGBoost | 0.747 | 0.824 |

Top features: **Contract (month-to-month)**, **TotalCharges**, **tenure**, **MonthlyCharges**, **OnlineSecurity**

![ROC Curve](reports/figures/roc_curve.png)
![Feature Importances](reports/figures/feature_importances.png)

---

## Project Structure

```
├── api/              # FastAPI (thin controllers + service layer)
├── data/             # Datasets (raw + dirty)
├── models/           # Serialized pipeline (single .joblib file)
├── notebooks/        # Exploration notebook
├── reports/figures/  # EDA + evaluation plots
├── scripts/          # CLI entry points (train, predict)
├── src/              # Core ML package (8 modules)
├── tests/            # Unit tests (9 tests)
└── docs/             # Architecture documentation
```

---

## Architecture

The system follows a **layered architecture**:

```
Client (HTTP) → FastAPI (routes) → Depends (DI) → PredictionService → Pipeline → Prediction
```

- `main.py` — thin HTTP controllers, no business logic
- `schemas.py` — Pydantic models with `Field(example=...)` for Swagger
- `dependencies.py` — `@lru_cache` singleton lazy loading
- `services.py` — framework-agnostic business logic (no FastAPI imports)
- `Pipeline` — preprocessor (Scaler + OHE) + model as a single serialized object

Full architecture document: [docs/architecture.md](docs/architecture.md)

---

## Roadmap

- [x] CLI training + prediction
- [x] FastAPI service with DI
- [ ] **Docker** containerisation
- [ ] **SHAP** model explainability
- [ ] **CI/CD** (GitHub Actions)
- [ ] **Model versioning**

---

## License

MIT
