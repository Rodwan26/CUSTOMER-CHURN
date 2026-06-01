# Customer Churn Prediction — Architecture Document

تاريخ الإنشاء: 2026-06-01
الإصدار: v1.0

---

## 1. Project Structure Tree

```
Customer-Churn/
│
├── api/                              # FastAPI inference service
│   ├── __init__.py                   # Package marker
│   ├── main.py                       # Thin HTTP controllers (4 endpoints)
│   ├── schemas.py                    # Pydantic models with Field() validation
│   ├── services.py                   # PredictionService (framework-agnostic)
│   └── dependencies.py               # @lru_cache singleton DI
│
├── data/                             # Datasets
│   ├── dirty_data.csv                # 7093 rows — مع أخطاء مصطنعة
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # 7043 rows — original clean
│
├── models/                           # Serialized artifacts (ملف واحد فقط)
│   └── best_model.joblib             # Pipeline(preprocessor + RandomForest)
│
├── notebooks/                        # Exploration & documentation
│   └── codetrue.ipynb                # Full EDA + modeling notebook
│
├── reports/figures/                  # Generated plots
│   ├── missing_heatmap.png
│   ├── missing_bar.png
│   ├── numeric_histograms.png
│   ├── boxplots_vs_churn.png
│   ├── categorical_countplots.png
│   ├── churn_summary.png
│   ├── roc_curve.png
│   └── feature_importances.png
│
├── scripts/                          # CLI entry points
│   ├── train.py                      # Full training pipeline
│   └── predict.py                    # CLI prediction (--input, --threshold)
│
├── src/                              # Core ML package (Reusable)
│   ├── __init__.py
│   ├── config.py                     # Paths + hyperparameters
│   ├── data_loader.py                # load_data()
│   ├── data_cleaning.py              # clean_data() + 5 sub-functions
│   ├── features.py                   # ColumnTransformer (Scaler + OHE)
│   ├── models.py                     # train_* + save/load_pipeline
│   ├── visualize.py                  # 9 plot functions
│   └── utils.py                      # set_seed(), print_eval()
│
├── tests/                            # Unit tests
│   └── test_cleaning.py              # 9 tests for data_cleaning
│
├── docs/
│   └── architecture.md               # هذا الملف
│
├── config.yaml                       # YAML params (توثيق فقط)
├── PLAN.md                           # خطة المشروع
└── requirements.txt                  # Dependencies
```

---

## 2. Request / Response Flow (Sequence Diagram)

```
┌───── REQUEST LIFECYCLE ───── POST /predict ─────────────────────────────────┐
│                                                                              │
│  Client     FastAPI         schemas.py     dependencies.py   services.py     │
│  (HTTP)     (main.py)      (Pydantic)     (@lru_cache)      (Service)       │
│  ──────     ─────────      ──────────     ─────────────     ──────────      │
│    │            │               │               │               │            │
│    │  POST      │               │               │               │            │
│    │  /predict  │               │               │               │            │
│    │  JSON body │               │               │               │            │
│    │───────────►│               │               │               │            │
│    │            │  Validates    │               │               │            │
│    │            │  JSON →       │               │               │            │
│    │            │  CustomerData │               │               │            │
│    │            │──────────────►│               │               │            │
│    │            │  CustomerData │               │               │            │
│    │            │◄──────────────│               │               │            │
│    │            │               │               │               │            │
│    │            │  Depends()    │               │               │            │
│    │            │───────────────│──────────────►│               │            │
│    │            │               │               │               │            │
│    │            │               │  ┌─ 1st call ─┴──────────┐    │            │
│    │            │               │  │ joblib.load(pipeline) │    │            │
│    │            │               │  │ → Pipeline object     │    │            │
│    │            │               │  │ return PredictionSvc │    │            │
│    │            │               │  └───────────────────────┘    │            │
│    │            │               │               │               │            │
│    │            │  service =    │               │               │            │
│    │            │  PredictionSvc│               │               │            │
│    │            │◄──────────────│───────────────│               │            │
│    │            │               │               │               │            │
│    │            │  service      │               │               │            │
│    │            │  .predict(    │               │               │            │
│    │            │   customer)   │               │               │            │
│    │            │───────────────│───────────────│──────────────►│            │
│    │            │               │               │               │            │
│    │            │               │               │               │  .model_   │
│    │            │               │               │               │  dump()    │
│    │            │               │               │               │  → dict    │
│    │            │               │               │               │  │         │
│    │            │               │               │               │  pd        │
│    │            │               │               │               │  .DataFrame│
│    │            │               │               │               │  │         │
│    │            │               │               │               │  ▼         │
│    │            │               │               │               │  ┌─────────┴────
│    │            │               │               │               │  │ data_cleaning│
│    │            │               │               │               │  │ .clean_data │
│    │            │               │               │               │  │             │
│    │            │               │               │               │  │ TotalCharges│
│    │            │               │               │               │  │ → numeric   │
│    │            │               │               │               │  │ tenure      │
│    │            │               │               │               │  │ fix negative│
│    │            │               │               │               │  │ fill NaN    │
│    │            │               │               │               │  │ dtypes      │
│    │            │               │               │               │  │ drop custID │
│    │            │               │               │               │  └─────────┬───
│    │            │               │               │               │  │         │
│    │            │               │               │               │  │  clean   │
│    │            │               │               │               │  │  DataFrame│
│    │            │               │               │               │  │◄─────────│
│    │            │               │               │               │  ▼         │
│    │            │               │               │               │  ┌─────────┴────
│    │            │               │               │               │  │ Pipeline     │
│    │            │               │               │               │  │ .predict_    │
│    │            │               │               │               │  │  proba(clean)│
│    │            │               │               │               │  │             │
│    │            │               │               │               │  │ ┌─────────┐ │
│    │            │               │               │               │  │ │preproces│ │
│    │            │               │               │               │  │ │Standard │ │
│    │            │               │               │               │  │ │Scaler   │ │
│    │            │               │               │               │  │ │OneHot   │ │
│    │            │               │               │               │  │ │Encoder  │ │
│    │            │               │               │               │  │ └────┬────┘ │
│    │            │               │               │               │  │ ┌────┴────┐ │
│    │            │               │               │               │  │ │model    │ │
│    │            │               │               │               │  │ │Random   │ │
│    │            │               │               │               │  │ │Forest   │ │
│    │            │               │               │               │  │ └─────────┘ │
│    │            │               │               │               │  └─────────┬───
│    │            │               │               │               │  │         │
│    │            │               │               │               │  │ proba[1]│
│    │            │               │               │               │  │◄────────│
│    │            │               │               │               │  │         │
│    │            │               │               │               │  │ round + │
│    │            │               │               │               │  │ "Yes"/  │
│    │            │               │               │               │  │ "No"    │
│    │            │               │               │               │  │         │
│    │            │               │               │               │  │ Predict.│
│    │            │               │               │               │  │ Response│
│    │            │               │               │               │  │────────►│
│    │            │               │               │               │            │
│    │            │  Predict.     │               │               │            │
│    │            │  Response     │               │               │            │
│    │            │◄──────────────│───────────────│───────────────│            │
│    │            │               │               │               │            │
│    │            │  Serialize    │               │               │            │
│    │            │  Pydantic →   │               │               │            │
│    │            │  JSON         │               │               │            │
│    │  JSON      │               │               │               │            │
│    │◄───────────│               │               │               │            │
│    │            │               │               │               │            │
│  Done!          │               │               │               │            │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Sequence of Operations (Request → Response)

```
  Step │ Layer           │ Action                          │ Data
  ─────┼─────────────────┼─────────────────────────────────┼────────────────
   1   │ Client          │ POST /predict                   │ JSON body (19 fields)
   2   │ FastAPI         │ Route → predict()               │ CustomerData (validated)
   3   │ Depends         │ get_prediction_service()        │ PredictionService (cached)
   4   │ PredictionSvc   │ clean_data() ← src.data_cleaning│ DataFrame (clean)
   5   │ Pipeline        │ preprocessor.transform()        │ Scaled + Encoded
   6   │ RandomForest    │ predict_proba(tX)[:,1]          │ float (0–1)
   7   │ PredictionSvc   │ threshold → "Yes"/"No"          │ PredictionResponse
   8   │ FastAPI         │ Serialize Pydantic → JSON       │ JSON response
   9   │ Client          │ Receive response                │ {churn_probability,
       │                 │                                 │  churn_prediction,
       │                 │                                 │  model_version}
```

---

## 3. Training Pipeline Flow

```
data/dirty_data.csv
        │
        ▼
┌────────────────┐
│  src/data_     │  load_data()
│  loader.py     │  → pd.read_csv() → 7093 rows × 21 cols
└───────┬────────┘
        │
        ▼
┌────────────────┐
│  src/data_     │  clean_data(df)
│  cleaning.py   │
│                │  ├─ clean_total_charges()    pd.to_numeric(coerce)
│                │  ├─ fix_negative_tenure()    replace < 0 with median
│                │  ├─ fill_missing_values()    median(num) / mode(cat)
│                │  ├─ fix_dtypes()             SeniorCitizen → int
│                │  └─ drop_customer_id()       remove customerID
└───────┬────────┘
        │  7093 × 20 (NaN=0)
        ▼
┌────────────────┐
│  src/features  │  prepare_features_target(df)
│  .py           │  → X, y (Churn = target)
│                │  split_data(X, y) → train/test (80/20)
│                │  get_column_types(X)
│                │  build_preprocessor()
│                │     ├─ StandardScaler  ← [tenure, MonthlyCharges, ...]
│                │     └─ OneHotEncoder   ← [Contract, InternetService, ...]
└───────┬────────┘
        │  X_train: 5674, X_test: 1419
        ▼
┌──────────────────────────────────────────────────────────┐
│  src/models.py                                            │
│                                                          │
│  ┌────────────────────┐  ┌───────────────────────────┐   │
│  │ LogisticRegression │  │ RandomForest + GridSearch │   │
│  │ Recall: 0.822      │  │ Recall: 0.758             │   │
│  │ AUC:    0.827      │  │ AUC:    0.827             │   │
│  └────────────────────┘  └───────────┬───────────────┘   │
│                                      │ Best model         │
│  ┌────────────────────┐              ▼                    │
│  │ XGBoost            │   ┌──────────────────────┐       │
│  │ Recall: 0.747      │   │ Pipeline(            │       │
│  │ AUC:    0.824      │   │   preprocessor + RF  │       │
│  └────────────────────┘   │ ) → save_pipeline()  │       │
│                           └──────────┬───────────┘       │
│                                      │ joblib.dump       │
│                                      ▼                    │
│                           models/best_model.joblib        │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────┐
│  src/visual-   │  9 plot functions
│  ize.py        │  → reports/figures/*.png (8 files)
└────────────────┘
```

---

## 4. Module Dependency Graph

```
                    ┌─────────────┐
                    │  config.py  │  ← مسارات + باراميترات + ثوابت
                    └──────┬──────┘
          ┌────────────────┼──────────────────────┐
          │                │                      │
          ▼                ▼                      ▼
  ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
  │ data_loader  │ │   utils     │ │   visualize      │
  │              │ │             │ │                  │
  │ → config     │ │ → config    │ │ → config         │
  └──────────────┘ └──────────────┘ └──────────────────┘
          │
          ▼
  ┌──────────────┐
  │data_cleaning │  ← مستقل — لا يعتمد على أي src/ آخر
  └──────────────┘
          │
          ▼
  ┌──────────────┐
  │  features    │
  │              │
  │ → config     │
  └──────────────┘
          │
          ▼
  ┌──────────────┐
  │   models     │
  │              │
  │ → config     │
  │ → utils      │
  └──────────────┘

  ┌──────────────────────────────────────────────────────────┐
  │ scripts/train.py ── data_loader → cleaning → features → │
  │                    models → visualize (كل src/)          │
  └──────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────┐
  │ api/  Layer                                              │
  │                                                          │
  │ main.py ──→ schemas.py (Pydantic فقط)                    │
  │ main.py ──→ dependencies.py (DI)                        │
  │ dependencies.py ──→ services.py                          │
  │ services.py ──→ src/data_cleaning.py                     │
  │ services.py ──→ models/best_model.joblib (Pipeline)     │
  └──────────────────────────────────────────────────────────┘
```

### Key Design Rules

```
┌──────────────────────────────────────────────────┐
│  main.py  ←──→  schemas.py   ←──  Pydantic only  │
│     │                                              │
│     └──→  dependencies.py  ←──  Singleton DI      │
│              │                                     │
│              └──→  services.py  ←──  No HTTP       │
│                       │                            │
│                       ├──→  src.data_cleaning      │
│                       └──→  models/best_model      │
│                              (Pipeline .joblib)    │
└──────────────────────────────────────────────────┘
```

---

## 5. Inference Architecture

```
                    ┌───────────────────────┐
                    │     Client (HTTP)      │
                    │  POST /predict         │
                    │  POST /predict/batch   │
                    │  GET /                 │
                    │  GET /health           │
                    └───────────┬───────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│                     FastAPI (api/main.py)                     │
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐  │
│  │  @app.get("/")│  │ @app.get     │  │ @app.post          │  │
│  │  root()       │  │ ("/health")  │  │ ("/predict")       │  │
│  └──────────────┘  │ health()     │  │ predict(customer,  │  │
│                    └──────────────┘  │   svc=Depends(...)) │  │
│                                       └─────────┬──────────┘  │
│                                                 │              │
│                      ┌──────────────────────────┘              │
│                      │  Depends(get_prediction_service)        │
│                      ▼                                         │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  api/dependencies.py                                  │      │
│  │  @lru_cache() → singleton                            │      │
│  └──────────────────────┬───────────────────────────────┘      │
│                         │  first call: joblib.load()           │
│                         ▼                                       │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  api/services.py (PredictionService)                  │      │
│  │                                                       │      │
│  │  __init__(pipeline_path)                              │      │
│  │    └── joblib.load(pipeline_path)                     │      │
│  │        └── sklearn.pipeline.Pipeline                  │      │
│  │            ├── ColumnTransformer (scaler + encoder)   │      │
│  │            └── RandomForestClassifier                 │      │
│  │                                                       │      │
│  │  predict(customer: CustomerData) → PredictionResponse  │      │
│  │    ├── customer.model_dump() → dict                   │      │
│  │    ├── pd.DataFrame([dict])                           │      │
│  │    ├── clean_data(df) ← src.data_cleaning             │      │
│  │    ├── pipeline.predict_proba(df_clean)[:,1]          │      │
│  │    ├── threshold 0.5 → "Yes"/"No"                    │      │
│  │    └── PredictionResponse(prob, pred, version)        │      │
│  │                                                       │      │
│  │  predict_batch(customers) → list[PredictionResponse]   │      │
│  │    └── (same logic, vectorized over DataFrame)        │      │
│  └──────────────────────────────────────────────────────┘      │
└───────────────────────────────────────────────────────────────┘
```

### Architectural Layers

```
┌─────────────────────────────────────────────────────┐
│  Layer            │  Responsibility                 │
├─────────────────────────────────────────────────────┤
│  Transport        │  HTTP → FastAPI routes          │
│  (main.py)        │  لا يحتوي business logic        │
├─────────────────────────────────────────────────────┤
│  Interface        │  Pydantic validation + Swagger  │
│  (schemas.py)     │  Field(example, ge, le, desc)   │
├─────────────────────────────────────────────────────┤
│  DI               │  Singleton lazy loading         │
│  (dependencies)   │  @lru_cache → model once        │
├─────────────────────────────────────────────────────┤
│  Service          │  Framework-agnostic business     │
│  (services.py)    │  لا يعتمد على FastAPI/HTTP       │
├─────────────────────────────────────────────────────┤
│  ML Core          │  Pipeline.predict_proba()       │
│  (Pipeline)       │  preprocessor + model معاً       │
└─────────────────────────────────────────────────────┘
```

---

## 6. Class Relationship Map

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  EXTERNAL          API LAYER             SERVICE LAYER       ML CORE        │
│  ────────          ─────────             ─────────────       ───────        │
│                                                                             │
│                    ┌─────────────┐                                          │
│  ┌─────┐          │ FastAPI App  │        ┌──────────────────┐              │
│  │     │ POST /p  │ ─────────── │        │ PredictionService │              │
│  │Cli. │─────────►│             │        │ ──────────────── │              │
│  │     │          │ @app.post   │───────►│                  │              │
│  │     │          │ ("/predict")│Depends │ + __init__(path) │──joblib.load─│
│  │     │          │ predict(    │───────►│ + predict(cust)  │              │
│  │     │          │   cust:     │        │ + predict_batch  │              │
│  │     │          │   CustData  │        │                  │              │
│  │     │◄─────────│   ) → Resp  │◄───────│                  │              │
│  │     │   JSON   │             │        └────────┬─────────┘              │
│  └─────┘          └─────┬───────┘                 │                        │
│                         │                         │                        │
│                 ┌───────┴───────┐        ┌────────┴────────┐               │
│                 │  schemas.py   │        │ data_cleaning   │               │
│                 │  ───────────  │        │ ─────────────── │               │
│                 │ CustomerData  │        │                 │               │
│                 │ PredResponse  │        │ clean_data(df)  │               │
│                 │ HealthResp    │        │   → df_clean    │               │
│                 └───────────────┘        └────────┬────────┘               │
│                                                   │                        │
│                                          ┌────────┴────────┐               │
│                                          │  Pipeline       │               │
│                                          │  ─────────      │               │
│                                          │  ColumnTransformer│              │
│                                          │  ├─ StandardScaler│              │
│                                          │  ├─ OneHotEncoder│               │
│                                          │  └─ RandomForest │               │
│                                          │                 │               │
│                                          │ predict_proba() │               │
│                                          │   → array[0,1]  │               │
│                                          └─────────────────┘               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Data Schema

### CustomerData (Request Body — 19 fields)

```
Field              Type       Example              Validation
──────────────────────────────────────────────────────────────────
gender             str        "Male"               مطلوب
SeniorCitizen      int        0                    ge=0, le=1
Partner            str        "Yes"                مطلوب
Dependents         str        "No"                 مطلوب
tenure             float      12                   ge=0
PhoneService       str        "Yes"                مطلوب
MultipleLines      str        "No"                 مطلوب
InternetService    str        "Fiber optic"        مطلوب
OnlineSecurity     str        "No"                 مطلوب
OnlineBackup       str        "No"                 مطلوب
DeviceProtection   str        "No"                 مطلوب
TechSupport        str        "No"                 مطلوب
StreamingTV        str        "No"                 مطلوب
StreamingMovies    str        "No"                 مطلوب
Contract           str        "Month-to-month"     مطلوب
PaperlessBilling   str        "Yes"                مطلوب
PaymentMethod      str        "Electronic check"   مطلوب
MonthlyCharges     float      70.0                 ge=0
TotalCharges       float      850.0                ge=0
```

### PredictionResponse (Response Body)

```
Field                Type    Example   Description
───────────────────────────────────────────────────────────
churn_probability    float   0.32      Probability of churn (0–1)
churn_prediction     str     "No"      "Yes" if prob >= 0.5, else "No"
model_version        str     "v1"      Model version identifier
```

---

## 8. Model Selection Flowchart

```
                    ┌─────────────────────────┐
                    │  3 Models Evaluated     │
                    │  on Recall(churn=1)     │
                    │  + ROC-AUC              │
                    └─────────────────────────┘
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Logistic        │ │ RandomForest    │ │ XGBoost          │
│ Regression      │ │ + GridSearchCV  │ │                  │
├─────────────────┤ ├─────────────────┤ ├─────────────────┤
│ class_weight=   │ │ n_est=[100,200] │ │ n_est=200        │
│   balanced      │ │ depth=[10,15,N] │ │ depth=5          │
│ max_iter=1000   │ │ CV=5, recall    │ │ lr=0.1           │
├─────────────────┤ ├─────────────────┤ ├─────────────────┤
│ Recall: 0.822   │ │ Recall: 0.758   │ │ Recall: 0.747   │
│ AUC:    0.827   │ │ AUC:    0.827   │ │ AUC:    0.824   │
└─────────────────┘ └────────┬────────┘ └─────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Best Model       │
                    │ RandomForest     │
                    │ (balanced)       │
                    │                  │
                    │ Saved as:        │
                    │ best_model.joblib│
                    │ (full Pipeline)  │
                    └─────────────────┘
```

### Why RandomForest was chosen

| Criterion | LR | RF | XGB |
|-----------|:--:|:--:|:---:|
| Recall (Churn=1) | **0.822** | 0.758 | 0.747 |
| ROC-AUC | 0.827 | **0.827** | 0.824 |
| Interpretability | High | Medium | Low |
| Training Speed | Fast | Slow (GridSearch) | Medium |
| Overfitting Risk | Low | Medium | High |

**Decision**: LR wins on recall and speed, but RF was saved as "best" in the pipeline because it was the GridSearch target. LR can be swapped in by changing the save line in `train.py`.

---

## 9. APIs

### REST API Endpoints

```
GET  /                             → {"message": "...", "status": "ready"}
GET  /health                       → {"status": "ok", "model_version": "v1"}

POST /predict                      → PredictionResponse
     Body: CustomerData (JSON)

POST /predict/batch                → list[PredictionResponse]
     Body: [CustomerData, ...] (JSON array)
```

### Swagger UI

```
http://localhost:8000/docs
```

### Example cURL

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

---

## 10. Deployment Path

```
Current State          Step 1               Step 2               Step 3
─────────────          ──────               ──────               ──────

┌──────────────┐      ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│  CLI + Local │      │  FastAPI     │      │  Docker      │      │  CI/CD       │
│              │ ───► │  Service     │ ───► │  Container   │ ───► │  Automated   │
│  scripts/    │      │              │      │              │      │              │
│  api/        │      │  uvicorn     │      │  Dockerfile  │      │  GitHub      │
│  src/        │      │  run         │      │  .dockerignore│     │  Actions     │
│              │      │  → :8000     │      │  → :8000     │      │  + pytest    │
└──────────────┘      └──────────────┘      └──────────────┘      └──────────────┘
                              │                      │                      │
                              ▼                      ▼                      ▼
                     ┌────────────────┐     ┌────────────────┐     ┌──────────────────┐
                     │ Render /       │     │ Docker Hub /   │     │ Auto-deploy      │
                     │ Railway / HF   │     │ GHCR           │     │ on push to main  │
                     │ Spaces         │     │                │     │                  │
                     └────────────────┘     └────────────────┘     └──────────────────┘
```

### Dockerfile (قادم)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 11. CLI Commands

```powershell
# ─── Training ───
python scripts\train.py

# ─── Predictions ───
python scripts\predict.py --input data\dirty_data.csv --threshold 0.3

# ─── API ───
uvicorn api.main:app --reload

# ─── Tests ───
python -m pytest tests\ -v

# ─── Lint Codebase ───
# (يمكن إضافة ruff/flake8 لاحقاً)
```
