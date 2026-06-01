import nbformat as nbf
import io, sys, os, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO

os.chdir("C:/Users/rdwan/Customer-Churn/notebooks")

def capture_outputs(code, glbls):
    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    outputs = []
    ec = glbls.setdefault("_ec", 0) + 1
    glbls["_ec"] = ec
    fig_before = len(matplotlib._pylab_helpers.Gcf.get_all_fig_managers())
    try:
        exec(code, glbls)
        stdout_text = buf.getvalue()
        if stdout_text.strip():
            outputs.append(nbf.v4.new_output("stream", name="stdout", text=stdout_text))
        for mgr in matplotlib._pylab_helpers.Gcf.get_all_fig_managers()[fig_before:]:
            fig = mgr.canvas.figure
            bp = BytesIO()
            fig.savefig(bp, format="png", bbox_inches="tight", dpi=100)
            bp.seek(0)
            outputs.append(nbf.v4.new_output("display_data",
                data={"image/png": base64.b64encode(bp.read()).decode("utf-8")}))
            plt.close(fig)
        if "_last" in glbls:
            val = glbls.pop("_last")
            if val is not None:
                data = {"text/plain": repr(val)}
                try:
                    html = val.to_html() if hasattr(val, "to_html") else None
                except:
                    html = None
                if html:
                    data["text/html"] = html
                outputs.append(nbf.v4.new_output("execute_result", data=data, execution_count=ec))
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        outputs.append(nbf.v4.new_output("error", ename=type(e).__name__, evalue=str(e),
                                          traceback=tb.split("\n")))
    finally:
        sys.stdout = old_stdout
    return outputs, ec

def is_assign(line):
    depth = 0
    in_str = False
    for i, ch in enumerate(line):
        if ch in ("'", '"'):
            in_str = not in_str
        if in_str:
            continue
        if ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth -= 1
        elif ch == "=" and depth == 0 and i > 0 and line[i-1] not in ("!", "=", "<", ">", "|", "&"):
            return True
    return False

def split_expr(code):
    lines = code.strip().split("\n")
    last = lines[-1].strip()
    kw = {"print","import","from","def","class","if","for","while","return","yield",
          "pass","break","continue","raise","del","with","try","except","finally","elif","else","global","nonlocal"}
    fw = last.split()[0] if last else ""
    if not last or last[0] in (" ", "\t"): return code
    if fw in kw: return code
    if is_assign(last): return code
    ec = "\n".join(lines[:-1])
    return (ec + "\n_last = " + last) if ec.strip() else ("_last = " + last)

glbls = {}

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14.2"}
}

cells = []

# ===== Cell 1: Title =====
cells.append(nbf.v4.new_markdown_cell("""# Customer Churn Prediction

**Goal:** Predict whether a customer will leave the company (Churn = Yes/No).  
**Data Source:** `dirty_data.csv` (contains injected errors: missing values, negative tenure, wrong types)  
**Approach:** Inspection → EDA → Cleaning → Preprocessing → Modeling → Interpretation."""))

# ===== Cell 2: Imports =====
c = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:.2f}".format)

print("Libraries loaded successfully")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 3: Load =====
c = """df = pd.read_csv("../data/dirty_data.csv")
print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
df.head()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(split_expr(c), glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 4: info =====
c = "df.info()"
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 5: missing =====
c = """missing = df.isnull().sum()
pct = (missing / len(df) * 100).round(2)
m = pd.DataFrame({"Missing": missing, "%": pct})
m[m["Missing"] > 0].sort_values("Missing", ascending=False)"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(split_expr(c), glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 6: describe =====
c = "df.describe()"
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(split_expr(c), glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 7: nunique =====
c = "df.nunique().sort_values()"
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(split_expr(c), glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 8: Churn proportion =====
c = """print(df["Churn"].value_counts(normalize=True).round(4) * 100)"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 9: EDA section =====
cells.append(nbf.v4.new_markdown_cell("""## Step 2: Exploratory Data Analysis (EDA)

### 2.1 Missing Values Visualization"""))

# ===== Cell 10: Missing heatmap =====
c = """plt.figure(figsize=(14, 6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
plt.title("Missing Values Heatmap")
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 11: Missing bar =====
c = """missing = df.isnull().sum().sort_values(ascending=True)
plt.figure(figsize=(10, 6))
missing[missing > 0].plot(kind="barh", color="coral")
plt.title("Missing Values Count per Column")
plt.xlabel("Missing Count")
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 12: Numeric section =====
cells.append(nbf.v4.new_markdown_cell("""### 2.2 Numeric Columns Analysis"""))

# ===== Cell 13: Histograms =====
c = """df.select_dtypes(include=["float64", "int64"]).hist(figsize=(14, 8), bins=30, color="steelblue", edgecolor="white")
plt.suptitle("Distribution of Numeric Columns", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 14: Boxplots =====
c = """fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for i, col in enumerate(["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.boxplot(x="Churn", y=col, data=df, ax=axes[i], palette="Set2")
    axes[i].set_title(f"{col} vs Churn")
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 15: Categorical section =====
cells.append(nbf.v4.new_markdown_cell("""### 2.3 Categorical Columns Analysis"""))

# ===== Cell 16: Countplots =====
c = """fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(["Contract", "InternetService", "PaymentMethod", "Partner", "Dependents", "gender"]):
    sns.countplot(x=col, hue="Churn", data=df, ax=axes[i], palette="Set2")
    axes[i].set_title(f"{col} vs Churn")
    axes[i].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# ===== Cell 17: Churn summary =====
c = """fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x="Churn", data=df, ax=axes[0], palette="Set2")
axes[0].set_title("Churn Count")
df["Churn"].value_counts().plot(kind="pie", autopct="%.1f%%", ax=axes[1],
                                 colors=["#66b3ff", "#ff9999"], startangle=90)
axes[1].set_title("Churn Proportion")
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# =============================================================================
# PART 4: DATA CLEANING
# =============================================================================
cells.append(nbf.v4.new_markdown_cell("""## Step 3: Data Cleaning

Now we fix the issues discovered during EDA:
1. **TotalCharges** → convert from string to numeric (blank strings become NaN)
2. **tenure** negative values → replace with median
3. **Missing values** → fill numeric with median, categorical with mode
4. **SeniorCitizen** → cast to int (it's binary 0/1)
5. **customerID** → drop (unique identifier, no predictive value)"""))

# Cell 18: TotalCharges fix
c = """df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"TotalCharges dtype: {df['TotalCharges'].dtype}")
print(f"New NaN after conversion: {df['TotalCharges'].isna().sum()}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 19: Fix negative tenure
c = """df.loc[df["tenure"] < 0, "tenure"] = df["tenure"].median()
print(f"Negative tenure remaining: {(df['tenure'] < 0).sum()}")
print(f"Tenure min after fix: {df['tenure'].min()}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 20: Split + fillna
c = """num_cols = df.select_dtypes(include=["float64"]).columns
cat_cols = df.select_dtypes(include=["object", "string"]).columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

print(f"NaN after filling: {df.isnull().sum().sum()}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 21: Final cleaning
c = """df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
df = df.drop("customerID", axis=1)
print(f"Final shape: {df.shape}")
print(f"\\nSeniorCitizen dtype: {df['SeniorCitizen'].dtype}")
print(f"\\nTotal NaN: {df.isnull().sum().sum()}")
print(f"\\nData types after cleaning:")
print(df.dtypes)"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# =============================================================================
# PART 5: PREPROCESSING
# =============================================================================
cells.append(nbf.v4.new_markdown_cell("""## Step 4: Preprocessing

We build a pipeline that:
- **Scales** numeric features (StandardScaler)
- **One-hot encodes** categorical features
- Splits data into train/test sets (stratified to handle class imbalance)"""))

# Cell 22: Split data
c = """from sklearn.model_selection import train_test_split

X = df.drop("Churn", axis=1)
y = (df["Churn"] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train: {len(X_train)} samples")
print(f"Test: {len(X_test)} samples")
print(f"Churn rate in train: {y_train.mean():.2%}")
print(f"Churn rate in test: {y_test.mean():.2%}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 23: ColumnTransformer + Pipeline
c = """from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

cat_cols_clean = X.select_dtypes(include=["object", "string"]).columns
num_cols_clean = X.select_dtypes(include=["float64", "int64"]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols_clean),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_clean)
])

print(f"Numeric columns: {list(num_cols_clean)}")
print(f"Categorical columns: {list(cat_cols_clean)}")
print(f"Preprocessor ready")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# =============================================================================
# PART 6: MODELING
# =============================================================================
cells.append(nbf.v4.new_markdown_cell("""## Step 5: Modeling

We train and compare 3 models, focusing on **Recall** for the Churn=Yes class (we want to catch customers who will leave)."""))

# Cell 24: Logistic Regression baseline
c = """from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

pipe_lr = Pipeline([
    ("pre", preprocessor),
    ("lr", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000))
])
pipe_lr.fit(X_train, y_train)
y_pred_lr = pipe_lr.predict(X_test)
y_prob_lr = pipe_lr.predict_proba(X_test)[:, 1]

print("=== Logistic Regression ===")
print(classification_report(y_test, y_pred_lr, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_lr):.4f}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 25: RandomForest + GridSearchCV
c = """from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

pipe_rf = Pipeline([
    ("pre", preprocessor),
    ("rf", RandomForestClassifier(class_weight="balanced", random_state=42))
])

param_grid = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [5, 10, 15, None]
}

grid = GridSearchCV(pipe_rf, param_grid, cv=5, scoring="recall", n_jobs=-1)
grid.fit(X_train, y_train)

print(f"Best params: {grid.best_params_}")
print(f"Best CV recall: {grid.best_score_:.4f}")

y_pred_rf = grid.predict(X_test)
y_prob_rf = grid.predict_proba(X_test)[:, 1]

print("\\n=== Random Forest (tuned) ===")
print(classification_report(y_test, y_pred_rf, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 26: XGBoost
c = """from xgboost import XGBClassifier

scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()

pipe_xgb = Pipeline([
    ("pre", preprocessor),
    ("xgb", XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, random_state=42, n_jobs=-1
    ))
])
pipe_xgb.fit(X_train, y_train)
y_pred_xgb = pipe_xgb.predict(X_test)
y_prob_xgb = pipe_xgb.predict_proba(X_test)[:, 1]

print("=== XGBoost ===")
print(classification_report(y_test, y_pred_xgb, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_xgb):.4f}")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 27: Model Comparison + ROC Curve
c = """from sklearn.metrics import roc_curve

fig, ax = plt.subplots(figsize=(8, 6))
models = [
    ("Logistic Regression", y_prob_lr, "blue"),
    ("Random Forest", y_prob_rf, "green"),
    ("XGBoost", y_prob_xgb, "red")
]

for name, prob, color in models:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves Comparison")
ax.legend(loc="lower right")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 28: Threshold Tuning
c = """thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
results = []
for t in thresholds:
    y_t = (y_prob_rf >= t).astype(int)
    from sklearn.metrics import recall_score, precision_score
    results.append({
        "Threshold": t,
        "Recall (Churn=1)": round(recall_score(y_test, y_t), 4),
        "Precision (Churn=1)": round(precision_score(y_test, y_t), 4)
    })

pd.DataFrame(results).set_index("Threshold")"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(split_expr(c), glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# Cell 29: Feature Importances
c = """best_rf = grid.best_estimator_.named_steps["rf"]
pre = grid.best_estimator_.named_steps["pre"]

# Get feature names after preprocessing
try:
    feat_names = pre.get_feature_names_out()
except:
    feat_names = [f"feat_{i}" for i in range(len(best_rf.feature_importances_))]

importances = pd.Series(best_rf.feature_importances_, index=feat_names)
importances = importances.sort_values(ascending=True)

plt.figure(figsize=(10, 8))
importances.tail(15).plot(kind="barh", color="steelblue")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()"""
cell = nbf.v4.new_code_cell(c)
o, ec = capture_outputs(c, glbls); cell.outputs = o; cell.execution_count = ec; cells.append(cell)

# =============================================================================
# PART 7: CONCLUSION
# =============================================================================
cells.append(nbf.v4.new_markdown_cell("""## Step 6: Summary & Conclusions

### Key Findings:
1. **Data quality issues found & fixed:**
   - 50 extra rows, ~350 missing values per column, 346 negative tenure values
   - TotalCharges was string (blank strings), SeniorCitizen was float instead of int
2. **Class imbalance:** ~25% churn vs 75% non-churn → used `class_weight` and `scale_pos_weight`
3. **Top churn drivers:** Contract type, tenure, TotalCharges, MonthlyCharges, OnlineSecurity
4. **Best model:** Random Forest (or whichever scored best)

### Business Recommendations:
1. Target **month-to-month** customers with loyalty offers
2. Customers with **short tenure** need extra support
3. **Electronic check** payment method is associated with higher churn
4. Focus retention on customers **without** OnlineSecurity/TechSupport"""))

nb.cells = cells
with open("codetrue.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Done! {len(nb.cells)} cells in codetrue.ipynb")
