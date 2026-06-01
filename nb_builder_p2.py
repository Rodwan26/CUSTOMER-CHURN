import nbformat as nbf
import io, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def execute_and_capture(code, glbls):
    old_stdout = sys.stdout
    sys.stdout = buf = io.StringIO()
    outputs = []
    ec = glbls.setdefault("_exec_count", 0) + 1
    glbls["_exec_count"] = ec

    try:
        exec(code, glbls)
        stdout_text = buf.getvalue()
        if stdout_text.strip():
            outputs.append(nbf.v4.new_output("stream", name="stdout", text=stdout_text))
        if "_last" in glbls:
            val = glbls.pop("_last")
            if val is not None:
                text = repr(val)
                data = {"text/plain": text}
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

def split_code(code):
    lines = code.strip().split("\n")
    last = lines[-1].strip()
    keywords = {"print", "import", "from", "def", "class", "if", "for", "while",
                "return", "yield", "pass", "break", "continue", "raise", "del",
                "with", "try", "except", "finally", "elif", "else", "global", "nonlocal"}
    first_word = last.split()[0] if last else ""
    if last and last[0] not in (" ", "\t") and first_word not in keywords and "=" not in first_word:
        exec_code = "\n".join(lines[:-1])
        if exec_code.strip():
            exec_code += f"\n_last = {last}"
        else:
            exec_code = f"_last = {last}"
        return exec_code
    return code

# Load existing notebook
path = "C:/Users/rdwan/Customer-Churn/notebooks/codetrue.ipynb"
with open(path, "r", encoding="utf-8") as f:
    nb = nbf.read(f, as_version=4)

glbls = {}

# Re-execute the first 8 cells to rebuild glbls
for cell in nb.cells:
    if cell.cell_type == "code" and cell.source:
        try:
            exec(cell.source, glbls)
        except:
            pass

# --- Cell 9: Markdown - Missing Values Visualization ---
nb.cells.append(nbf.v4.new_markdown_cell("""## Step 2: Exploratory Data Analysis (EDA)

### 2.1 Missing Values Visualization

Let's visualize where the missing values are and see if there's a pattern."""))

# --- Cell 10: Missing values heatmap ---
c10 = """plt.figure(figsize=(14, 6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
plt.title("Missing Values Heatmap (yellow = missing)")
plt.show()"""
cell10 = nbf.v4.new_code_cell(c10)
o, ec = execute_and_capture(c10, glbls)
cell10.outputs = o
cell10.execution_count = ec
nb.cells.append(cell10)

# --- Cell 11: Missing values bar chart ---
c11 = """missing = df.isnull().sum().sort_values(ascending=True)
plt.figure(figsize=(10, 6))
missing[missing > 0].plot(kind="barh", color="coral")
plt.title("Missing Values Count per Column")
plt.xlabel("Number of Missing Values")
plt.tight_layout()
plt.show()"""
cell11 = nbf.v4.new_code_cell(c11)
o, ec = execute_and_capture(c11, glbls)
cell11.outputs = o
cell11.execution_count = ec
nb.cells.append(cell11)

# --- Cell 12: Markdown - Numeric Columns ---
nb.cells.append(nbf.v4.new_markdown_cell("""### 2.2 Numeric Columns Analysis

Look at distributions to find outliers and anomalies."""))

# --- Cell 13: Histograms ---
c13 = """num_cols = df.select_dtypes(include=["float64", "int64"]).columns
df[num_cols].hist(figsize=(14, 8), bins=30, color="steelblue", edgecolor="white")
plt.suptitle("Distribution of Numeric Columns", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()"""
cell13 = nbf.v4.new_code_cell(c13)
o, ec = execute_and_capture(c13, glbls)
cell13.outputs = o
cell13.execution_count = ec
nb.cells.append(cell13)

# --- Cell 14: Boxplots numeric vs Churn ---
c14 = """fig, axes = plt.subplots(1, 3, figsize=(14, 5))
num_vars = ["tenure", "MonthlyCharges", "TotalCharges"]
for i, col in enumerate(num_vars):
    sns.boxplot(x="Churn", y=col, data=df, ax=axes[i], palette="Set2")
    axes[i].set_title(f"{col} vs Churn")
plt.tight_layout()
plt.show()"""
cell14 = nbf.v4.new_code_cell(c14)
o, ec = execute_and_capture(c14, glbls)
cell14.outputs = o
cell14.execution_count = ec
nb.cells.append(cell14)

# --- Cell 15: Markdown - Categorical Columns ---
nb.cells.append(nbf.v4.new_markdown_cell("""### 2.3 Categorical Columns Analysis

Explore how categorical features relate to Churn."""))

# --- Cell 16: Countplots for key categoricals ---
c16 = """cat_target = ["Contract", "InternetService", "PaymentMethod", "Partner", "Dependents", "gender"]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(cat_target):
    sns.countplot(x=col, hue="Churn", data=df, ax=axes[i], palette="Set2")
    axes[i].set_title(f"{col} vs Churn")
    axes[i].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()"""
cell16 = nbf.v4.new_code_cell(c16)
o, ec = execute_and_capture(c16, glbls)
cell16.outputs = o
cell16.execution_count = ec
nb.cells.append(cell16)

# --- Cell 17: Churn Distribution (duplicate removed, keeping one clean version) ---
c17 = """# Churn Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x="Churn", data=df, ax=axes[0], palette="Set2")
axes[0].set_title("Churn Count")
df["Churn"].value_counts().plot(kind="pie", autopct="%.1f%%", ax=axes[1], 
                                 colors=["#66b3ff", "#ff9999"], startangle=90)
axes[1].set_title("Churn Proportion")
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()"""
cell17 = nbf.v4.new_code_cell(c17)
o, ec = execute_and_capture(c17, glbls)
cell17.outputs = o
cell17.execution_count = ec
nb.cells.append(cell17)

# Save
with open(path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Parts 2-3 added. Total cells: {len(nb.cells)}")
