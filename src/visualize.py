import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from src.config import FIGURES_DIR


def plot_missing_heatmap(df, save=True):
    plt.figure(figsize=(14, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURES_DIR / "missing_heatmap.png", dpi=100)
    plt.show()


def plot_missing_bar(df, save=True):
    missing = df.isnull().sum().sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    missing[missing > 0].plot(kind="barh", color="coral")
    plt.title("Missing Values Count per Column")
    plt.xlabel("Missing Count")
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "missing_bar.png", dpi=100)
    plt.show()


def plot_numeric_histograms(df, save=True):
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    df[num_cols].hist(figsize=(14, 8), bins=30, color="steelblue", edgecolor="white")
    plt.suptitle("Distribution of Numeric Columns", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "numeric_histograms.png", dpi=100)
    plt.show()


def plot_boxplots_vs_churn(df, save=True):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for i, col in enumerate(["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.boxplot(x="Churn", y=col, data=df, ax=axes[i], palette="Set2")
        axes[i].set_title(f"{col} vs Churn")
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "boxplots_vs_churn.png", dpi=100)
    plt.show()


def plot_categorical_countplots(df, save=True):
    cols = ["Contract", "InternetService", "PaymentMethod", "Partner", "Dependents", "gender"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.countplot(x=col, hue="Churn", data=df, ax=axes[i], palette="Set2")
        axes[i].set_title(f"{col} vs Churn")
        axes[i].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "categorical_countplots.png", dpi=100)
    plt.show()


def plot_churn_summary(df, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(x="Churn", data=df, ax=axes[0], palette="Set2")
    axes[0].set_title("Churn Count")
    df["Churn"].value_counts().plot(
        kind="pie", autopct="%.1f%%", ax=axes[1],
        colors=["#66b3ff", "#ff9999"], startangle=90
    )
    axes[1].set_title("Churn Proportion")
    axes[1].set_ylabel("")
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "churn_summary.png", dpi=100)
    plt.show()


def plot_roc_curve(y_test, probas_dict, save=True):
    from sklearn.metrics import roc_curve, roc_auc_score
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"Logistic Regression": "blue", "Random Forest": "green", "XGBoost": "red"}
    for name, prob in probas_dict.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, color=colors.get(name, "black"), lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves Comparison")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=100)
    plt.show()


def plot_feature_importances(importances, top_n=15, save=True):
    plt.figure(figsize=(10, 8))
    importances.sort_values(ascending=True).tail(top_n).plot(
        kind="barh", color="steelblue"
    )
    plt.title(f"Top {top_n} Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    if save:
        plt.savefig(FIGURES_DIR / "feature_importances.png", dpi=100)
    plt.show()
