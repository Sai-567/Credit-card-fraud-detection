import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CHART_DIR = BASE / "Documentation" / "Model-Charts"
MODEL_DIR = HERE / "models"
CHART_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

data = joblib.load(HERE / "prepared_data.joblib")
X_train, X_test = data["X_train"], data["X_test"]
y_train, y_test = data["y_train"], data["y_test"]


class FraudDetector:
    """Wraps a scikit-learn model: train it, then score it."""

    def __init__(self, name, model):
        self.name = name
        self.model = model

    def train(self, X, y):
        self.model.fit(X, y)
        return self

    def evaluate(self, X, y):
        pred = self.model.predict(X)
        proba = self.model.predict_proba(X)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        return {
            "model": self.name,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }


# class_weight="balanced" tells the model that fraud cases matter more,
# because there are so few of them
detectors = [
    FraudDetector("Logistic Regression",
                  LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    FraudDetector("Random Forest",
                  RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                         class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
]

results = []
for d in detectors:
    print("Training", d.name, "...")
    d.train(X_train, y_train)
    results.append(d.evaluate(X_test, y_test))

table = pd.DataFrame(results).set_index("model")
print("\nRESULTS ON THE 10,000 TEST TRANSACTIONS")
print(table[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4))
print("\nCONFUSION MATRIX COUNTS")
print(table[["tn", "fp", "fn", "tp"]])
print("\nA model that says 'legitimate' every time would score accuracy:",
      round((y_test == 0).mean(), 4), "but recall 0.0")

# pick the best model by F1-score
best_name = table["f1"].idxmax()
best = next(d for d in detectors if d.name == best_name)
print("\nBEST MODEL (by F1):", best_name)

# save the best model and the preprocessing for the web app
joblib.dump({"model": best.model, "model_name": best_name,
             "preprocessor": data["preprocessor"],
             "numeric_cols": data["numeric_cols"], "flag_cols": data["flag_cols"],
             "category_cols": data["category_cols"]}, MODEL_DIR / "fraud_model.joblib")
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(results, f, indent=2)

# ---------- CHARTS ----------
plt.style.use("dark_background")
CYAN, RED, ORANGE, VIOLET = "#00E5FF", "#FF4D6D", "#FFB703", "#7C4DFF"

# 1. confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, r in zip(axes, results):
    m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    ax.imshow(m, cmap="magma")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=15, color="white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred legit", "Pred fraud"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual legit", "Actual fraud"])
    ax.set_title(r["model"])
plt.tight_layout()
plt.savefig(CHART_DIR / "01_confusion_matrices.png", dpi=150)
plt.close()

# 2. precision / recall / F1 comparison
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(3); w = 0.35
for k, (r, color) in enumerate(zip(results, [CYAN, ORANGE])):
    vals = [r["precision"], r["recall"], r["f1"]]
    bars = ax.bar(x + (k - 0.5) * w, vals, w, label=r["model"], color=color)
    ax.bar_label(bars, fmt="%.2f", padding=2)
ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1-score"])
ax.set_ylim(0, 1.1); ax.set_title("Model Comparison"); ax.legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "02_model_comparison.png", dpi=150)
plt.close()

# 3. which features matter most (Random Forest)
rf = next(d for d in detectors if d.name == "Random Forest").model
imp = pd.Series(rf.feature_importances_, index=data["feature_names"]).sort_values().tail(12)
imp.index = [n.split("__", 1)[1] for n in imp.index]
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(imp.index, imp.values, color=VIOLET)
ax.set_title("Top 12 Features Used by the Random Forest")
plt.tight_layout()
plt.savefig(CHART_DIR / "03_feature_importance.png", dpi=150)
plt.close()

print("\nCharts saved in:", CHART_DIR)
print("Model saved in:", MODEL_DIR)