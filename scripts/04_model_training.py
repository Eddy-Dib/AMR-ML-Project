import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, balanced_accuracy_score, matthews_corrcoef
)


X = pd.read_parquet("data/processed/ecoli_ampicillin_X.parquet")
meta = pd.read_parquet("data/processed/ecoli_ampicillin_meta.parquet")

y = meta["target"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

keep = X_train.columns[X_train.sum() >= 20]
X_train, X_val, X_test = X_train[keep], X_val[keep], X_test[keep]
print("features kept:", len(keep))

models = {
    "majority": DummyClassifier(strategy="most_frequent"),
    "logreg": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             eval_metric="logloss", random_state=42),
}

rows = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_val)
    prob = m.predict_proba(X_val)[:, 1]
    rows[name] = {
        "train_acc": accuracy_score(y_train, m.predict(X_train)),
        "val_acc": accuracy_score(y_val, pred),
        "balanced_acc": balanced_accuracy_score(y_val, pred),
        "precision_R": precision_score(y_val, pred, zero_division=0),
        "recall_R": recall_score(y_val, pred),
        "f1_R": f1_score(y_val, pred),
        "mcc": matthews_corrcoef(y_val, pred),
        "auroc": roc_auc_score(y_val, prob),
    }
    print(f"\n{name} confusion matrix (rows = truth S/R, columns = predicted S/R):")
    print(confusion_matrix(y_val, pred))

print(pd.DataFrame(rows).T.round(3))

# ROC curve for Logistic Regression (example)
model = models["logreg"]
prob = model.predict_proba(X_val)[:, 1]

fpr, tpr, _ = roc_curve(y_val, prob)
auc = roc_auc_score(y_val, prob)

# Default threshold to use for plotting
tn, fp, fn, tp = confusion_matrix(y_val, prob >= 0.5).ravel()
op_fpr, op_tpr = fp / (fp + tn), tp / (tp + fn)

# Plotting AUROC
fig, ax = plt.subplots(figsize=(6, 6))

ax.fill_between(fpr, tpr, alpha=0.12, color="#0F6E56")

ax.plot(fpr, tpr, color="#0F6E56", lw=2.5, label=f"Logistic regression (AUROC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.5, label="Random guessing (AUROC: 0.5)")
ax.scatter(op_fpr, op_tpr, color="#D85A30", s=50, zorder=5, label=f"Cutoff 0.5 (recall: {op_tpr:.2f}, FPR: {op_fpr:.2f})")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("ROC curve: E. coli - ampicillin")
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=10)

plt.show()