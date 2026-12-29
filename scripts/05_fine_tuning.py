import json
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, matthews_corrcoef, roc_auc_score)

# Loading processed data
ROOT = Path(__file__).resolve().parents[1]
TAG = "ecoli_ampicillin"
X = pd.read_parquet(ROOT / "data" / "processed" / f"{TAG}_X.parquet")
meta = pd.read_parquet(ROOT / "data" / "processed" / f"{TAG}_meta.parquet")

y = meta["target"]

# Splitting data
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

# Filtering out elements with less than 20 samples
keep = X_train.columns[X_train.sum() >= 20]
X_train, X_val = X_train[keep], X_val[keep]
print("features kept:", len(keep))

# Default models used for comparison
defaults = {
    "logreg": LogisticRegression(max_iter=1000),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=42),
}

# Cross validation split
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression tuning search, grid => test all parameters
lr_search = GridSearchCV(
    LogisticRegression(max_iter=2000),
    {"alpha": [100, 30, 10, 3, 1, 0.3, 0.1, 0.03, 0.01]}, # alpha = 1/C
    scoring="roc_auc", cv=cv, n_jobs=-1,
)

# XGBoost tuning search, random => pick 50 combinations to test
xgb_search = RandomizedSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    {
        "n_estimators": [100, 200, 400, 700],
        "max_depth": [2, 3, 4, 6],
        "learning_rate": [0.03, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.5, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_lambda": [1, 5, 10],
    },
    n_iter=50, scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42,
)

# Running searches
searches = {"logreg": lr_search, "xgboost": xgb_search}

for name, s in searches.items():
    s.fit(X_train, y_train)
    print(f"\n{name}: best CV AUROC {s.best_score_:.4f}")
    print(s.best_params_)

# Comparison between tuned and default
rows = {}

for name, s in searches.items():
    default = defaults[name].fit(X_train, y_train)

    for label, model in [("default", default), ("tuned", s.best_estimator_)]:

        pred = model.predict(X_val)
        prob = model.predict_proba(X_val)[:, 1]

        rows[f"{name} {label}"] = {
            "val_acc": accuracy_score(y_val, pred),
            "balanced_acc": balanced_accuracy_score(y_val, pred),
            "recall_R": recall_score(y_val, pred),
            "mcc": matthews_corrcoef(y_val, pred),
            "auroc": roc_auc_score(y_val, prob),
        }

print(pd.DataFrame(rows).T.round(4))

# Save settings
out = ROOT / "results"
out.mkdir(exist_ok=True)

with open(out / f"{TAG}_tuned_params.json", "w") as f:
    json.dump({n: s.best_params_ for n, s in searches.items()}, f, indent=2, default=int)