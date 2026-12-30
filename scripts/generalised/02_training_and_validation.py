
import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score
)


# Paths
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

MIN_COUNT = 20 # Select only the features with at least 20 samples


# Species - Antibiotic Combinations
TASKS = {
    "Escherichia coli": ["ampicillin", "ciprofloxacin", "trimethoprim-sulfamethoxazole"],
    "Salmonella enterica": ["ampicillin", "streptomycin", "sulfisoxazole"],
    "Neisseria gonorrhoeae": ["ciprofloxacin", "tetracycline", "penicillin"],
    "Klebsiella pneumoniae": ["gentamicin", "meropenem", "ciprofloxacin"],
    "Streptococcus pneumoniae": ["erythromycin", "tetracycline", "trimethoprim-sulfamethoxazole"],
}

# Machine learning models and configs (based on fine tuning)
models = {
    "logreg": LogisticRegression(max_iter=1000),

    "random_forest": RandomForestClassifier(
        n_estimators=400,
        n_jobs=-1,
        random_state=42
    ),

    "xgboost": XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
        reg_lambda=1,
        subsample=0.85,
        min_child_weight=1,
        colsample_bytree=1
    )
}

# Metrics calculations
def calculate_metrics(model, features, target):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        target, predictions, labels=[0, 1]
    ).ravel()

    return {
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "acc": accuracy_score(target, predictions),
        "recall": recall_score(target, predictions),
        "specificity": tn / (tn + fp),
        "precision": precision_score(target, predictions, zero_division=0),
        "f1": f1_score(target, predictions, zero_division=0),
        "balanced_acc": balanced_accuracy_score(target, predictions),
        "mcc": matthews_corrcoef(target, predictions),
        "auroc": roc_auc_score(target, probabilities)
    }


# Split data into training, validation, and testing sets
def split_data(matrix):
    target = matrix["target"]
    features = matrix.drop(columns=["target"])

    # 70% training, 30% validation and testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        features,
        target,
        test_size=0.30,
        stratify=target,
        random_state=42
    )

    # Split remaining data equally into validation and testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )

    # Select features based only on the training data
    selected_features = X_train.columns[X_train.sum() >= MIN_COUNT].tolist()

    X_train = X_train[selected_features]
    X_val = X_val[selected_features]
    X_test = X_test[selected_features]

    return (X_train, X_val, X_test, y_train, y_val, y_test, selected_features)



# Train and validate models
def train_and_validate(species, antibiotic):

    filename = f"{species}_{antibiotic}.parquet".replace(" ", "_")
    matrix = pd.read_parquet(DATA / filename).set_index("BioSample_ID")

    target = matrix["target"]

    # Check dataset size and class representation
    if len(target) < 500 or target.value_counts().min() < 100:
        print(f"!! Skipped {species} / {antibiotic}: too little data !!")
        return []

    (X_train, X_val, X_test, y_train, y_val, y_test, selected_features) = split_data(matrix)

    validation_results = {}
    rows = []

    # Train and evaluate each model on the validation set
    for name, model in models.items():

        model.fit(X_train, y_train)

        scores = calculate_metrics(model, X_val, y_val)
        validation_results[name] = scores

        rows.append({
            "species": species,
            "drug": antibiotic,
            "isolates": len(target),
            "R_share": round(target.mean(), 2),
            "features": len(selected_features),
            "model": name,
            **scores
        })

    # Save fitted models and information needed for final testing
    model_bundle = {
        "species": species,
        "antibiotic": antibiotic,
        "features": selected_features,
        "validation_metrics": validation_results,
        "val_ids": X_val.index.tolist(),
        "test_ids": X_test.index.tolist(),
        **models
    }

    model_path = MODELS / f"{species}_{antibiotic}.joblib".replace(" ", "_")

    joblib.dump(model_bundle, model_path, compress=3)

    print(f"Saved models: {model_path.name}")

    return rows


def main():

    validation_rows = []

    for species, antibiotics in TASKS.items():
        for antibiotic in antibiotics:

            print(f"\nTraining {species} / {antibiotic}")

            validation_rows.extend(train_and_validate(species, antibiotic))

    validation_results = pd.DataFrame(validation_rows)

    validation_results.to_csv(
        RESULTS / "validation_results.csv",
        index=False
    )

    print("\nVALIDATION RESULTS:")
    print(validation_results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()