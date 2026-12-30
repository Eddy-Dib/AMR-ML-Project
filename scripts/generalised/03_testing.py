
import joblib
import pandas as pd
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)


# Species - Antibiotic Combinations
TASKS = {
    "Escherichia coli": ["ampicillin", "ciprofloxacin", "trimethoprim-sulfamethoxazole"],
    "Salmonella enterica": ["ampicillin", "streptomycin", "sulfisoxazole"],
    "Neisseria gonorrhoeae": ["ciprofloxacin", "tetracycline", "penicillin"],
    "Klebsiella pneumoniae": ["gentamicin", "meropenem", "ciprofloxacin"],
    "Streptococcus pneumoniae": ["erythromycin", "tetracycline", "trimethoprim-sulfamethoxazole"],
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


# Evaluate saved models on the test set
def test_models(species, antibiotic):
    model_path = MODELS / f"{species}_{antibiotic}.joblib".replace(" ", "_")

    if not model_path.exists():
        print(f"!! No saved models for {species} / {antibiotic} !!")
        return []

    # Load saved models and selected features
    model_bundle = joblib.load(model_path)

    # Load the corresponding feature matrix
    filename = f"{species}_{antibiotic}.parquet".replace(" ", "_")
    matrix = pd.read_parquet(DATA / filename).set_index("BioSample_ID")

    selected_features = model_bundle["features"]
    test_ids = model_bundle["test_ids"]

    # Reconstruct the original test set
    X_test = matrix.loc[test_ids, selected_features]
    y_test = matrix.loc[test_ids, "target"]

    rows = []

    # Evaluate each saved model
    for name in ["logreg", "random_forest", "xgboost"]:
        model = model_bundle[name]

        test_scores = calculate_metrics(model, X_test, y_test)

        rows.append({
            "species": species,
            "drug": antibiotic,
            "model": name,
            "n_test": len(y_test),
            "R_share": round(y_test.mean(), 2),
            "val_acc": model_bundle["validation_metrics"][name]["acc"],
            **{f"test_{key}": value for key, value in test_scores.items()}
        })

    return rows


def main():

    test_rows = []

    for species, antibiotics in TASKS.items():
        for antibiotic in antibiotics:

            print(f"\nTesting {species} / {antibiotic}")

            test_rows.extend(
                test_models(species, antibiotic)
            )

    test_results = pd.DataFrame(test_rows)

    test_results.to_csv(RESULTS / "test_results.csv", index=False)

    print("\nTEST RESULTS:")
    print(test_results.round(3).to_string(index=False))

    if not test_results.empty:
        print("\nMean performance per model:")

        print(test_results.groupby("model")[
            ["val_acc", "test_acc",
             "test_balanced_acc", "test_auroc"]
            ].mean().round(4)
        )


if __name__ == "__main__":
    main()