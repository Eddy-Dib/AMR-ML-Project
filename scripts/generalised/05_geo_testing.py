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


# Paths
ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "geographical"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)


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


# Test one saved geographical model bundle
def test_geographical_model(model_filename):

    model_bundle = joblib.load(MODELS / model_filename)

    X_test = model_bundle["X_test"]
    y_test = model_bundle["y_test"]

    rows = []

    for name in ["logreg", "random_forest", "xgboost"]:
        model = model_bundle[name]
        scores = calculate_metrics(model, X_test, y_test)

        rows.append({
            "species": model_bundle["species"],
            "drug": model_bundle["antibiotic"],
            "held_out": model_bundle["held_out_country"],
            "model": name,
            "n_train": model_bundle["n_train"],
            "n_test": model_bundle["n_test"],
            "test_R_share": round(model_bundle["test_R_share"], 2),
            **scores
        })

    return rows


# Run all geographical tests
def main():

    manifest = pd.read_csv(RESULTS / "geographical_model_manifest.csv")

    all_rows = []

    for _, entry in manifest.iterrows():

        model_filename = entry["model_path"]
        print(f"\nTesting {entry['species']}  /  {entry['drug']} / {entry['held_out']}")

        all_rows.extend(test_geographical_model(model_filename))

    results = pd.DataFrame(all_rows)

    results.to_csv(RESULTS / "unseen_country_results.csv",index=False)

    print("\nGeographical Test Results:")
    print(results.round(3).to_string(index=False))

    if results.empty:
        print("\nNo valid geographical test results.")
        return

    # Result summary
    summary = (
        results.groupby(["species", "drug", "model"])
        .agg(
            countries=("held_out", "nunique"),
            unseen_acc=("acc", "mean"),
            unseen_bal=("balanced_acc", "mean"),
            worst_bal=("balanced_acc", "min"),
            unseen_auroc=("auroc", "mean")
        )
        .reset_index()
    )


    print("\n\n Comparison of Geographical and Random-Split Performance:")
    # Load random-split test results
    random_results = pd.read_csv(RESULTS / "test_results.csv")[["species", "drug", "model", "test_acc", "test_balanced_acc", "test_auroc"]]

    # Compare geographical and random-split performance
    summary = summary.merge(random_results, on=["species", "drug", "model"], how="left")
    summary["bal_drop"] = (summary["test_balanced_acc"] - summary["unseen_bal"])
    summary = summary.rename(columns={"test_acc": "random_acc", "test_balanced_acc": "random_bal", "test_auroc": "random_auroc"})
    summary.to_csv(RESULTS / "unseen_country_summary.csv", index=False)

    print("\nMeans of Unseen Countries:")
    print(summary.round(3).to_string(index=False))

    print("\nOverall Performance:")
    print(
        summary.groupby("model")[
            ["random_acc","unseen_acc","random_bal","unseen_bal","random_auroc","unseen_auroc"]
        ].mean().round(3)
    )

    print("\nTop 5 Models:")
    print(results.sort_values("balanced_acc").head(5).round(3).to_string(index=False))

    print("\nCountries per combination:")
    print(results.groupby(["species", "drug"])["held_out"].unique().to_string())

    expected_tasks = {
        (species, drug)
        for species, drugs in {
            "Escherichia coli": ["ampicillin", "ciprofloxacin", "trimethoprim-sulfamethoxazole"],
            "Salmonella enterica": ["ampicillin", "streptomycin", "sulfisoxazole"],
            "Neisseria gonorrhoeae": ["ciprofloxacin", "tetracycline", "penicillin"],
            "Klebsiella pneumoniae": ["gentamicin", "meropenem", "ciprofloxacin"],
            "Streptococcus pneumoniae": ["erythromycin", "tetracycline", "trimethoprim-sulfamethoxazole"]
        }.items()
        for drug in drugs
    }

    completed_tasks = set(zip(results["species"], results["drug"]))
    missing_tasks = expected_tasks - completed_tasks

    print("\nCombinations with no suitable countries:")
    print(sorted(missing_tasks))


if __name__ == "__main__":
    main()
