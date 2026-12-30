import joblib
import pandas as pd
import re
from pathlib import Path

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# Paths and settings
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models" / "geographical"
RESULTS = ROOT / "results"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(exist_ok=True)

MIN_COUNT = 20 # Select only the features with at least 20 samples
MIN_TEST = 200 # Min num of isolates to qualify as test
MIN_TEST_CLASS = 30 # Min num of isolates required in each class (test set)
MIN_TRAIN = 500 # Min num of isolates required in the training set
MIN_TRAIN_CLASS = 50 # Min num if isolates required in each class (training set)


# Species - Antibiotic Combinations
TASKS = {
    "Escherichia coli": ["ampicillin", "ciprofloxacin", "trimethoprim-sulfamethoxazole"],
    "Salmonella enterica": ["ampicillin", "streptomycin", "sulfisoxazole"],
    "Neisseria gonorrhoeae": ["ciprofloxacin", "tetracycline", "penicillin"],
    "Klebsiella pneumoniae": ["gentamicin", "meropenem", "ciprofloxacin"],
    "Streptococcus pneumoniae": ["erythromycin", "tetracycline", "trimethoprim-sulfamethoxazole"],
}


# Models
MODELS_TO_TRAIN = {
    "logreg": LogisticRegression(max_iter=1000),

    "random_forest": RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        random_state=42
    ),

    "xgboost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    )
}


# Load cleaned data
ph = pd.read_parquet(DATA / "cleaned" / "phenotype_clean.parquet",
    columns=["BioSample_ID", "species", "antibiotic_name", "resistance_phenotype", "country"])

gt = pd.read_parquet(DATA / "cleaned" / "genotype_clean.parquet",
    columns=["BioSample_ID", "amr_element_symbol"])


# Train models for one species-antibiotic combination
def train_geographical_task(species, drug):

    # Load the preconstructed feature matrix
    filename = f"{species}_{drug}.parquet".replace(" ", "_")

    features = pd.read_parquet(ROOT / "data" / "processed" / filename).set_index("BioSample_ID")

    # Retrieve phenotype for the corresponding isolates
    phenotype_subset = ph[
        (ph["species"] == species) &
        (ph["antibiotic_name"] == drug)
    ].set_index("BioSample_ID")

    # Exclude isolates without country information
    valid_ids = phenotype_subset[phenotype_subset["country"].notna()].index

    features = features.loc[features.index.isin(valid_ids)]
    phenotype_subset = phenotype_subset.loc[features.index]

    # Extract target and country
    target = features.pop("target")
    country = phenotype_subset["country"]
    rows = []
    count = 0

    # Hold out each country in turn
    for held_out_country, country_size in country.value_counts().items():

        if country_size < MIN_TEST:
            continue
        if count >= 3:
            print("country limit reached")
            break

        test_mask = country == held_out_country

        y_train = target[~test_mask]
        y_test = target[test_mask]

        # Check training and test set sizes and class representation
        if (
            len(y_train) < MIN_TRAIN
            or y_train.value_counts().min() < MIN_TRAIN_CLASS
            or y_test.value_counts().min() < MIN_TEST_CLASS
            or y_train.nunique() < 2
            or y_test.nunique() < 2
        ):
            print(f"  Skipped {held_out_country}: too little data on one side")
            continue

        X_train = features.loc[~test_mask]
        X_test = features.loc[test_mask]

        # Select features using training data only
        selected_features = X_train.columns[X_train.sum() >= MIN_COUNT].tolist()

        if not selected_features:
            print(f"  Skipped {held_out_country}: no selected features")
            continue

        X_train = X_train[selected_features]
        X_test = X_test[selected_features]

        fitted_models = {}
        count += 1
        
        # Train each model
        for name, model in MODELS_TO_TRAIN.items():

            fitted_model = clone(model)
            fitted_model.fit(X_train, y_train)

            fitted_models[name] = fitted_model

        # Create a safe country name for the filename
        country_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(held_out_country)).strip("_")

        task_slug = f"{species}_{drug}".replace(" ", "_")
        model_filename = f"{task_slug}_{country_slug}.joblib"

        # Save models and the corresponding held-out test data
        model_bundle = {
            "species": species,
            "antibiotic": drug,
            "held_out_country": held_out_country,
            "features": selected_features,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "test_R_share": y_test.mean(),
            "X_test": X_test,
            "y_test": y_test,
            **fitted_models
        }

        joblib.dump(model_bundle, MODELS / model_filename, compress=3)

        rows.append({
            "species": species,
            "drug": drug,
            "held_out": held_out_country,
            "model_path": model_filename,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "features": len(selected_features)
        })

        print(f"  Saved {held_out_country}: " f"{len(y_train)} training / {len(y_test)} testing isolates")

    return rows


def main():

    all_rows = []

    for species, drugs in TASKS.items():
        for drug in drugs:

            print(f"\nTraining {species} / {drug}")

            all_rows.extend(
                train_geographical_task(species, drug)
            )

    manifest = pd.DataFrame(all_rows)

    manifest.to_csv(RESULTS / "geographical_model_manifest.csv", index=False)

    print("\nGeographical data split results:")
    print(manifest.round(3).to_string(index=False))

    print("\nCountries held out per task:")
    if not manifest.empty:
        print(manifest.groupby(["species", "drug"])["held_out"].unique().to_string())


if __name__ == "__main__":
    main()