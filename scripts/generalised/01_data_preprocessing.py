
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

# Load raw data
ph = pd.read_parquet(DATA / "phenotype.parquet",
    columns=["BioSample_ID", "species", "antibiotic_name", "resistance_phenotype", "country",
             "collection_year", "ast_standard", "laboratory_typing_method", "database"]
)

gt = pd.read_parquet(DATA / "genotype.parquet", columns=["BioSample_ID", "amr_element_symbol"])

print("Raw phenotype:", ph.shape)
print("Raw genotype:", gt.shape)

print("\n -Data Cleaning:")

# PHENOTYPE CLEANING
# Drop isolates with ambiguous species
num_species = ph.groupby("BioSample_ID")["species"].nunique()
multispecies_id = num_species[num_species > 1].index

ph = ph[ph["BioSample_ID"].isin(multispecies_id) == False].copy()

# Keep only resistant and susceptible classifications
ph = ph[ph["resistance_phenotype"].isin(["resistant", "susceptible"])].copy()

# Drop pairs with conflicting labels
num_labels = ph.groupby(["BioSample_ID", "antibiotic_name"])["resistance_phenotype"].transform("nunique")
ph = ph[num_labels == 1].copy()

# Drop duplications (keep first)
ph = ph.drop_duplicates(["BioSample_ID", "antibiotic_name"])


# GENOTYPE CLEANING
# Remove duplicate isolate-element pairs
gt = gt.drop_duplicates(["BioSample_ID", "amr_element_symbol"])


# Save cleaned, unfiltered tables
OUT = DATA / "cleaned"
OUT.mkdir(exist_ok=True)

ph.to_parquet(OUT / "phenotype_clean.parquet", index=False)
gt.to_parquet(OUT / "genotype_clean.parquet", index=False)


print("\nCleaned phenotype:", ph.shape)
print("Cleaned genotype:", gt.shape)
print("Saved cleaned datasets to:", OUT)


# DATA FILTERING
# Species - Antibiotic Pairs
TASKS = {
    "Escherichia coli": ["ampicillin", "ciprofloxacin", "trimethoprim-sulfamethoxazole"],
    "Salmonella enterica": ["ampicillin", "streptomycin", "sulfisoxazole"],
    "Neisseria gonorrhoeae": ["ciprofloxacin", "tetracycline", "penicillin"],
    "Klebsiella pneumoniae": ["gentamicin", "meropenem", "ciprofloxacin"],
    "Streptococcus pneumoniae": ["erythromycin", "tetracycline", "trimethoprim-sulfamethoxazole"],
}

print("\n -Data Filtering and Feature Matrix Construction:")
# Feature matrix construction

PROCESSED = DATA / "processed"
PROCESSED.mkdir(exist_ok=True)

for species, antibiotics in TASKS.items():
    for antibiotic in antibiotics:

        print(f"Processing {species} - {antibiotic} ...")

        # Select the phenotypes of each pair
        phenotype_subset = ph[(ph["species"] == species) & (ph["antibiotic_name"] == antibiotic)].set_index("BioSample_ID")

        # Create target (R=1, S=0)
        target = (phenotype_subset["resistance_phenotype"] == "resistant").astype("int8")

        # Select the genotypes of each pair
        genotype_subset = gt[gt["BioSample_ID"].isin(target.index)]

        # Construct the binary feature matrix
        features = (genotype_subset.assign(value=1)
             .pivot(index="BioSample_ID", columns="amr_element_symbol", values="value")
             .reindex(target.index)
             .fillna(0)
             .astype("int8")
        )

        # Add target
        features["target"] = target

        # Save feature matrix
        filename = f"{species}_{antibiotic}.parquet".replace(" ", "_")
        features.reset_index().to_parquet(PROCESSED / filename, index=False)

        print(f"Isolates: {len(features)}")
        print(f"Features: {features.shape[1] - 1}")
        print(f"Saved: {filename}")
        print("-----\n")

print("\nAll feature matrices generated.")
