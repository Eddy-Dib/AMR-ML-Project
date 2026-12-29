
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
