import pandas as pd

OUT ="data/processed"
SPECIES, ANTIBIOTIC, TAG = "Escherichia coli", "ampicillin", "ecoli_ampicillin"

ph_cols = ["BioSample_ID", "species", "antibiotic_name", "resistance_phenotype", "country", 
           "collection_year", "database", "ast_standard", "laboratory_typing_method", "used_ECOFF"]

gh_cols = ["BioSample_ID", "amr_element_symbol"]

# loading data
ph = pd.read_parquet("data/phenotype.parquet",columns=ph_cols)
gt = pd.read_parquet("data/genotype.parquet", columns=gh_cols)

# Clean data: One label per isolate (R or S)
multi_species = ph.groupby("BioSample_ID")["species"].nunique()
bad_species = set(multi_species[multi_species > 1].index)

y = ph[(ph["species"] == SPECIES) & (ph["antibiotic_name"] == ANTIBIOTIC)
       & ph["resistance_phenotype"].isin(["resistant", "susceptible"])
       & ~ph["BioSample_ID"].isin(bad_species)]

phenotype_count = y.groupby("BioSample_ID")["resistance_phenotype"].nunique()

y = y[y["BioSample_ID"].isin(phenotype_count[phenotype_count == 1].index)].drop_duplicates("BioSample_ID").set_index("BioSample_ID")

# Target: resistant=1, susceptible=0
target = (y["resistance_phenotype"] == "resistant").astype(int)

# Features: amr elements presence
genotype_elements = gt[gt["BioSample_ID"].isin(y.index)].drop_duplicates()

X = (genotype_elements.assign(v=1)
      .pivot(index="BioSample_ID", columns="amr_element_symbol", values="v")
      .reindex(y.index)
      .fillna(0)
      .astype("int8"))

# Metadata, not necessary in the feature matrix
meta = y.drop(columns=["species", "antibiotic_name", "resistance_phenotype"]).assign(target=target)

# Data review
print("num of isolates:", len(X))
print("num of features:", X.shape[1])

print("\nclass balance (R=1, S=0):", target.value_counts().to_dict())

no_hit = X.sum(axis=1) == 0
print("isolates with no elements:", no_hit.sum())
print("class with no elements:", target[no_hit].value_counts().to_dict())

print()

freq = X.sum()
for k in [5, 50, 100, 300]:
    print(f"elements in less than {k} isolates:", (freq < k).sum())

print("elements in over 95% of isolates:", (freq > 0.95 * len(X)).sum())
print("\nmost common elements:\n", freq.sort_values(ascending=False).head(10))



# Save matrix to files
X.to_parquet(f"{OUT}/{TAG}_X.parquet")
X.to_csv(f"{OUT}/{TAG}_X.csv")
meta.to_parquet(f"{OUT}/{TAG}_meta.parquet")
meta.to_csv(f"{OUT}/{TAG}_meta.csv")

print("saved to", OUT)