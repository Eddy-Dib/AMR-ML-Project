import pandas as pd
from pathlib import Path

input_path = Path("data/processed/ngonorrhoeae_tetracycline.parquet")

data = pd.read_parquet(input_path)

isolate_id = ["BioSample_ID", "assembly_ID"]

# Feature selection: rows=samples, columns=amr_elements
amr_gene_data = data.dropna(subset=["amr_element_symbol"])

features = pd.crosstab(
    [amr_gene_data["BioSample_ID"], amr_gene_data["assembly_ID"]],
    amr_gene_data["amr_element_symbol"]
)

features = (features > 0).astype(int)

# Build target using isolate ID. R=1, S=0
target = (
    data[data["resistance_phenotype"].isin(["resistant", "susceptible"])]
    .drop_duplicates(subset=isolate_id)
    .set_index(isolate_id)["resistance_phenotype"]
    .map({"resistant": 1, "susceptible": 0})
)
# Join features to target (auto joins on isolate_id)
dataset = features.join(target.rename("target"))

print("Dataset shape:", dataset.shape)
print("Number of isolates:", len(dataset))
print("Number of genomic features:", features.shape[1])

print("\nClass distribution:")
print(target.value_counts())

print("\nFeature matrix preview:")
print(dataset.head())


# Save the matrix
parquet_path = Path("data/processed/ngonorrhoeae_tet_feature_matrix.parquet")
csv_path = Path("data/processed/ngonorrhoeae_tet_feature_matrix.csv")

dataset.to_parquet(parquet_path)
dataset.to_csv(csv_path)