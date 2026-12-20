import pandas as pd
from pathlib import Path

input_path = Path("data/phenotype_genotype_merged.parquet")
output_dir = Path("data/processed")

data = pd.read_parquet(input_path)

species_name = "Neisseria gonorrhoeae"
antibiotic = "tetracycline"

phenotype_columns = [
    "BioSample_ID",     # PK
    "assembly_ID",      # PK
    "antibiotic_name",  # PK
    "resistance_phenotype" # Target
]

phenotype_records = data[phenotype_columns].drop_duplicates()

binary_records = phenotype_records[
    phenotype_records["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
]

binary_groups = (
    binary_records
    .groupby(["BioSample_ID", "assembly_ID", "antibiotic_name"])
    .agg(
        phenotype_count=("resistance_phenotype", "nunique"),
        phenotype=("resistance_phenotype", "first")
    )
)

print(f"Number of non conforming records: {len(binary_groups[binary_groups['phenotype_count']> 1])}")

# Drop non conforming records
clean_phenotypes = binary_groups[binary_groups["phenotype_count"] == 1].reset_index()

# Get Species data
taxonomy = data[["BioSample_ID", "assembly_ID", "species"]].drop_duplicates()

# Join species to the cleaned data
selected = clean_phenotypes.merge(
    taxonomy,
    on=["BioSample_ID", "assembly_ID"],
    how="inner"
)

selected = selected[(selected["species"] == species_name) & (selected["antibiotic_name"] == antibiotic)]
selected_ids = selected[["BioSample_ID", "assembly_ID"]].drop_duplicates()

# Merge it into original data to get the full, cleaned and filtered data
project_data = data.merge(
    selected_ids,
    on=["BioSample_ID", "assembly_ID"],
    how="inner"
)

# Save the cleaned and filtered data
parquet_path = output_dir / "ngonorrhoeae_tetracycline.parquet"
csv_path = output_dir / "ngonorrhoeae_tetracycline.csv"

project_data.to_parquet(parquet_path, index=False)
project_data.to_csv(csv_path, index=False)

print("Rows:", len(project_data))
print("Distinct isolates:", len(selected_ids))
print("Distinct AMR elements:", project_data["amr_element_symbol"].nunique())
