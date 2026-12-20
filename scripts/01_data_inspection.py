import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

path = Path(__file__).resolve().parents[1]/"data"/"phenotype_genotype_merged.parquet"
p_file = pq.ParquetFile(path)

data = pd.read_parquet(path)

# 1. Inspecting the schema
print(f"Number of rows: {p_file.metadata.num_rows}\n")
print(f"Number of Columns: {len(p_file.schema_arrow.names)}\n")

print(f"Column names: {p_file.schema_arrow.names}\n")
print("\n --------- \n")



# 2. Inspecting columns
columns_to_inspect = [
    "BioSample_ID",
    "assembly_ID",
    "collection_year",
    "antibiotic_name",
    "resistance_phenotype", # Target
    "country",
    "species",
    "isolate",
    "id", # gene_id
    "gene_symbol", # Features in later models?
    "amr_element_symbol", # Features
]

# Number of unique values for each column
print("Unique Values:")
for column in columns_to_inspect:
    print(f"{column}: {data[column].nunique(dropna=True)}")

# Number of null values for each column
print(f"\nNull values:\n{data[columns_to_inspect].isnull().sum()}")

# Top 15 most common values for each column
print(f"\nMost common species:\n{data['species'].value_counts().head(15)}")
print(f"\nMost common antibiotics:\n{data['antibiotic_name'].value_counts().head(15)}")
print(f"\nResistance phenotypes:\n{data['resistance_phenotype'].value_counts(dropna=False)}")
print(f"\nMost common genes:\n{data['gene_symbol'].value_counts().head(15)}")
print(f"\nMost common amr elements:\n{data['amr_element_symbol'].value_counts().head(15)}")
print("\n --------- \n")




# 3. investigating potential features
# Are AMR_element_symbols the same as gene_symbols? Which is best?
gene_element_pairs = (data[["gene_symbol", "amr_element_symbol"]].dropna().drop_duplicates())

# How many AMR elements does each gene have?
elements_per_gene = (gene_element_pairs.groupby("gene_symbol")["amr_element_symbol"].nunique().sort_values(ascending=False))
print("Gene --> AMR Element:")
print(elements_per_gene.head(10))

# How many genes is each AMR_element found in?
genes_per_element = (gene_element_pairs.groupby("amr_element_symbol")["gene_symbol"].nunique().sort_values(ascending=False))
print("\nAMR Element --> Genes:")
print(genes_per_element.head(10))


# Relationship between gene and amr elements
both = data[["gene_symbol", "amr_element_symbol"]].notna().all(axis=1).sum()
gene_only = (data["gene_symbol"].notna() & data["amr_element_symbol"].isna()).sum()
element_only = (data["gene_symbol"].isna() & data["amr_element_symbol"].notna()).sum()
neither = data[["gene_symbol", "amr_element_symbol"]].isna().all(axis=1).sum()

# Conclusion: AMR elements are more significant for our study
print("\nBoth present:", both)
print("Gene only:", gene_only)
print("AMR element only:", element_only)
print("Neither present:", neither)
print("\n --------- \n")


# 4. Investigating row grouping
sample_antibiotic = (
    data.groupby(["BioSample_ID", "antibiotic_name"]) # Each sample + antibiotic = 1
    .agg(
        rows=("BioSample_ID", "size"),
        phenotype_count=("resistance_phenotype", "nunique"),
        gene_count=("gene_symbol", "nunique"),
        element_count=("amr_element_symbol", "nunique")
    )
    .sort_values("rows", ascending=False)
)

# Keep only columns describing phenotype observations
phenotype_columns = [
    "BioSample_ID",
    "assembly_ID",
    "antibiotic_name",
    "resistance_phenotype",
    "measurement",
    "measurement_sign",
    "measurement_units",
    "ast_standard",
    "laboratory_typing_method",
    "used_ECOFF",
    "database",
    "AMR_associated_publications"
]

# Remove repeated copies of the same phenotype record
phenotype_records = data[phenotype_columns].drop_duplicates()

# Group phenotype records by biological sample and antibiotic
phenotype_groups = (
    phenotype_records
    .groupby(["BioSample_ID", "assembly_ID", "antibiotic_name"])
    .agg(
        record_count=("resistance_phenotype", "size"),
        phenotype_count=("resistance_phenotype", "nunique"),
        phenotypes=("resistance_phenotype", lambda x: sorted(x.unique()))
    )
)

# Identify combinations with more than one phenotype
conflicts = phenotype_groups[
    phenotype_groups["phenotype_count"] > 1
]

# Identify direct resistant-susceptible disagreements
resistant_susceptible_conflicts = conflicts[
    conflicts["phenotypes"].apply(
        lambda x: "resistant" in x and "susceptible" in x
    )
]

# Exclude intermediate observations and check remaining disagreements
binary_records = phenotype_records[
    phenotype_records["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
]

binary_groups = (
    binary_records
    .groupby(["BioSample_ID", "assembly_ID", "antibiotic_name"])
    ["resistance_phenotype"]
    .nunique()
)

binary_conflicts = binary_groups[binary_groups > 1]

# Conclusion: conflicts are mostly caused by data coming from multiple sources
# Decision: Discard intermediate findings for now
print("Unique phenotype records:", len(phenotype_records))
print("Sample-Antibiotic combinations:", len(phenotype_groups))
print("Num of conflicts:", len(conflicts))
print("Resistant-Susceptible conflicts:", len(resistant_susceptible_conflicts))
print("Conflicts after removing intermediates:", len(binary_conflicts))

print("\nConflict types:")
print(conflicts["phenotypes"].value_counts())


# Keep only Resistant and Susceptible observations
binary_records = phenotype_records[
    phenotype_records["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
]

# Group by sample, assembly, and antibiotic
binary_groups = (
    binary_records
    .groupby(["BioSample_ID", "assembly_ID", "antibiotic_name"])
    .agg(
        phenotype_count=("resistance_phenotype", "nunique"),
        phenotype=("resistance_phenotype", "first")
    )
)

# Keep only combinations with one unambiguous phenotype
clean_phenotypes = binary_groups[
    binary_groups["phenotype_count"] == 1
].reset_index()

# Display the results
print("\nUnique phenotypes:", len(clean_phenotypes))

print("\nPhenotype Distribution (%):")
print(
    clean_phenotypes["phenotype"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# 5. Inspecting candidates

# Get all species without duplication (No conflicts here)
taxonomy = data[["BioSample_ID", "assembly_ID", "species"]].drop_duplicates()

# Join cleaned phenotypes with species
phenotypes_with_species = clean_phenotypes.merge(
    taxonomy,
    on=["BioSample_ID", "assembly_ID"],
    how="left"
)

# Combine phenotype counts by species and antibiotic
species_antibiotic_counts = (
    phenotypes_with_species
    .groupby(["species", "antibiotic_name", "phenotype"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["resistant", "susceptible"], fill_value=0)
)

# Total species-antibiotic combination
species_antibiotic_counts["total"] = (species_antibiotic_counts["resistant"]+ species_antibiotic_counts["susceptible"])

# Calculate the size of the smaller class (R vs S)
species_antibiotic_counts["minority_class"] = (species_antibiotic_counts[["resistant", "susceptible"]].min(axis=1))

# Sort by smaller class
ranked_combinations = species_antibiotic_counts.sort_values("minority_class", ascending=False)

# Conclusion: Neisseria gonorrhoeae and Tetracycline is the best combination to start with
print("\nTop 30 Species-Antibiotic Combinations:")
print(ranked_combinations.head(30).to_string())
print("\n --------- \n")

# 6. Inspecting the selected candidate
species_name = "Neisseria gonorrhoeae"
antibiotic = "tetracycline"

# Select the candidate data
selected = clean_phenotypes[clean_phenotypes["antibiotic_name"] == antibiotic].merge(
    data[
        ["BioSample_ID", "assembly_ID", "species","country", "collection_year"]
    ].drop_duplicates(),
    on=["BioSample_ID", "assembly_ID"],
    how="inner"
)

selected = selected[selected["species"] == species_name]

# Identify the selected biological samples
selected_ids = selected[["BioSample_ID", "assembly_ID"]].drop_duplicates()

# Get genomic data of the selected candidate
genomic_data = data.merge(
    selected_ids,
    on=["BioSample_ID", "assembly_ID"],
    how="inner"
)

# Count distinct genomic features
features = genomic_data["amr_element_symbol"].dropna().nunique()

# Count samples with at least one reported genomic feature
samples_with_features = (
    genomic_data.groupby(["BioSample_ID", "assembly_ID"])
    ["amr_element_symbol"].count()
    .gt(0)
    .sum()
)

# Conclusion: Candidate combination Neisseria-Tet is confirmed for the first model
# Next step: data cleaning and labelling
print("Selection:", len(selected))
print("Distinct isolates:", len(selected_ids))
print("Distinct AMR elements:", features)
print("Isolates with features:", samples_with_features)

print("\nCountry Data (will use for geographic study):")
print(selected["country"].isna().sum(), "missing country values")
print(selected["country"].nunique(), "distinct countries")

print("\nTop 15 countries:")
print(selected["country"].value_counts().head(15))

print("\nCollection Years:")
print(selected["collection_year"].value_counts().head(15))

# Count how often each AMR element appears
element_counts = (genomic_data["amr_element_symbol"].value_counts())

print(f"\nAMR element freq:\n{element_counts}")