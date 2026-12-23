import pandas as pd

# candidates
SPECIES, ANTIBIOTIC = "Escherichia coli", "ampicillin"

ph_cols = ["BioSample_ID", "species", "antibiotic_name", "resistance_phenotype", "database", "country"]
gt_cols = ["BioSample_ID", "amr_element_symbol", "annotation_tool_mode"]

# loading data
ph = pd.read_parquet("data/phenotype.parquet", columns=ph_cols)
gt = pd.read_parquet("data/genotype.parquet", columns=gt_cols)

# Cleaning conflicting data (keeping only one species per isolate)
multi_species = ph.groupby("BioSample_ID")["species"].nunique()
bad_species = set(multi_species[multi_species > 1].index)

# Selecting candidate species-antibiotic combinations
# Keep only binary classes (R or S), removes conflicting data
y = ph[(ph["species"] == SPECIES) & (ph["antibiotic_name"] == ANTIBIOTIC)
       & ph["resistance_phenotype"].isin(["resistant", "susceptible"])
       & ~ph["BioSample_ID"].isin(bad_species)]

# Drop duplicates
phenotype_count = y.groupby("BioSample_ID")["resistance_phenotype"].nunique()
y = y[y["BioSample_ID"].isin(phenotype_count[phenotype_count == 1].index)].drop_duplicates("BioSample_ID").set_index("BioSample_ID")

classes = y["resistance_phenotype"]
print("isolates:", len(y), "\n", classes.value_counts())