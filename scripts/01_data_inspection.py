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



# 2. Inspecting identifiers
columns_to_inspect = [
    "BioSample_ID",
    "assembly_ID",
    "SRA_accession",
    "isolate",
    "antibiotic_name",
    "resistance_phenotype",
    "genus",
    "species",
    "country",
    "collection_year",
    "gene_symbol",
    "organism",
    "taxon_id",
    "id", # gene_id i think?
    "amr_element_symbol",
]

print("Unique Values:")
for column in columns_to_inspect:
    print(f"{column}: {data[column].nunique(dropna=True)}")

print(f"\nNull values:\n{data[columns_to_inspect].isnull().sum()}")

print(f"\nMost common organisms:\n{data['organism'].value_counts().head(15)}")
print(f"\nMost common species:\n{data['species'].value_counts().head(15)}")
print(f"\nMost common antibiotics:\n{data['antibiotic_name'].value_counts().head(15)}")
print(f"\nResistance phenotypes:\n{data['resistance_phenotype'].value_counts(dropna=False)}")
