import pandas as pd
import pyarrow.parquet as pq

ph_path = "data/phenotype.parquet"
gt_path = "data/genotype.parquet"

# 1. Inspecting the full schema
for name, path in [("PHENOTYPE", ph_path), ("GENOTYPE", gt_path)]:
    f = pq.ParquetFile(path)
    print(f"{name}: {f.metadata.num_rows} rows, {len(f.schema_arrow.names)} columns")
    print(f"Column names:")
    print("\n".join(f"- {name}" for name in f.schema_arrow.names))
    print()
print("\n --------- \n")

# Columns to load
ph_cols = ["BioSample_ID", "assembly_ID", "collection_year", "country", "species", "antibiotic_name", "resistance_phenotype"]

gt_cols = ["BioSample_ID", "assembly_ID", "species", "gene_symbol", "amr_element_symbol", "id"]

ph = pd.read_parquet(ph_path, columns=ph_cols)
gt = pd.read_parquet(gt_path, columns=gt_cols)

# 2. Inspecting columns
# unique and null counts per column
for name, df in [("PHENOTYPE", ph), ("GENOTYPE", gt)]:
    print(f"{name}:")
    print(pd.DataFrame({"unique": df.nunique(dropna=True),
                        "nulls": df.isnull().sum(),
                        "null_%": (df.isnull().mean() * 100).round(1)}))
    print()

# Most common values
iso = ph.drop_duplicates("BioSample_ID")
print(f"Most common species:\n{iso['species'].value_counts().head(15)}")
print(f"\nMost common antibiotics:\n{ph['antibiotic_name'].value_counts().head(15)}")
print(f"\nResistance phenotypes:\n{ph['resistance_phenotype'].value_counts(dropna=False)}")
print(f"\nMost common countries:\n{iso['country'].value_counts(dropna=False).head(10)}")
print(f"\nMost common AMR elements:\n{gt['amr_element_symbol'].value_counts().head(15)}")
print("\n --------- \n")

# 3. Investigating potential features
# are amr_element_symbol and gene_symbol the same? which is better?
both = gt[["gene_symbol", "amr_element_symbol"]].notna().all(axis=1).sum()
gene_only = (gt["gene_symbol"].notna() & gt["amr_element_symbol"].isna()).sum()
element_only = (gt["gene_symbol"].isna() & gt["amr_element_symbol"].notna()).sum()
neither = gt[["gene_symbol", "amr_element_symbol"]].isna().all(axis=1).sum()
print("Both present:", both, "| Gene only:", gene_only, "| Element only:", element_only, "| Neither:", neither)

pairs = gt[["gene_symbol", "amr_element_symbol"]].dropna().drop_duplicates()
print("\nGene --> AMR elements:")
print(pairs.groupby("gene_symbol")["amr_element_symbol"].nunique().sort_values(ascending=False).head(10))
print("\nAMR element --> genes:")
print(pairs.groupby("amr_element_symbol")["gene_symbol"].nunique().sort_values(ascending=False).head(10))

# Duplicates and number of elements per isolate
print("\nDuplicate (isolate, element) rows:", gt.duplicated(["BioSample_ID", "amr_element_symbol"]).sum())
elt_per_iso = gt.drop_duplicates(["BioSample_ID", "amr_element_symbol"]).groupby("BioSample_ID").size()
print("Distinct elements per isolate:")
print(elt_per_iso.describe())
print("\n --------- \n")

# 4. Investigating the phenotype labels
keys = ["BioSample_ID", "antibiotic_name"]

# Conflicting species
print("\nIsolates with more than one species:", (ph.groupby("BioSample_ID")["species"].nunique() > 1).sum())

# Conflicting labels for the same isolate-antibiotic pair
labelled = ph[ph["resistance_phenotype"].notna()]
pair_n = labelled.groupby(keys)["resistance_phenotype"].nunique()
conflict_keys = pair_n[pair_n > 1].reset_index()[keys]
conflicts = labelled.merge(conflict_keys, on=keys)
conflict_types = conflicts.groupby(keys)["resistance_phenotype"].agg(lambda x: tuple(sorted(x.unique())))
print("\nIsolate-antibiotic pairs:", len(pair_n))
print("Pairs with conflicting labels:", len(conflict_keys))
print("Conflict types:")
print(conflict_types.value_counts())

# Keep resistant / susceptible only and drop conflicting pairs
binary = labelled[labelled["resistance_phenotype"].isin(["resistant", "susceptible"])].copy()
binary["n_labels"] = binary.groupby(keys)["resistance_phenotype"].transform("nunique")
print("\nConflicts after removing intermediates:", binary.loc[binary["n_labels"] > 1, keys].drop_duplicates().shape[0])
clean = binary[binary["n_labels"] == 1].drop_duplicates(keys)
print("Clean labelled pairs:", len(clean))
print("Phenotype distribution (%):")
print(clean["resistance_phenotype"].value_counts(normalize=True).mul(100).round(2))
print("\n --------- \n")

# 5. Best Identifier to use to join tables
p_ids, g_ids = set(ph["BioSample_ID"]), set(gt["BioSample_ID"])
print("Phenotype isolates:", len(p_ids), "| Genotype isolates:", len(g_ids))
print("Phenotype isolates with genotype rows:", len(p_ids & g_ids))
print("Phenotype isolates without genotype rows:", len(p_ids - g_ids))
print("Genotype isolates without phenotype rows:", len(g_ids - p_ids))
print("\n --------- \n")

# 6. Inspecting candidates (without TB because I dont trust the values it gave)
t = clean.groupby(["species", "antibiotic_name", "resistance_phenotype"]).size().unstack(fill_value=0)
t = t.reindex(columns=["resistant", "susceptible"], fill_value=0)
t["total"] = t["resistant"] + t["susceptible"]
t["minority"] = t[["resistant", "susceptible"]].min(axis=1)
t["R_ratio"] = (t["resistant"] / t["total"]).round(2)
t = t.drop("Mycobacterium tuberculosis", level="species", errors="ignore")

print("Top 40 species-antibiotic combinations by minority class:")
print(t.sort_values("minority", ascending=False).head(40))
print("\n --------- \n")