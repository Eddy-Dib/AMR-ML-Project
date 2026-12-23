import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

# display settings so wide tables print in full
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 80)

# paths to the two raw tables
ph_path = "data/phenotype.parquet"
gt_path = "data/genotype.parquet"

# 1. Inspecting the schema (from file metadata, nothing loaded yet)
for name, path in [("PHENOTYPE", ph_path), ("GENOTYPE", gt_path)]:
    f = pq.ParquetFile(path)
    print(f"{name}: {f.metadata.num_rows} rows, {len(f.schema_arrow.names)} columns")
    print(f"Column names: {f.schema_arrow.names}\n")
print("\n --------- \n")

# load only the columns used below
ph_cols = ["BioSample_ID", "assembly_ID", "collection_year", "country", "species", "antibiotic_name",
           "resistance_phenotype", "Updated_phenotype_CLSI", "Updated_phenotype_EUCAST",
           "used_ECOFF", "ast_standard", "laboratory_typing_method", "database"]
gt_cols = ["BioSample_ID", "assembly_ID", "species", "gene_symbol", "amr_element_symbol",
           "element_type", "element_subtype", "class", "annotation_tool_mode"]
ph = pd.read_parquet(ph_path, columns=ph_cols)
gt = pd.read_parquet(gt_path, columns=gt_cols)

# 2. Inspecting columns
# unique and null counts per column
for name, df in [("PHENOTYPE", ph), ("GENOTYPE", gt)]:
    print(f"{name}: unique values and nulls")
    print(pd.DataFrame({"unique": df.nunique(dropna=True),
                        "nulls": df.isnull().sum(),
                        "null_%": (df.isnull().mean() * 100).round(1)}))
    print()

# most common values
iso = ph.drop_duplicates("BioSample_ID")
print(f"Most common species (by isolate):\n{iso['species'].value_counts().head(15)}")
print(f"\nMost common antibiotics (by row):\n{ph['antibiotic_name'].value_counts().head(15)}")
print(f"\nResistance phenotypes:\n{ph['resistance_phenotype'].value_counts(dropna=False)}")
print(f"\nMost common countries (by isolate):\n{iso['country'].value_counts(dropna=False).head(10)}")
print(f"\nElement subtypes:\n{gt['element_subtype'].value_counts()}")
print(f"\nElement classes:\n{gt['class'].value_counts().head(15)}")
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

# point mutations versus acquired genes
print("\nMost common point mutations:")
print(gt.loc[gt["element_subtype"] == "POINT", "amr_element_symbol"].value_counts().head(10))

# duplicates and number of elements per isolate
print("\nDuplicate (isolate, element) rows:", gt.duplicated(["BioSample_ID", "amr_element_symbol"]).sum())
per_iso = gt.drop_duplicates(["BioSample_ID", "amr_element_symbol"]).groupby("BioSample_ID").size()
print("Distinct elements per isolate:")
print(per_iso.describe())
print("\n --------- \n")

# 4. Investigating the phenotype labels
keys = ["BioSample_ID", "antibiotic_name"]

# rows without a label: can the updated columns rescue them?
nolab = ph[ph["resistance_phenotype"].isna()]
print("Rows without a label:", len(nolab))
print("With updated CLSI label:", nolab["Updated_phenotype_CLSI"].notna().sum())
print("With updated EUCAST label:", nolab["Updated_phenotype_EUCAST"].notna().sum())
print("With neither:", (nolab["Updated_phenotype_CLSI"].isna() & nolab["Updated_phenotype_EUCAST"].isna()).sum())

# is there exactly one species per isolate?
print("\nIsolates with more than one species:", (ph.groupby("BioSample_ID")["species"].nunique() > 1).sum())

# conflicting labels for the same isolate-antibiotic pair
labelled = ph[ph["resistance_phenotype"].notna()]
pair_n = labelled.groupby(keys)["resistance_phenotype"].nunique()
conflict_keys = pair_n[pair_n > 1].reset_index()[keys]
conflicts = labelled.merge(conflict_keys, on=keys)
conflict_types = conflicts.groupby(keys)["resistance_phenotype"].agg(lambda x: tuple(sorted(x.unique())))
print("\nIsolate-antibiotic pairs:", len(pair_n))
print("Pairs with conflicting labels:", len(conflict_keys))
print("Conflict types:")
print(conflict_types.value_counts())

# keep resistant / susceptible only and drop pairs that still disagree
binary = labelled[labelled["resistance_phenotype"].isin(["resistant", "susceptible"])].copy()
binary["n_labels"] = binary.groupby(keys)["resistance_phenotype"].transform("nunique")
print("\nConflicts after removing intermediates:", binary.loc[binary["n_labels"] > 1, keys].drop_duplicates().shape[0])
clean = binary[binary["n_labels"] == 1].drop_duplicates(keys)
print("Clean labelled pairs:", len(clean))
print("Phenotype distribution (%):")
print(clean["resistance_phenotype"].value_counts(normalize=True).mul(100).round(2))
print("\n --------- \n")

# 5. Link between the two tables
p_ids, g_ids = set(ph["BioSample_ID"]), set(gt["BioSample_ID"])
print("Phenotype isolates:", len(p_ids), "| Genotype isolates:", len(g_ids))
print("Phenotype isolates with genotype rows:", len(p_ids & g_ids))
print("Phenotype isolates without genotype rows:", len(p_ids - g_ids))
print("Genotype isolates without phenotype rows:", len(g_ids - p_ids))
print("\n --------- \n")

# 6. Inspecting candidates (tuberculosis excluded: AMRFinderPlus has no TB mutation catalogue)
t = clean.groupby(["species", "antibiotic_name", "resistance_phenotype"]).size().unstack(fill_value=0)
t = t.reindex(columns=["resistant", "susceptible"], fill_value=0)
t["total"] = t["resistant"] + t["susceptible"]
t["minority"] = t[["resistant", "susceptible"]].min(axis=1)
t["R_share"] = (t["resistant"] / t["total"]).round(2)
t["ecoff_%"] = (clean.assign(e=clean["used_ECOFF"].eq("yes")).groupby(["species", "antibiotic_name"])["e"].mean() * 100).round(0)
t = t.drop("Mycobacterium tuberculosis", level="species", errors="ignore")
print("Top 40 species-antibiotic combinations by minority class:")
print(t.sort_values("minority", ascending=False).head(40))
print("\n --------- \n")

# 7. Inspecting one selected candidate (change these two after reading section 6)
SPECIES = "Escherichia coli"
ANTIBIOTIC = "ampicillin"

selected = clean[(clean["species"] == SPECIES) & (clean["antibiotic_name"] == ANTIBIOTIC)]
sel_ids = set(selected["BioSample_ID"])
sel_gt = gt[gt["BioSample_ID"].isin(sel_ids)]

# size, classes and feature availability
print("Selected isolates:", len(selected))
print(selected["resistance_phenotype"].value_counts())
print("Distinct AMR elements:", sel_gt["amr_element_symbol"].nunique())
with_features = sel_gt["BioSample_ID"].nunique()
print("Isolates with at least one element:", with_features, "| with none:", len(sel_ids) - with_features)
counts = sel_gt.drop_duplicates(["BioSample_ID", "amr_element_symbol"]).groupby("BioSample_ID").size()
print("Elements per isolate (zero-hit isolates included):")
print(counts.reindex(list(sel_ids), fill_value=0).describe())

# label provenance
for c in ["laboratory_typing_method", "ast_standard", "used_ECOFF", "database"]:
    print(f"\n{c}:")
    print(selected[c].value_counts(dropna=False).head(8))

# does the annotation mode relate to the label?
mode = sel_gt.drop_duplicates("BioSample_ID").set_index("BioSample_ID")["annotation_tool_mode"]
print("\nAnnotation mode vs label:")
print(pd.crosstab(selected["BioSample_ID"].map(mode).fillna("no genotype"), selected["resistance_phenotype"]))

# geography and time
print("\nMissing country:", selected["country"].isna().sum(), "| distinct countries:", selected["country"].nunique())
print(selected["country"].value_counts().head(15))
print("\nCollection years:")
print(selected["collection_year"].describe())

# element prevalence in each class (sanity check against known biology)
elem = (sel_gt.drop_duplicates(["BioSample_ID", "amr_element_symbol"])
              .merge(selected[["BioSample_ID", "resistance_phenotype"]], on="BioSample_ID"))
prev = pd.crosstab(elem["amr_element_symbol"], elem["resistance_phenotype"])
prev["count"] = prev.sum(axis=1)
prev[["resistant", "susceptible"]] = prev[["resistant", "susceptible"]] / selected["resistance_phenotype"].value_counts()
print("\nTop 25 elements: share of resistant / susceptible isolates carrying each")
print(prev.sort_values("count", ascending=False).head(25).round(3))