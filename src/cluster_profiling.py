
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "processed"
    / "ml"
    / "ML_FEATURE_DATASET.csv"
)

CLUSTER_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "processed"
    / "ml"
    / "KMEANS_CLUSTER_ASSIGNMENTS.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "processed" / "ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nWHO GLASS - CLUSTER PROFILING")
print("=" * 60)

data = pd.read_csv(DATA_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

print("Original feature dataset:", data.shape)
print("Cluster assignment dataset:", clusters.shape)

# Select the two-cluster K-Means solution
clusters = clusters[["Region", "Year", "KMeans_k2"]]

# Merge using Region and Year
df = data.merge(
    clusters,
    on=["Region", "Year"],
    how="inner",
    validate="one_to_one"
)

if len(df) != len(data):
    raise ValueError("Mismatch in observations after merging.")

print("Merged dataset:", df.shape)


# --------------------------------------------------
# 3. IDENTIFY FEATURE COLUMNS
# --------------------------------------------------

identifier_columns = ["Region", "Year", "KMeans_k2"]

feature_columns = [
    col for col in df.columns
    if col not in identifier_columns
]

print("\nNumber of profiling features:", len(feature_columns))


# --------------------------------------------------
# 4. CALCULATE CLUSTER MEANS
# --------------------------------------------------

cluster_means = (
    df.groupby("KMeans_k2")[feature_columns]
    .mean()
    .round(2)
)

print("\nCLUSTER-WISE FEATURE MEANS")
print("-" * 60)
print(cluster_means.to_string())


# --------------------------------------------------
# 5. CALCULATE DIFFERENCES BETWEEN CLUSTERS
# --------------------------------------------------

if 0 in cluster_means.index and 1 in cluster_means.index:

    differences = pd.DataFrame({
        "Cluster_0_Mean": cluster_means.loc[0],
        "Cluster_1_Mean": cluster_means.loc[1]
    })

    differences["Difference_0_minus_1"] = (
        differences["Cluster_0_Mean"]
        - differences["Cluster_1_Mean"]
    )

    differences["Absolute_Difference"] = (
        differences["Difference_0_minus_1"].abs()
    )

    differences = differences.sort_values(
        by="Absolute_Difference",
        ascending=False
    )

    print("\nLARGEST DIFFERENCES BETWEEN CLUSTERS")
    print("-" * 60)
    print(differences.round(2).to_string())

else:
    raise ValueError("Expected exactly two clusters: 0 and 1.")


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

means_path = OUTPUT_DIR / "CLUSTER_PROFILE_MEANS.csv"
differences_path = OUTPUT_DIR / "CLUSTER_PROFILE_DIFFERENCES.csv"

cluster_means.to_csv(means_path)
differences.to_csv(differences_path)

print("\nSaved files:")
print(means_path)
print(differences_path)

print("\nCLUSTER PROFILING COMPLETED")
print("=" * 60)
