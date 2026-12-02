
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    davies_bouldin_score
)
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "outputs" / "processed" / "ml"
    / "ML_FEATURE_DATASET.csv"
)

ORIGINAL_ASSIGNMENTS = (
    ROOT / "outputs" / "processed" / "ml"
    / "KMEANS_CLUSTER_ASSIGNMENTS.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "processed" / "ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("\nWHO GLASS - FINAL SENSITIVITY ANALYSIS")
print("=" * 65)


# ==================================================
# 2. LOAD DATA
# ==================================================

data = pd.read_csv(DATA_PATH)
original = pd.read_csv(ORIGINAL_ASSIGNMENTS)

metadata = data[["Region", "Year"]].copy()

features = data.drop(columns=["Region", "Year"])

original_labels = original[
    ["Region", "Year", "KMeans_k2"]
].rename(
    columns={"KMeans_k2": "Original_Cluster"}
)

if len(data) != len(original):
    raise ValueError("Dataset and cluster assignments differ in size.")

print("Original dataset:", data.shape)
print("Original cluster assignments:", original.shape)


# ==================================================
# 3. EXCLUDE NON-ENROLMENT FEATURES
# ==================================================

excluded_features = [
    col for col in features.columns
    if "NOT_ENROLLED_IN_GLASS" in col
]

if len(excluded_features) != 5:
    raise ValueError(
        f"Expected 5 non-enrolment features, "
        f"found {len(excluded_features)}."
    )

features = features.drop(columns=excluded_features)

print("\nExcluded features:")

for feature in excluded_features:
    print("-", feature)


# ==================================================
# 4. DEFINE INDICATOR GROUPS
# ==================================================

indicator_groups = {
    "COORD02": [
        col for col in features.columns
        if "AMRGLASS_COORD02__" in col
    ],
    "COORD04": [
        col for col in features.columns
        if "AMRGLASS_COORD04__" in col
    ],
    "QA01": [
        col for col in features.columns
        if "AMRGLASS_QA01__" in col
    ],
    "QA03": [
        col for col in features.columns
        if "AMRGLASS_QA03__" in col
    ],
    "QA05": [
        col for col in features.columns
        if "AMRGLASS_QA05__" in col
    ]
}

if any(len(columns) == 0 for columns in indicator_groups.values()):
    raise ValueError("One or more indicator groups have no features.")


# ==================================================
# 5. RENORMALIZE AND APPLY HELLINGER TRANSFORMATION
# ==================================================

n_groups = len(indicator_groups)

group_weight = 1 / np.sqrt(n_groups)

processed_groups = []

print("\nINDICATOR GROUP PREPROCESSING")
print("-" * 65)

for group_name, columns in indicator_groups.items():

    # Convert percentages to proportions
    proportions = features[columns].astype(float) / 100.0

    # Renormalize remaining categories within each indicator
    row_totals = proportions.sum(axis=1)

    if (row_totals <= 0).any():
        raise ValueError(
            f"Zero category total found in {group_name}."
        )

    proportions = proportions.div(
        row_totals,
        axis=0
    )

    # Verify normalized row totals
    if not np.allclose(
        proportions.sum(axis=1).values,
        1.0
    ):
        raise ValueError(
            f"Renormalization failed for {group_name}."
        )

    # Hellinger transformation
    hellinger = np.sqrt(proportions)

    # Equal indicator-group weighting
    weighted = hellinger * group_weight

    processed_groups.append(weighted)

    print(
        f"{group_name}: "
        f"{len(columns)} features | "
        f"Weight = {group_weight:.4f}"
    )


reduced_features = pd.concat(
    processed_groups,
    axis=1
)

if reduced_features.isna().any().any():
    raise ValueError("Missing values found after preprocessing.")

print("\nRemaining features:", reduced_features.shape[1])
print("Processed observations:", reduced_features.shape[0])


# ==================================================
# 6. K-MEANS CLUSTERING
# ==================================================

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=50,
    max_iter=500
)

kmeans_labels = kmeans.fit_predict(reduced_features)

kmeans_silhouette = silhouette_score(
    reduced_features,
    kmeans_labels
)

kmeans_db = davies_bouldin_score(
    reduced_features,
    kmeans_labels
)


# ==================================================
# 7. HIERARCHICAL CLUSTERING
# ==================================================

distance_matrix = pdist(
    reduced_features,
    metric="euclidean"
)

linkage_matrix = linkage(
    distance_matrix,
    method="ward"
)

hierarchical_labels = fcluster(
    linkage_matrix,
    t=2,
    criterion="maxclust"
)

hierarchical_silhouette = silhouette_score(
    reduced_features,
    hierarchical_labels
)

hierarchical_db = davies_bouldin_score(
    reduced_features,
    hierarchical_labels
)


# ==================================================
# 8. COMPARE CLUSTER ASSIGNMENTS
# ==================================================

comparison = metadata.merge(
    original_labels,
    on=["Region", "Year"],
    how="inner",
    validate="one_to_one"
)

if len(comparison) != len(metadata):
    raise ValueError("Mismatch during cluster assignment merge.")

comparison["KMeans_Corrected"] = kmeans_labels

comparison["Hierarchical_Corrected"] = (
    hierarchical_labels
)

ari_kmeans = adjusted_rand_score(
    comparison["Original_Cluster"],
    comparison["KMeans_Corrected"]
)

ari_hierarchical = adjusted_rand_score(
    comparison["Original_Cluster"],
    comparison["Hierarchical_Corrected"]
)

ari_methods = adjusted_rand_score(
    kmeans_labels,
    hierarchical_labels
)


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\nFINAL SENSITIVITY RESULTS")
print("-" * 65)

print("\nK-MEANS")
print(f"Silhouette Score: {kmeans_silhouette:.4f}")
print(f"Davies-Bouldin Index: {kmeans_db:.4f}")
print(f"ARI vs Original: {ari_kmeans:.4f}")

print("\nHIERARCHICAL CLUSTERING")
print(f"Silhouette Score: {hierarchical_silhouette:.4f}")
print(f"Davies-Bouldin Index: {hierarchical_db:.4f}")
print(f"ARI vs Original: {ari_hierarchical:.4f}")

print("\nAGREEMENT BETWEEN METHODS")
print(f"Adjusted Rand Index: {ari_methods:.4f}")


# ==================================================
# 10. CLUSTER SIZES
# ==================================================

print("\nK-MEANS CLUSTER SIZES")
print("-" * 65)

print(
    pd.Series(kmeans_labels)
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nHIERARCHICAL CLUSTER SIZES")
print("-" * 65)

print(
    pd.Series(hierarchical_labels)
    .value_counts()
    .sort_index()
    .to_string()
)


# ==================================================
# 11. SAVE ASSIGNMENTS
# ==================================================

assignment_path = (
    OUTPUT_DIR
    / "CLUSTER_SENSITIVITY_FINAL_ASSIGNMENTS.csv"
)

comparison.to_csv(
    assignment_path,
    index=False
)


# ==================================================
# 12. SAVE EVALUATION
# ==================================================

evaluation = pd.DataFrame([
    {
        "Method": "KMeans",
        "Silhouette": kmeans_silhouette,
        "Davies_Bouldin": kmeans_db,
        "ARI_vs_Original": ari_kmeans
    },
    {
        "Method": "Hierarchical",
        "Silhouette": hierarchical_silhouette,
        "Davies_Bouldin": hierarchical_db,
        "ARI_vs_Original": ari_hierarchical
    }
])

evaluation_path = (
    OUTPUT_DIR
    / "CLUSTER_SENSITIVITY_FINAL_EVALUATION.csv"
)

evaluation.to_csv(
    evaluation_path,
    index=False
)


# ==================================================
# 13. SAVE PREPROCESSED FEATURES
# ==================================================

processed_output = pd.concat(
    [metadata, reduced_features],
    axis=1
)

processed_path = (
    OUTPUT_DIR
    / "ML_SENSITIVITY_PREPROCESSED_DATASET.csv"
)

processed_output.to_csv(
    processed_path,
    index=False
)


# ==================================================
# 14. COMPLETION
# ==================================================

print("\nSAVED FILES")
print("-" * 65)

print(assignment_path)
print(evaluation_path)
print(processed_path)

print("\nFINAL SENSITIVITY ANALYSIS COMPLETED")
print("=" * 65)
