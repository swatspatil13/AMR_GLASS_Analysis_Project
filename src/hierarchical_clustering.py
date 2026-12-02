
"""
WHO GLASS - Hierarchical Clustering

Performs agglomerative hierarchical clustering
on Hellinger-transformed WHO GLASS profiles.

Method:
- Distance: Euclidean
- Linkage: Ward
- Cluster counts evaluated: 2 to 5
- Evaluation: Silhouette score

Outputs:
- Dendrogram
- Cluster assignments
- Silhouette evaluation results
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster,
)

from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
    / "ML_PREPROCESSED_DATASET.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
)

FIGURE_DIR = (
    BASE_DIR
    / "outputs"
    / "figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

CLUSTER_COUNTS = [2, 3, 4, 5]

LINKAGE_METHOD = "ward"
DISTANCE_METRIC = "euclidean"


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data():
    """Load the preprocessed ML dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    if data.empty:
        raise ValueError("Input dataset is empty.")

    return data


# --------------------------------------------------
# 4. PREPARE CLUSTERING MATRIX
# --------------------------------------------------

def prepare_features(data):
    """Separate identifiers from clustering features."""

    identifier_columns = ["Region", "Year"]

    for column in identifier_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing identifier column: {column}"
            )

    feature_columns = [
        column for column in data.columns
        if column not in identifier_columns
    ]

    if len(feature_columns) == 0:
        raise ValueError("No clustering features found.")

    X = data[feature_columns].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite values found in clustering features."
        )

    if len(X) <= max(CLUSTER_COUNTS):
        raise ValueError(
            "Not enough observations for requested cluster counts."
        )

    return X, feature_columns


# --------------------------------------------------
# 5. PERFORM HIERARCHICAL CLUSTERING
# --------------------------------------------------

def perform_clustering(X):
    """Create Ward linkage matrix."""

    linkage_matrix = linkage(
        X,
        method=LINKAGE_METHOD,
        metric=DISTANCE_METRIC,
        optimal_ordering=True,
    )

    return linkage_matrix


# --------------------------------------------------
# 6. EVALUATE CLUSTER COUNTS
# --------------------------------------------------

def evaluate_clusters(X, linkage_matrix, data):
    """Evaluate candidate cluster counts using silhouette."""

    evaluation_results = []
    cluster_assignments = {}

    for k in CLUSTER_COUNTS:

        labels = fcluster(
            linkage_matrix,
            t=k,
            criterion="maxclust",
        )

        actual_clusters = len(np.unique(labels))

        if actual_clusters < 2 or actual_clusters >= len(X):
            score = np.nan
        else:
            score = silhouette_score(
                X,
                labels,
                metric="euclidean",
            )

        evaluation_results.append({
            "Requested_Clusters": k,
            "Actual_Clusters": actual_clusters,
            "Silhouette_Score": score,
        })

        cluster_assignments[k] = labels

        print(
            f"k={k}: "
            f"actual clusters={actual_clusters}, "
            f"silhouette={score:.4f}"
            if np.isfinite(score)
            else f"k={k}: silhouette unavailable"
        )

    evaluation_df = pd.DataFrame(evaluation_results)

    return evaluation_df, cluster_assignments


# --------------------------------------------------
# 7. GENERATE DENDROGRAM
# --------------------------------------------------

def generate_dendrogram(linkage_matrix, data):
    """Generate and save hierarchical dendrogram."""

    labels = (
        data["Region"].astype(str)
        + "-"
        + data["Year"].astype(str)
    ).tolist()

    plt.figure(figsize=(14, 7))

    dendrogram(
        linkage_matrix,
        labels=labels,
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=0,
    )

    plt.title(
        "WHO GLASS Region-Year Profiles - Hierarchical Clustering"
    )

    plt.xlabel("Region-Year Profiles")
    plt.ylabel("Ward Linkage Distance")

    plt.tight_layout()

    output_file = (
        FIGURE_DIR / "hierarchical_dendrogram.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nDendrogram saved:", output_file)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

def save_results(data, evaluation_df, cluster_assignments):
    """Save cluster assignments and evaluation metrics."""

    # Save evaluation results.
    evaluation_file = (
        OUTPUT_DIR / "HIERARCHICAL_CLUSTER_EVALUATION.csv"
    )

    evaluation_df.to_csv(
        evaluation_file,
        index=False,
    )

    # Save assignments for every candidate k.
    assignments = data[["Region", "Year"]].copy()

    for k, labels in cluster_assignments.items():
        assignments[f"Cluster_k{k}"] = labels

    assignment_file = (
        OUTPUT_DIR / "HIERARCHICAL_CLUSTER_ASSIGNMENTS.csv"
    )

    assignments.to_csv(
        assignment_file,
        index=False,
    )

    print("\nEvaluation saved:", evaluation_file)
    print("Cluster assignments saved:", assignment_file)


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nWHO GLASS - HIERARCHICAL CLUSTERING")
    print("=" * 60)

    data = load_data()

    print("\nDataset loaded:", data.shape)

    X, feature_columns = prepare_features(data)

    print("Observations:", X.shape[0])
    print("Features:", X.shape[1])

    print("\nLinkage method:", LINKAGE_METHOD)
    print("Distance metric:", DISTANCE_METRIC)

    # Generate linkage matrix.
    linkage_matrix = perform_clustering(X)

    print("\nHierarchical clustering completed.")

    # Evaluate candidate cluster counts.
    print("\nCLUSTER EVALUATION")
    print("-" * 60)

    evaluation_df, cluster_assignments = evaluate_clusters(
        X,
        linkage_matrix,
        data,
    )

    print("\nEvaluation summary:")
    print(evaluation_df.to_string(index=False))

    # Generate dendrogram.
    generate_dendrogram(
        linkage_matrix,
        data,
    )

    # Save outputs.
    save_results(
        data,
        evaluation_df,
        cluster_assignments,
    )

    print("\nHIERARCHICAL CLUSTERING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
