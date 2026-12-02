
"""
WHO GLASS - K-Means Clustering

Performs K-Means clustering on Hellinger-transformed
WHO GLASS region-year profiles.

Methods:
- K-Means clustering
- Candidate cluster counts: 2 to 5
- Evaluation: Silhouette Score and Davies-Bouldin Index
- Comparison with hierarchical clustering using ARI

Outputs:
- K-Means evaluation metrics
- Cluster assignments
- PCA cluster visualisation
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)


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

HIERARCHICAL_FILE = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
    / "HIERARCHICAL_CLUSTER_ASSIGNMENTS.csv"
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

RANDOM_STATE = 42
N_INIT = 50
MAX_ITER = 500


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    if data.empty:
        raise ValueError("Input dataset is empty.")

    return data


# --------------------------------------------------
# 4. PREPARE FEATURES
# --------------------------------------------------

def prepare_features(data):

    identifier_columns = ["Region", "Year"]

    for column in identifier_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing identifier column: {column}"
            )

    feature_columns = [
        col for col in data.columns
        if col not in identifier_columns
    ]

    X = data[feature_columns].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite values found in feature matrix."
        )

    if len(X) <= max(CLUSTER_COUNTS):
        raise ValueError(
            "Insufficient observations for requested clusters."
        )

    return X, feature_columns


# --------------------------------------------------
# 5. LOAD HIERARCHICAL RESULTS
# --------------------------------------------------

def load_hierarchical_results():

    if not HIERARCHICAL_FILE.exists():
        raise FileNotFoundError(
            f"Hierarchical assignments not found: "
            f"{HIERARCHICAL_FILE}"
        )

    hierarchical = pd.read_csv(HIERARCHICAL_FILE)

    required_columns = [
        "Region",
        "Year",
        "Cluster_k2",
    ]

    if not all(
        col in hierarchical.columns
        for col in required_columns
    ):
        raise ValueError(
            "Hierarchical assignments do not contain "
            "the required columns."
        )

    return hierarchical


# --------------------------------------------------
# 6. PERFORM K-MEANS
# --------------------------------------------------

def perform_kmeans(X, k):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
        max_iter=MAX_ITER,
    )

    labels = model.fit_predict(X)

    return model, labels


# --------------------------------------------------
# 7. EVALUATE CLUSTERS
# --------------------------------------------------

def evaluate_clusters(X, labels, k):

    actual_clusters = len(np.unique(labels))

    if actual_clusters < 2 or actual_clusters >= len(X):

        return {
            "Requested_Clusters": k,
            "Actual_Clusters": actual_clusters,
            "Inertia": np.nan,
            "Silhouette_Score": np.nan,
            "Davies_Bouldin_Index": np.nan,
        }

    silhouette = silhouette_score(
        X,
        labels,
        metric="euclidean",
    )

    davies_bouldin = davies_bouldin_score(
        X,
        labels,
    )

    return {
        "Requested_Clusters": k,
        "Actual_Clusters": actual_clusters,
        "Inertia": np.nan,
        "Silhouette_Score": silhouette,
        "Davies_Bouldin_Index": davies_bouldin,
    }


# --------------------------------------------------
# 8. PCA VISUALISATION
# --------------------------------------------------

def generate_pca_plot(X, labels, k):

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(X)

    plt.figure(figsize=(9, 7))

    for cluster in sorted(np.unique(labels)):

        mask = labels == cluster

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=f"Cluster {cluster}",
            s=90,
        )

    plt.title(
        f"K-Means Clustering of WHO GLASS Profiles (k={k})"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        FIGURE_DIR / f"kmeans_pca_k{k}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("PCA plot saved:", output_file)


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nWHO GLASS - K-MEANS CLUSTERING")
    print("=" * 60)

    data = load_data()

    print("\nDataset loaded:", data.shape)

    X, feature_columns = prepare_features(data)

    print("Observations:", X.shape[0])
    print("Features:", X.shape[1])

    hierarchical = load_hierarchical_results()

    # Confirm matching region-year observations.
    comparison = data[
        ["Region", "Year"]
    ].merge(
        hierarchical,
        on=["Region", "Year"],
        how="left",
        validate="one_to_one",
    )

    if comparison["Cluster_k2"].isna().any():
        raise ValueError(
            "Missing hierarchical cluster assignments."
        )

    evaluation_results = []
    all_assignments = data[["Region", "Year"]].copy()

    ari_results = []

    print("\nK-MEANS EVALUATION")
    print("-" * 60)

    for k in CLUSTER_COUNTS:

        model, labels = perform_kmeans(X, k)

        metrics = evaluate_clusters(X, labels, k)

        metrics["Inertia"] = model.inertia_

        evaluation_results.append(metrics)

        all_assignments[f"KMeans_k{k}"] = labels

        # Compare k=2 K-Means with k=2 hierarchical clustering.
        if k == 2:

            ari = adjusted_rand_score(
                comparison["Cluster_k2"],
                labels,
            )

            ari_results.append({
                "Comparison": "KMeans_k2_vs_Hierarchical_k2",
                "Adjusted_Rand_Index": ari,
            })

            print(f"Adjusted Rand Index (k=2): {ari:.4f}")

        print(
            f"k={k} | "
            f"Silhouette={metrics['Silhouette_Score']:.4f} | "
            f"Davies-Bouldin="
            f"{metrics['Davies_Bouldin_Index']:.4f} | "
            f"Inertia={model.inertia_:.4f}"
        )

        # Generate PCA plot for each candidate.
        generate_pca_plot(X, labels, k)

    # --------------------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------------------

    evaluation_df = pd.DataFrame(evaluation_results)

    evaluation_file = (
        OUTPUT_DIR / "KMEANS_CLUSTER_EVALUATION.csv"
    )

    evaluation_df.to_csv(
        evaluation_file,
        index=False,
    )

    assignments_file = (
        OUTPUT_DIR / "KMEANS_CLUSTER_ASSIGNMENTS.csv"
    )

    all_assignments.to_csv(
        assignments_file,
        index=False,
    )

    ari_df = pd.DataFrame(ari_results)

    ari_file = (
        OUTPUT_DIR / "CLUSTER_ALGORITHM_COMPARISON.csv"
    )

    ari_df.to_csv(
        ari_file,
        index=False,
    )

    # --------------------------------------------------
    # 11. DISPLAY SUMMARY
    # --------------------------------------------------

    print("\nEVALUATION SUMMARY")
    print("-" * 60)

    print(evaluation_df.to_string(index=False))

    print("\nALGORITHM COMPARISON")
    print(ari_df.to_string(index=False))

    print("\nSaved files:")
    print(evaluation_file)
    print(assignments_file)
    print(ari_file)

    print("\nK-MEANS CLUSTERING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
