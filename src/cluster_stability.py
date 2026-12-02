
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

print("\nWHO GLASS - REGION-LEVEL CLUSTER STABILITY ANALYSIS")
print("=" * 70)

# ---------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "processed" / "ml"

DATA_PATH = DATA_DIR / "ML_SENSITIVITY_PREPROCESSED_DATASET.csv"
ASSIGNMENT_PATH = DATA_DIR / "CLUSTER_SENSITIVITY_FINAL_ASSIGNMENTS.csv"

K = 2
RANDOM_STATE = 42

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

data = pd.read_csv(DATA_PATH)
assignments = pd.read_csv(ASSIGNMENT_PATH)

feature_columns = [
    col for col in data.columns
    if col not in ["Region", "Year"]
]

X = data[feature_columns].to_numpy()

if len(data) != 24:
    raise ValueError("Expected 24 region-year observations.")

regions = sorted(data["Region"].unique())

if len(regions) != 6:
    raise ValueError("Expected six WHO regions.")

print("\nDataset shape:", data.shape)
print("Number of regions:", len(regions))
print("Number of features:", len(feature_columns))

# ---------------------------------------------------------
# 3. FULL-DATA BASELINE CLUSTERS
# ---------------------------------------------------------

full_kmeans = KMeans(
    n_clusters=K,
    random_state=RANDOM_STATE,
    n_init=50,
    max_iter=500
)

full_kmeans_labels = full_kmeans.fit_predict(X)

full_hierarchical = AgglomerativeClustering(
    n_clusters=K,
    linkage="ward"
)

full_hierarchical_labels = full_hierarchical.fit_predict(X)

print("\nFULL-DATA BASELINE")
print("-" * 70)

print(
    "K-Means silhouette:",
    round(silhouette_score(X, full_kmeans_labels), 4)
)

print(
    "Hierarchical silhouette:",
    round(silhouette_score(X, full_hierarchical_labels), 4)
)

# ---------------------------------------------------------
# 4. LEAVE-ONE-REGION-OUT ANALYSIS
# ---------------------------------------------------------

results = []

for region in regions:

    print(f"\nExcluding region: {region}")

    # Keep all observations except the selected region
    mask = data["Region"].to_numpy() != region

    X_subset = X[mask]

    # Full-data baseline assignments for retained rows
    baseline_kmeans = full_kmeans_labels[mask]
    baseline_hierarchical = full_hierarchical_labels[mask]

    # Refit K-Means
    km = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=50,
        max_iter=500
    )

    km_labels = km.fit_predict(X_subset)

    # Refit hierarchical clustering
    hc = AgglomerativeClustering(
        n_clusters=K,
        linkage="ward"
    )

    hc_labels = hc.fit_predict(X_subset)

    # Compare assignments with full-data baseline
    ari_kmeans = adjusted_rand_score(
        baseline_kmeans,
        km_labels
    )

    ari_hierarchical = adjusted_rand_score(
        baseline_hierarchical,
        hc_labels
    )

    ari_between_methods = adjusted_rand_score(
        km_labels,
        hc_labels
    )

    results.append({
        "Excluded_Region": region,
        "Observations_Retained": len(X_subset),
        "KMeans_ARI_vs_Full": ari_kmeans,
        "Hierarchical_ARI_vs_Full": ari_hierarchical,
        "ARI_Between_Methods": ari_between_methods
    })

    print("Retained observations:", len(X_subset))
    print("K-Means ARI vs full:", round(ari_kmeans, 4))
    print("Hierarchical ARI vs full:", round(ari_hierarchical, 4))
    print("Agreement between methods:", round(ari_between_methods, 4))

# ---------------------------------------------------------
# 5. SAVE RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

output_path = DATA_DIR / "CLUSTER_STABILITY_LEAVE_ONE_REGION_OUT.csv"

results_df.to_csv(output_path, index=False)

print("\nSTABILITY SUMMARY")
print("-" * 70)
print(results_df.round(4).to_string(index=False))

print("\nMEAN ARI")
print("-" * 70)

print(
    "K-Means:",
    round(results_df["KMeans_ARI_vs_Full"].mean(), 4)
)

print(
    "Hierarchical:",
    round(results_df["Hierarchical_ARI_vs_Full"].mean(), 4)
)

print(
    "Between methods:",
    round(results_df["ARI_Between_Methods"].mean(), 4)
)

print("\nSaved:", output_path)

print("\nREGION-LEVEL STABILITY ANALYSIS COMPLETED")
print("=" * 70)
