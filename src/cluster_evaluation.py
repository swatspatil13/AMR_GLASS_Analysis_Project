
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "processed" / "ml"

# Load original evaluation results
kmeans = pd.read_csv(
    DATA_DIR / "KMEANS_CLUSTER_EVALUATION.csv"
)

hierarchical = pd.read_csv(
    DATA_DIR / "HIERARCHICAL_CLUSTER_EVALUATION.csv"
)

corrected = pd.read_csv(
    DATA_DIR / "CLUSTER_SENSITIVITY_FINAL_EVALUATION.csv"
)

comparison = pd.read_csv(
    DATA_DIR / "CLUSTER_ALGORITHM_COMPARISON.csv"
)

# Extract original k=2 results
km_original = kmeans.loc[
    kmeans["Requested_Clusters"] == 2
].iloc[0]

hc_original = hierarchical.loc[
    hierarchical["Requested_Clusters"] == 2
].iloc[0]

# Extract corrected results
km_corrected = corrected.loc[
    corrected["Method"] == "KMeans"
].iloc[0]

hc_corrected = corrected.loc[
    corrected["Method"] == "Hierarchical"
].iloc[0]

original_ari = comparison.iloc[0]["Adjusted_Rand_Index"]

# Build consolidated table
rows = [
    {
        "Feature_Set": "Original",
        "Algorithm": "K-Means",
        "Clusters": 2,
        "Silhouette": km_original["Silhouette_Score"],
        "Davies_Bouldin": km_original["Davies_Bouldin_Index"],
        "Inertia": km_original["Inertia"],
        "ARI_vs_Original": None
    },
    {
        "Feature_Set": "Original",
        "Algorithm": "Hierarchical",
        "Clusters": 2,
        "Silhouette": hc_original["Silhouette_Score"],
        "Davies_Bouldin": None,
        "Inertia": None,
        "ARI_vs_Original": None
    },
    {
        "Feature_Set": "Corrected",
        "Algorithm": "K-Means",
        "Clusters": 2,
        "Silhouette": km_corrected["Silhouette"],
        "Davies_Bouldin": km_corrected["Davies_Bouldin"],
        "Inertia": None,
        "ARI_vs_Original": km_corrected["ARI_vs_Original"]
    },
    {
        "Feature_Set": "Corrected",
        "Algorithm": "Hierarchical",
        "Clusters": 2,
        "Silhouette": hc_corrected["Silhouette"],
        "Davies_Bouldin": hc_corrected["Davies_Bouldin"],
        "Inertia": None,
        "ARI_vs_Original": hc_corrected["ARI_vs_Original"]
    }
]

results = pd.DataFrame(rows)

output_path = (
    DATA_DIR / "FINAL_CLUSTER_COMPARATIVE_EVALUATION.csv"
)

results.to_csv(output_path, index=False)

print("\nFINAL COMPARATIVE EVALUATION")
print("=" * 75)
print(results.round(4).to_string(index=False))

print("\nOriginal K-Means vs Hierarchical ARI:", original_ari)

print("\nSaved:", output_path)
print("\nCOMPARATIVE EVALUATION COMPLETED")
