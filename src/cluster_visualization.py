
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from sklearn.decomposition import PCA

print("\nWHO GLASS - CLUSTER VISUALIZATION")
print("=" * 65)

# ---------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "outputs" / "processed" / "ml"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

ASSIGNMENT_PATH = (
    DATA_DIR / "CLUSTER_SENSITIVITY_FINAL_ASSIGNMENTS.csv"
)

PREPROCESSED_PATH = (
    DATA_DIR / "ML_SENSITIVITY_PREPROCESSED_DATASET.csv"
)

# ---------------------------------------------------------
# 2. LOAD CLUSTER ASSIGNMENTS
# ---------------------------------------------------------

df = pd.read_csv(ASSIGNMENT_PATH)

required_columns = [
    "Region",
    "Year",
    "Original_Cluster",
    "KMeans_Corrected",
    "Hierarchical_Corrected"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required assignment columns are missing.")

region_order = ["AFR", "AMR", "EMR", "EUR", "SEAR", "WPR"]

df["Region"] = pd.Categorical(
    df["Region"],
    categories=region_order,
    ordered=True
)

df = df.sort_values(
    ["Region", "Year"]
).reset_index(drop=True)

if len(df) != 24:
    raise ValueError("Expected 24 region-year observations.")

# ---------------------------------------------------------
# 3. ORIGINAL VS CORRECTED CLUSTER COMPARISON
# ---------------------------------------------------------

methods = [
    ("Original clustering", "Original_Cluster"),
    ("Corrected K-Means", "KMeans_Corrected"),
    ("Corrected hierarchical", "Hierarchical_Corrected")
]

labels = [
    f"{row.Region} {row.Year}"
    for row in df.itertuples()
]

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(15, 11),
    sharey=True
)

for ax, (title, column) in zip(axes, methods):

    values = df[column].to_numpy()

    ax.imshow(
        values.reshape(-1, 1),
        aspect="auto",
        cmap="coolwarm",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([0])
    ax.set_xticklabels(["Cluster"])

    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)

    for i, value in enumerate(values):
        ax.text(
            0,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=8,
            color="black"
        )

    ax.set_ylabel("WHO Region and Year")

fig.suptitle(
    "Original and Corrected Cluster Assignment Comparison",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

comparison_path = (
    FIGURE_DIR / "cluster_assignment_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCluster comparison saved:", comparison_path)

# ---------------------------------------------------------
# 4. LOAD CORRECTED FEATURE DATASET
# ---------------------------------------------------------

pca_data = pd.read_csv(PREPROCESSED_PATH)

pca_features = [
    col for col in pca_data.columns
    if col not in ["Region", "Year"]
]

X = pca_data[pca_features].to_numpy()

if X.shape != (24, 19):
    raise ValueError(
        f"Expected 24 observations and 19 features, got {X.shape}"
    )

# ---------------------------------------------------------
# 5. PCA
# ---------------------------------------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

explained_variance = pca.explained_variance_ratio_

print("\nCORRECTED PCA RESULTS")
print("-" * 65)

print(
    "PC1 explained variance:",
    round(explained_variance[0] * 100, 2), "%"
)

print(
    "PC2 explained variance:",
    round(explained_variance[1] * 100, 2), "%"
)

print(
    "Total explained variance:",
    round(explained_variance.sum() * 100, 2), "%"
)

# ---------------------------------------------------------
# 6. MERGE PCA COORDINATES AND ASSIGNMENTS
# ---------------------------------------------------------

pca_plot_data = pca_data[
    ["Region", "Year"]
].copy()

pca_plot_data["PC1"] = X_pca[:, 0]
pca_plot_data["PC2"] = X_pca[:, 1]

pca_plot_data = pca_plot_data.merge(
    df[
        [
            "Region",
            "Year",
            "KMeans_Corrected",
            "Hierarchical_Corrected"
        ]
    ],
    on=["Region", "Year"],
    validate="one_to_one"
)

# ---------------------------------------------------------
# 7. GENERATE CORRECTED PCA PLOTS
# ---------------------------------------------------------

pca_methods = [
    ("KMeans_Corrected", "Corrected K-Means"),
    ("Hierarchical_Corrected", "Corrected Hierarchical")
]

for column, title in pca_methods:

    plt.figure(figsize=(10, 7))

    plt.scatter(
        pca_plot_data["PC1"],
        pca_plot_data["PC2"],
        c=pca_plot_data[column],
        cmap="coolwarm",
        s=100,
        edgecolors="black"
    )

    for _, row in pca_plot_data.iterrows():

        plt.annotate(
            f"{row['Region']}-{int(row['Year'])}",
            (row["PC1"], row["PC2"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    plt.xlabel(
        f"PC1 ({explained_variance[0] * 100:.2f}% variance)"
    )

    plt.ylabel(
        f"PC2 ({explained_variance[1] * 100:.2f}% variance)"
    )

    plt.title(
        title + " - Corrected 19-Feature Dataset"
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()

    filename = (
        "corrected_kmeans_pca.png"
        if column == "KMeans_Corrected"
        else "corrected_hierarchical_pca.png"
    )

    output_file = FIGURE_DIR / filename

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("PCA plot saved:", output_file)

# ---------------------------------------------------------
# 8. COMPLETION
# ---------------------------------------------------------

print("\nALL CLUSTER VISUALIZATIONS COMPLETED")
print("=" * 65)

# ---------------------------------------------------------
# 9. LEAVE-ONE-REGION-OUT STABILITY VISUALIZATION
# ---------------------------------------------------------

STABILITY_PATH = (
    DATA_DIR / "CLUSTER_STABILITY_LEAVE_ONE_REGION_OUT.csv"
)

stability = pd.read_csv(STABILITY_PATH)

plt.figure(figsize=(10, 6))

x = np.arange(len(stability))
width = 0.35

plt.bar(
    x - width / 2,
    stability["KMeans_ARI_vs_Full"],
    width,
    label="K-Means"
)

plt.bar(
    x + width / 2,
    stability["Hierarchical_ARI_vs_Full"],
    width,
    label="Hierarchical"
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.xticks(
    x,
    stability["Excluded_Region"]
)

plt.xlabel("Excluded WHO Region")
plt.ylabel("Adjusted Rand Index")
plt.title("Leave-One-Region-Out Cluster Stability")

plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

stability_figure = (
    FIGURE_DIR / "leave_one_region_out_stability.png"
)

plt.savefig(
    stability_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nStability visualization saved:", stability_figure)
