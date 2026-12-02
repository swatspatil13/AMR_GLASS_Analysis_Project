
import pandas as pd
import numpy as np
from pathlib import Path

print("\nWHO GLASS - CORRECTED SENSITIVITY CLUSTER PROFILING")
print("=" * 65)

# ---------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "outputs" / "processed" / "ml"
    / "ML_FEATURE_DATASET.csv"
)

ASSIGNMENT_PATH = (
    BASE_DIR / "outputs" / "processed" / "ml"
    / "CLUSTER_SENSITIVITY_FINAL_ASSIGNMENTS.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "processed" / "ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

data = pd.read_csv(DATA_PATH)
assignments = pd.read_csv(ASSIGNMENT_PATH)

print("\nOriginal feature dataset:", data.shape)
print("Sensitivity assignments:", assignments.shape)

# Merge assignments with original percentages
df = data.merge(
    assignments[
        [
            "Region",
            "Year",
            "KMeans_Corrected",
            "Hierarchical_Corrected"
        ]
    ],
    on=["Region", "Year"],
    how="inner",
    validate="one_to_one"
)

if len(df) != 24:
    raise ValueError(
        f"Expected 24 matched observations, found {len(df)}"
    )

# ---------------------------------------------------------
# 3. IDENTIFY INDICATOR GROUPS
# ---------------------------------------------------------

feature_columns = [
    col for col in data.columns
    if col not in ["Region", "Year"]
    and not col.endswith("__NOT_ENROLLED_IN_GLASS")
]

groups = {}

for col in feature_columns:
    indicator = col.split("__")[0]
    groups.setdefault(indicator, []).append(col)

print("\nINDICATOR GROUPS")
print("-" * 65)

for indicator, columns in groups.items():
    print(f"{indicator}: {len(columns)} categories")

# ---------------------------------------------------------
# 4. RENORMALISE REMAINING CATEGORY PERCENTAGES
# ---------------------------------------------------------

profile_data = df[
    ["Region", "Year", "KMeans_Corrected",
     "Hierarchical_Corrected"]
].copy()

for indicator, columns in groups.items():

    totals = df[columns].sum(axis=1)

    if (totals <= 0).any():
        raise ValueError(
            f"Zero percentage total detected in {indicator}"
        )

    for col in columns:
        profile_data[col] = (
            df[col] / totals * 100
        )

    # Validate that each indicator sums to 100
    check = profile_data[columns].sum(axis=1)

    if not np.allclose(check, 100, atol=0.01):
        raise ValueError(
            f"Renormalisation failed for {indicator}"
        )

print("\nRenormalisation successful.")
print("All five indicators sum to 100% per observation.")

# ---------------------------------------------------------
# 5. PROFILE BOTH CLUSTERING METHODS
# ---------------------------------------------------------

all_profiles = []

methods = {
    "KMeans": "KMeans_Corrected",
    "Hierarchical": "Hierarchical_Corrected"
}

for method, cluster_column in methods.items():

    print(f"\n{method.upper()} CLUSTER PROFILES")
    print("-" * 65)

    profile = (
        profile_data
        .groupby(cluster_column)[feature_columns]
        .mean()
    )

    cluster_sizes = (
        profile_data[cluster_column]
        .value_counts()
        .sort_index()
    )

    profile.insert(
        0,
        "Observation_Count",
        cluster_sizes
    )

    print(profile.round(2).to_string())

    # Convert to long format
    long_profile = (
        profile.reset_index()
        .melt(
            id_vars=[cluster_column, "Observation_Count"],
            value_vars=feature_columns,
            var_name="Feature",
            value_name="Mean_Percentage"
        )
    )

    long_profile.insert(0, "Algorithm", method)
    long_profile = long_profile.rename(
        columns={cluster_column: "Cluster"}
    )

    long_profile["Indicator"] = (
        long_profile["Feature"].str.split("__").str[0]
    )

    long_profile["Category"] = (
        long_profile["Feature"].str.split("__").str[1]
    )

    all_profiles.append(long_profile)

# ---------------------------------------------------------
# 6. SAVE RESULTS
# ---------------------------------------------------------

final_profiles = pd.concat(
    all_profiles,
    ignore_index=True
)

output_path = (
    OUTPUT_DIR / "CLUSTER_SENSITIVITY_PROFILE_MEANS.csv"
)

final_profiles.to_csv(output_path, index=False)

print("\nSAVED FILE")
print("-" * 65)
print(output_path)

print("\nFINAL PROFILE DATASET SHAPE:")
print(final_profiles.shape)

print("\nCORRECTED SENSITIVITY PROFILING COMPLETED")
print("=" * 65)
