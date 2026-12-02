
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FOLDER = BASE / "outputs" / "processed" / "ml"

files = [
    "KMEANS_CLUSTER_EVALUATION.csv",
    "HIERARCHICAL_CLUSTER_EVALUATION.csv",
    "CLUSTER_PROFILE_MEANS.csv",
    "CLUSTER_PROFILE_DIFFERENCES.csv",
    "CLUSTER_SENSITIVITY_FINAL_EVALUATION.csv",
    "CLUSTER_SENSITIVITY_FINAL_ASSIGNMENTS.csv",
    "CLUSTER_SENSITIVITY_PROFILE_MEANS.csv",
    "CLUSTER_STABILITY_LEAVE_ONE_REGION_OUT.csv",
    "FINAL_CLUSTER_COMPARATIVE_EVALUATION.csv",
    "CLUSTER_ALGORITHM_COMPARISON.csv"
]

for filename in files:
    path = FOLDER / filename

    print("\n" + "=" * 80)
    print(filename)
    print("=" * 80)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print(df.to_string(index=False))
