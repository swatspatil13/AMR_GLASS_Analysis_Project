
"""
WHO GLASS - ML Preprocessing

Preprocessing pipeline:
1. Load categorical percentage features.
2. Separate identifiers from features.
3. Convert percentages into proportions.
4. Apply Hellinger transformation within each indicator group.
5. Apply equal weighting to the five indicator groups.
6. Save transformed features for clustering.

The Hellinger transformation is suitable for
compositional percentage distributions.
"""

from pathlib import Path
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
    / "ML_FEATURE_DATASET.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. INDICATOR GROUPS
# --------------------------------------------------

INDICATOR_GROUPS = [
    "AMRGLASS_COORD02",
    "AMRGLASS_COORD04",
    "AMRGLASS_QA01",
    "AMRGLASS_QA03",
    "AMRGLASS_QA05",
]


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data():
    """Load the prepared ML feature dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    return data


# --------------------------------------------------
# 4. IDENTIFY FEATURE COLUMNS
# --------------------------------------------------

def identify_feature_columns(data):
    """Separate identifiers and feature columns."""

    identifier_columns = ["Region", "Year"]

    missing_identifiers = [
        col for col in identifier_columns
        if col not in data.columns
    ]

    if missing_identifiers:
        raise ValueError(
            f"Missing identifier columns: {missing_identifiers}"
        )

    feature_columns = [
        col for col in data.columns
        if col not in identifier_columns
    ]

    if not feature_columns:
        raise ValueError("No feature columns found.")

    return identifier_columns, feature_columns


# --------------------------------------------------
# 5. VALIDATE INPUT DATA
# --------------------------------------------------

def validate_input(data, feature_columns):
    """Validate dimensions, missing values and percentages."""

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data.duplicated(["Region", "Year"]).any():
        raise ValueError(
            "Duplicate region-year observations detected."
        )

    if data[feature_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in feature columns."
        )

    values = data[feature_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values detected in feature columns."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative percentage values detected."
        )

    # Check that every selected indicator group exists.
    for indicator in INDICATOR_GROUPS:

        group_columns = [
            col for col in feature_columns
            if col.startswith(indicator + "__")
        ]

        if not group_columns:
            raise ValueError(
                f"No features found for {indicator}."
            )

        # Each indicator group must sum to 100 per observation.
        totals = data[group_columns].sum(axis=1)

        if not np.allclose(
            totals.to_numpy(),
            100.0,
            atol=0.01,
        ):
            raise ValueError(
                f"Percentage totals are invalid for {indicator}."
            )


# --------------------------------------------------
# 6. HELLINGER TRANSFORMATION
# --------------------------------------------------

def hellinger_transform(data, feature_columns):
    """
    Convert percentages to proportions and apply
    the square-root Hellinger transformation.

    Each indicator group is transformed separately
    and assigned equal total feature weight.
    """

    transformed = pd.DataFrame(index=data.index)

    group_weights = {}

    for indicator in INDICATOR_GROUPS:

        group_columns = [
            col for col in feature_columns
            if col.startswith(indicator + "__")
        ]

        # Convert percentage values into proportions.
        proportions = (
            data[group_columns].astype(float) / 100.0
        )

        # Hellinger transformation.
        hellinger_values = np.sqrt(proportions)

        # Equalize the total squared contribution
        # of each indicator group.
        weight = 1.0 / np.sqrt(len(INDICATOR_GROUPS))

        hellinger_values = hellinger_values * weight

        transformed[group_columns] = hellinger_values

        group_weights[indicator] = weight

    return transformed, group_weights


# --------------------------------------------------
# 7. CREATE FINAL PREPROCESSED DATASET
# --------------------------------------------------

def preprocess_data(data):

    identifier_columns, feature_columns = (
        identify_feature_columns(data)
    )

    validate_input(data, feature_columns)

    transformed_features, group_weights = (
        hellinger_transform(data, feature_columns)
    )

    # Preserve Region and Year for identification.
    processed_data = pd.concat(
        [
            data[identifier_columns].reset_index(drop=True),
            transformed_features.reset_index(drop=True),
        ],
        axis=1,
    )

    return processed_data, group_weights


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nWHO GLASS - ML PREPROCESSING")
    print("=" * 55)

    # Load dataset.
    data = load_data()

    print("\nInput dataset shape:", data.shape)

    # Apply preprocessing.
    processed_data, group_weights = preprocess_data(data)

    # Save output.
    output_file = (
        OUTPUT_DIR / "ML_PREPROCESSED_DATASET.csv"
    )

    processed_data.to_csv(
        output_file,
        index=False,
    )

    feature_columns = [
        col for col in processed_data.columns
        if col not in ["Region", "Year"]
    ]

    # Display results.
    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("\nOutput file:")
    print(output_file)

    print("\nProcessed dataset shape:")
    print(processed_data.shape)

    print("\nObservations:", len(processed_data))
    print("Features:", len(feature_columns))

    print("\nTransformation:")
    print("Percentage -> Proportion -> Hellinger transformation")

    print("\nIndicator group weights:")

    for indicator, weight in group_weights.items():
        print(f"{indicator}: {weight:.4f}")

    print("\nMissing values:")
    print(processed_data.isnull().sum().sum())

    print("\nFirst five observations:")
    print(processed_data.head().to_string(index=False))

    print("\nSaved preprocessed dataset successfully.")


if __name__ == "__main__":
    main()
