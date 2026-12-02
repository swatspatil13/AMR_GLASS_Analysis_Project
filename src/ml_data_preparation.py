
"""
WHO GLASS - ML Data Preparation

Creates one observation per WHO region and reporting year.

Selected indicators:
1. COORD02 - National Coordination Centre
2. COORD04 - National Reference Laboratory
3. QA01     - EQA provided to NRL
4. QA03     - EQA provided to local laboratories
5. QA05     - AST standards followed

Categorical indicators are expanded into percentage-based features.

Output:
- One row per WHO region-year combination
- Region and Year identifier columns
- All available category-specific percentage features
- Numerical surveillance indicators excluded
"""

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MASTER_FILE = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "AMR_GLASS_MASTER.csv"
)

CATEGORY_FILE = (
    BASE_DIR
    / "codes"
    / "AMRGLASSCATEGORY.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "processed"
    / "ml"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. SELECTED INDICATORS
# --------------------------------------------------

CATEGORICAL_INDICATORS = [
    "AMRGLASS_COORD02",
    "AMRGLASS_COORD04",
    "AMRGLASS_QA01",
    "AMRGLASS_QA03",
    "AMRGLASS_QA05",
]

EXPECTED_REGIONS = {
    "AFR",
    "AMR",
    "EMR",
    "EUR",
    "SEAR",
    "WPR",
}

EXPECTED_YEARS = {
    2017,
    2018,
    2019,
    2020,
}


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data():
    """Load master dataset and category metadata."""

    if not MASTER_FILE.exists():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER_FILE}"
        )

    if not CATEGORY_FILE.exists():
        raise FileNotFoundError(
            f"Category metadata not found: {CATEGORY_FILE}"
        )

    data = pd.read_csv(MASTER_FILE)
    categories = pd.read_csv(CATEGORY_FILE)

    return data, categories


# --------------------------------------------------
# 4. PREPARE REGION-YEAR PROFILES
# --------------------------------------------------

def prepare_region_year_profiles(data, categories):
    """
    Create region-year profiles using only the
    five selected categorical indicators.
    """

    required_columns = [
        "IndicatorCode",
        "SpatialDimensionValueCode",
        "TimeDim",
        "DisaggregatingDimension1ValueCode",
        "NumericValue",
    ]

    # Check required columns.
    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Filter selected indicators.
    categorical_data = data[
        data["IndicatorCode"].isin(
            CATEGORICAL_INDICATORS
        )
    ].copy()

    if categorical_data.empty:
        raise ValueError(
            "No selected categorical indicators found."
        )

    # Map category codes to category titles.
    categorical_data = categorical_data.merge(
        categories[["Code", "Title"]],
        left_on="DisaggregatingDimension1ValueCode",
        right_on="Code",
        how="left",
        validate="many_to_one",
    )

    # Check for unmapped category codes.
    if categorical_data["Title"].isna().any():

        unmapped = categorical_data.loc[
            categorical_data["Title"].isna(),
            "DisaggregatingDimension1ValueCode",
        ].unique()

        raise ValueError(
            f"Unmapped category codes found: {unmapped}"
        )

    # Create readable feature names.
    categorical_data["Feature"] = (
        categorical_data["IndicatorCode"]
        + "__"
        + categorical_data["Title"]
        .str.upper()
        .str.replace(
            r"[^A-Z0-9]+",
            "_",
            regex=True,
        )
        .str.strip("_")
    )

    # Check duplicate records before pivoting.
    duplicate_check = categorical_data.duplicated(
        subset=[
            "SpatialDimensionValueCode",
            "TimeDim",
            "IndicatorCode",
            "Feature",
        ],
        keep=False,
    )

    if duplicate_check.any():
        raise ValueError(
            "Duplicate region-year-category records detected."
        )

    # Pivot category percentages into individual features.
    features = categorical_data.pivot(
        index=[
            "SpatialDimensionValueCode",
            "TimeDim",
        ],
        columns="Feature",
        values="NumericValue",
    )

    features = features.reset_index()

    features = features.rename(
        columns={
            "SpatialDimensionValueCode": "Region",
            "TimeDim": "Year",
        }
    )

    features.columns.name = None

    # --------------------------------------------------
    # 5. VALIDATE REGION-YEAR COVERAGE
    # --------------------------------------------------

    expected_profiles = {
        (region, year)
        for region in EXPECTED_REGIONS
        for year in EXPECTED_YEARS
    }

    actual_profiles = set(
        zip(
            features["Region"],
            features["Year"],
        )
    )

    if actual_profiles != expected_profiles:

        missing_profiles = (
            expected_profiles - actual_profiles
        )

        unexpected_profiles = (
            actual_profiles - expected_profiles
        )

        raise ValueError(
            "Unexpected region-year coverage.\n"
            f"Missing profiles: {missing_profiles}\n"
            f"Unexpected profiles: {unexpected_profiles}"
        )

    # Identify feature columns.
    feature_columns = [
        col for col in features.columns
        if col not in ["Region", "Year"]
    ]

    # --------------------------------------------------
    # 6. VALIDATE FEATURE AVAILABILITY
    # --------------------------------------------------

    for indicator in CATEGORICAL_INDICATORS:

        indicator_features = [
            col for col in feature_columns
            if col.startswith(indicator + "__")
        ]

        if not indicator_features:
            raise ValueError(
                f"No category features found for {indicator}"
            )

    print(
        f"\nValidated {len(feature_columns)} "
        "categorical features."
    )

    # --------------------------------------------------
    # 7. CHECK MISSING VALUES
    # --------------------------------------------------

    missing_values = (
        features[feature_columns]
        .isnull()
        .sum()
    )

    if missing_values.any():

        raise ValueError(
            "Missing values detected in selected features:\n"
            f"{missing_values[missing_values > 0]}"
        )

    # --------------------------------------------------
    # 8. CHECK CATEGORY PERCENTAGE TOTALS
    # --------------------------------------------------

    for indicator in CATEGORICAL_INDICATORS:

        indicator_features = [
            col for col in feature_columns
            if col.startswith(indicator + "__")
        ]

        row_totals = (
            features[indicator_features]
            .sum(axis=1)
        )

        valid_totals = (
            (row_totals - 100).abs() < 0.01
        )

        if not valid_totals.all():

            invalid_rows = features.loc[
                ~valid_totals,
                ["Region", "Year"],
            ].copy()

            invalid_rows["Percentage_Total"] = (
                row_totals[~valid_totals]
            )

            raise ValueError(
                f"Category percentages do not sum to 100 "
                f"for {indicator}:\n{invalid_rows}"
            )

    # --------------------------------------------------
    # 9. SORT FINAL DATASET
    # --------------------------------------------------

    features = (
        features
        .sort_values(["Region", "Year"])
        .reset_index(drop=True)
    )

    return features


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nWHO GLASS - ML DATA PREPARATION")
    print("=" * 55)

    # Load data.
    data, categories = load_data()

    print("\nMaster dataset loaded:", data.shape)
    print("Category metadata loaded:", categories.shape)

    # Prepare profiles.
    profiles = prepare_region_year_profiles(
        data,
        categories,
    )

    # Save output.
    output_file = (
        OUTPUT_DIR / "ML_FEATURE_DATASET.csv"
    )

    profiles.to_csv(
        output_file,
        index=False,
    )

    # Identify feature columns.
    feature_columns = [
        col for col in profiles.columns
        if col not in ["Region", "Year"]
    ]

    # --------------------------------------------------
    # 11. DISPLAY VALIDATION RESULTS
    # --------------------------------------------------

    print("\nML FEATURE DATASET CREATED SUCCESSFULLY")
    print("=" * 55)

    print("\nOutput file:")
    print(output_file)

    print("\nDataset shape:", profiles.shape)

    print("Number of observations:", len(profiles))

    print("Number of features:", len(feature_columns))

    print("\nRegions:")
    print(sorted(profiles["Region"].unique()))

    print("\nYears:")
    print(sorted(profiles["Year"].unique()))

    print("\nSelected indicators:")
    for indicator in CATEGORICAL_INDICATORS:
        print(" -", indicator)

    print("\nGenerated features:")

    for feature in feature_columns:
        print(" -", feature)

    print("\nMissing values:")
    print(
        profiles.isnull()
        .sum()
        .to_string()
    )

    print("\nFirst five observations:")
    print(
        profiles.head()
        .to_string(index=False)
    )

    print("\nFinal dataset dimensions:")
    print(
        f"{len(profiles)} observations x "
        f"{len(feature_columns)} features"
    )

    print("\nData preparation completed.")


if __name__ == "__main__":
    main()
